from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import re
from statistics import median
import threading
from time import perf_counter

import pytest
import torch

from mirai.core.training.optim.optimizer import build_optimizer, build_cpu_offload_optimizer
from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.training.lifecycle import resume_validation as resume
from mirai.core.training.runtime.contract import validate_training_runtime_config

ENABLED = "zenflow_async_offload"
FRACTION = "zenflow_hot_expert_fraction"
INTERVAL = "zenflow_cold_update_interval"
DEFAULTS = {ENABLED: False, FRACTION: 0.2, INTERVAL: 2}


def test_defaults():
    cfg = TrainingConfig.from_dict({})
    for key, value in DEFAULTS.items():
        assert hasattr(cfg.optimizer, key)
        assert getattr(cfg.optimizer, key) == value


@pytest.mark.parametrize("fraction,interval", [(1.0, 1), (0.25, 4)])
def test_opt_in(fraction, interval):
    cfg = TrainingConfig.from_dict(
        {
            "training": {"optimizer_cpu_offload": True},
            "optimizer": {ENABLED: True, FRACTION: fraction, INTERVAL: interval},
        }
    )
    validate_training_runtime_config(cfg)
    assert cfg.optimizer.zenflow_async_offload is True
    assert cfg.optimizer.zenflow_hot_expert_fraction == fraction
    assert cfg.optimizer.zenflow_cold_update_interval == interval


@pytest.mark.parametrize(
    "key,value,reason",
    [
        (ENABLED, "yes", "bool"),
        (FRACTION, 0.0, "0"),
        (FRACTION, 1.1, "1"),
        (INTERVAL, 0, "1"),
        (INTERVAL, 1.5, "int"),
    ],
)
def test_domain(key, value, reason):
    with pytest.raises(ConfigError, match=rf"(?i){key}.*{reason}") as error:
        TrainingConfig.from_dict({"optimizer": {key: value}})
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


@pytest.mark.parametrize(
    "conflict", ["async_cpu_adamw", "async_cpu_flash_adamw", "in_backward_expert_step"]
)
def test_conflicts(conflict):
    options = {conflict: True} if conflict == "in_backward_expert_step" else {"type": conflict}
    with pytest.raises(ValueError, match=rf"(?i)zenflow.*{conflict}") as error:
        cfg = TrainingConfig.from_dict({"optimizer": {ENABLED: True, **options}})
        validate_training_runtime_config(cfg)
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


@pytest.mark.parametrize("key,value", [(ENABLED, True), (FRACTION, 0.5), (INTERVAL, 3)])
def test_strict_resume(key, value):
    assert resume._resume_contract_from_config({})["optimizer"].get(key) == DEFAULTS[key]
    assert (
        resume._resume_contract_from_config({"optimizer": {key: value}})["optimizer"][key] == value
    )


def _build(params):
    name = "mirai.core.training.optim.zenflow_offload"
    assert importlib.util.find_spec(name) is not None, "Missing gradient-priority optimizer"
    module = importlib.import_module(name)
    assert hasattr(module, "ZenFlowOffload")
    assert DEFAULTS.keys() <= inspect.signature(build_optimizer).parameters.keys()
    result = build_optimizer(
        params=params,
        named_params=[(f"experts.{i}.lora_b", p) for i, p in enumerate(params)],
        optimizer_type="adamw",
        lr=0.01,
        weight_decay=0.0,
        allow_fallback=False,
        zenflow_async_offload=True,
        zenflow_hot_expert_fraction=0.25,
        zenflow_cold_update_interval=2,
    )
    opt = result.optimizer
    assert isinstance(opt, module.ZenFlowOffload)
    for symbol in (
        "step",
        "flush",
        "publish_pending_update",
        "close_async_updates",
        "close",
        "state_dict",
        "load_state_dict",
    ):
        assert hasattr(opt, symbol)
    return result


def _params(device="cpu", size=8):
    return [torch.nn.Parameter(torch.ones(size, device=device)) for _ in range(4)]


def _step(opt, params, values=(1.0, 2.0, 3.0, 100.0)):
    for p, value in zip(params, values, strict=True):
        p.grad = torch.full_like(p, value)
    opt.step()


def test_optimizer_identity():
    result = _build(_params())
    try:
        identity = resume.optimizer_implementation_identity(result)
        assert "zenflow" in identity["implementation"].lower()
        payload = {
            "metadata": {"schema_version": 2},
            "optimizer_identity": identity,
            "config": {},
            "trainer_state": {},
            "strategy_metadata": {},
            "optimizer_state": result.optimizer.state_dict(),
            "scheduler_state": {},
            "rng_state": {},
            "torch_rng_state": torch.get_rng_state(),
            "skipped_steps": 0,
            "consecutive_skipped_steps": 0,
            "early_stop_state": {},
            "runtime_overrides": {},
        }
        args = dict(
            config={},
            resume_path="checkpoint",
            dataset_snapshot_id="",
            cache_snapshot_id="",
            model_snapshot_id="",
            optimizer_result=result,
        )
        resume.validate_resume_checkpoint_compatibility(payload=payload, **args)
        payload["optimizer_identity"] = dict(identity, implementation="torch.optim.adamw.AdamW")
        with pytest.raises(ValueError, match="optimizer implementation mismatch"):
            resume.validate_resume_checkpoint_compatibility(payload=payload, **args)
    finally:
        result.optimizer.close()


@pytest.mark.parametrize("close", ["close", "close_async_updates"])
def test_partition_lag_and_shutdown(monkeypatch, close):
    pools = []
    init = ThreadPoolExecutor.__init__

    def record(pool, *args, **kwargs):
        init(pool, *args, **kwargs)
        pools.append(pool)

    monkeypatch.setattr(ThreadPoolExecutor, "__init__", record)
    before = set(threading.enumerate())
    params = _params()
    opt = _build(params).optimizer
    try:
        _step(opt, params)
        assert (params[3] < 1).all()
        assert all((p == 1).all() for p in params[:3])
        opt.publish_pending_update()
        assert all((p == 1).all() for p in params[:3])
        _step(opt, params)
        if close == "close":
            opt.flush()
        else:
            opt.publish_pending_update()
        assert all((p < 1).all() for p in params)
        assert len(pools) == 1 and pools[0]._max_workers == 1
        workers = set(pools[0]._threads)
        assert workers and workers.isdisjoint(before)
        previous = [p.detach().clone() for p in params]
        _step(opt, params, (4.0, 2.0, 3.0, 3.9))
        # A small instantaneous reversal should not erase the previous norm history.
        assert (params[3] < previous[3]).all()
        torch.testing.assert_close(params[0], previous[0])
        _step(opt, params, (10000.0, 2.0, 3.0, 0.0))
        assert (params[0] < previous[0]).all()
    finally:
        getattr(opt, close)()
    assert not workers.intersection(threading.enumerate())


def test_pending_checkpoint_and_deterministic_continuation():
    def run(restart):
        params = _params()
        opt = _build(params).optimizer
        try:
            _step(opt, params)
            state = deepcopy(opt.state_dict())
            for key in ("pending_cold_grads", "step", "ema_norms", "hot_indices"):
                assert key in state
            assert state["step"] == 1 and list(state["hot_indices"]) == [3]
            assert len(state["pending_cold_grads"]) == 3
            assert len(state["ema_norms"]) == 4
            if restart:
                opt.close()
                params = [torch.nn.Parameter(p.detach().clone()) for p in params]
                opt = _build(params).optimizer
                opt.load_state_dict(deepcopy(state))
                torch.testing.assert_close(opt.state_dict(), state, rtol=0, atol=0)
            for _ in range(3):
                _step(opt, params, (-0.2, 2.0, 3.0, 5.0))
                opt.publish_pending_update()
            opt.flush()
            return torch.stack(params).detach(), deepcopy(opt.state_dict())
        finally:
            opt.close()

    reference = run(False)
    assert reference[1]["step"] == 4
    assert (reference[0][0] < 1).all()
    torch.testing.assert_close(run(False), reference, rtol=0, atol=0)
    torch.testing.assert_close(run(True), reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_copy_overlap_and_shutdown(monkeypatch):
    params = _params("cuda", 2**20)
    baseline = build_cpu_offload_optimizer(torch.optim.AdamW(params, lr=0.01, weight_decay=0.0))
    matrix = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)

    def measure(opt, async_mode):
        times = []
        for _ in range(14):
            for i, p in enumerate(params):
                p.grad = torch.full_like(p, float(i + 1))
            torch.cuda.synchronize()
            start = perf_counter()
            opt.step()
            elapsed = perf_counter() - start
            for _ in range(12):
                torch.mm(matrix, matrix)
            start = perf_counter()
            if async_mode:
                opt.publish_pending_update()
            times.append(elapsed + perf_counter() - start)
        torch.cuda.synchronize()
        return median(times[4:])

    sync = measure(baseline, False)
    copies = []
    original = torch.Tensor.copy_
    stream = torch.cuda.current_stream()

    def trace(dst, src, non_blocking=False):
        if src.is_cuda and dst.device.type == "cpu":
            copies.append((non_blocking, dst.is_pinned(), torch.cuda.current_stream() != stream))
        return original(dst, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", trace)
    before = set(threading.enumerate())
    opt = _build(params).optimizer
    try:
        elapsed = measure(opt, True)
        opt.flush()
        assert (True, True, True) in copies
        assert elapsed < sync
    finally:
        opt.close_async_updates()
    assert not [
        t
        for t in set(threading.enumerate()) - before
        if "zenflow" in t.name.lower() or "ThreadPoolExecutor" in t.name
    ]


def test_feature_registration():
    root = Path(__file__).resolve().parents[1]
    features = json.loads((root / "agent/features.json").read_text(encoding="utf-8"))["features"]
    keys = {
        "optimizer.zenflow_async_offload",
        "optimizer.zenflow_hot_expert_fraction",
        "optimizer.zenflow_cold_update_interval",
    }
    assert any(keys.issubset(item.get("config_keys", ())) for item in features), keys


def test_readme_feature():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Features\n")[2].partition("\n## ")[0]
    lines = [line for line in section.splitlines() if re.search(r"zenflow", line, re.I)]
    assert any(not re.search(r"lingbot|magi2|vidu|agnes", line, re.I) for line in lines), lines
