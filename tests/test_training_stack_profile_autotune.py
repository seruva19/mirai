from dataclasses import asdict
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import sys

import pytest
import torch

from mirai.config.loader import load_config, tomllib
from mirai.core.models.compressed_weights.quantization import sm120_fp8_dx as dx
from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.training.lifecycle import resume_validation as resume
from mirai.core.training.runtime.contract import validate_training_runtime_config

PROFILE = "training_stack_profile"
CACHE = "training_stack_profile_cache"


def _config(profile, training=None, **sections):
    cfg = TrainingConfig.from_dict({"training": {PROFILE: profile, **(training or {})}, **sections})
    validate_training_runtime_config(cfg)
    return cfg


def test_defaults_and_off():
    cfg = TrainingConfig.from_dict({})
    assert hasattr(cfg.training, PROFILE) and hasattr(cfg.training, CACHE)
    assert cfg.training.training_stack_profile == "off"
    assert cfg.training.training_stack_profile_cache == ""
    assert _config("off") == cfg


def test_unknown_profile():
    with pytest.raises(ConfigError, match=rf"{PROFILE}.*exact_fast.*balanced.*max_throughput"):
        _config("fastest")


def test_cache_requires_path_string():
    with pytest.raises(ConfigError, match=rf"(?i){CACHE}.*(string|path)") as error:
        _config("auto", {CACHE: 3})
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


@pytest.mark.parametrize("count,schedule", [(1, "sequential"), (4, "sequential"), (4, "layerwise")])
def test_exact_changes_only_execution(count, schedule):
    options = {"gradient_accumulation": count, "grad_accum_schedule": schedule}
    expected = asdict(TrainingConfig.from_dict({"training": options}))
    expected["training"].update(
        training_stack_profile="exact_fast",
        fused_dit_block=True,
        expert_major_grad_accum=count > 1 and schedule == "sequential",
    )
    expected["memory"].update(moe_permutation_elision=True, moe_tile_skip_null_experts=True)
    actual = _config("exact_fast", options)
    assert actual.optimizer.zenflow_async_offload is False
    assert asdict(actual) == expected


def test_exact_with_cpu_offload_stays_synchronous():
    cfg = _config("exact_fast", {"optimizer_cpu_offload": True})
    assert cfg.optimizer.zenflow_async_offload is False


@pytest.mark.parametrize(
    "profile,quant,precision",
    [
        ("balanced", "fp8", "fp8_scaled_mm"),
        ("balanced", "nvfp4", "fp8_scaled_mm"),
        ("max_throughput", "fp8", "fp8_scaled_mm"),
        ("max_throughput", "nvfp4", "nvfp4_scaled_mm"),
    ],
)
def test_conditional_expansion(profile, quant, precision, monkeypatch):
    cfg = _config(
        profile,
        {"gradient_accumulation": 4, "optimizer_cpu_offload": True},
        memory={"frozen_weight_quantization": quant},
        adapter={"train_router": True, "target_preset": "attn_router_routed_experts"},
    )
    assert cfg.training.fused_dit_block and cfg.training.expert_major_grad_accum
    assert cfg.memory.moe_permutation_elision and cfg.memory.moe_tile_skip_null_experts
    assert cfg.memory.frozen_weight_backward_precision == precision
    assert cfg.adapter.moe_adapter_basis_mode == "shared_a"
    assert cfg.training.router_drift_control_weight == 0.01
    assert cfg.optimizer.zenflow_async_offload is True
    assert cfg.training.sparse_video_attention_train_mode == (
        "sla" if profile == "max_throughput" else "none"
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    assert not dx.probe_sm120_scaled_mm_backward_support(
        cfg.memory.frozen_weight_backward_precision
    ).available
    kernel = (
        dx.sm120_fp8_dx_from_dense_weight
        if precision == "fp8_scaled_mm"
        else dx.sm120_nvfp4_dx_scaled_mm
    )
    with pytest.raises(RuntimeError, match=r"(?i)cuda|sm120|12\.0"):
        kernel(torch.ones(17, 129), torch.ones(129, 35), native=True)


@pytest.mark.parametrize("profile", ["balanced", "max_throughput"])
def test_unavailable_features_stay_disabled(profile):
    cfg = _config(
        profile,
        adapter={"type": "selected_expert", "train_router": False},
        optimizer={"type": "selected_expert_adamw", "selected_expert_ids": [0]},
    )
    assert cfg.adapter.moe_adapter_basis_mode == "per_expert"
    assert cfg.training.router_drift_control_weight == 0
    assert cfg.memory.frozen_weight_backward_precision == "bf16"
    assert cfg.optimizer.zenflow_async_offload is False


@pytest.mark.parametrize(
    "options",
    [
        {"lazy_sparse_attention_backward": True, "gradient_checkpointing": "off"},
        {"maskdit_mask_ratio": 0.3},
    ],
)
def test_attention_guard(options):
    assert _config("max_throughput", options).training.sparse_video_attention_train_mode == "none"


@pytest.mark.parametrize("optimizer", ["async_cpu_adamw", "async_cpu_flash_adamw"])
def test_async_backend_does_not_stack_offload(optimizer):
    cfg = _config("balanced", optimizer={"type": optimizer})
    assert cfg.optimizer.type == optimizer
    assert cfg.optimizer.zenflow_async_offload is False


@pytest.mark.parametrize("toml", [False, True])
def test_explicit_overrides(tmp_path, toml):
    source = """
[training]
training_stack_profile = "max_throughput"
gradient_accumulation = 4
optimizer_cpu_offload = true
fused_dit_block = false
expert_major_grad_accum = false
router_drift_control_weight = 0.0
sparse_video_attention_train_mode = "none"
[memory]
frozen_weight_quantization = "nvfp4"
frozen_weight_backward_precision = "bf16"
moe_tile_skip_null_experts = false
[adapter]
train_router = true
moe_adapter_basis_mode = "per_expert"
[optimizer]
zenflow_async_offload = false
"""
    raw = tomllib.loads(source)
    if toml:
        path = tmp_path / "train.toml"
        path.write_text(source, encoding="utf-8")
        cfg = load_config(path)
    else:
        cfg = TrainingConfig.from_dict(tomllib.loads(source))
    validate_training_runtime_config(cfg)
    assert cfg.memory.moe_permutation_elision
    for section, fields in raw.items():
        for key, value in fields.items():
            assert getattr(getattr(cfg, section), key) == value


def test_profile_metadata_preserves_math_contract():
    assert {PROFILE, CACHE} <= resume._RESIDENCY_TRANSPORT_TRAINING_FIELDS
    contract = resume._resume_contract_from_config
    exact = _config("exact_fast")
    assert contract(exact) == contract(_config("off"))
    balanced = _config("balanced")
    assert contract(balanced)["adapter"]["moe_adapter_basis_mode"] == "shared_a"
    assert contract(balanced) != contract(exact)
    assert (
        contract(_config("max_throughput"))["training"]["sparse_video_attention_train_mode"]
        == "sla"
    )


@pytest.mark.parametrize("data", [None, "{bad json"])
def test_explicit_cache_errors(tmp_path, data):
    path = tmp_path / "profile.json"
    if data is not None:
        path.write_text(data, encoding="utf-8")
    reason = "missing|not found|does not exist" if data is None else "invalid|corrupt|json|parse"
    with pytest.raises(ConfigError, match=rf"(?i)(cache|profile).*({reason})") as error:
        _config("auto", {CACHE: str(path)})
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


def test_absent_default_cache(tmp_path, monkeypatch):
    name = "mirai.config.training_stack_profile"
    assert importlib.util.find_spec(name) is not None
    module = importlib.import_module(name)
    assert hasattr(module, "default_cache_path")
    monkeypatch.setattr(module, "default_cache_path", lambda *a, **kw: tmp_path / "absent.json")
    for _ in range(2):
        with pytest.warns(Warning, match="exact_fast"):
            actual = asdict(_config("auto"))
        actual["training"][PROFILE] = "exact_fast"
        assert actual == asdict(_config("exact_fast"))


def test_autotuner_phases_and_cache(tmp_path, monkeypatch, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts/tools/autotune_training_stack.py"
    assert script.is_file(), "Missing training stack autotuner CLI"
    config = tmp_path / "config.toml"
    config.write_text("[training]\ngradient_accumulation = 4\n", encoding="utf-8")
    cache, report = tmp_path / "profile.json", tmp_path / "measurements.json"
    published = []
    replace = os.replace

    def atomic(src, dst, *args, **kwargs):
        if Path(dst).resolve() in (cache, report):
            assert Path(src).resolve() != Path(dst).resolve()
            published.append(
                (Path(dst).resolve(), json.loads(Path(src).read_text(encoding="utf-8")))
            )
        return replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", atomic)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--config",
            str(config),
            "--device",
            "cpu",
            "--grad-cos-min",
            "0.999",
            "--save-profile",
            str(cache),
            "--json-out",
            str(report),
        ],
    )

    def run():
        published.clear()
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as exc:
            assert exc.code in (0, None)
        output = capsys.readouterr().out
        data = json.loads(report.read_text(encoding="utf-8"))
        saved = json.loads(cache.read_text(encoding="utf-8"))
        assert (cache, saved) in published and (report, data) in published
        singles, joint = data["phase1"], data["phase2"]
        assert len(singles) == 9 and 6 <= len(joint) <= 10
        assert not singles[0]["overrides"]
        assert len({tuple(row["overrides"]) for row in singles[1:]}) == 8
        assert all(len(row["overrides"]) == 1 for row in singles[1:])
        for row in joint:
            assert len(row["overrides"]) >= 2
            raw = {"training": {"gradient_accumulation": 4}}
            for dotted, value in row["overrides"].items():
                section, key = dotted.split(".")
                raw.setdefault(section, {})[key] = value
            validate_training_runtime_config(TrainingConfig.from_dict(raw))
        for row in singles + joint:
            assert row["step_ms"] > 0 and row["peak_vram_mb"] >= 0 and row["h2d_mb"] >= 0
            assert -1 <= row["grad_cos_sim"] <= 1.000001
        baseline = singles[0]
        costs = ("step_ms", "peak_vram_mb", "h2d_mb")
        for single in singles[1:]:
            if single["grad_cos_sim"] < 0.999 or all(single[k] >= baseline[k] for k in costs):
                assert all(
                    not single["overrides"].items() <= row["overrides"].items() for row in joint
                )
        points = data["pareto"]
        assert set(points) == {"Exact-Parity", "Min-VRAM", "Max-Speed"}
        viable = [r for r in singles + joint if r["grad_cos_sim"] >= 0.999]
        for point in points.values():
            assert point in viable
        assert points["Max-Speed"]["step_ms"] == min(r["step_ms"] for r in viable)
        assert points["Min-VRAM"]["peak_vram_mb"] == min(r["peak_vram_mb"] for r in viable)
        assert points["Exact-Parity"]["grad_cos_sim"] >= 0.9999
        snippet = data["toml"].strip()
        assert snippet in output and tomllib.loads(snippet)
        validate_training_runtime_config(TrainingConfig.from_dict(tomllib.loads(snippet)))
        resolved = _config("auto", {CACHE: str(cache), "gradient_accumulation": 4})
        overrides = saved["overrides"]
        assert overrides and overrides in [p["overrides"] for p in points.values()]
        for dotted, value in overrides.items():
            section, key = dotted.split(".")
            assert getattr(getattr(resolved, section), key) == value
        assert (
            _config(
                "auto", {CACHE: str(cache), "gradient_accumulation": 4, "fused_dit_block": False}
            ).training.fused_dit_block
            is False
        )
        return {name: p["overrides"] for name, p in points.items()}

    assert run() == run()


def test_feature_registration():
    root = Path(__file__).resolve().parents[1]
    features = json.loads((root / "agent/features.json").read_text(encoding="utf-8"))["features"]
    keys = {"training.training_stack_profile", "training.training_stack_profile_cache"}
    assert any(keys.issubset(item.get("config_keys", ())) for item in features), keys
    assert any("scripts/tools/autotune_training_stack.py" in json.dumps(item) for item in features)


def test_readme_feature():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Features\n")[2].partition("\n## ")[0]
    lines = [
        line
        for line in section.splitlines()
        if re.search(r"training[-_ ]stack[-_ ]profile", line, re.I)
    ]
    assert any(not re.search(r"lingbot|magi2|vidu|agnes", line, re.I) for line in lines), lines
    assert re.search(r"pareto.*autotun|autotun.*pareto", section, re.I)
