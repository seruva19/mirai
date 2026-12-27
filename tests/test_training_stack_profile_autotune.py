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
        assert data["evidence"] == "cpu_reference"
        assert not singles[0]["overrides"]
        assert len(singles) == 13 and 6 <= len(joint) <= 10
        assert {tuple(sorted(row["overrides"].items())) for row in singles[1:]} == {
            (("training.expert_major_grad_accum", True),),
            (("memory.moe_tile_skip_null_experts", True),),
            (("memory.moe_permutation_elision", True),),
            (("adapter.moe_adapter_basis_mode", "shared_a"),),
            (("training.fused_dit_block", True),),
            (("training.sparse_video_attention_train_mode", "sla"),),
            (("optimizer.zenflow_async_offload", True),),
            (("memory.dual_orientation_packed_backward", True),),
            *((("training.spatiotemporal_token_merge_mode", "static_patches"),
                ("training.spatiotemporal_token_merge_ratio", ratio)) for ratio in (.125, .25)),
            (("optimizer.muon_state_quantization", "int8"), ("optimizer.type", "muon_8bit")),
            (("optimizer.muon_state_quantization", "int4"), ("optimizer.type", "muon_q4")),
        }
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
        viable = [r for r in singles + joint if r["applicable"] and r["grad_cos_sim"] >= 0.999]
        for point in points.values():
            assert point in viable
        assert points["Max-Speed"]["step_ms"] == min(r["step_ms"] for r in viable)
        assert points["Min-VRAM"]["peak_vram_mb"] == min(r["peak_vram_mb"] for r in viable)
        assert points["Exact-Parity"]["grad_cos_sim"] >= 0.9999
        snippet = data["toml"].strip()
        assert snippet == output.strip()
        source = tomllib.loads(config.read_text(encoding="utf-8"))
        parsed = tomllib.loads(snippet)
        for section, table in parsed.items():
            source.setdefault(section, {}).update(table)
        validate_training_runtime_config(TrainingConfig.from_dict(source))
        resolved = _config("auto", {CACHE: str(cache), "gradient_accumulation": 4})
        overrides = saved["overrides"]
        assert overrides == data["selected"] == points["Max-Speed"]["overrides"]
        assert overrides == {f"{s}.{k}": v for s, table in parsed.items() for k, v in table.items()}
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


_PRECISION = "memory.frozen_weight_backward_precision"
_SMALL = (32, 4, 4, 128, 1)


@pytest.mark.parametrize("family,width,experts", [
    ("magi2-preview", 3072, 256), ("lingbot-video", 2048, 128),
    ("vidu-s3", 4096, 256), ("agnes-video", 5120, 3),
])
def test_family_shape_cache_identity(family, width, experts, tmp_path, monkeypatch):
    from scripts.tools import autotune_training_stack as tuner

    config, cache = tmp_path / "train.toml", tmp_path / "profile.json"
    monkeypatch.setattr(sys, "argv", ["tune", "--config", str(config), "--save-profile", str(cache)])
    observed = []

    def capture(raw, shape, *args, **kwargs):
        observed.append(shape)
        return {"toml": "training.fused_dit_block = true"}, {"training.fused_dit_block": True}

    monkeypatch.setattr(tuner, "tune", capture)
    for params, expected in [
        ({}, (width, experts)), ({"hidden_size": 64}, (64, experts)),
        ({"num_experts": 7}, (width, 7)), ({"hidden_size": 32, "num_experts": 4}, (32, 4)),
    ]:
        source = f'[model]\ntype = "{family}"\n[model.params]\n'
        config.write_text(source + "".join(f"{k} = {v}\n" for k, v in params.items()), encoding="utf8")
        tuner.main()
        shape = observed[-1]
        assert shape[:2] == expected
        assert shape[3] == max(128, (expected[1] + 1) // 2)
        model = {"type": family.replace("-", "_"),
                 "params": dict(zip(("hidden_size", "num_experts"), expected))}
        cfg = TrainingConfig.from_dict({"model": model, "training": {PROFILE: "auto", CACHE: str(cache)}})
        assert cfg.training.fused_dit_block
        model["params"]["hidden_size"] += 32
        with pytest.raises(ConfigError, match="model mismatch") as exc:
            TrainingConfig.from_dict({"model": model, "training": {PROFILE: "auto", CACHE: str(cache)}})
        assert not re.search("unknown|unsupported key", str(exc.value), re.I)


@pytest.mark.parametrize("guard", ["both", "device", "lock", "backend", "format", "runtime"])
def test_precision_candidates_before_timing(monkeypatch, guard):
    from scripts.tools import autotune_training_stack as tuner

    device = torch.device("cuda:1")
    memory = {"frozen_weight_quantization": "fp8" if guard == "format" else "nvfp4"}
    if guard == "backend":
        memory["moe_gemm_backend_dx"] = "sm120_fp8_dx"
    if guard == "lock":
        memory["frozen_weight_backward_precision"] = "bf16"
    fp, nv = "fp8_scaled_mm", "nvfp4_scaled_mm"
    allowed = {"both": {fp, nv}, "lock": set(), "device": {nv}, "backend": {fp},
               "format": {fp}, "runtime": {fp}}[guard]
    checked, validated, timed = set(), set(), []

    def supports(dev, precision):
        assert dev == device
        checked.add(precision)
        return guard != "device" or precision != fp

    def validate(cfg):
        validate_training_runtime_config(cfg)
        precision = cfg.memory.frozen_weight_backward_precision
        if guard == "runtime" and precision == nv:
            raise ValueError("incompatible runtime")
        validated.add(precision)

    def measure(dev, shape, options):
        if _PRECISION in options:
            p = options[_PRECISION]
            assert p in allowed, f"timed incompatible {p}"
            assert p in checked and p in validated, f"timed before validation: {p}"
            timed.append(p)
        return 1, 1, 1, torch.ones(3)

    monkeypatch.setattr(tuner, "supports_native_backward", supports)
    monkeypatch.setattr(tuner, "validate_training_runtime_config", validate)
    monkeypatch.setattr(tuner, "measure", measure)
    report, _ = tuner.tune({"memory": memory}, _SMALL, device, .999, user_raw={"memory": memory})
    assert sorted(timed) == sorted(allowed)
    singles = [tuple(sorted(r["overrides"].items())) for r in report["phase1"]]
    assert len(set(singles)) == len(singles)
    assert all(((_PRECISION, p),) in singles for p in allowed)


def test_backward_precision_dispatch(monkeypatch):
    from mirai.core.training.runtime import stack_workload as work

    calls = []

    def spy(name):
        def kernel(dy, w, *, native):
            calls.append((name, native))
            return dy @ w
        return kernel

    for owner in (dx, work):
        for name in ("sm120_nvfp4_dx_scaled_mm", "sm120_fp8_dx_from_dense_weight"):
            if hasattr(owner, name):
                monkeypatch.setattr(owner, name, spy(name))
    for precision, name in [("nvfp4_scaled_mm", "sm120_nvfp4_dx_scaled_mm"),
                            ("fp8_scaled_mm", "sm120_fp8_dx_from_dense_weight")]:
        calls.clear()
        work.measure(torch.device("cpu"), _SMALL, {_PRECISION: precision})
        assert calls and set(calls) == {(name, False)}


@pytest.mark.parametrize("baseline", [True, False])
def test_pareto_snippets_and_cache(monkeypatch, baseline):
    from scripts.tools import autotune_training_stack as tuner

    raw = {"training": {"gradient_accumulation": 4}}
    exact = {"training.fused_dit_block": True}

    def sample(shape, items):
        if not items:
            return 2, 3, 4, torch.tensor([1., 0.])
        if dict(items) == exact:
            return 3 if baseline else 1, 2, 1, torch.tensor([1., 0.])
        return .1, .1, .1, torch.tensor([0., 1.])

    monkeypatch.setattr(tuner, "cpu_sample", sample)
    report, cached = tuner.tune(raw, (*_SMALL[:4], 4), torch.device("cpu"), .999)
    assert cached == ({} if baseline else exact)
    assert report.get("selected_point") == "Max-Speed"
    assert report["selected"] == cached == report["pareto"]["Max-Speed"]["overrides"]
    snippets = report["toml_by_point"]
    assert set(snippets) == {"Exact-Parity", "Min-VRAM", "Max-Speed"}
    assert report["toml"] == snippets["Max-Speed"]
    for name, row in report["pareto"].items():
        assert row["applicable"] and row["grad_cos_sim"] >= .999
        if name == "Exact-Parity":
            assert row["grad_cos_sim"] >= .9999 and row["overrides"] == exact
            assert row["overrides"].keys() <= tuner.EXACT_FEATURES
        parsed = tomllib.loads(snippets[name])
        assert parsed == tuner.sections(row["overrides"])
        cfg = TrainingConfig.from_dict({"training": raw["training"] | parsed.get("training", {})})
        validate_training_runtime_config(cfg)
        assert cfg.training.fused_dit_block == bool(row["overrides"])

@pytest.mark.parametrize("width", [3072, 4096])
def test_canonical_weight_bank_is_bounded(monkeypatch, width):
    from mirai.core.training.runtime import stack_workload as work

    class BankChecked(Exception):
        pass

    def inspect_bank(shape, *, generator, dtype):
        slabs, rows, columns = shape
        assert rows == columns == width
        assert 0 < slabs * rows * columns * dtype.itemsize <= 64 * 2**20
        raise BankChecked

    monkeypatch.setattr(torch, "randn", inspect_bank)
    with pytest.raises(BankChecked):
        work.measure(torch.device("cpu"), (width, 256, 16, 128, 1), {})


def test_native_probe_uses_requested_device(monkeypatch):
    from mirai.core.training.runtime import stack_workload as work

    device = torch.device("cuda:1")
    seen = []

    def probe(precision, *, device):
        from types import SimpleNamespace
        seen.append((precision, device))
        return SimpleNamespace(available=True)

    monkeypatch.setattr(work, "probe_sm120_scaled_mm_backward_support", probe)
    assert work.supports_native_backward(device, "nvfp4_scaled_mm")
    assert seen == [("nvfp4_scaled_mm", device)]


@pytest.mark.parametrize("quant", ["nf4", "int8"])
def test_exact_resident_transposes_only(quant):
    memory = {"frozen_weight_quantization": quant}
    cfg = _config("exact_fast", memory=memory)
    assert cfg.memory.dual_orientation_packed_backward
    assert cfg.training.spatiotemporal_token_merge_ratio == 0
    assert cfg.optimizer.muon_state_quantization == "none"
    assert resume._resume_contract_from_config(cfg) == resume._resume_contract_from_config(_config("off", memory=memory))
    assert not _config("exact_fast", memory=memory | {"dual_orientation_packed_backward": False}).memory.dual_orientation_packed_backward
    assert not _config("exact_fast", memory=memory | {"moe_gemm_backend_dx": "torch_grouped"}).memory.dual_orientation_packed_backward


@pytest.mark.parametrize("mode,ratio", [("balanced", .125), ("max_throughput", .25)])
def test_merge_profiles_and_optimizer_lock(mode, ratio):
    cfg = _config(mode, optimizer={"type": "muon_q4"})
    assert cfg.training.spatiotemporal_token_merge_ratio == ratio
    assert cfg.training.spatiotemporal_token_merge_mode == "static_patches"
    assert cfg.optimizer.muon_state_quantization == "int4"
    assert _config(mode, {"spatiotemporal_token_merge_mode": "off"}).training.spatiotemporal_token_merge_ratio == 0


@pytest.mark.parametrize("mode", ["balanced", "max_throughput", "auto", "exact_fast"])
def test_cache_paired_locks_and_inherited_defaults(tmp_path, mode):
    cache = tmp_path / "cache.json"
    overrides = {"optimizer.type": "muon_8bit", "optimizer.muon_state_quantization": "int8",
                 "training.spatiotemporal_token_merge_mode": "static_patches",
                 "training.spatiotemporal_token_merge_ratio": .375,
                 "memory.dual_orientation_packed_backward": True, "memory.dual_orientation_host_budget_gib": .5}
    cache.write_text(json.dumps(dict(device="cpu", overrides=overrides)))
    path = tmp_path / "test.toml"
    source = f'[training]\ntraining_stack_profile="{mode}"\ntraining_stack_profile_cache={json.dumps(str(cache))}\n'
    path.write_text(source)
    cfg = load_config(path)
    validate_training_runtime_config(cfg)
    if mode == "exact_fast":
        assert cfg.optimizer.type == "adamw" and cfg.training.spatiotemporal_token_merge_ratio == 0
    else:
        for dotted, value in overrides.items():
            section, key = dotted.split(".")
            assert getattr(getattr(cfg, section), key) == value
    path.write_text(source + 'spatiotemporal_token_merge_ratio=0.0\n[optimizer]\ntype="adamw"\n'
                    '[memory]\ndual_orientation_packed_backward=false\n')
    locked = load_config(path)
    validate_training_runtime_config(locked)
    assert locked.optimizer.muon_state_quantization == "none"
    assert locked.training.spatiotemporal_token_merge_mode == "off"
    assert locked.memory.dual_orientation_host_budget_gib == 0


def test_new_candidates_before_timing_and_exact_floor(monkeypatch):
    from scripts.tools import autotune_training_stack as tuner

    seen = []
    def sample(shape, items):
        options = dict(items)
        seen.append(options)
        if "optimizer.type" in options:
            return .1, 1, 1, torch.ones(2)
        if options.get("memory.dual_orientation_packed_backward"):
            return .5, 1, 1, torch.tensor([1., .97])
        return 2, 1, 1, torch.ones(2)

    monkeypatch.setattr(tuner, "cpu_sample", sample)
    raw = {"training": {"spatiotemporal_token_merge_mode": "off"}}
    report, _ = tuner.tune(raw, _SMALL, torch.device("cpu"), .999)
    assert {row.get("optimizer.type") for row in seen} == {None, "muon_8bit", "muon_q4"}
    assert all("training.spatiotemporal_token_merge_ratio" not in row for row in seen)
    assert all("memory.expert_prefetch_predictor_mode" not in row for row in seen)
    assert report["pareto"]["Exact-Parity"]["overrides"] == {}
    assert report["pareto"]["Max-Speed"]["overrides"]["optimizer.type"].startswith("muon_")
    seen.clear()
    tuner.tune({"training": {PROFILE: "exact_fast"}}, _SMALL, torch.device("cpu"), .999)
    assert all(options.keys() <= tuner.EXACT_FEATURES for options in seen)


def test_trace_and_prefetch_reference_steps(tmp_path):
    from mirai.config.loader import load_config_payload
    from scripts.tools import autotune_training_stack as tuner

    path = tmp_path / "trace.json"
    trace = dict(version=1, architecture=TrainingConfig.from_dict({}).model.type, layers=[
        dict(layer_id=0, module_prefix="layer", reload_bytes=256, activation_bytes=32, compute_ms=.5)])
    path.write_text(json.dumps(trace))
    resident = {"training": {"gradient_checkpointing": "off"}, "memory": {
        "activation_checkpointing_policy": "tape_sac", "tape_sac_budget_gib": .25,
        "tape_sac_layer_profile_path": str(path)}}
    stream = load_config_payload(Path(__file__).resolve().parents[1] /
                                 "configs/magi2_preview/train_nf4_disk_stream_24gb_64gb_ram.toml")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for payload, key in [(resident, "memory.tape_sac_reload_cost_ms_per_gb"),
                             (stream, "memory.expert_prefetch_predictor_mode")]:
            report, _ = tuner.tune(payload, (32, 4, 2, 8, 1), torch.device("cpu"), .999)
            candidate = next(row for row in report["phase1"] if key in row["overrides"])
            assert candidate["grad_cos_sim"] >= .9999
    finally:
        torch.set_num_threads(threads)


def test_canonical_muon_state_deduplicates_before_timing(monkeypatch):
    from scripts.tools import autotune_training_stack as tuner

    calls = []

    def sample(shape, items):
        calls.append(items)
        return 1, 1, 1, torch.ones(3)

    monkeypatch.setattr(tuner, "cpu_sample", sample)
    tuner.tune({"optimizer": {"type": "muon_q4"}}, _SMALL, torch.device("cpu"), .999)
    assert len(calls) == len(set(calls))
    assert all(dict(items)["optimizer.muon_state_quantization"] == "int4" for items in calls)
    assert sum(len(items) == 2 for items in calls) == 1


def test_host_limit_before_allocation(monkeypatch):
    from mirai.core.training.runtime import stack_workload as work

    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: pytest.fail("unbounded allocation"))
    with pytest.raises(ValueError, match="host memory budget"):
        work.measure(torch.device("cpu"), (4096, 256, 16, 65536, 1), {})


@pytest.mark.parametrize("shape", [(2048, 16, 32, 1024, 4), (4096, 256, 16, 128, 1)])
def test_cuda_attention_does_not_consume_host_budget(monkeypatch, shape):
    from mirai.core.training.runtime import stack_workload as work

    class BankReached(Exception):
        pass

    def inspect_bank(dims, *, generator, dtype):
        assert dtype == torch.bfloat16 and dims[1:] == (shape[0], shape[0])
        raise BankReached

    monkeypatch.setattr(torch, "randn", inspect_bank)
    with pytest.raises(BankReached):
        work.measure(torch.device("cuda"), shape, {"memory.dual_orientation_packed_backward": True,
                                                  "training.expert_major_grad_accum": True})
    with pytest.raises(ValueError, match="host memory budget"):
        work.measure(torch.device("cuda"), (*shape[:3], 65536, 4), {})


def test_exact_skips_fp8_non_experts():
    payload = {"model": {"type": "magi2-preview"}, "training": {"training_stack_profile": "exact_fast"},
               "memory": {"frozen_weight_quantization": "nf4", "non_expert_quantization": "fp8"}}
    cfg = TrainingConfig.from_dict(payload)
    assert not cfg.memory.dual_orientation_packed_backward
    validate_training_runtime_config(cfg)
    payload["memory"]["dual_orientation_packed_backward"] = True
    with pytest.raises(ValueError, match="non_expert_quantization"):
        validate_training_runtime_config(TrainingConfig.from_dict(payload))


def test_exact_skips_expert_precision_plan():
    payload = {"training": {"training_stack_profile": "exact_fast"},
               "memory": {"frozen_weight_quantization": "nf4", "expert_precision_plan_path": "plan.json"}}
    cfg = TrainingConfig.from_dict(payload)
    assert not cfg.memory.dual_orientation_packed_backward
    cfg.memory.dual_orientation_packed_backward = True
    with pytest.raises(ValueError, match="expert_precision_plan_path"):
        validate_training_runtime_config(cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_workload_step():
    from mirai.core.training.runtime import stack_workload as work

    _, peak, traffic, grad = work.measure(torch.device("cuda"), (128, 4, 8, 128, 2), {})
    assert peak > 0 and traffic > 0 and grad.isfinite().all()


def test_cached_incompatible_pairs_stay_disabled(tmp_path, monkeypatch):
    from mirai.config import training_stack_profile as profiles

    monkeypatch.setattr(profiles, "device_key", lambda: "cpu")
    cache = tmp_path / "cache.json"
    overrides = {"training.spatiotemporal_token_merge_mode": "static_patches",
                 "training.spatiotemporal_token_merge_ratio": .25,
                 "memory.dual_orientation_packed_backward": True, "memory.dual_orientation_host_budget_gib": .5}
    cache.write_text(json.dumps(dict(device="cpu", overrides=overrides)))
    cfg = TrainingConfig.from_dict({
        "training": {"training_stack_profile": "balanced", "training_stack_profile_cache": str(cache),
                     "policy_options": {"mixture_of_depths": {"enabled": True}}},
        "memory": {"frozen_weight_quantization": "nf4", "expert_precision_plan_path": "plan.json"},
    })
    assert cfg.training.spatiotemporal_token_merge_mode == "off"
    assert cfg.training.spatiotemporal_token_merge_ratio == 0
    assert not cfg.memory.dual_orientation_packed_backward and cfg.memory.dual_orientation_host_budget_gib == 0
