"""Offline acceptance checks for the verification matrix."""

import hashlib
import importlib
from itertools import count
import json
import math
import os
from pathlib import Path
import re
import time
from unittest.mock import Mock

import pytest

SUITES = ("magi2", "lingbot", "vidu_s3", "agnes", "velocity_diff", "stage8")
IDENTITY = ("case_fingerprint", "config_digest", "model_digest", "dataset_digest")
FIELDS = {
    "schema_version",
    "suite",
    "case",
    "execution_mode",
    "status",
    *IDENTITY,
    "device_identity",
    "feature_names",
    "selected_training_stack_profile",
    "artifact_checksums",
    "step_ms",
    "peak_vram_gib",
    "peak_rss_gib",
    "cosine",
    "l2",
    "loss_start",
    "loss_end",
    "artifacts",
    "git_sha",
    "host",
    "timestamp_utc",
    "error",
}


def _api(*names):
    path = Path("scripts/tools/verify_matrix.py")
    assert path.is_file(), f"Missing verification harness {path}"
    module = importlib.import_module("scripts.tools.verify_matrix")
    for name in names:
        assert hasattr(module, name), f"Missing verify_matrix.{name}"
    return module


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _args(out, suite="all", host="local", budget="auto"):
    env = out.parent / "environment.toml"
    env.write_text("", encoding="utf-8")
    return [
        "--suite",
        suite,
        "--host",
        host,
        "--env-config",
        str(env),
        "--out-dir",
        str(out),
        "--disk-budget-gb",
        budget,
    ]


def _summary(out):
    text = (out / "SUMMARY.md").read_text(encoding="utf-8")
    assert text.strip()
    return text


def _admissions(text):
    return [
        line
        for line in text.splitlines()
        if re.search(r"\badmitted\b", line, re.I)
        and not re.search(r"\b(?:not|never)[ -]+admitted\b", line, re.I)
    ]


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--host", "unknown"),
        ("--suite", "unknown"),
        ("--disk-budget-gb", "lots"),
    ],
)
def test_invalid_cli_choice(tmp_path, capsys, flag, value):
    api = _api("main")
    args = _args(tmp_path / "out")
    args[args.index(flag) + 1] = value
    with pytest.raises(SystemExit) as exc:
        api.main([*args, "--dry-run"])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize("host,budget", [("colab", "auto"), ("runpod", "350.5"), ("local", "1")])
def test_host_and_budget(tmp_path, host, budget):
    api = _api("main")
    out = tmp_path / "out"
    assert api.main([*_args(out, "agnes", host, budget), "--dry-run"]) in (0, None)
    paths = list((out / "receipts/agnes").glob("*.json"))
    assert paths and all(_read(path)["host"] == host for path in paths)


@pytest.mark.parametrize("suite", (*SUITES, "all"))
@pytest.mark.parametrize(
    "flag,mode,status",
    [
        ("--dry-run", "dry_run", "DRY_RUN"),
        ("--synthetic-smoke", "synthetic", "PASS"),
    ],
)
def test_offline_matrix(tmp_path, monkeypatch, suite, flag, mode, status):
    api = _api("main", "run_real_case")
    monkeypatch.setattr(api, "run_real_case", Mock(side_effect=AssertionError("real execution")))
    out = tmp_path / "out"
    assert api.main([*_args(out, suite), flag]) in (0, None)
    paths = list((out / "receipts").glob("*/*.json"))
    expected = set(SUITES) if suite == "all" else {suite}
    assert {path.parent.name for path in paths} == expected
    catalog = {item["name"] for item in _read(Path("agent/features.json"))["features"]}
    summary = _summary(out)
    assert not _admissions(summary)
    for path in paths:
        row = _read(path)
        assert FIELDS <= row.keys()
        assert row["schema_version"] == 1
        assert (row["suite"], row["case"]) == (path.parent.name, path.stem)
        assert (row["execution_mode"], row["status"]) == (mode, status)
        assert all(isinstance(row[k], str) and row[k].strip() for k in IDENTITY)
        assert isinstance(row["artifact_checksums"], dict)
        assert isinstance(row["feature_names"], list)
        assert set(row["feature_names"]) <= catalog
        assert row["selected_training_stack_profile"] in (None, "", "off")
        if mode == "synthetic":
            assert row["feature_names"]
            for key in ("step_ms", "cosine", "l2", "loss_start", "loss_end"):
                assert type(row[key]) in (int, float) and math.isfinite(row[key]), key
            assert row["step_ms"] > 0
            assert -1.000001 <= row["cosine"] <= 1.000001
            assert row["l2"] >= 0
    api.run_real_case.assert_not_called()


def test_synthetic_timing_tracks_elapsed_time(tmp_path, monkeypatch):
    api = _api("main", "run_real_case")
    monkeypatch.setattr(api, "run_real_case", Mock(side_effect=AssertionError("real execution")))

    def measure(tick):
        out = tmp_path / str(tick)
        ticks = count()
        with monkeypatch.context() as clock:
            clock.setattr(time, "perf_counter", lambda: next(ticks) * tick)
            assert api.main([*_args(out, "agnes"), "--synthetic-smoke"]) in (0, None)
        return {p.stem: _read(p)["step_ms"] for p in (out / "receipts/agnes").glob("*.json")}

    baseline = measure(0.01)
    slower = measure(0.03)
    assert baseline and baseline.keys() == slower.keys()
    for case, elapsed in baseline.items():
        assert elapsed > 0
        assert slower[case] == pytest.approx(3 * elapsed)


def test_interrupted_receipt_replace_preserves_previous_json(tmp_path, monkeypatch):
    api = _api("main")
    out = tmp_path / "out"
    args = [*_args(out, "agnes"), "--dry-run"]
    assert api.main(args) in (0, None)
    old = {path: path.read_bytes() for path in (out / "receipts/agnes").glob("*.json")}
    assert old
    replace = os.replace

    class Interrupted(BaseException):
        pass

    def interrupt(src, dst, *args, **kwargs):
        target = Path(dst)
        if target in old:
            assert Path(src).parent == target.parent and Path(src) != target
            assert FIELDS <= _read(Path(src)).keys()
            assert target.read_bytes() == old[target]
            raise Interrupted
        return replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(Interrupted):
        api.main(args)
    for path, data in old.items():
        assert path.read_bytes() == data


def _evidence(tmp_path):
    artifact = tmp_path / "result.bin"
    artifact.write_bytes(b"verified output")
    profile, report = tmp_path / "profile.json", tmp_path / "report.json"
    profile.write_text(json.dumps({"training_stack_profile": "balanced"}), encoding="utf-8")
    report.write_text(json.dumps({"selected_training_stack_profile": "balanced"}), encoding="utf-8")
    checks = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (artifact, profile, report)
    }
    return {
        "artifacts": list(checks),
        "artifact_checksums": checks,
        "selected_training_stack_profile": "balanced",
        "step_ms": 2.5,
        "peak_vram_gib": 1.0,
        "peak_rss_gib": 0.5,
        "cosine": 1.0,
        "l2": 0.0,
        "loss_start": 1.0,
        "loss_end": 0.5,
    }


@pytest.mark.parametrize(
    "change",
    [
        "intact",
        "synthetic",
        "dry_run",
        "FAIL",
        "SKIP",
        *IDENTITY,
        "missing",
        "corrupt",
    ],
)
def test_real_resume_reexecutes_invalid_case(tmp_path, monkeypatch, change):
    api = _api("main", "run_real_case")
    execute = Mock(side_effect=lambda *a, **kw: _evidence(out))
    monkeypatch.setattr(api, "run_real_case", execute)
    out = tmp_path / "out"
    args = _args(out, "magi2")
    assert api.main(args) in (0, None)
    paths = list((out / "receipts/magi2").glob("*.json"))
    assert paths and execute.call_count == len(paths)
    path = paths[0]
    row = _read(path)
    assert (row["execution_mode"], row["status"]) == ("real", "PASS")
    assert all(row[k] for k in IDENTITY)
    original = {key: row[key] for key in IDENTITY}
    # Give this case a separate artifact so a bad checksum invalidates exactly one case.
    artifact = out / "isolated.bin"
    artifact.write_bytes(b"evidence")
    assert row["artifact_checksums"]
    row["artifacts"].append(artifact.name)
    row["artifact_checksums"][artifact.name] = hashlib.sha256(b"evidence").hexdigest()
    if change in ("synthetic", "dry_run"):
        row["execution_mode"] = change
    elif change in ("FAIL", "SKIP"):
        row["status"] = change
    elif change in IDENTITY:
        row[change] = hashlib.sha256(b"other input").hexdigest()
    elif change == "missing":
        artifact.unlink()
    elif change == "corrupt":
        artifact.write_bytes(b"tampered")
    path.write_text(json.dumps(row), encoding="utf-8")
    execute.reset_mock()
    assert api.main([*args, "--resume"]) in (0, None)
    assert execute.call_count == (0 if change == "intact" else 1)
    after = _read(path)
    assert (after["execution_mode"], after["status"]) == ("real", "PASS")
    assert {key: after[key] for key in IDENTITY} == original
    if change != "intact":
        assert after["artifact_checksums"] != row["artifact_checksums"]


def _receipt(tmp_path):
    return {
        **_evidence(tmp_path),
        **{key: hashlib.sha256(key.encode()).hexdigest() for key in IDENTITY},
        "schema_version": 1,
        "suite": "magi2",
        "case": "B1a",
        "execution_mode": "real",
        "status": "PASS",
        "feature_names": ["muon_lowbit"],
        "device_identity": "cpu",
        "git_sha": "a" * 40,
        "host": "local",
        "timestamp_utc": "2026-01-01T00:00:00Z",
        "error": None,
    }


@pytest.mark.parametrize(
    "mode,status",
    [
        ("real", "PASS"),
        ("real", "FAIL"),
        ("real", "SKIP"),
        ("synthetic", "PASS"),
        ("dry_run", "PASS"),
        ("dry_run", "DRY_RUN"),
    ],
)
def test_summary_admits_only_real_success(tmp_path, mode, status):
    api = _api("write_summary")
    row = dict(_receipt(tmp_path), execution_mode=mode, status=status)
    api.write_summary(tmp_path, [row])
    admitted = "\n".join(_admissions(_summary(tmp_path)))
    if (mode, status) == ("real", "PASS"):
        assert "muon_lowbit" in admitted and "balanced" in admitted
    else:
        assert not admitted


@pytest.mark.parametrize(
    "change",
    [
        "intact",
        "absent",
        "malformed",
        "wrong_case",
        "synthetic",
        "dry_run",
        "FAIL",
        "SKIP",
        "missing",
        "corrupt",
        "no_profile",
        *IDENTITY,
    ],
)
def test_stage8_profile_requires_validated_source(tmp_path, change):
    api = _api("resolve_stage8_profile")
    row = _receipt(tmp_path)
    expected = {key: row[key] for key in IDENTITY}
    path = tmp_path / "B1a.json"
    if change in ("synthetic", "dry_run"):
        row["execution_mode"] = change
    elif change in ("FAIL", "SKIP"):
        row["status"] = change
    elif change in IDENTITY:
        row[change] = "0" * 64
    elif change == "wrong_case":
        row["case"] = "B1b"
    elif change == "no_profile":
        row["selected_training_stack_profile"] = None
    elif change == "missing":
        (tmp_path / row["artifacts"][0]).unlink()
    elif change == "corrupt":
        (tmp_path / row["artifacts"][0]).write_bytes(b"tampered output")
    if change != "absent":
        path.write_text("{" if change == "malformed" else json.dumps(row), encoding="utf-8")
    profile = api.resolve_stage8_profile(path, expected=expected, default="off")
    assert profile == ("balanced" if change == "intact" else "off")


def _sensitive_args():
    user = "example-account"
    windows = "\\".join(("C:", "Users", user, "input.bin"))
    drive = "/".join(("", "content", "drive", "example-folder", "sample.bin"))
    return [
        "verify-example",
        "--token",
        "hf_" + "x" * 36,
        "--api-key",
        "example-key-value",
        "Authorization: Bearer example-bearer-value",
        windows,
        drive,
    ]


def _check_redaction(text):
    for marker in (
        "example-account",
        "example-folder",
        "hf_" + "x" * 12,
        "example-key-value",
        "example-bearer-value",
    ):
        assert marker not in text


@pytest.mark.parametrize("surface", ["command_preview", "dry_run_plan"])
def test_redacted_command_surfaces(surface):
    api = _api(surface)
    rendered = str(getattr(api, surface)(_sensitive_args()))
    assert "verify-example" in rendered
    _check_redaction(rendered)


def test_redacted_failure_receipts_and_output(tmp_path, monkeypatch, capsys):
    api = _api("main", "run_real_case")
    error = RuntimeError("failed probe " + " ".join(_sensitive_args()))
    monkeypatch.setattr(api, "run_real_case", Mock(side_effect=error))
    out = tmp_path / "out"
    assert api.main(_args(out, "agnes")) not in (0, None)
    captured = capsys.readouterr()
    _check_redaction(captured.out + captured.err + _summary(out))
    paths = list((out / "receipts/agnes").glob("*.json"))
    assert paths
    for path in paths:
        row = _read(path)
        assert row["status"] == "FAIL" and "failed probe" in row["error"]
        _check_redaction(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("host,free_gb", [("colab", 1), ("runpod", 350), ("runpod", 450)])
def test_cleanup_respects_ownership_and_capacity(tmp_path, host, free_gb):
    api = _api("cleanup_disk")
    weights = tmp_path / "workspace/weights"
    dataset = tmp_path / "inputs/dataset"
    cache = tmp_path / "owned/cache"
    staging = tmp_path / "owned/staging"
    protected = [
        weights,
        dataset,
        tmp_path / "cache",
        tmp_path / "owned/reports",
        weights / "cache",
        dataset / "staging",
    ]
    for folder in [*protected, cache, staging]:
        folder.mkdir(parents=True)
        (folder / "marker").write_bytes(b"keep")
    api.cleanup_disk(
        host=host,
        free_gb=free_gb,
        weights=weights,
        dataset=dataset,
        owned_cache=cache,
        owned_staging=staging,
    )
    for folder in protected:
        assert (folder / "marker").read_bytes() == b"keep"
    if host == "colab":
        assert not cache.exists() and not staging.exists()


@pytest.mark.parametrize("change", ["name", "report", "omit_report", "traversal", "empty"])
def test_profile_artifact_integrity(tmp_path, change):
    api = _api("valid")
    row = _receipt(tmp_path)
    if change == "name":
        row["selected_training_stack_profile"] = "exact_fast"
    elif change == "report":
        (tmp_path / "report.json").unlink()
    elif change == "omit_report":
        row["artifacts"].remove("report.json")
        del row["artifact_checksums"]["report.json"]
    elif change == "traversal":
        (tmp_path / "sub").mkdir()
        row["artifacts"].append("sub/../result.bin")
        row["artifact_checksums"]["sub/../result.bin"] = row["artifact_checksums"]["result.bin"]
    else:
        row.update(artifacts=[], artifact_checksums={})
    path = tmp_path / "source.json"
    path.write_text(json.dumps(row), encoding="utf-8")
    assert not api.valid(row, row, tmp_path)
    assert api.resolve_stage8_profile(path, expected=row, default="off") == "off"


def test_auto_profile_uses_one_receipt_snapshot(tmp_path, monkeypatch):
    api = _api("Matrix")
    matrix = api.Matrix({}, tmp_path, "local", "real")
    row = _receipt(tmp_path)
    row.update(matrix.identity(api.TUNING), selected_training_stack_profile="auto")
    point = dict(overrides={}, applicable=True, grad_cos_sim=1.0)
    report = dict(pareto={"fast": point}, selected_point="fast", evidence="native_cuda")
    for name, payload in [
        ("report.json", report),
        ("profile.json", dict(device="cpu", overrides={})),
    ]:
        file = tmp_path / name
        file.write_text(json.dumps(payload), encoding="utf-8")
        row["artifact_checksums"][name] = api.sha256(file)
    path = matrix.path(api.TUNING)
    api.atomic_write(path, json.dumps(row))
    reader = Mock(wraps=api.read_receipt)
    monkeypatch.setattr(api, "read_receipt", reader)
    assert matrix.profile() == dict(
        training_stack_profile="auto", training_stack_profile_cache=tmp_path / "profile.json"
    )
    assert sum(call.args == (path,) for call in reader.call_args_list) == 1
    row["selected_training_stack_profile"] = "balanced"
    assert not api.valid(row, row, tmp_path)


def test_weight_metadata_without_payload_reads(tmp_path, monkeypatch):
    api = _api("Matrix")
    weights = tmp_path / "weights"
    weights.mkdir()
    shard = weights / "model.bin"
    shard.write_bytes(b"abc")
    matrix = api.Matrix({"weights": {"model": str(weights)}}, tmp_path, "local", "real")
    monkeypatch.setattr(Path, "open", Mock(side_effect=AssertionError("payload read")))
    before = matrix.fingerprint_input("weights", "model")
    stamp = shard.stat().st_mtime_ns + 2_000_000_000
    os.utime(shard, ns=(stamp, stamp))
    assert before != matrix.fingerprint_input("weights", "model")


def test_resume_rechecks_live_inputs(tmp_path):
    api = _api("Matrix")
    data = tmp_path / "sample"
    data.write_bytes(b"one")
    matrix = api.Matrix({"datasets": {"train": str(data)}}, tmp_path / "out", "local", "real", True)
    case = next(c for c in api.CASES if c.suite == "lingbot")
    runner = Mock(side_effect=lambda *_: _evidence(matrix.out))
    first = matrix.execute(case, runner)
    assert first["status"] == "PASS" and matrix.execute(case, runner) == first
    data.write_bytes(b"two")
    second = matrix.execute(case, runner)
    assert second["status"] == "PASS" and runner.call_count == 2
    assert first["case_fingerprint"] != second["case_fingerprint"]


def test_redaction_before_truncation(tmp_path, monkeypatch):
    api = _api("invoke")
    token = "example" * 100
    result = Mock(returncode=1, stderr="Authorization: Bearer " + token)
    monkeypatch.setattr(api.subprocess, "run", Mock(return_value=result))
    with pytest.raises(RuntimeError) as error:
        api.invoke(["python", api.TRAIN])
    assert "example" not in str(error.value)
    text = api.command_preview(
        [
            "verify-example",
            'password="my secret pass"',
            "token='a b c'",
            "../example-user/file",
            r"local-folder\example-user\file",
            api.TRAIN,
            "configs/model.toml",
        ]
    )
    assert "example-user" not in text and "local-folder" not in text
    assert "my secret" not in text and "pass" not in text and "b c" not in text
    assert api.TRAIN in text and "configs/model.toml" in text


@pytest.mark.parametrize("suite", ["vidu_s3", "velocity_diff"])
def test_missing_optional_bundle_skips(tmp_path, suite):
    api = _api("Matrix")
    matrix = api.Matrix({"datasets": {"train": str(tmp_path)}}, tmp_path / "out", "local", "real")
    assert matrix.run(suite) == 0
    (row,) = matrix.rows
    assert row["status"] == "SKIP" and "datasets." + suite in row["error"]


@pytest.mark.parametrize("kind", ["file", "directory", "tar"])
def test_prebuilt_cache(tmp_path, monkeypatch, kind):
    import tarfile

    api = _api("Matrix")
    cache = tmp_path / "cache.pt"
    cache.write_bytes(b"prebuilt")
    sidecar = cache.with_suffix(".pt.sha256")
    sidecar.write_text(api.sha256(cache), encoding="utf-8")
    source = cache if kind == "file" else tmp_path
    if kind == "tar":
        source = tmp_path / "samples.tar"
        with tarfile.open(source, "w") as archive:
            for file in (cache, sidecar):
                archive.add(file, arcname="inputs/" + file.name)
    env = {"weights": {"vidu_s3": str(tmp_path)}, "datasets": {"vidu_s3": str(source)}}
    matrix = api.Matrix(env, tmp_path / "out", "local", "real")

    def invoke(args):
        cfg = api.read_env(args[3])
        assert cfg["dataset"]["auto_preprocess_cache"] is False
        assert Path(cfg["dataset"]["cache_path"]).read_bytes() == b"prebuilt"
        run = Path(cfg["logging"]["output_dir"])
        run.mkdir()
        (run / "adapter.pt").write_bytes(b"result")
        (run / "adapter.pt.sha256").write_text(api.sha256(run / "adapter.pt"), encoding="utf-8")

    monkeypatch.setattr(api, "invoke", invoke)
    assert matrix.run("vidu_s3") == 0 and matrix.rows[0]["status"] == "PASS"


@pytest.mark.parametrize(
    "host,free,clean", [("colab", 100, True), ("runpod", 9, True), ("runpod", 10, False)]
)
def test_case_cleanup_preserves_evidence(tmp_path, monkeypatch, host, free, clean):
    api = _api("Matrix")
    staging = tmp_path / "staging"
    orphan = staging / "matrix-orphan"
    weights = staging / "matrix-weights"
    data = staging / "matrix-data"
    for folder in (orphan, weights, data):
        folder.mkdir(parents=True)
        (folder / "marker").write_bytes(b"protected")
    env = dict(
        staging_dir=staging,
        weights={"lingbot": str(weights)},
        datasets={"train": str(data)},
        preserve_weights_min_free_gb=10,
    )
    cleanup = Mock(wraps=api.cleanup_disk)
    monkeypatch.setattr(api, "cleanup_disk", cleanup)
    monkeypatch.setattr(api.shutil, "disk_usage", lambda _: Mock(free=free * 1e9))
    matrix = api.Matrix(env, tmp_path / "out", host, "real", True)

    def invoke(args):
        cfg = api.read_env(args[3])
        Path(cfg["dataset"]["cache_path"]).write_bytes(b"scratch")
        api.atomic_write(
            args[5], json.dumps({"metrics": {"p95_step_time_ms": 1, "peak_vram_mb": 4}})
        )

    monkeypatch.setattr(api, "invoke", invoke)
    assert matrix.run("lingbot") == 0
    assert cleanup.called == clean
    assert orphan.exists() == (host != "colab")
    assert all((folder / "marker").exists() for folder in (weights, data))
    (row,) = matrix.rows
    assert api.valid(row, row, matrix.out)
    assert bool(list(matrix.out.rglob("cache.pt"))) != clean


def test_velocity_bundle_needs_top_level_inputs(tmp_path, monkeypatch):
    api = _api("Matrix")
    data = tmp_path / "bundle"
    data.mkdir()
    for name in ("adapter.pt", "lineage.json"):
        (data / name).write_bytes(b"fixture")
    nested = data / "nested"
    nested.mkdir()
    sample = nested / "input.safetensors"
    sample.write_bytes(b"sample")
    env = {"datasets": {"velocity_diff": str(data)}}
    matrix = api.Matrix(env, tmp_path / "out", "local", "real")
    native = Mock(return_value=_evidence(matrix.out))
    monkeypatch.setattr(api, "run_native", native)
    assert matrix.run("velocity_diff") == 0 and matrix.rows[-1]["status"] == "SKIP"
    native.assert_not_called()
    sample.rename(data / sample.name)
    assert matrix.run("velocity_diff") == 0 and matrix.rows[-1]["status"] == "PASS"
    native.assert_called_once()


def test_magi2_render_command_uses_bounded_preview_geometry(tmp_path):
    api = _api("CASES", "command")
    magi2_render = next(c for c in api.CASES if c.suite == "magi2" and c.name == "render")
    agnes_render = next(c for c in api.CASES if c.suite == "agnes" and c.name == "render")
    magi2_args = api.command(magi2_render, tmp_path / "cfg.toml", tmp_path, {})
    agnes_args = api.command(agnes_render, tmp_path / "cfg.toml", tmp_path, {})
    assert ["--width", "448", "--height", "256", "--frames", "57", "--steps", "8"] == magi2_args[-8:]
    assert "--frames" not in agnes_args
