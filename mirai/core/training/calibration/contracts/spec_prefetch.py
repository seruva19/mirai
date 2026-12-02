"""CPU contracts for bounded offline speculative prefetch fitting."""

import copy
import hashlib
import json

import pytest
import torch

from mirai.core.moe.runtime.spec_prefetch import SpecPrefetchArtifact
from mirai.core.training.calibration.spec_prefetch import (
    fit_spec_prefetch,
    identity_sha256,
    load_spec_prefetch_trace,
    split_for_prompt,
)


def _lineage():
    layers = [{"layer": f"layers.{index}.experts", "input_dim": 2, "num_experts": 3, "top_k": 1}
              for index in range(3)]
    return {"model_sha256": "a" * 64, "adapter_sha256": "b" * 64, "scope": {"steps": 2},
            "cache": {"policy": "oled_temporal"}, "layers": layers, "execution": {"torch": "test"},
            "device": {"name": "test"}, "prediction": "same-branch-adjacent-router-input-low-rank/v1"}


def _prompts():
    prompts = {"train": [], "held_out": []}
    for index in range(1000):
        value = identity_sha256({"prompt": str(index), "negative_prompt": ""})
        prompts[split_for_prompt(value)].append(value)
        if prompts["train"] and prompts["held_out"]:
            return prompts["train"][0], prompts["held_out"][0]
    raise AssertionError("Expected both deterministic prompt splits.")


def _fixture(tmp_path):
    lineage = _lineage()
    rows = []
    for prompt in _prompts():
        trajectory = identity_sha256({"prompt_sha256": prompt, "seed": 1})
        for source, target in zip(lineage["layers"], lineage["layers"][1:]):
            rows.append({"trajectory_id": trajectory, "prompt_sha256": prompt, "step": 0, "branch": "cond",
                         "source": source["layer"], "target": target["layer"],
                         "inputs": torch.tensor([[1., 0.], [0., 1.], [1., 1.]]),
                         "target_probabilities": torch.tensor([[.7, .2, .1], [.2, .7, .1], [.4, .4, .2]]),
                         "target_experts": torch.tensor([[0], [1], [1]], dtype=torch.int64)})
    trace = {"format": "mirai.spec_prefetch.trace", "version": 1, "lineage": lineage, "rows": rows}
    windows = [{"source": source["layer"], "target": target["layer"],
                "window": {"max_experts": 1, "max_bytes": 100, "window_us": 10.,
                           "bytes_per_second": 10_000_000., "transfer_overhead_us": 1.}}
               for source, target in zip(lineage["layers"], lineage["layers"][1:])]
    profile = {"format": "mirai.spec_prefetch.profile", "version": 1, "lineage": lineage, "windows": windows}
    trace_path, profile_path = tmp_path / "trace.pt", tmp_path / "profile.json"
    torch.save(trace, trace_path)
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    return trace, profile, trace_path, profile_path


def test_fit_exports_runtime_artifact_and_measures_held_out(tmp_path):
    trace, _, trace_path, profile_path = _fixture(tmp_path)
    output = tmp_path / "predictor.pt"
    report = fit_spec_prefetch(trace_path, profile_path, output, rank=2, steps=5, batch_size=3, seed=7)
    artifact = SpecPrefetchArtifact.load(output, expected_lineage=trace["lineage"])
    assert len(artifact.adapters) == 2
    assert all(pair.down.shape == (2, 2) and pair.up.shape == (3, 2) for pair in artifact.adapters)
    assert all(bool(pair.up.abs().sum() > 0) for pair in artifact.adapters)
    assert artifact.training["trace_sha256"] == hashlib.sha256(trace_path.read_bytes()).hexdigest()
    assert artifact.training["profile_sha256"] == hashlib.sha256(profile_path.read_bytes()).hexdigest()
    assert report["train_rows"] == report["held_out_rows"] == 2
    for pair in report["pairs"]:
        metrics = pair["held_out"]
        assert metrics["rows"] == 1 and metrics["tokens"] == 3
        assert 0 <= metrics["token_top_k_recall"] <= 1
        assert 0 <= metrics["expert_recall_at_max_experts"] <= 1
        assert 0 <= metrics["target_probability_mass_at_max_experts"] <= 1
        assert metrics["mean_target_cross_entropy"] > 0
    with pytest.raises(FileExistsError):
        fit_spec_prefetch(trace_path, profile_path, output, rank=2, steps=1)


def test_trace_rejects_pair_order_duplicate_observation_and_invalid_targets(tmp_path):
    trace, _, trace_path, _ = _fixture(tmp_path)
    invalid = copy.deepcopy(trace)
    invalid["rows"][0], invalid["rows"][1] = invalid["rows"][1], invalid["rows"][0]
    torch.save(invalid, trace_path)
    with pytest.raises(ValueError, match="order"):
        load_spec_prefetch_trace(trace_path)
    invalid = copy.deepcopy(trace)
    invalid["rows"].extend(copy.deepcopy(invalid["rows"][:2]))
    torch.save(invalid, trace_path)
    with pytest.raises(ValueError, match="Duplicate"):
        load_spec_prefetch_trace(trace_path)
    invalid = copy.deepcopy(trace)
    invalid["rows"][0]["target_probabilities"][0, 0] = 2
    torch.save(invalid, trace_path)
    with pytest.raises(ValueError, match="probabilities"):
        load_spec_prefetch_trace(trace_path)


def test_profile_lineage_and_rank_fail_before_export(tmp_path):
    _, profile, trace_path, profile_path = _fixture(tmp_path)
    output = tmp_path / "predictor.pt"
    profile["lineage"]["device"]["name"] = "different"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="lineage mismatch"):
        fit_spec_prefetch(trace_path, profile_path, output, rank=2, steps=1)
    assert not output.exists()
    profile["lineage"]["device"]["name"] = "test"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="rank"):
        fit_spec_prefetch(trace_path, profile_path, output, rank=3, steps=1)
    assert not output.exists()


def test_native_profile_rank_is_enforced_and_legacy_profiles_remain_valid(tmp_path):
    _, profile, trace_path, profile_path = _fixture(tmp_path)
    profile["predictor_rank"] = 1
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="profile predictor rank"):
        fit_spec_prefetch(trace_path, profile_path, tmp_path / "wrong.pt", rank=2, steps=1)
    assert not (tmp_path / "wrong.pt").exists()
    report = fit_spec_prefetch(trace_path, profile_path, tmp_path / "matching.pt", rank=1, steps=1)
    assert report["held_out_rows"] > 0
    for invalid in (None, True, 0, 1025):
        profile["predictor_rank"] = invalid
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        with pytest.raises(ValueError, match="profile predictor rank"):
            fit_spec_prefetch(trace_path, profile_path, tmp_path / "invalid.pt", rank=1, steps=1)
