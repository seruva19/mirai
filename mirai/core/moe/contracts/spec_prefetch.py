"""CPU contracts for bounded transfer-only expert prediction."""

from types import SimpleNamespace

import pytest
import torch

from mirai.core.models.lingbot_video.spec_prefetch import SpecPrefetchRun
from mirai.core.moe.runtime.spec_prefetch import (
    SpecPrefetchArtifact, TransferCandidate, TransferWindow, export_spec_prefetch_artifact,
    plan_window, predict_priorities,
)
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner


def _payload():
    lineage = {"model": "model", "device": "device", "scope": {"steps": 2}}
    return {
        "format": "mirai.spec_prefetch", "version": 1, "lineage": lineage,
        "training": {"trace_sha256": "a" * 64, "profile_sha256": "b" * 64,
                     "train_rows": 2, "held_out_rows": 1},
        "adapters": [{"source": "blocks.0.ffn.experts", "target": "blocks.1.ffn.experts",
                      "down": torch.eye(2), "up": torch.tensor([[2., 0.], [0., 2.], [-1., -1.]]),
                      "window": {"max_experts": 2, "max_bytes": 100, "window_us": 10.,
                                 "bytes_per_second": 10_000_000., "transfer_overhead_us": 1.}}],
    }


def test_window_counts_only_missing_pairs_and_obeys_both_bounds():
    candidates = (TransferCandidate(2, (0, 3, 3)), TransferCandidate(0, (4, 4, 4)),
                  TransferCandidate(1, (0, 2, 0)))
    window = TransferWindow(2, 10, 4, 10_000_000, 1)
    assert plan_window(candidates, window, projection_limit=3) == (candidates[0], candidates[2])
    assert plan_window(candidates, TransferWindow(2, 100, 1, 10_000_000, 1),
                       projection_limit=3) == ()
    with pytest.raises(ValueError):
        plan_window((candidates[0], candidates[0]), window, projection_limit=3)
    with pytest.raises(ValueError):
        TransferWindow(1, 10, float("nan"), 1, 0)


def test_artifact_round_trip_rejects_mismatches_and_bad_shapes(tmp_path):
    payload = _payload()
    path = tmp_path / "spec.pt"
    export_spec_prefetch_artifact(path, payload, expected_lineage=payload["lineage"])
    artifact = SpecPrefetchArtifact.load(path, expected_lineage=payload["lineage"])
    assert artifact.adapters[0].target == "blocks.1.ffn.experts"
    with pytest.raises(FileExistsError):
        export_spec_prefetch_artifact(path, payload, expected_lineage=payload["lineage"])
    with pytest.raises(ValueError, match="lineage"):
        SpecPrefetchArtifact.load(path, expected_lineage={**payload["lineage"], "device": "other"})
    payload["adapters"][0]["up"] = torch.ones(3, 3)
    with pytest.raises(ValueError, match="adapter"):
        SpecPrefetchArtifact.from_payload(payload, expected_lineage=payload["lineage"])


def test_prediction_uses_valid_tokens_and_stable_ties():
    down = torch.eye(2)
    up = torch.tensor([[2., 0.], [0., 2.], [0., 2.]])
    tokens = torch.tensor([[2., 0.], [0., 100.]])
    assert predict_priorities(tokens, down, up, torch.tensor([True, False])) == (0, 1, 2)
    assert predict_priorities(tokens, down, up, torch.tensor([False, False])) == ()


class _Router(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[2., 0.], [0., 2.], [-1., -1.]]))

    def forward(self, tokens, *, valid_token_mask=None, route_scope_mask=None):
        logits = torch.nn.functional.linear(tokens, self.weight)
        return logits.argmax(-1), logits


def _fixture():
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList()
    layers = []
    for index in range(2):
        block = torch.nn.Module()
        block.ffn = torch.nn.Module()
        block.ffn.router = _Router()
        model.blocks.append(block)
        layers.append(SimpleNamespace(name=f"blocks.{index}.ffn.experts",
                                      owner=SimpleNamespace(num_experts=3)))
    return model.eval(), tuple(layers)


class _Residency:
    def __init__(self, layers):
        self.layers, self.device = layers, torch.device("cpu")
        self.requests, self.branch, self.generation = [], "", 0

    def prediction_generation(self):
        return self.generation

    def begin_branch(self, step, branch):
        self.branch = branch

    def schedule_speculative(self, target, ranking, window):
        self.requests.append((self.branch, target, ranking, window))

    def end_branch(self):
        self.branch = ""


def test_hooks_leave_routes_and_scores_unchanged_and_isolate_branches():
    model, layers = _fixture()
    residency = _Residency(layers)
    payload = _payload()
    artifact = SpecPrefetchArtifact.from_payload(payload, expected_lineage=payload["lineage"])
    planner = DeviceResidencyPlanner()
    run = SpecPrefetchRun(model, residency, artifact, planner)
    tokens = torch.tensor([[2., 0.], [0., 2.]])
    baseline = [block.ffn.router(tokens) for block in model.blocks]
    run.attach()
    try:
        with torch.no_grad():
            for branch in ("cond", "uncond"):
                run.begin_branch(0, branch)
                for block, expected in zip(model.blocks, baseline):
                    result = block.ffn.router(tokens)
                    assert all(torch.equal(actual, original) for actual, original in zip(result, expected))
                run.end_branch()
        assert [request[0] for request in residency.requests] == ["cond", "uncond"]
        assert all(request[1] == layers[1].name for request in residency.requests)
        with pytest.raises(ValueError, match="lineage"):
            run.begin_branch(0, "cond")
        residency.generation += 1
        with pytest.raises(RuntimeError, match="cache changed"):
            run.begin_branch(1, "cond")
    finally:
        run.close()
    assert not planner.snapshot()["reservations"]
    assert all(not block.ffn.router._forward_pre_hooks for block in model.blocks)


def test_config_is_default_off_and_rejects_competing_policies():
    from mirai.config.schema import ConfigError, TrainingConfig

    assert TrainingConfig.from_dict({}).inference.spec_prefetch_artifact_path == ""
    with pytest.raises(ConfigError, match="oled_temporal"):
        TrainingConfig.from_dict({"inference": {"spec_prefetch_artifact_path": "predictor.pt"}})
    config = {"memory": {"expert_device_cache_policy": "oled_temporal", "expert_device_cache_gib": 1,
                         "frozen_weight_quantization": "int8", "expert_weight_access": "chunked_dequant",
                         "expert_dequant_chunk_size": 2, "moe_kernel_backend": "torch"},
              "inference": {"spec_prefetch_artifact_path": "predictor.pt"}}
    assert TrainingConfig.from_dict(config).inference.spec_prefetch_artifact_path == "predictor.pt"
    with pytest.raises(ConfigError, match="competing"):
        TrainingConfig.from_dict({**config, "inference": {**config["inference"],
                                                          "temporal_expert_feature_cache": True,
                                                          "temporal_expert_feature_cache_capacity_gib": 1.0}})
