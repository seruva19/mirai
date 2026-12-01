"""Behavioral contracts for bounded block-sparse execution planning."""

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import torch

from mirai.core.models.basa_attention import BasaLayout, BasaSample
from mirai.core.models.block_sparse_video_attention import (
    BlockSparsePlan, BlockSparsePolicy, BlockSparseRequest, _blocks, _global_row, _row, block_sparse_attention,
)
from mirai.core.models.bsa_execution_planner import (
    BSAExecutionPlanner, CalibrationMeasurement, CalibrationProfile, PhysicalSpec, map_physical_plan,
)


def _case(device="cpu"):
    generator = torch.Generator(device=device).manual_seed(389)
    q = torch.randn(15, 2, 4, device=device, generator=generator)
    k = torch.randn(15, 1, 4, device=device, generator=generator)
    v = torch.randn(15, 1, 4, device=device, generator=generator)
    sample = BasaSample(torch.arange(12, device=device), torch.arange(12, 15, device=device),
                        torch.arange(12, 14, device=device), (2, 3, 2))
    request = BlockSparseRequest(q, k, BasaLayout((sample,), 15), density=.5, clip="clip")
    rows = []
    blocks = _blocks(sample.video, sample.grid, (1, 2, 2))
    for head in range(2):
        for i, block in enumerate(blocks):
            start = 4 * ((i + head) % 2)
            keys = torch.cat((sample.video[start:start + 4], sample.global_keys))
            rows.append(_row(0, head, block, keys))
        rows.extend(_global_row(0, head, sample))
    mask = torch.ones(2, 15, 15, device=device, dtype=torch.bool)
    mask[0, :7, 0] = False
    mask[1, 3:12, 7] = False
    mask[1, 12, 3] = False
    return request, v, BlockSparsePlan(tuple(rows)), mask


def _shape(plan):
    return len(plan.rows), sum(row.queries.numel() for row in plan.rows), sum(row.keys.numel() for row in plan.rows)


def test_wavealign_asymmetric_head_specific_masks_preserve_results_and_skip_dense():
    request, value, plan, mask = _case()
    planner = BSAExecutionPlanner("wavealign", "cpu", wave_size=2)
    identity = tuple(range(len(plan.rows)))
    order = planner(plan)
    assert sorted(order) == list(identity)
    assert order != identity
    planner.clear()
    assert planner(plan) == order
    original = block_sparse_attention(request, value, lambda _: plan, attn_mask=mask)
    actual = block_sparse_attention(request, value, lambda _: plan, attn_mask=mask, scheduler=planner)
    torch.testing.assert_close(actual, original, rtol=1e-5, atol=1e-5)
    dense_keys = torch.cat((request.layout.samples[0].video, request.layout.samples[0].global_keys))
    dense = BlockSparsePlan(tuple(replace(row, keys=dense_keys, log_weights=torch.zeros_like(dense_keys, dtype=torch.float))
                                  for row in plan.rows))
    assert planner(dense) == identity
    oversized = BlockSparsePlan(plan.rows * 820)
    assert planner(oversized) == tuple(range(len(oversized.rows)))


def test_physical_mapping_preserves_all_edges_and_log_weights_with_partial_tiles():
    _, _, plan, _ = _case()
    physical = map_physical_plan(plan, PhysicalSpec(query_tile=3, key_tile=4, tiles_per_task=2))
    assert sorted(i for task in physical.tasks for i in task.tiles) == list(range(len(physical.tiles)))
    for row_index, row in enumerate(plan.rows):
        expected = {(int(q), int(k)): float(w) for q in row.queries for k, w in zip(row.keys, row.log_weights)}
        actual = {}
        for tile in physical.tiles:
            if tile.row != row_index:
                continue
            for q in row.queries[tile.query_start:tile.query_stop]:
                for k, w in zip(row.keys[tile.key_start:tile.key_stop],
                                row.log_weights[tile.key_start:tile.key_stop]):
                    edge = (int(q), int(k))
                    assert edge not in actual
                    actual[edge] = float(w)
        assert actual == expected
    with pytest.raises(ValueError, match="tile limit"):
        map_physical_plan(plan, PhysicalSpec(query_tile=1, key_tile=1), max_tiles=2)


def test_tessera_selects_only_executor_supported_candidates_and_binds_architecture():
    _, _, plan, _ = _case()
    rows, queries, keys = _shape(plan)
    original, wave = PhysicalSpec(), PhysicalSpec(row_order="wavealign")
    tiled = PhysicalSpec(query_tile=1, key_tile=2, tiles_per_task=3)
    observations = tuple(CalibrationMeasurement(spec, rows, queries, keys, latency)
                         for spec, latency in ((original, 4.), (wave, 2.), (tiled, .01)))
    profile = CalibrationProfile("test-sm90", "eager_rows", observations)
    planner = BSAExecutionPlanner("tessera", "test-sm90", profile=profile, wave_size=2, max_cache=2)
    assert planner.select(plan, (original, tiled, wave)).spec == wave
    physical = planner.select(plan, (original, tiled, wave))
    assert len(physical.tiles) == len(plan.rows) == len(physical.tasks)
    assert planner(plan) == BSAExecutionPlanner("wavealign", "test-sm90", wave_size=2)(plan)
    assert tuple(tile.row for tile in physical.tiles) == planner(plan)
    assert len(planner._cache) == 1
    with pytest.raises(ValueError, match="supported"):
        planner.select(plan, (tiled, PhysicalSpec(tiles_per_task=2)))
    with pytest.raises(ValueError, match="architecture"):
        BSAExecutionPlanner("tessera", "test-sm80", profile=profile)
    incomplete = CalibrationProfile("test-sm90", "eager_rows", (observations[1],))
    assert BSAExecutionPlanner("tessera", "test-sm90", profile=incomplete).select(plan, (original, wave)).spec == original
    with pytest.raises(ValueError, match="profile"):
        CalibrationProfile("test-sm90", "eager_rows", observations * 34)


def test_profile_file_schema_and_limits(tmp_path):
    path = tmp_path / "profile.json"
    data = {"version": 1, "architecture": "cpu", "executor": "eager_rows", "measurements": [{
        "spec": {"query_tile": None, "key_tile": None, "tiles_per_task": 1, "row_order": "original"},
        "rows": 1, "queries": 2, "keys": 3, "latency_ms": 1.0,
    }]}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert CalibrationProfile.load(str(path)).measurements[0].spec == PhysicalSpec()
    data["measurements"][0]["latency_ms"] = float("nan")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="measurement"):
        CalibrationProfile.load(str(path))
    path.write_text("x" * 65537, encoding="utf-8")
    with pytest.raises(ValueError, match="64 KiB"):
        CalibrationProfile.load(str(path))


def test_config_planner_gate():
    from mirai.config.schema import ConfigError, TrainingConfig

    assert TrainingConfig.from_dict({}).inference.bsa_execution_planner == "off"
    cfg = TrainingConfig.from_dict({"inference": {"sparse_attention_mode": "spade",
                                                   "bsa_execution_planner": "wavealign"}})
    assert cfg.inference.bsa_execution_planner == "wavealign"
    for inference in ({"bsa_execution_planner": "wavealign"},
                      {"sparse_attention_mode": "hva", "bsa_execution_planner": "bad"},
                      {"sparse_attention_mode": "hva", "bsa_execution_planner": "wavealign",
                       "bsa_execution_profile_path": "profile.json"},
                      {"sparse_attention_mode": "hva", "bsa_execution_planner": "tessera",
                       "bsa_execution_profile_path": "\tprofile.json"}):
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict({"inference": inference})


@pytest.mark.parametrize("selector", [False, True])
def test_lingbot_passes_scheduler_to_both_normal_branches(selector, monkeypatch):
    from mirai.core.models.bsa_selectors import SelectorRun
    from mirai.core.models.lingbot_video.basa import LingBotBlockSparseRun

    request, value, _, _ = _case()
    calls = []
    original = BSAExecutionPlanner.__call__

    def observe(self, plan):
        calls.append(plan)
        return original(self, plan)

    monkeypatch.setattr(BSAExecutionPlanner, "__call__", observe)

    def execute(mode):
        run = LingBotBlockSparseRun(BlockSparsePolicy("spade", density=.5, execution_planner=mode), 41)
        if selector:
            run.selector = SelectorRun("psa", run.clip, block_size=2)
            run.selector.configure_schedule((1.,))
        run.begin_branch(0, "cond")
        return run.attention(request.query, request.key, value, layout=request.layout, layer=0)

    baseline = execute("off")
    assert not calls
    candidate = execute("wavealign")
    assert calls
    torch.testing.assert_close(candidate, baseline, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
def test_cuda_scheduler_parity_with_lease():
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        request, value, plan, mask = _case("cuda")
        baseline = block_sparse_attention(request, value, lambda _: plan, attn_mask=mask)
        actual = block_sparse_attention(request, value, lambda _: plan, attn_mask=mask,
                                        scheduler=BSAExecutionPlanner("wavealign", "cuda-test", wave_size=2))
        torch.testing.assert_close(actual, baseline, rtol=1e-5, atol=1e-5)
