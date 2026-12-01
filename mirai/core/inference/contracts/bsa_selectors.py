"""Behavioral contracts for bounded video-attention selector references."""

import json
import os
from dataclasses import replace

import pytest
import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.basa_attention import BasaLayout, BasaSample
from mirai.core.models.block_sparse_video_attention import BlockSparseRequest, block_sparse_attention
from mirai.core.models.bsa_selector_names import SELECTORS
from mirai.core.models.bsa_selectors import (
    SelectorRun, WestPrior, _centroid_mass, _clusters, _dense_plan, _icats_schedule,
    _merge_tails, build_west_prior, fingerprint_west_model, west_adapter_signature,
)


def _request(*, step=0, branch="cond", clip="clip", density=0.5, grid=(2, 1, 3)):
    generator = torch.Generator().manual_seed(7)
    count = grid[0] * grid[1] * grid[2]
    q, k = (torch.randn(count + 2, 2, 3, generator=generator) for _ in range(2))
    sample = BasaSample(torch.arange(count), torch.arange(count, count + 2),
                        torch.arange(count, count + 1), grid)
    return BlockSparseRequest(q, k, BasaLayout((sample,), count + 2), density=density,
                              step=step, branch=branch, clip=clip)


def _run(name, request, *, block_size=2, prior=None):
    run = SelectorRun(name, request.clip, block_size=block_size, prior=prior)
    run.configure_schedule((1.0, 0.6, 0.2))
    return run


def _prior(request, block_size=2):
    observations = [replace(request, step=step) for step in range(3)]
    return build_west_prior(observations, model_sha256="a" * 64, calibration_sha256="b" * 64,
                            sigmas=(1., .6, .2), block_size=block_size)


@pytest.mark.parametrize("name", SELECTORS)
def test_full_density_preserves_sample_padding_and_global_keys(name):
    request = _request(density=1.0)
    value = torch.arange(request.key.numel()).reshape_as(request.key).float() / 10
    prior = _prior(request) if name == "west" else None
    run = _run(name, request, prior=prior)
    expected = block_sparse_attention(request, value, _dense_plan)
    torch.testing.assert_close(run.attention(request, value), expected)
    assert torch.isfinite(expected).all()
    run.clear()
    assert not run.states and not run.schedule


@pytest.mark.parametrize("name", SELECTORS)
def test_sparse_plans_are_deterministic_and_keep_samples_isolated(name):
    original = _request(density=.9 if name == "west" else .5)
    source = original.layout.samples[0]
    offset = original.layout.tokens
    other = BasaSample(source.video + offset, source.global_queries + offset,
                       source.global_keys + offset, source.grid)
    request = BlockSparseRequest(torch.cat((original.query, original.query * 2)),
                                 torch.cat((original.key, original.key - .3)),
                                 BasaLayout((source, other), offset * 2), density=original.density, clip="clip")
    value = torch.arange(request.key.numel()).reshape_as(request.key).float() / 10
    prior = _prior(original) if name == "west" else None
    run1, run2 = _run(name, request, prior=prior), _run(name, request, prior=prior)
    plan, _ = run1._plan(request, value, None)
    for row in plan.rows:
        sample = request.layout.samples[row.sample]
        assert bool(torch.isin(row.keys, torch.cat((sample.video, sample.global_keys))).all())
        assert bool(torch.isin(sample.global_keys, row.keys).all())
        assert not bool(torch.isin(row.keys, sample.global_queries[1:]).any())
    torch.testing.assert_close(run1.attention(request, value), run2.attention(request, value))


def test_park_averages_per_query_normalized_mass_and_transforms_keys():
    sample = BasaSample(torch.arange(4), torch.tensor([], dtype=torch.long),
                        torch.tensor([], dtype=torch.long), (1, 1, 4))
    q = torch.tensor([[[10., 0.]], [[0., 0.]], [[0., 0.]], [[0., 0.]]])
    k = torch.tensor([[[1., 0.]], [[0., 0.]], [[-1., 0.]], [[0., 0.]]])
    request = BlockSparseRequest(q, k, BasaLayout((sample,), 4), scale=1)
    groups = [torch.tensor([0]), torch.tensor([1]), torch.tensor([2]), torch.tensor([3])]
    actual = _centroid_mass(request, torch.tensor([0, 1]), groups, 0, 0)
    logits = q[:2, 0] @ k[:, 0].T
    torch.testing.assert_close(actual, logits.softmax(-1).mean(0))
    assert not torch.allclose(actual, logits.mean(0).softmax(-1))
    points = torch.tensor([[0., 0.], [0., 10.], [4., 0.], [4., 10.]])
    transformed = _clusters(points, torch.diag(torch.tensor([1., 0.])), 2)
    assert {frozenset(group.tolist()) for group in transformed} == {frozenset((0, 1)), frozenset((2, 3))}


def test_gsrs_researches_fixed_early_candidates_per_branch_and_clip():
    sample = BasaSample(torch.arange(4), torch.tensor([4]), torch.tensor([4]), (1, 1, 4))
    layout = BasaLayout((sample,), 5)
    q = torch.full((5, 1, 1), 10.)
    keys = torch.tensor([2., 1.9, -2., -2., -3.]).reshape(5, 1, 1)
    value = torch.arange(5.).reshape(5, 1, 1)
    def request(step, key, query=q, branch="cond"):
        return BlockSparseRequest(query, key, layout, density=0.5, scale=1, step=step,
                                  branch=branch, clip="x")
    first = request(0, keys)
    run = _run("gsrs", first, block_size=1)
    run.attention(first, value)
    initial = run.states[("cond", 0)]["candidates"][(0, 0)][0].tolist()
    assert initial == [0, 1]
    run.attention(request(1, keys, q * 2), value)
    swapped = keys.clone()
    swapped[:2] = swapped[:2].flip(0)
    plan, _ = run._plan(request(2, swapped, q * 2), value, run.states[("cond", 0)])
    assert plan.rows[0].keys.tolist() == [1, 4]
    run.attention(request(0, keys, branch="uncond"), value)
    assert len(run.states) == 2
    with pytest.raises(ValueError, match="step did not advance"):
        run.attention(request(2, keys, branch="uncond"), value)
    run.clear()
    assert not run.states


def test_icats_snr_mapping_quadratic_metric_and_union_tail_merge():
    schedule = _icats_schedule((1., .7, .4, .1), .2)
    assert all(a > b for a, b in zip(schedule, schedule[1:]))
    assert all(.2 < p < 1 for p in schedule)
    with pytest.raises(ValueError):
        _icats_schedule((.5, .6), .2)
    points = torch.tensor([[0., 0.], [0., 10.], [4., 0.], [4., 10.]])
    clusters = _clusters(points, torch.tensor([[1., 0.], [0., 0.]]), 2)
    assert {frozenset(c.tolist()) for c in clusters} == {frozenset((0, 1)), frozenset((2, 3))}
    merged = _merge_tails([(torch.tensor([0]), {0}), (torch.tensor([1]), {1})], 2)
    assert len(merged) == 1 and set(merged[0][0].tolist()) == {0, 1} and merged[0][1] == {0, 1}


def test_west_prior_roundtrip_lineage_union_and_no_runtime_search(tmp_path):
    first = _request(density=.9)
    second_input = _request()
    second = BlockSparseRequest(second_input.query * -2, second_input.key, second_input.layout,
                                density=second_input.density, clip=second_input.clip)
    observations = [replace(request, step=step) for request in (first, second) for step in range(3)]
    prior = build_west_prior(observations, model_sha256="a" * 64, calibration_sha256="b" * 64,
                             sigmas=(1., .6, .2), block_size=2)
    path = tmp_path / "prior.json"
    prior.save(path)
    loaded = WestPrior.load(path, model_sha256="a" * 64)
    assert loaded == prior
    one = _prior(first)
    two = _prior(second)
    assert torch.equal(torch.tensor(prior.maps["0:0"]),
                       torch.minimum(torch.tensor(one.maps["0:0"]), torch.tensor(two.maps["0:0"])))
    with pytest.raises(ValueError, match="fingerprint"):
        WestPrior.load(path, model_sha256="c" * 64)
    with pytest.raises(ValueError, match="schedule"):
        SelectorRun("west", "clip", prior=loaded, block_size=2).configure_schedule((1., .5, .2))
    run = _run("west", first, prior=loaded)
    value = torch.ones_like(first.key)
    plan1, _ = run._plan(first, value, None)
    altered = BlockSparseRequest(first.query * -99, first.key * 88, first.layout, density=first.density,
                                 step=0, clip=first.clip)
    plan2, _ = run._plan(altered, value, None)
    assert all(torch.equal(a.keys, b.keys) for a, b in zip(plan1.rows, plan2.rows))
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["data"]["model_sha256"] = "d" * 64
    path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        WestPrior.load(path, model_sha256="a" * 64)
    path.write_text('{"format":"mirai.west","format":"mirai.west"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        WestPrior.load(path, model_sha256="a" * 64)


def test_mc_sparse_anchor_and_reuse_include_residual_and_are_bounded():
    first = _request()
    value = torch.arange(first.key.numel()).reshape_as(first.key).float() / 10
    run = _run("mc_sparse", first)
    anchor = run.attention(first, value)
    dense = block_sparse_attention(first, value, _dense_plan)
    torch.testing.assert_close(anchor, dense)
    cached = run.states[("cond", 0)]
    assert cached["residual"].shape == anchor.shape
    next_request = BlockSparseRequest(first.query + .2, first.key - .1, first.layout,
                                      density=.5, step=1, clip="clip")
    sparse = block_sparse_attention(next_request, value, lambda _: cached["plan"])
    torch.testing.assert_close(run.attention(next_request, value), sparse + cached["residual"])
    tiny = SelectorRun("mc_sparse", "clip", block_size=2, max_bytes=1)
    tiny.configure_schedule((1., .5))
    with pytest.raises(ValueError, match="byte limit"):
        tiny.attention(first, value)
    assert not tiny.states
    with pytest.raises(ValueError, match="clip"):
        run.attention(_request(step=2, clip="other"), value)


def test_west_fingerprint_tracks_adapter_scales_and_rejects_dynamic_gates():
    from mirai.core.models.adapters.lora import LoRALinear

    model = torch.nn.Sequential(LoRALinear(torch.nn.Linear(2, 2), rank=1, alpha=1)).eval()
    initial = fingerprint_west_model(model)
    signature = west_adapter_signature(model)
    model[0].set_lora_scale(.5)
    assert fingerprint_west_model(model) != initial
    assert west_adapter_signature(model) != signature
    model[0].set_timestep_rank_masks(torch.ones(1, 1), None)
    with pytest.raises(ValueError, match="dynamic adapter"):
        west_adapter_signature(model)


def test_psa_periodic_stripes_and_eg_value_aware_domains(monkeypatch):
    request = _request(grid=(2, 1, 6), density=.25)
    value = torch.ones_like(request.key)
    psa = _run("psa", request, block_size=1)
    plan, _ = psa._plan(request, value, None)
    assert set(plan.rows[0].keys.tolist()) == {0, 1, 2, 4, 5, 12}
    assert 3 not in plan.rows[0].keys.tolist()

    request = _request(grid=(1, 1, 4))
    value = torch.ones_like(request.key)
    value[1, 0] *= 20
    def mass(request, queries, groups, head, kh, global_keys=None):
        return torch.tensor([.8, .2, 0., 0.]) if head == 0 else torch.full((4,), .25)
    monkeypatch.setattr("mirai.core.models.bsa_selectors._centroid_mass", mass)
    eg = _run("eg_sparse", request, block_size=1)
    plan, _ = eg._plan(request, value, None)
    low = [row for row in plan.rows if row.head == 0 and row.queries[0] < 4]
    high = [row for row in plan.rows if row.head == 1 and row.queries[0] < 4]
    assert any(1 in row.keys.tolist() for row in low)
    assert all(row.keys.tolist() == [0, 1, 4] for row in high)


def test_selector_config_is_default_off_and_invalid_combinations_fail():
    assert TrainingConfig.from_dict({}).inference.sparse_attention_selector == "none"
    for selector in SELECTORS:
        data = {"sparse_attention_mode": "spade", "sparse_attention_selector": selector}
        if selector == "west":
            data["sparse_attention_west_prior_path"] = "west.json"
        assert TrainingConfig.from_dict({"inference": data}).inference.sparse_attention_selector == selector
    for data in ({"sparse_attention_selector": "park"},
                 {"sparse_attention_mode": "hva", "sparse_attention_selector": "west"},
                 {"sparse_attention_west_prior_path": "west.json"},
                 {"sparse_attention_mode": "hva", "sparse_attention_selector": "unknown"}):
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict({"inference": data})


def test_disabled_selector_does_not_read_schedule():
    from mirai.core.models.block_sparse_video_attention import BlockSparsePolicy
    from mirai.core.models.lingbot_video.basa import LingBotBlockSparseRun

    class NoTransfer:
        def detach(self):
            raise AssertionError("disabled selector must not transfer the schedule")

    run = LingBotBlockSparseRun(BlockSparsePolicy("spade"), 7)
    assert run.selector is None
    run.configure_timesteps(NoTransfer())


@pytest.mark.parametrize("name", SELECTORS)
@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
def test_cuda_selector_full_density_with_lease(name):
    from pathlib import Path
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        original = _request(density=1.)
        sample = original.layout.samples[0]
        cuda_sample = BasaSample(sample.video.cuda(), sample.global_queries.cuda(), sample.global_keys.cuda(), sample.grid)
        request = BlockSparseRequest(original.query.cuda().bfloat16(), original.key.cuda().bfloat16(),
                                     BasaLayout((cuda_sample,), original.layout.tokens), density=1., clip="clip")
        value = torch.randn_like(request.key)
        prior = _prior(request) if name == "west" else None
        run = _run(name, request, prior=prior)
        expected = block_sparse_attention(request, value, _dense_plan)
        torch.testing.assert_close(run.attention(request, value), expected, rtol=.03, atol=.03)
