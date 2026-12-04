"""Behavioral contracts for bounded video-attention selector references."""

import json
import math
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.basa_attention import BasaLayout, BasaSample
from mirai.core.models.block_sparse_video_attention import BlockSparseRequest, block_sparse_attention
from mirai.core.models.bsa_selector_names import SELECTORS
from mirai.core.models.bsa_selectors import (
    SelectorRun, WestPrior, _centroid_mass, _clusters, _dense_plan, _exact_mass, _icats_schedule,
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


def test_selector_mass_uses_softcapped_logits_and_per_head_sink_denominators():
    sample = BasaSample(torch.arange(3), torch.arange(3, 5), torch.arange(3, 5), (1, 1, 3))
    q = torch.tensor([[[3., 1.], [1., 3.]], [[-1., 2.], [2., -1.]],
                      [[0., 0.], [0., 0.]], [[0., 0.], [0., 0.]], [[0., 0.], [0., 0.]]])
    k = torch.tensor([[[2., 0.]], [[1., 1.]], [[-1., 2.]], [[0., 1.]], [[1., -1.]]])
    request = BlockSparseRequest(q, k, BasaLayout((sample,), 5), scale=.7)
    groups = [torch.tensor([0, 1]), torch.tensor([2])]
    queries, sinks, cap = torch.tensor([0, 1]), torch.tensor([[.2, 1.3], [-.7, -.1]]), .6
    logits = q[queries, 1] @ k[:, 0].T * request.scale
    logits = cap * torch.tanh(logits / cap)
    probs = torch.cat((logits, sinks[:, 1].expand(2, -1)), dim=-1).softmax(-1)
    expected = torch.stack((probs[:, :2].sum(-1).mean(), probs[:, 2].mean()))
    torch.testing.assert_close(_exact_mass(request, queries, groups, 1, 0, sample.global_keys,
                                           sink_logits=sinks, softcap=cap), expected)
    centroids = torch.stack((k[:2, 0].mean(0), k[2, 0], k[3, 0], k[4, 0]))
    estimate = q[queries, 1] @ centroids.T * request.scale
    estimate = cap * torch.tanh(estimate / cap) + torch.tensor([2., 1., 1., 1.]).log()
    estimate = torch.cat((estimate, sinks[:, 1].expand(2, -1)), dim=-1).softmax(-1).mean(0)[:2]
    actual = _centroid_mass(request, queries, groups, 1, 0, sample.global_keys,
                            sink_logits=sinks, softcap=cap)
    torch.testing.assert_close(actual, estimate)
    assert not torch.allclose(actual, _centroid_mass(request, queries, groups, 1, 0, sample.global_keys))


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


def test_west_streaming_limits_and_branch_specific_maps(tmp_path):
    from mirai.core.models.bsa_selectors import WestCalibrationAccumulator

    original = _request()
    streamed = (replace(original, step=i % 3) for i in range(300))
    prior = build_west_prior(streamed, model_sha256="a" * 64, calibration_sha256="b" * 64,
                             sigmas=(1., .6, .2), block_size=2)
    assert prior == _prior(original)
    bounded = WestCalibrationAccumulator(model_sha256="a" * 64, calibration_sha256="b" * 64,
                                         sigmas=(1.,), block_size=1, max_map_bytes=1)
    with pytest.raises(ValueError, match="before capture"):
        bounded.preflight((1, 1, 2), (1,))
    assert bounded.map_bytes == 0 and bounded.observations == 0

    maps = {"cond:0:0": [[[.1, .9], [.1, .9]]],
            "uncond:0:0": [[[.9, .1], [.9, .1]]]}
    native = WestPrior("a" * 64, "b" * 64, (1, 1, 2), 1, (1.,), maps,
                       ("cond", "uncond"), "euler", (1, 8, 8), 3., "c" * 64)
    path = tmp_path / "branch-prior.json"
    native.save(path)
    assert WestPrior.load(path, model_sha256="a" * 64) == native
    sample = BasaSample(torch.tensor([0, 1]), torch.tensor([2]), torch.tensor([2]), (1, 1, 2))
    query = torch.ones(3, 1, 2)
    run = SelectorRun("west", "clip", prior=native, block_size=1)
    run.configure_schedule((1.,))
    request = BlockSparseRequest(query, query, BasaLayout((sample,), 3), density=.5, clip="clip")
    cond, _ = run._plan(request, query, None)
    uncond, _ = run._plan(replace(request, branch="uncond"), query, None)
    assert cond.rows[0].keys.tolist() == [0, 2]
    assert uncond.rows[0].keys.tolist() == [1, 2]
    with pytest.raises(ValueError, match="absent"):
        run._plan(replace(request, branch="other"), query, None)
    from mirai.core.inference.solvers.flow import EulerFlowSolver
    from mirai.core.models.block_sparse_video_attention import BlockSparsePolicy
    from mirai.core.models.lingbot_video.basa import LingBotBlockSparseRun

    bound = LingBotBlockSparseRun(BlockSparsePolicy("spade"), 1)
    bound.selector = run
    bound.configure_sampling(sampler="euler", geometry=(1, 8, 8), cfg_scale=3., solver=EulerFlowSolver())
    with pytest.raises(ValueError, match="sampler, geometry or CFG"):
        bound.configure_sampling(sampler="euler", geometry=(1, 8, 8), cfg_scale=2., solver=EulerFlowSolver())


def test_west_observation_uses_exact_sink_and_softcap_mass_and_rejects_unproven_modifiers():
    from mirai.core.models.bsa_selectors import WestCalibrationAccumulator

    request = _request(grid=(1, 1, 4), density=1.)
    sink = torch.tensor([[2., -1.], [-.5, 1.]])
    accumulator = WestCalibrationAccumulator(model_sha256="a" * 64, calibration_sha256="b" * 64,
                                              sigmas=(1.,), block_size=2)
    accumulator.observe(request, sink_logits=sink, softcap=1.3)
    groups = list(request.layout.samples[0].video.split(2))
    all_keys = torch.cat((*groups, request.layout.samples[0].global_keys))
    for head in range(2):
        scores = []
        for queries in groups:
            logits = request.query[queries, head] @ request.key[all_keys, head].T / (3 ** .5)
            probabilities = torch.cat((1.3 * torch.tanh(logits / 1.3),
                                       sink[:, head].expand(len(queries), -1)), dim=-1).softmax(-1)
            scores.extend((probabilities[:, :2].sum(-1).mean() / 2,
                           probabilities[:, 2:4].sum(-1).mean() / 2))
        order = torch.argsort(torch.stack(scores), descending=True, stable=True)
        ranks = torch.empty(4, dtype=torch.float64)
        ranks[order] = torch.arange(1, 5, dtype=torch.float64) / 4
        torch.testing.assert_close(accumulator.maps["0:0"][head], ranks.reshape(2, 2))
    with pytest.raises(ValueError, match="finite sink"):
        accumulator.observe(request, sink_logits=torch.full_like(sink, float("nan")))
    run = SelectorRun("west", "clip", prior=accumulator.finish(), block_size=2)
    run.configure_schedule((1.,))
    with pytest.raises(ValueError, match="family-owned lineage"):
        run.attention(request, torch.ones_like(request.key), sink_logits=sink, softcap=1.3)


def test_native_west_calibration_uses_the_provider_cfg_mode(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from mirai.core.training.calibration.west import WestCalibrationRequest, calibrate_native_west

    model = torch.nn.Linear(1, 1).eval()
    pipeline = SimpleNamespace(get_training_model=lambda: model)
    inference = SimpleNamespace(cfg_mode="batched")
    cfg = SimpleNamespace(inference=inference, model=SimpleNamespace(type="test", path=""),
                          memory=SimpleNamespace())
    session = SimpleNamespace(cfg=cfg, pipeline=pipeline, use_native=True)
    calls = []

    class Consumer:
        cfg_mode = "batched"

        def source_fingerprint(self): return "a" * 64
        def adapter_signature(self): return "c" * 64
        def layer_count(self): return 1
        def capture_shape(self, geometry): return (1, 1, 1), (1,)
        def calibration_solver(self, **kwargs): return SimpleNamespace(timesteps=torch.tensor([1.]))

        @contextmanager
        def bind(self, accumulator, seed):
            yield SimpleNamespace(accumulator=accumulator, finish=lambda: None)

    consumer = Consumer()
    monkeypatch.setattr("mirai.core.training.calibration.west.get_model_family_provider",
                        lambda _: SimpleNamespace(west_capture_consumer=lambda _: consumer))

    def denoise(**kwargs):
        calls.append(kwargs["cfg_mode"])
        sample = BasaSample(torch.tensor([0]), torch.tensor([1]), torch.tensor([1]), (1, 1, 1))
        q = torch.ones(2, 1, 1)
        for branch in ("cond", "uncond"):
            kwargs["block_sparse_run"].accumulator.observe(
                BlockSparseRequest(q, q, BasaLayout((sample,), 2), branch=branch))

    monkeypatch.setattr("mirai.core.training.preview.preview.run_native_denoise_loop", denoise)
    request = WestCalibrationRequest("p", "n", 1, 1, 2., 1, 16, 16, "unipc")
    result = calibrate_native_west(session, requests=[request], output_path=tmp_path / "prior.json", block_size=1)
    assert calls == ["batched"] and result.observations == 2
    inference.cfg_mode = "sequential"
    with pytest.raises(ValueError, match="batched CFG"):
        calibrate_native_west(session, requests=[request], output_path=tmp_path / "wrong.json", block_size=1)


@pytest.fixture
def west_device_lease(device):
    if device != "cuda":
        yield
        return
    if os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available():
        pytest.skip("CUDA contract is opt-in in the leased GPU environment")
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        yield


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_west_native_capture_complete_scoped_and_incomplete_not_published(
        device, tmp_path, monkeypatch, west_device_lease):
    from mirai.core.models.lingbot_video.basa import LingBotWestCaptureConsumer
    from mirai.core.training.calibration.west import WestCalibrationRequest, calibrate_native_west
    from mirai.core.training.preview.preview import run_native_denoise_loop
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoAttention

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = LingBotVideoAttention(16, 2, 1e-6, False, True).eval()

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])
            self.config = SimpleNamespace(patch_size=(1, 1, 1))

    class Pipeline:
        def __init__(self):
            self.model = Transformer().eval().to(device)
            self.skip_layer = False
            self.calls = 0

        def get_training_model(self): return self.model
        def preview_latent_geometry(self, **kwargs): return (1, 1, 1, 4)
        def resolve_flow_shift_for_latent_shape(self, shape): return 1.0
        def load_text_encoder(self, *, device): pass
        def offload_text_encoder(self): pass
        def encode_prompt(self, prompt, *, device):
            return torch.full((1, 1, 16), 1. if prompt == "a" else -1., device=device)

        def forward(self, sample, timestep, text):
            self.calls += 1
            hidden = sample.reshape(1, 4, 1).expand(-1, -1, 16)
            hidden = torch.cat((hidden, text["t5"]), dim=1)
            for block in self.model.blocks[:1] if self.skip_layer else self.model.blocks:
                factory = getattr(self.model, "_mirai_basa_layout_factory", None)
                if factory is not None:
                    block.attn._mirai_basa_layout = factory((1, 1, 4), [1], 1, None, device=sample.device)
                rotary = torch.ones(1, 5, 4, dtype=torch.complex64, device=sample.device)
                hidden = block.attn(hidden, rotary)
            return hidden[:, :4, 0].reshape_as(sample)

    torch.manual_seed(937)
    pipeline = Pipeline()
    consumer = LingBotWestCaptureConsumer(pipeline)
    monkeypatch.setattr("mirai.core.training.calibration.west.get_model_family_provider",
                        lambda _: SimpleNamespace(west_capture_consumer=lambda _: consumer))
    cfg = SimpleNamespace(inference=SimpleNamespace(), model=SimpleNamespace(type="lingbot-video", path=""),
                          memory=SimpleNamespace(frozen_weight_packed_state_path=""))
    session = SimpleNamespace(cfg=cfg, use_native=True, pipeline=pipeline)
    request = WestCalibrationRequest("a", "b", 5, 2, 3., 1, 1, 4)
    kwargs = dict(pipeline=pipeline, prompt="a", negative_prompt="b", cfg_scale=3., seed=5, step=0,
                  denoise_steps=2, scheduler="euler", solver_name="euler", frame_count=1, height=1,
                  width=4, cfg_mode="sequential")
    before, _ = run_native_denoise_loop(**kwargs)
    path = tmp_path / "native-west.json"
    result = calibrate_native_west(session, requests=[request, replace(request, seed=7)],
                                   output_path=path, block_size=2)
    assert result.observations == 16 and result.retained_map_bytes > 0
    assert result.estimated_map_working_bytes >= result.retained_map_bytes
    assert set(result.prior.maps) == {f"{b}:{layer}:{step}" for b in ("cond", "uncond")
                                      for layer in range(2) for step in range(2)}
    assert WestPrior.load(path, model_sha256=consumer.source_fingerprint()) == result.prior
    assert not hasattr(pipeline.model, "_mirai_basa_layout_factory")
    assert not hasattr(pipeline.model, "_mirai_block_sparse_run")
    assert all(not hasattr(block.attn, "_mirai_block_sparse_run") for block in pipeline.model.blocks)
    after, _ = run_native_denoise_loop(**kwargs)
    torch.testing.assert_close(after, before)
    calls = pipeline.calls
    with pytest.raises(ValueError, match="before capture"):
        calibrate_native_west(session, requests=[request], output_path=tmp_path / "bounded.json",
                              block_size=2, max_map_bytes=1)
    assert pipeline.calls == calls and not (tmp_path / "bounded.json").exists()
    pipeline.skip_layer = True
    with pytest.raises(ValueError, match="complete|order"):
        calibrate_native_west(session, requests=[request], output_path=tmp_path / "incomplete.json", block_size=2)
    assert not (tmp_path / "incomplete.json").exists()
    assert not hasattr(pipeline.model, "_mirai_block_sparse_run")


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
    def mass(request, queries, groups, head, kh, global_keys=None, **kwargs):
        return torch.tensor([.8, .2, 0., 0.]) if head == 0 else torch.full((4,), .25)
    monkeypatch.setattr("mirai.core.models.bsa_selectors._centroid_mass", mass)
    eg = _run("eg_sparse", request, block_size=1)
    plan, _ = eg._plan(request, value, None)
    low = [row for row in plan.rows if row.head == 0 and row.queries[0] < 4]
    high = [row for row in plan.rows if row.head == 1 and row.queries[0] < 4]
    assert any(1 in row.keys.tolist() for row in low)
    assert all(row.keys.tolist() == [0, 1, 4] for row in high)


def test_psa_cartesian_keys_match_position_mask_and_share_head_topology():
    grid = (3, 2, 5)
    video_count = grid[0] * grid[1] * grid[2]
    video = torch.arange(video_count).flip(0)
    global_queries = torch.tensor([video_count, video_count + 1])
    global_keys = torch.tensor([video_count + 1])
    tokens = video_count + global_queries.numel()
    query = torch.zeros(tokens, 4, 8)
    key = torch.zeros(tokens, 2, 8)
    sample = BasaSample(video, global_queries, global_keys, grid)
    request = BlockSparseRequest(query, key, BasaLayout((sample,), tokens), density=.4, clip="clip")
    selector = SelectorRun("psa", request.clip)
    plan, _ = selector._plan(request, torch.zeros_like(key), None)

    positions = torch.arange(video_count)
    spatial = grid[1] * grid[2]
    ratio = math.sqrt(request.density)
    tw, sw = max(1, math.ceil(grid[0] * ratio)), max(1, math.ceil(spatial * ratio))
    ts, ss = max(tw + 1, math.ceil(grid[0] / 2)), max(sw + 1, math.ceil(spatial / 2))
    selected_by_position = []
    cursor = 0
    for head in range(query.shape[1]):
        for position, query_id in enumerate(video):
            delta_t = positions.div(spatial, rounding_mode="floor") - position // spatial
            delta_s = positions.remainder(spatial) - position % spatial
            mask = (delta_t.abs().remainder(ts) < tw) & (delta_s.abs().remainder(ss) < sw)
            expected_keys = torch.cat((video[mask], global_keys))
            row = plan.rows[cursor]
            cursor += 1
            assert row.head == head
            assert row.queries.tolist() == [query_id.item()]
            assert torch.equal(row.keys, expected_keys)
            if head == 0:
                selected_by_position.append(row.keys)
            else:
                assert row.keys.data_ptr() == selected_by_position[position].data_ptr()

        global_row = plan.rows[cursor]
        cursor += 1
        assert global_row.head == head
        assert torch.equal(global_row.queries, global_queries)
        assert torch.equal(global_row.keys, torch.cat((video, global_keys)))
        if head == 0:
            selected_global = global_row.keys
        else:
            assert global_row.keys.data_ptr() == selected_global.data_ptr()
    assert cursor == len(plan.rows)
    assert any(row.keys[:-1].tolist() != sorted(row.keys[:-1].tolist())
               for row in plan.rows if row.queries.numel() == 1)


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
