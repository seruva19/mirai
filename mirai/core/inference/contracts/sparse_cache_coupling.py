"""CPU references for retained-mass attention and per-clip refinement."""

from contextlib import contextmanager
import pickle
from types import SimpleNamespace

import pytest
import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.inference.diffusion_cache import DiffusionPredictionCache
from mirai.core.inference.sparse_cache_coupling import SparseCacheCoupling, SparseCachePolicy
from mirai.core.models.attention_backends import dispatch_attention
from mirai.core.models.basa_attention import BasaLayout, BasaSample


def _layout():
    return BasaLayout((
        BasaSample(torch.tensor([0, 1, 2]), torch.tensor([3, 4]), torch.tensor([3]), (1, 1, 3)),
        BasaSample(torch.tensor([5, 6]), torch.tensor([7]), torch.tensor([7]), (1, 1, 2)),
    ), 8)


def _forward(controller, q, k, v, layout, *, layer=0):
    result = controller.attention(q, k, v, layout=layout, layer=layer, backend="auto")
    if result is not None:
        return result
    result = torch.empty_like(q)
    for sample in layout.samples:
        queries = torch.cat((sample.video, sample.global_queries))
        keys = torch.cat((sample.video, sample.global_keys))
        result[queries] = dispatch_attention(q[queries][None], k[keys][None], v[keys][None])[0]
    return result


def test_exact_mass_selection_is_minimal_per_head_and_sample():
    torch.manual_seed(7)
    q, k, v = (torch.randn(8, 2, 4) for _ in range(3))
    layout = _layout()
    controller = SparseCacheCoupling(SparseCachePolicy(mode="losa", mass=0.7, block_size=2))
    forward = lambda: _forward(controller, q, k, v, layout)
    dense = controller.predict("cond", forward)
    mask = controller._branches["cond"].masks[0]
    expected = torch.empty_like(q)
    for block in mask.blocks:
        keys = torch.cat(block.keys)
        assert 4 not in keys.tolist()
        assert (bool((keys < 5).all()) and bool((block.queries < 5).all())
                or bool((keys >= 5).all()) and bool((block.queries >= 5).all()))
        for head, selected in enumerate(block.selected):
            logits = q[block.queries, head].float() @ k[keys, head].float().T / 2
            probs = logits.softmax(-1)
            masses = torch.stack([x.sum() for x in probs.split([len(x) for x in block.keys], -1)])
            order = torch.argsort(masses, descending=True, stable=True).tolist()
            assert list(selected) == order[:len(selected)]
            target = 0.7 * masses.sum()
            assert masses[list(selected)].sum() >= target
            assert len(selected) == 1 or masses[list(selected[:-1])].sum() < target
            retained = torch.cat([block.keys[index] for index in selected])
            scores = q[block.queries, head] @ k[retained, head].T / 2
            expected[block.queries, head] = scores.softmax(-1) @ v[retained, head]
    assert dense.shape == q.shape
    torch.testing.assert_close(controller.predict("cond", forward), expected, atol=1e-6, rtol=1e-6)
    first_sample_blocks = [block for block in mask.blocks if int(block.queries[0]) < 5]
    assert first_sample_blocks[0].keys is first_sample_blocks[1].keys


def test_tied_mass_selection_is_stable_and_grouped_query_heads_are_separate():
    q = torch.ones(8, 4, 2)
    k = torch.ones(8, 2, 2)
    v = torch.arange(8 * 2 * 2, dtype=torch.float32).reshape(8, 2, 2)
    controller = SparseCacheCoupling(SparseCachePolicy(mode="losa", mass=0.5, block_size=2))
    layout = _layout()
    controller._begin("cond", "anchor")
    assert controller.attention(q, k, v, layout=layout, layer=0, backend="auto") is None
    blocks = controller._branches["cond"].masks[0].blocks
    assert blocks[0].selected == ((0,), (0,), (0,), (0,))
    controller._begin("cond", "sparse")
    actual = controller.attention(q, k, v, layout=layout, layer=0, backend="auto")
    expected = torch.empty_like(q)
    for block in blocks:
        for head, selected in enumerate(block.selected):
            key_indices = torch.cat([block.keys[index] for index in selected])
            kv_head = head // 2
            scores = q[block.queries, head] @ k[key_indices, kv_head].T / (2 ** 0.5)
            expected[block.queries, head] = scores.softmax(-1) @ v[key_indices, kv_head]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_recap_decay_branch_isolation_refresh_and_clip_reset():
    torch.manual_seed(13)
    q, k, values = (torch.randn(8, 2, 4) for _ in range(3))
    controller = SparseCacheCoupling(SparseCachePolicy(
        mode="recap", mass=0.6, block_size=2, max_age=4, drift_threshold=100, residual_decay=0.5,
    ))
    calls = {"cond": 0, "uncond": 0}

    def run(branch):
        def forward():
            calls[branch] += 1
            value = values if branch == "cond" else values * 2
            return _forward(controller, q, k, value, _layout())
        return controller.predict(branch, forward)

    cond = run("cond")
    uncond = run("uncond")
    assert calls == {"cond": 2, "uncond": 2}
    assert not torch.equal(cond, uncond)
    assert controller._branches["cond"].masks is not controller._branches["uncond"].masks
    state = controller._branches["cond"]
    residual = state.residual.clone()
    controller.tick()
    controller._begin("cond", "sparse")
    sparse = _forward(controller, q, k, values, _layout())
    torch.testing.assert_close(run("cond"), sparse + residual * 0.5)
    for _ in range(3):
        controller.tick()
    assert controller.needs_anchor("cond") and controller.needs_anchor("uncond")
    run("cond")
    assert calls["cond"] == 5
    controller.reset()
    assert controller.needs_anchor("cond") and not controller._branches


def test_sparse_drift_refreshes_dense_anchor():
    q, k, values = (torch.ones(8, 1, 2) for _ in range(3))
    controller = SparseCacheCoupling(SparseCachePolicy(mode="recap", mass=0.5, block_size=2,
                                                       max_age=10, drift_threshold=0.01))
    calls = []

    def forward():
        calls.append(controller._phase)
        return _forward(controller, q, k, values, _layout())

    controller.predict("cond", forward)
    controller.tick()
    values.mul_(3)
    result = controller.predict("cond", forward)
    assert calls == ["anchor", "sparse", "sparse", "anchor", "sparse"]
    torch.testing.assert_close(result, torch.full_like(result, 3))


def test_full_mass_and_exception_cleanup_leave_provider_path_unchanged():
    from mirai.core.models.lingbot_video.basa import bind_lingbot_sparse_cache

    attention = SimpleNamespace()
    transformer = SimpleNamespace(blocks=[SimpleNamespace(attn=attention)])
    controller = SparseCacheCoupling(SparseCachePolicy(mode="recap", mass=1.0))
    result = torch.randn(2)
    with bind_lingbot_sparse_cache(transformer, controller):
        assert not hasattr(attention, "_mirai_sparse_cache")
        assert controller.predict("cond", lambda: result) is result
        with pytest.raises(ValueError, match="serialized"):
            with bind_lingbot_sparse_cache(transformer, controller):
                pass
    assert not hasattr(transformer, "_mirai_sparse_cache_active")
    controller = SparseCacheCoupling(SparseCachePolicy(mode="losa"))
    with pytest.raises(RuntimeError, match="interrupt"):
        with bind_lingbot_sparse_cache(transformer, controller):
            raise RuntimeError("interrupt")
    assert not hasattr(attention, "_mirai_sparse_cache")
    assert not hasattr(transformer, "_mirai_basa_layout_factory")
    assert not controller._branches


def test_policy_roundtrip_excludes_transient_clip_state():
    policy = SparseCachePolicy(mode="recap", mass=0.8, max_age=3)
    assert SparseCachePolicy.from_state_dict(policy.state_dict()) == policy
    controller = SparseCacheCoupling(policy)
    with pytest.raises(TypeError, match="transient"):
        pickle.dumps(controller)
    with pytest.raises(ValueError, match="Unsupported"):
        SparseCachePolicy.from_state_dict({"version": 2, "policy": {}})


def test_full_mass_and_anchor_use_original_lingbot_dense_backend():
    from mirai.core.models.lingbot_video.basa import bind_lingbot_sparse_cache, lingbot_basa_layout
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoAttention

    torch.manual_seed(23)
    attention = LingBotVideoAttention(16, 2, 1e-6, False, True).eval()
    transformer = SimpleNamespace(blocks=[SimpleNamespace(attn=attention)])
    hidden = torch.randn(1, 7, 16)
    rotary = torch.ones(1, 7, 4, dtype=torch.complex64)
    with torch.inference_mode():
        expected = attention(hidden, rotary)
        for mass in (1.0, 0.6):
            controller = SparseCacheCoupling(SparseCachePolicy(mode="losa", mass=mass, block_size=2))
            with bind_lingbot_sparse_cache(transformer, controller):
                if mass < 1:
                    attention._mirai_basa_layout = lingbot_basa_layout((1, 2, 3), [1], 1, None, device="cpu")
                actual = controller.predict("cond", lambda: attention(hidden, rotary))
                assert torch.equal(actual, expected)


def test_generic_loop_forces_anchor_ahead_of_prediction_cache():
    from mirai.core.training.preview.preview import run_native_denoise_loop

    class Pipeline:
        supports_sparse_cache_coupling = True

        def __init__(self):
            self.model = torch.nn.Linear(1, 1)
            self.calls = []

        def get_training_model(self): return self.model
        def load_text_encoder(self, *, device): pass
        def offload_text_encoder(self): pass
        def encode_prompt(self, prompt, *, device):
            return torch.tensor([[[1.0 if prompt == "cond" else 2.0]]], device=device)
        def preview_latent_geometry(self, **kwargs): return (1, 1, 1, 1)
        def resolve_flow_shift_for_latent_shape(self, shape): return 1.0

        @contextmanager
        def sparse_cache_coupling(self, controller):
            self.controller = controller
            try:
                yield
            finally:
                self.branches = set(controller._branches)
                controller.reset()
                self.controller = None

        def forward(self, sample, timestep, text):
            self.calls.append(self.controller._phase)
            q = torch.ones(8, 1, 2)
            k = torch.ones_like(q)
            v = torch.ones_like(q) * text["t5"].mean()
            attended = _forward(self.controller, q, k, v, _layout())
            return sample * 0 + attended.mean()

    pipeline = Pipeline()
    cache = DiffusionPredictionCache(threshold=1e9, max_reuse=20)
    controller = SparseCacheCoupling(SparseCachePolicy(mode="recap", mass=0.5, block_size=2, max_age=1))
    run_native_denoise_loop(pipeline=pipeline, prompt="cond", negative_prompt="uncond", cfg_scale=2,
                            seed=2, step=0, denoise_steps=3, scheduler="euler", solver_name="euler",
                            frame_count=1, height=8, width=8, cfg_mode="sequential",
                            diffusion_cache=cache, sparse_cache_coupling=controller)
    assert pipeline.branches == {"cond", "uncond"}
    assert pipeline.calls == ["anchor", "sparse", "anchor", "sparse"] * 3
    assert cache.snapshot() == {"reused": 0, "computed": 3, "invalidated": 2}
    assert not controller._branches


def test_config_validation_and_unsupported_combinations():
    assert TrainingConfig.from_dict({}).inference.sparse_cache_coupling == "off"
    with pytest.raises(ConfigError, match="positive.*diffusion_cache_threshold"):
        TrainingConfig.from_dict({"inference": {"sparse_cache_coupling": "recap"}})
    for inference in (
        {"sparse_cache_coupling": "losa", "sparse_attention_mode": "basa"},
        {"sparse_cache_coupling": "losa", "cfg_mode": "batched"},
        {"sparse_cache_coupling": "losa", "sparse_cache_mass": 0},
    ):
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict({"inference": inference})


@pytest.mark.parametrize("kv_heads", [8, 2])
def test_batched_sparse_selection_matches_independent_packed_heads(monkeypatch, kv_heads):
    from mirai.core.inference import sparse_cache_coupling as sparse

    rng = torch.Generator().manual_seed(19)
    q = torch.randn(43, 8, 4, generator=rng)
    k, v = (torch.randn(43, kv_heads, 4, generator=rng) for _ in range(2))
    v[1::2] += 100
    samples = []
    expected = torch.empty_like(q)
    for start in range(2):
        ids = torch.arange(start, len(q), 2)
        samples.append(BasaSample(ids[:-2], ids[-2:], ids[-2:-1], (1, 1, len(ids)-2)))
        keys = ids[:-1].split(4)
        for rows in ids.split(4):
            for h in range(8):
                g = h // (8 // kv_heads)
                scores = q[rows, h] @ k[ids[:-1], g].T / 2
                mass = torch.stack([x.sum() for x in scores.softmax(-1).split(4, -1)])
                order = mass.argsort(descending=True, stable=True)
                count = int((mass[order].cumsum(0) < .68 * mass.sum()).sum()) + 1
                keep = torch.cat([keys[i] for i in order[:count]])
                expected[rows, h] = (q[rows, h] @ k[keep, g].T / 2).softmax(-1) @ v[keep, g]

    calls = []
    reads = []
    def dispatch(query, *args, **kwargs):
        calls.append(query.shape[0])
        return dispatch_attention(query, *args, **kwargs)

    monkeypatch.setattr(sparse, "dispatch_attention", dispatch)
    for name in ("item", "tolist", "__bool__"):
        original = getattr(torch.Tensor, name)
        def record(self, method=original):
            reads.append(method)
            return method(self)
        monkeypatch.setattr(torch.Tensor, name, record)
    controller = SparseCacheCoupling(SparseCachePolicy(mode="losa", mass=.68, block_size=4))
    layout = BasaLayout(tuple(samples), len(q))
    controller._begin("cond", "anchor")
    controller.attention(q, k, v, layout=layout, layer=0, backend="auto")
    controller._begin("cond", "sparse")
    actual = controller.attention(q, k, v, layout=layout, layer=0, backend="auto")
    assert len(calls) <= 22 and max(calls) > 1
    assert len(reads) <= 16
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=1e-5)
