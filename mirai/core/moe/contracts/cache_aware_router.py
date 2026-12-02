"""Behavioral contracts for cache-aware routing primitives."""

import copy
from types import SimpleNamespace

import pytest
import torch

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
from mirai.core.moe.adaptation.cache_aware_router import (
    CacheAvailability,
    ExpertCacheLayout,
    MaskCoFT,
    ReuseDistanceScorer,
    ReuseHistory,
    ReusePredictorArtifact,
    TemporalCacheRouter,
    capture_cache_availability,
    cecar_logit_selection,
    export_maskcoft_state,
    export_temporal_cache_state,
    load_maskcoft_state,
    load_temporal_cache_state,
    post_access_retention,
    train_reuse_predictor,
)


def _layout():
    return ExpertCacheLayout("layer", ("w1", "w2"), (0, 0, 1, None))


def _snapshot(generation=0, keys=()):
    return CacheAvailability(generation, frozenset(keys), "cpu", _layout())


def test_snapshot_is_read_only_and_resolves_physical_aliases():
    cache = ExpertDeviceCache(1024)
    pair = (torch.ones(1), torch.ones(1))
    cache.put(("layer:w1", 0, "cpu"), pair)
    cache.put(("layer:w2", 0, "cpu"), pair)
    cache.put(("layer:w1", 1, "cpu"), pair)
    before = cache.snapshot()
    snapshot = capture_cache_availability(cache, _layout(), "cpu")
    assert snapshot.logical_residency() == (True, True, False, False)
    assert cache.snapshot() == before


def test_maskcoft_search_gradients_and_fixed_state_round_trip():
    mask = MaskCoFT(4, 3)
    probabilities = torch.tensor([[0.4, 0.3, 0.2, 0.1]], requires_grad=True)
    selected = mask.select(probabilities, top_k=2, training=True, normalize=True,
                           generator=torch.Generator().manual_seed(7))
    expert_values = torch.tensor([1.0, 2.0, 4.0, 8.0])
    (selected.weights * expert_values[selected.indices]).sum().backward()
    assert probabilities.grad is not None and probabilities.grad.abs().sum() > 0
    assert mask.mask_logits.grad is not None and mask.mask_logits.grad.abs().sum() > 0
    mask.fix_mask((0, 2, 3))
    restored = MaskCoFT(4, 3)
    restored.load_state_dict(copy.deepcopy(mask.state_dict()))
    assert torch.equal(restored.fixed_mask, mask.fixed_mask)
    assert bool(restored.mask_is_fixed)
    with pytest.raises(ValueError, match="top-1"):
        MaskCoFT(4, 3).select(probabilities, top_k=1, training=True, normalize=True)


def test_maskcoft_eval_prior_changes_selection_but_not_selected_gate():
    mask = MaskCoFT(3, 2)
    with torch.no_grad():
        mask.mask_logits.copy_(torch.tensor([0.0, 2.0, 0.0]))
    scores = torch.tensor([[0.6, 0.3, 0.1]])
    result = mask.select(scores, top_k=1, training=False, normalize=False)
    assert result.indices.tolist() == [[1]]
    assert torch.equal(result.weights, scores[:, 1:2])


def test_temporal_coverage_uses_only_valid_successors_and_trains_both_routers():
    temporal = TemporalCacheRouter(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]))
    tokens = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [10.0, 10.0]],
                           [[2.0, 1.0], [3.0, 1.0], [-9.0, 3.0]]], requires_grad=True)
    native = torch.tensor([[[2.0, 0.0, -1.0], [0.0, 1.0, 0.0], [4.0, 1.0, 0.0]],
                           [[1.0, 2.0, 0.0], [3.0, 0.0, 1.0], [0.0, 1.0, 3.0]]], requires_grad=True)
    valid = torch.tensor([[True, True, False], [True, False, True]])
    loss = temporal.coverage_loss(tokens, native, valid=valid, capacity=2, temperature=0.1)
    loss.backward()
    assert temporal.weight.grad is not None and temporal.weight.grad.abs().sum() > 0
    assert native.grad is not None and native.grad.abs().sum() > 0
    assert tokens.grad is not None and tokens.grad[0, 0].abs().sum() > 0
    assert torch.count_nonzero(native.grad[1]) == 0
    assert torch.count_nonzero(native.grad[0, 2]) == 0


def test_packed_temporal_pairs_follow_video_frames_without_crossing_samples():
    from mirai.vendors.lingbot_video.transformer_lingbot_video import _lingbot_video_temporal_pairs

    previous, following = _lingbot_video_temporal_pairs(
        grid=(2, 1, 2), text_lengths=[1, 3], packed_batch=True, device="cpu",
    )
    assert previous.tolist() == [0, 1, 5, 6]
    assert following.tolist() == [2, 3, 7, 8]
    assert _lingbot_video_temporal_pairs(
        grid=(1, 2, 2), text_lengths=[2], packed_batch=False, device="cpu",
    )[0].numel() == 0
    scorer = TemporalCacheRouter(torch.randn(4, 3), capacity=2, temperature=0.2)
    tokens = torch.randn(12, 3, requires_grad=True)
    logits = torch.randn(12, 4, requires_grad=True)
    loss = scorer.packed_coverage_loss(tokens, logits, previous, following)
    loss.backward()
    assert scorer.weight.grad is not None and scorer.weight.grad.abs().sum() > 0
    assert logits.grad is not None and logits.grad[[4, 9, 10, 11]].count_nonzero() == 0
    assert tokens.grad is not None and tokens.grad[[2, 3, 4, 7, 8, 9, 10, 11]].count_nonzero() == 0


def test_disabled_temporal_loss_preserves_native_routes_loss_and_gradients():
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoRouter

    torch.manual_seed(17)
    base = LingBotVideoRouter(3, 4, 2, "softmax", True, None, None, 1.0)
    torch.nn.init.normal_(base.weight)
    candidate = copy.deepcopy(base)
    scorer = TemporalCacheRouter(base.weight, capacity=2, loss_weight=0.0)
    x_base = torch.randn(4, 3, requires_grad=True)
    x_candidate = x_base.detach().clone().requires_grad_()
    base_indices, base_weights, *_ = base(x_base)
    indices, weights, logits, *_ = candidate(x_candidate)
    disabled = scorer.packed_coverage_loss(
        x_candidate, logits, torch.tensor([0, 1]), torch.tensor([2, 3]),
    )
    base_loss = base_weights.square().sum()
    candidate_loss = weights.square().sum() + disabled
    base_loss.backward()
    candidate_loss.backward()
    assert torch.equal(indices, base_indices)
    assert torch.equal(weights, base_weights)
    assert torch.equal(candidate_loss, base_loss)
    assert torch.equal(x_candidate.grad, x_base.grad)
    assert torch.equal(candidate.weight.grad, base.weight.grad)
    assert scorer.weight.grad is not None and scorer.weight.grad.count_nonzero() == 0


def test_temporal_scorer_checkpoint_requires_matching_topology_and_complete_state():
    root = torch.nn.Module()
    root.scorer = TemporalCacheRouter(torch.randn(4, 3), capacity=2, temperature=0.2, loss_weight=0.5)
    state = export_temporal_cache_state(root)
    restored = torch.nn.Module()
    restored.scorer = TemporalCacheRouter(torch.zeros(4, 3), capacity=2, temperature=0.2, loss_weight=0.5)
    load_temporal_cache_state(restored, state)
    assert torch.equal(root.scorer.weight, restored.scorer.weight)
    with pytest.raises(ValueError, match="schema or topology"):
        load_temporal_cache_state(restored, {})
    wrong = torch.nn.Module()
    wrong.scorer = TemporalCacheRouter(torch.zeros(4, 3), capacity=3, temperature=0.2, loss_weight=0.5)
    with pytest.raises(ValueError, match="schema or topology"):
        load_temporal_cache_state(wrong, state)
    with pytest.raises(ValueError, match="disabled"):
        load_temporal_cache_state(torch.nn.Module(), state)


def test_cecar_zero_empty_and_stable_ties_with_physical_aliases():
    logits = torch.tensor([[2.0, 1.0, 0.5, -4.0]])
    gates = logits.softmax(-1)
    native = torch.tensor([[0, 2]])
    weights = gates.gather(-1, native)
    keys = (("layer:w1", 0, "cpu"), ("layer:w2", 0, "cpu"),
            ("layer:w1", 1, "cpu"), ("layer:w2", 1, "cpu"))
    snapshot = _snapshot(keys=keys)
    kwargs = dict(logits=logits, gate_scores=gates, native_indices=native,
                  native_weights=weights, expected_generation=0,
                  eviction_scores=torch.tensor([0.0, 1.0]), margin_index=2,
                  normalize=False)
    disabled = cecar_logit_selection(**kwargs, availability=snapshot, strength=0.0)
    assert disabled.indices is native and disabled.weights is weights
    empty = cecar_logit_selection(**kwargs, availability=_snapshot(), strength=1.0)
    assert empty.indices is native and empty.weights is weights
    biased = cecar_logit_selection(**kwargs, availability=snapshot, strength=1.0)
    assert biased.indices.tolist() == [[0, 1]]
    assert torch.equal(biased.weights, gates.gather(-1, biased.indices))
    with pytest.raises(ValueError, match="generation"):
        cecar_logit_selection(**kwargs, availability=_snapshot(generation=1), strength=1.0)


def test_post_access_retention_and_history_reject_cross_prompt_and_stale_state():
    before = _snapshot(keys=(("layer:w1", 0, "cpu"), ("layer:w2", 0, "cpu")))
    after = _snapshot(keys=tuple(before.ready_keys) + (("layer:w1", 1, "cpu"), ("layer:w2", 1, "cpu")))
    assert post_access_retention(before, after, selected_logical=[2], priorities=[0.9, 0.1], capacity=1) == (1,)
    history = ReuseHistory(sequence="prompt-a/cond", generation=0, physical_experts=2)
    history.record_executed([0, 1, 2], before=before, after=after, sequence="prompt-a/cond")
    assert history.counts == [1, 1]
    restored = ReuseHistory.from_state_dict(history.state_dict(), sequence="prompt-a/cond",
                                           generation=0, physical_experts=2)
    assert torch.equal(restored.features(), history.features())
    with pytest.raises(ValueError, match="lineage"):
        ReuseHistory.from_state_dict(history.state_dict(), sequence="prompt-b/cond",
                                    generation=0, physical_experts=2)
    with pytest.raises(ValueError, match="generation"):
        history.record_executed([0], before=before, after=_snapshot(generation=1),
                                sequence="prompt-a/cond")


def test_reuse_predictor_is_expert_independent():
    predictor = ReuseDistanceScorer(hidden_size=4)
    features = torch.tensor([[1.0, 0.5], [0.25, 1.0], [1.0, 0.5]])
    scores = predictor(features, capacity=2, capacity_scale=4)
    assert torch.equal(scores[0], scores[2])
    scores.sum().backward()
    assert all(parameter.grad is not None for parameter in predictor.parameters())


def _trained_artifact():
    return train_reuse_predictor(
        features=torch.tensor([[0.0, 0.0], [1.0, 0.5], [0.5, 1.0]]),
        hot_targets=torch.tensor([4.0, 1.0, 2.0]),
        cold_targets=torch.tensor([5.0, 2.0, 3.0]),
        lineage={"model_sha256": "a" * 64, "adapter_sha256": "b" * 64,
                 "scope": {"layers": ["test"], "frames": 17}},
        capacity=2, capacity_scale=4, margin_index=2, strength=1.0,
        hidden_size=4, steps=2,
    )


def test_cecar_trained_artifact_round_trip_and_lineage(tmp_path):
    artifact = _trained_artifact()
    path = tmp_path / "reuse.json"
    artifact.save(path)
    loaded = ReusePredictorArtifact.load(path, expected_lineage=artifact.lineage)
    assert loaded.training["steps"] == 2
    assert loaded.weights == artifact.weights
    with pytest.raises(ValueError, match="lineage"):
        ReusePredictorArtifact.load(path, expected_lineage={**artifact.lineage, "scope": {"frames": 9}})
    damaged = copy.deepcopy(artifact.weights)
    damaged["hot.0.weight"] = [[1.0]]
    with pytest.raises(ValueError, match="shape"):
        ReusePredictorArtifact(**{**artifact.__dict__, "weights": damaged}).validate()
    path.write_text(path.read_text().replace('"steps":2', '"steps":3'))
    with pytest.raises(ValueError, match="envelope"):
        ReusePredictorArtifact.load(path, expected_lineage=artifact.lineage)


def test_cecar_post_access_updates_branch_history_and_lru_only_after_success():
    from mirai.core.models.lingbot_video.cecar import CecarRun

    layout = ExpertCacheLayout("layer", ("w1", "w2"), (0, 0, 1))
    cache = ExpertDeviceCache(1024)
    owner = SimpleNamespace(expert_cache_availability=lambda device: capture_cache_availability(cache, layout, device))
    router = SimpleNamespace(score_func="softmax", e_score_correction_bias=torch.zeros(3), n_group=1)
    ffn = SimpleNamespace(router=router)
    run = CecarRun([("layer", ffn, owner)], _trained_artifact(), torch.device("cpu"), cache)
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    gates = logits.softmax(-1)
    native = torch.tensor([[0, 2]])
    run.begin_branch(0, "cond")
    selected = run.select("layer", ffn, owner, logits, native, training=False,
                          native_gate_scores=gates, native_top_weights=gates.gather(-1, native),
                          valid_token_mask=None, route_scope_mask=None, norm_topk_prob=False, route_scale=1.0)
    assert selected.indices is native
    assert run.histories[("layer", "cond")].step == 0
    for physical in (0, 1):
        for key in layout.keys(physical, "cpu"):
            cache.put(key, (torch.ones(1), torch.ones(1)))
    run.observed("layer", owner)
    run.end_branch()
    assert run.histories[("layer", "cond")].counts == [1, 1]
    with pytest.raises(ValueError, match="branches"):
        run.begin_branch(0, "cond")
    run.begin_branch(0, "uncond")
    run.select("layer", ffn, owner, logits, native, training=False,
               native_gate_scores=gates, native_top_weights=gates.gather(-1, native),
               valid_token_mask=None, route_scope_mask=None, norm_topk_prob=False, route_scale=1.0)
    assert run.histories[("layer", "uncond")].counts == [0, 0]
    cache.clear()
    with pytest.raises(ValueError, match="generation"):
        run.observed("layer", owner)


def test_cecar_replacement_preserves_ties_and_rejects_stale_generation():
    cache = ExpertDeviceCache(1024)
    keys = [("layer:w1", i, "cpu") for i in range(3)]
    for key in keys:
        cache.put(key, (torch.ones(1), torch.ones(1)))
    cache.reprioritize_ready({keys[0]: 1.0, keys[1]: 1.0, keys[2]: 2.0}, generation=0)
    assert list(cache._entries) == [keys[2], keys[0], keys[1]]
    cache.clear()
    with pytest.raises(ValueError, match="generation"):
        cache.reprioritize_ready({}, generation=0)


def test_native_lingbot_selector_trains_mask_router_and_expert_coefficients():
    from mirai.core.models.lingbot_video.route_extensions import bind_lingbot_route_extensions
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoRouter

    router = LingBotVideoRouter(2, 4, 2, "softmax", True, None, None, 1.0)
    with torch.no_grad():
        router.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 1.0], [-1.0, 1.0], [1.0, -1.0]]))
    router.cache_aware_maskcoft = MaskCoFT(4, 3)
    bind_lingbot_route_extensions(
        router, layer_name="router", diversity=None, expert_dropout=None,
        dynamic_topk=None, router_temperature=None, selective_sinkhorn=None,
        prototypical=None, cache_aware=router.cache_aware_maskcoft,
    )
    router.eval()
    with pytest.raises(RuntimeError, match="trained"):
        router(torch.tensor([[0.7, 0.3]]))
    router.train()
    values = torch.nn.Parameter(torch.tensor([1.0, 2.0, 4.0, 8.0]))
    indices, weights, *_ = router(torch.tensor([[0.7, 0.3], [0.4, 0.6]]))
    (weights * values[indices]).sum().backward()
    assert router.weight.grad is not None and router.weight.grad.abs().sum() > 0
    assert router.cache_aware_maskcoft.mask_logits.grad is not None
    assert router.cache_aware_maskcoft.mask_logits.grad.abs().sum() > 0
    assert values.grad is not None and values.grad.abs().sum() > 0
    state = export_maskcoft_state(router)
    clone = LingBotVideoRouter(2, 4, 2, "softmax", True, None, None, 1.0)
    clone.cache_aware_maskcoft = MaskCoFT(4, 3)
    load_maskcoft_state(clone, state)
    assert torch.equal(clone.cache_aware_maskcoft.mask_logits,
                       router.cache_aware_maskcoft.mask_logits)
    with pytest.raises(ValueError, match="schema or topology"):
        load_maskcoft_state(clone, {})
