"""Behavioral contracts for cache-aware routing primitives."""

import copy

import pytest
import torch

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
from mirai.core.moe.adaptation.cache_aware_router import (
    CacheAvailability,
    ExpertCacheLayout,
    MaskCoFT,
    ReuseDistanceScorer,
    ReuseHistory,
    TemporalCacheRouter,
    capture_cache_availability,
    cecar_logit_selection,
    export_maskcoft_state,
    load_maskcoft_state,
    post_access_retention,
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
