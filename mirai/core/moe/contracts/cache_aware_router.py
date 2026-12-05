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
    SpatialCacheRouter,
    TemporalCacheRouter,
    capture_cache_availability,
    cecar_logit_selection,
    export_maskcoft_state,
    export_spatial_cache_state,
    export_temporal_cache_state,
    load_maskcoft_state,
    load_spatial_cache_state,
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


@pytest.mark.parametrize("wrap", [False, True])
def test_spatiotemporal_coverage_uses_packed_video_pairs_and_causal_layer(wrap):
    from mirai.vendors.lingbot_video.transformer_lingbot_video import _lingbot_video_temporal_pairs

    torch.manual_seed(138)
    previous, following = _lingbot_video_temporal_pairs(
        grid=(2, 1, 2), text_lengths=[1, 3], packed_batch=True, device="cpu",
    )
    assert previous.tolist() == [0, 1, 5, 6]
    assert following.tolist() == [2, 3, 7, 8]
    temporal = TemporalCacheRouter(torch.randn(4, 3), capacity=2, temperature=0.7, loss_weight=0.5)
    spatial = SpatialCacheRouter(torch.randn(4, 3), target_layer="target")
    target_tokens = torch.randn(14, 3, requires_grad=True)
    target_logits = torch.randn(14, 4, requires_grad=True)
    source_tokens = torch.randn(14, 3, requires_grad=True)
    loss = spatial.packed_coverage_loss(
        temporal, target_tokens, target_logits, source_tokens, previous, following, wrap=wrap,
    )
    source_ids = previous if wrap else following
    priority = (target_logits[previous].softmax(-1)
                + torch.nn.functional.linear(target_tokens[previous], temporal.weight).softmax(-1)
                + torch.nn.functional.linear(source_tokens[source_ids], spatial.weight).softmax(-1))
    threshold = priority.sort(dim=-1, descending=True).values[:, 1:2]
    reference = (target_logits[following].softmax(-1)
                 * (1 - torch.sigmoid((priority - threshold) / 0.7))).sum(-1).mean() * 0.5
    torch.testing.assert_close(loss, reference)
    loss.backward()
    assert temporal.weight.grad is not None and temporal.weight.grad.abs().sum() > 0
    assert spatial.weight.grad is not None and spatial.weight.grad.abs().sum() > 0
    assert target_logits.grad is not None and target_logits.grad.abs().sum() > 0
    assert target_tokens.grad is not None and target_tokens.grad[previous].abs().sum() > 0
    assert source_tokens.grad is not None and source_tokens.grad[source_ids].abs().sum() > 0
    inactive_source = following if wrap else previous
    assert source_tokens.grad[inactive_source].count_nonzero() == 0
    for grad in (target_tokens.grad, target_logits.grad, source_tokens.grad):
        assert grad[[4, 9, 10, 11, 12, 13]].count_nonzero() == 0


def test_spatiotemporal_layer_order_and_wrap_use_source_router_inputs():
    from mirai.core.models.lingbot_video.router_runtime import _joint_cache_auxiliary_terms
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock

    torch.manual_seed(139)
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList()
    for _ in range(3):
        block = torch.nn.Module()
        block.ffn = LingBotVideoSparseMoeBlock(3, 4, 4, 2, 4, "softmax", True, None, None, 1.0, 0)
        model.blocks.append(block)
    routers = [block.ffn.router for block in model.blocks]
    for index, router in enumerate(routers):
        router.training_joint_aux_tokens = torch.randn(6, 3, requires_grad=True)
        router.training_logits = torch.randn(6, 4, requires_grad=True)
        router.cache_aware_joint_aux = TemporalCacheRouter(torch.randn(4, 3), capacity=2, temperature=0.5)
        router.cache_aware_joint_spatial = SpatialCacheRouter(
            torch.randn(4, 3), target_layer=f"blocks.{(index + 1) % 3}.ffn.router",
        )
    previous, following = torch.tensor([0, 1]), torch.tensor([2, 3])
    model._mirai_joint_aux_token_pairs = (6, previous, following)
    model._mirai_joint_aux_spatial_enabled = True
    terms = _joint_cache_auxiliary_terms(model)
    assert len(terms) == 3
    for index, target in enumerate(routers):
        source = routers[(index - 1) % 3]
        temporal = target.cache_aware_joint_aux
        spatial = source.cache_aware_joint_spatial
        source_ids = previous if index == 0 else following
        priority = (target.training_logits[previous].softmax(-1)
                    + torch.nn.functional.linear(target.training_joint_aux_tokens[previous], temporal.weight).softmax(-1)
                    + torch.nn.functional.linear(source.training_joint_aux_tokens[source_ids], spatial.weight).softmax(-1))
        threshold = priority.sort(dim=-1, descending=True).values[:, 1:2]
        expected = (target.training_logits[following].softmax(-1)
                    * (1 - torch.sigmoid((priority - threshold) / 0.5))).sum(-1).mean()
        torch.testing.assert_close(terms[index], expected)
    sum(terms).backward()
    assert all(router.cache_aware_joint_aux.weight.grad is not None for router in routers)
    assert all(router.cache_aware_joint_spatial.weight.grad is not None for router in routers)


def test_spatiotemporal_single_frame_contributes_zero():
    from mirai.vendors.lingbot_video.transformer_lingbot_video import _lingbot_video_temporal_pairs

    previous, following = _lingbot_video_temporal_pairs(
        grid=(1, 2, 2), text_lengths=[1, 2], packed_batch=True, device="cpu",
    )
    temporal = TemporalCacheRouter(torch.randn(4, 3), capacity=2)
    spatial = SpatialCacheRouter(torch.randn(4, 3), target_layer="target")
    tokens = torch.randn(11, 3, requires_grad=True)
    logits = torch.randn(11, 4, requires_grad=True)
    source = torch.randn(11, 3, requires_grad=True)
    loss = spatial.packed_coverage_loss(temporal, tokens, logits, source, previous, following, wrap=True)
    assert loss.item() == 0.0
    loss.backward()
    assert all(value.grad is not None and value.grad.count_nonzero() == 0
               for value in (tokens, logits, source, temporal.weight, spatial.weight))


def test_spatial_auxiliary_preserves_native_topk_and_requires_complete_checkpoint():
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoRouter

    torch.manual_seed(140)
    router = LingBotVideoRouter(3, 4, 2, "softmax", True, None, None, 1.0)
    torch.nn.init.normal_(router.weight)
    baseline = copy.deepcopy(router)
    router.cache_aware_joint_aux = TemporalCacheRouter(router.weight, capacity=2)
    router.cache_aware_joint_spatial = SpatialCacheRouter(router.weight, target_layer="router")
    x = torch.randn(4, 3)
    with torch.no_grad():
        indices, weights, *_ = router(x)
        baseline_indices, baseline_weights, *_ = baseline(x)
    assert torch.equal(indices, baseline_indices)
    assert torch.equal(weights, baseline_weights)

    state = export_spatial_cache_state(router)
    restored = copy.deepcopy(router)
    with torch.no_grad():
        restored.cache_aware_joint_spatial.weight.zero_()
    load_spatial_cache_state(restored, state)
    assert torch.equal(restored.cache_aware_joint_spatial.weight, router.cache_aware_joint_spatial.weight)
    with pytest.raises(ValueError, match="temporal-only"):
        load_spatial_cache_state(restored, export_temporal_cache_state(router))
    with pytest.raises(ValueError, match="disabled"):
        load_spatial_cache_state(baseline, state)
    wrong = copy.deepcopy(restored)
    wrong.cache_aware_joint_spatial.target_layer = "different"
    with pytest.raises(ValueError, match="schema or topology"):
        load_spatial_cache_state(wrong, state)
    legacy = copy.deepcopy(baseline)
    legacy.cache_aware_joint_aux = TemporalCacheRouter(legacy.weight, capacity=2)
    load_temporal_cache_state(legacy, export_temporal_cache_state(router))
    assert torch.equal(legacy.cache_aware_joint_aux.weight, router.cache_aware_joint_aux.weight)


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


def _cecar_reuse_fixture(names=("layer",)):
    from mirai.core.models.lingbot_video.cecar import CecarRun

    cache = ExpertDeviceCache(1024)
    layouts = {name: ExpertCacheLayout(name, ("w1", "w2"), (0, 1, 2)) for name in names}
    owners = {name: SimpleNamespace(
        expert_cache_availability=lambda device, layout=layouts[name]:
            capture_cache_availability(cache, layout, device),
    ) for name in names}
    ffns = {name: SimpleNamespace(router=SimpleNamespace(
        score_func="softmax", e_score_correction_bias=torch.zeros(3), n_group=1,
    )) for name in names}
    layers = [(name, ffns[name], owners[name]) for name in names]
    return CecarRun(layers, _trained_artifact(), torch.device("cpu"), cache), layouts, ffns, owners


def _cecar_select(run, name, ffn, owner, logits):
    gates = logits.softmax(-1)
    native = logits.topk(2, dim=-1).indices
    return run.select(name, ffn, owner, logits, native, training=False,
                      native_gate_scores=gates, native_top_weights=gates.gather(-1, native),
                      valid_token_mask=None, route_scope_mask=None, norm_topk_prob=False, route_scale=1.0)


def _cecar_access(cache, layout, selected):
    for physical in selected.indices.unique().tolist():
        for key in layout.keys(physical, "cpu"):
            if cache.get(key) is None:
                cache.put(key, (torch.ones(1), torch.ones(1)))


def test_cecar_reuses_scores_per_layer_branch_and_run_with_fresh_oracle(monkeypatch):
    from mirai.core.models.lingbot_video import cecar

    names = ("layer_a", "layer_b")
    run, layouts, ffns, owners = _cecar_reuse_fixture(names)
    oracle = copy.deepcopy(run.scorer)
    calls = []
    run.scorer.register_forward_hook(lambda *_args: calls.append(1))
    supplied_scores = []
    select_impl = cecar.cecar_logit_selection
    priority_calls = []
    reprioritize_impl = run.cache.reprioritize_ready

    def capture_scores(*args, **kwargs):
        supplied_scores.append(kwargs["eviction_scores"].detach().clone())
        return select_impl(*args, **kwargs)

    def capture_priorities(priorities, *, generation):
        priority_calls.append(dict(priorities))
        reprioritize_impl(priorities, generation=generation)

    monkeypatch.setattr(cecar, "cecar_logit_selection", capture_scores)
    monkeypatch.setattr(run.cache, "reprioritize_ready", capture_priorities)
    for step in range(3):
        for branch in ("cond", "uncond"):
            run.begin_branch(step, branch)
            for name in names:
                logits = (torch.tensor([[2.1, 1.8, 0.1]]) if branch == "cond"
                          else torch.tensor([[0.1, 1.8, 2.1]]))
                if step == 2:
                    logits = logits.roll(1, dims=-1)
                gates = logits.softmax(-1)
                native = logits.topk(2, dim=-1).indices
                before = owners[name].expert_cache_availability("cpu")
                history = run.histories.get((name, branch))
                if history is None:
                    history = ReuseHistory(sequence=f"{name}/{branch}", generation=run.generation,
                                           physical_experts=3)
                with torch.no_grad():
                    expected_scores = oracle(history.features(), capacity=run.artifact.capacity,
                                             capacity_scale=run.artifact.capacity_scale)
                    expected = cecar_logit_selection(
                        logits, gates, native, gates.gather(-1, native), availability=before,
                        expected_generation=run.generation, eviction_scores=expected_scores,
                        margin_index=run.artifact.margin_index, strength=run.artifact.strength,
                        normalize=False, choice_transform=lambda adjusted: adjusted.softmax(dim=-1),
                    )
                count_before = len(calls)
                selected = _cecar_select(run, name, ffns[name], owners[name], logits)
                assert len(calls) - count_before == (1 if step == 0 else 0)
                torch.testing.assert_close(supplied_scores[-1], expected_scores, rtol=0, atol=0)
                assert torch.equal(selected.indices, expected.indices)
                assert torch.equal(selected.weights, expected.weights)

                _cecar_access(run.cache, layouts[name], selected)
                after = owners[name].expert_cache_availability("cpu")
                order_before = list(run.cache._entries)
                run.observed(name, owners[name])
                assert len(calls) - count_before == (2 if step == 0 else 1)
                with torch.no_grad():
                    fresh = oracle(run.histories[(name, branch)].features(), capacity=run.artifact.capacity,
                                   capacity_scale=run.artifact.capacity_scale).tolist()
                priorities = {key: fresh[physical] for physical in range(3)
                              for key in layouts[name].keys(physical, "cpu") if key in after.ready_keys}
                assert priority_calls[-1] == priorities
                ordered = iter(sorted((key for key in order_before if key in priorities),
                                      key=lambda key: -priorities[key]))
                assert list(run.cache._entries) == [next(ordered) if key in priorities else key
                                                    for key in order_before]
            run.end_branch()
        if step == 0:
            assert run.histories[("layer_a", "cond")].counts != run.histories[("layer_a", "uncond")].counts

    from mirai.core.models.lingbot_video.cecar import CecarRun

    next_run = CecarRun(run.layers, run.artifact, torch.device("cpu"), run.cache)
    next_calls = []
    next_run.scorer.register_forward_hook(lambda *_args: next_calls.append(1))
    next_run.begin_branch(0, "cond")
    _cecar_select(next_run, names[0], ffns[names[0]], owners[names[0]], torch.tensor([[2.1, 1.8, 0.1]]))
    assert len(next_calls) == 1
    assert next_run.histories[(names[0], "cond")].counts == [0, 0, 0]
    with torch.no_grad():
        initial = oracle(next_run.histories[(names[0], "cond")].features(), capacity=run.artifact.capacity,
                         capacity_scale=run.artifact.capacity_scale)
    torch.testing.assert_close(supplied_scores[-1], initial, rtol=0, atol=0)


def test_cecar_cached_scores_preserve_fresh_layout_and_generation_checks():
    run, layouts, ffns, owners = _cecar_reuse_fixture()
    logits = torch.tensor([[2.1, 1.8, 0.1]])
    run.begin_branch(0, "cond")
    selected = _cecar_select(run, "layer", ffns["layer"], owners["layer"], logits)
    _cecar_access(run.cache, layouts["layer"], selected)
    run.observed("layer", owners["layer"])
    run.end_branch()
    run.begin_branch(1, "cond")
    changed = ExpertCacheLayout("layer", ("w1", "w2"), (0, 1, 3))
    owner = SimpleNamespace(expert_cache_availability=lambda device:
                            capture_cache_availability(run.cache, changed, device))
    with pytest.raises(ValueError, match="layouts"):
        _cecar_select(run, "layer", ffns["layer"], owner, logits)
    run.cache.clear()
    with pytest.raises(ValueError, match="generation"):
        _cecar_select(run, "layer", ffns["layer"], owners["layer"], logits)


def test_cecar_score_consumers_cannot_change_later_predictions(monkeypatch):
    from mirai.core.models.lingbot_video import cecar

    run, layouts, ffns, owners = _cecar_reuse_fixture()
    select_impl = cecar.cecar_logit_selection
    supplied_scores = []

    def consume_scores(*args, **kwargs):
        scores = kwargs["eviction_scores"]
        supplied_scores.append(scores.detach().clone())
        result = select_impl(*args, **kwargs)
        scores.fill_(-1)
        return result

    monkeypatch.setattr(cecar, "cecar_logit_selection", consume_scores)
    logits = torch.tensor([[2.1, 1.8, 0.1]])
    for step in range(3):
        run.begin_branch(step, "cond")
        selected = _cecar_select(run, "layer", ffns["layer"], owners["layer"], logits)
        _cecar_access(run.cache, layouts["layer"], selected)
        run.observed("layer", owners["layer"])
        run.end_branch()
    assert all(bool((scores >= 0).all()) for scores in supplied_scores)


@pytest.mark.parametrize(("observed_dtype", "select_dtype"), [
    (None, torch.bfloat16), (torch.bfloat16, None), (torch.bfloat16, torch.float16),
])
def test_cecar_recomputes_scores_when_autocast_changes(monkeypatch, observed_dtype, select_dtype):
    from mirai.core.models.lingbot_video import cecar

    run, layouts, ffns, owners = _cecar_reuse_fixture()
    oracle = copy.deepcopy(run.scorer)
    calls = []
    run.scorer.register_forward_hook(lambda *_args: calls.append(1))
    supplied_scores = []
    select_impl = cecar.cecar_logit_selection

    def capture_scores(*args, **kwargs):
        supplied_scores.append(kwargs["eviction_scores"].detach().clone())
        return select_impl(*args, **kwargs)

    monkeypatch.setattr(cecar, "cecar_logit_selection", capture_scores)
    logits = torch.tensor([[2.1, 1.8, 0.1]])
    run.begin_branch(0, "cond")
    with torch.autocast("cpu", enabled=observed_dtype is not None, dtype=observed_dtype or torch.bfloat16):
        selected = _cecar_select(run, "layer", ffns["layer"], owners["layer"], logits)
        _cecar_access(run.cache, layouts["layer"], selected)
        run.observed("layer", owners["layer"])
    run.end_branch()
    run.begin_branch(1, "cond")
    with torch.autocast("cpu", enabled=select_dtype is not None, dtype=select_dtype or torch.bfloat16):
        with torch.no_grad():
            fresh = oracle(run.histories[("layer", "cond")].features(), capacity=run.artifact.capacity,
                           capacity_scale=run.artifact.capacity_scale)
        count_before = len(calls)
        _cecar_select(run, "layer", ffns["layer"], owners["layer"], logits)
    assert len(calls) == count_before + 1
    assert supplied_scores[-1].dtype == fresh.dtype
    torch.testing.assert_close(supplied_scores[-1], fresh, rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["score", "reprioritize"])
def test_cecar_does_not_publish_stale_scores_after_observation_failure(monkeypatch, failure):
    run, layouts, ffns, owners = _cecar_reuse_fixture()
    calls = []
    run.scorer.register_forward_hook(lambda *_args: calls.append(1))
    logits = torch.tensor([[2.1, 1.8, 0.1]])
    run.begin_branch(0, "cond")
    selected = _cecar_select(run, "layer", ffns["layer"], owners["layer"], logits)
    _cecar_access(run.cache, layouts["layer"], selected)
    run.observed("layer", owners["layer"])
    run.end_branch()
    run.begin_branch(1, "cond")
    _cecar_select(run, "layer", ffns["layer"], owners["layer"], logits)

    def fail(*_args, **_kwargs):
        raise RuntimeError("injected failure")

    with monkeypatch.context() as patch:
        if failure == "score":
            patch.setattr(run.scorer, "forward", fail)
        else:
            patch.setattr(run.cache, "reprioritize_ready", fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            run.observed("layer", owners["layer"])
    assert run.histories[("layer", "cond")].step == 2
    count_before = len(calls)
    _cecar_select(run, "layer", ffns["layer"], owners["layer"], logits)
    assert len(calls) == count_before + 1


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


def _trace_fixture(path, *, held_out=(1, 0, 1)):
    from mirai.core.models.lingbot_video.cecar import CecarTraceRun
    from mirai.core.moe.calibration.cecar import ReuseTraceWriter

    class Router(torch.nn.Module):
        def forward(self, indices):
            return indices, torch.ones_like(indices, dtype=torch.float32)

    class FFN(torch.nn.Module):
        def __init__(self, cache, layout):
            super().__init__()
            self.router, self.cache, self.layout = Router(), cache, layout

        def forward(self, indices):
            selected, scores = self.router(indices)
            for expert in selected.unique().tolist():
                for key in self.layout.keys(expert, "cpu"):
                    if self.cache.get(key) is None:
                        self.cache.put(key, (torch.ones(1), torch.ones(1)))
            return selected.float() * scores

    layout = ExpertCacheLayout("layer", ("w1", "w2"), (0, 1, 2))
    cache = ExpertDeviceCache(1024)
    owner = SimpleNamespace(expert_cache_availability=lambda device: capture_cache_availability(cache, layout, device),
                            has_logical_expert_aliases=lambda: False)
    ffn = FFN(cache, layout).eval()
    lineage = {"model_sha256": "a" * 64, "adapter_sha256": "b" * 64,
               "scope": {"steps": 3, "cfg_scale": 1.0,
                         "layers": [{"name": "layer", "mapping": [0, 1, 2]}]}}
    trajectories = [{"split": "train", "prompt_sha256": "c" * 64, "request_sha256": "e" * 64, "seed": 7},
                    {"split": "held_out", "prompt_sha256": "d" * 64, "request_sha256": "f" * 64, "seed": 8}]
    execution = {"format": "mirai.cecar.execution", "version": 1, "dispatch": "vectorized",
                 "preprocess": "host", "batched_dequant": True, "pair_dequant": False,
                 "batched_gather": False, "gemm_forward": "auto",
                 "layers": {"layer": {"access": "chunked_dequant", "chunk_size": 2}}}
    writer = ReuseTraceWriter(path, lineage=lineage, trajectories=trajectories,
                              transfer_accounting="cache_loads_only", execution=execution,
                              max_bytes=100000, max_visits=6)
    try:
        for trajectory, routes in enumerate(((0, 1, 0), held_out)):
            # Compare the same cold-start native execution with and without hooks.
            cache.clear()
            with torch.no_grad():
                baseline = [ffn(torch.tensor([[expert]])) for expert in routes]
            baseline_keys = tuple(cache._entries)
            cache.clear()
            run = CecarTraceRun([("layer", ffn, owner)], writer=writer, trajectory=trajectory,
                                device=torch.device("cpu"), cache=cache, steps=3, branches=("cond",))
            run.attach()
            try:
                with torch.no_grad():
                    for step, expert in enumerate(routes):
                        run.begin_branch(step, "cond")
                        torch.testing.assert_close(ffn(torch.tensor([[expert]])), baseline[step], rtol=0, atol=0)
                        run.end_branch()
                run.finish()
                assert tuple(cache._entries) == baseline_keys
            finally:
                run.close()
            assert not ffn._forward_hooks and not ffn.router._forward_hooks
        writer.finish(expected_visits=6)
    finally:
        writer.close()
    return lineage


def test_cecar_trace_causal_labels_censoring_split_seed_and_lineage(tmp_path):
    from mirai.core.models.lingbot_video.cecar import require_cecar_execution_signature
    from mirai.core.moe.calibration.cecar import fit_reuse_trace, inspect_reuse_trace, labeled_reuse_samples

    path = tmp_path / "trace.jsonl"
    lineage = _trace_fixture(path)
    info = inspect_reuse_trace(path)
    samples = list(labeled_reuse_samples(path, info))
    assert ("train", [0.0, 0.0], False, 2) in samples
    assert ("train", [0.0, 0.0], False, None) in samples
    assert any(split == "train" and hot and distance == 1 for split, _, hot, distance in samples)
    rng = torch.random.get_rng_state().clone()
    options = dict(seed=19, capacity=2, capacity_scale=4, margin_index=1, strength=0.1,
                   hidden_size=4, epochs=2, batch_size=3)
    artifact, stats = fit_reuse_trace(path, **options)
    assert torch.equal(torch.random.get_rng_state(), rng)
    again, _ = fit_reuse_trace(path, **options)
    assert artifact.weights == again.weights
    assert stats["train"]["censored"] > 0 and stats["held_out"]["censored"] > 0
    assert artifact.training["seed"] == 19
    policy = SimpleNamespace(moe_dispatch="vectorized", moe_dispatch_preprocess="host", moe_batched_dequant=True,
                             moe_pair_dequant=False, moe_batched_gather=False, moe_gemm_backend_forward="",
                             moe_gemm_backend="auto")
    pipeline = SimpleNamespace(_moe_optimization_policy=policy)
    owner = SimpleNamespace(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2)
    layers = [("layer", None, owner)]
    require_cecar_execution_signature(artifact, pipeline, layers)
    policy.moe_pair_dequant = True
    with pytest.raises(ValueError, match="execution settings"):
        require_cecar_execution_signature(artifact, pipeline, layers)
    owner.expert_dequant_chunk_size = 3
    policy.moe_pair_dequant = False
    with pytest.raises(ValueError, match="execution settings"):
        require_cecar_execution_signature(artifact, pipeline, layers)
    require_cecar_execution_signature(_trained_artifact(), pipeline, layers)
    damaged = copy.deepcopy(artifact.training)
    damaged["execution"]["version"] = 2
    with pytest.raises(ValueError, match="execution signature"):
        ReusePredictorArtifact(**{**artifact.__dict__, "training": damaged}).validate()
    artifact_path = tmp_path / "predictor.json"
    artifact.save(artifact_path)
    assert ReusePredictorArtifact.load(artifact_path, expected_lineage=lineage).weights == artifact.weights
    with pytest.raises(ValueError, match="lineage"):
        ReusePredictorArtifact.load(artifact_path, expected_lineage={**lineage, "adapter_sha256": "e" * 64})
    other = tmp_path / "other.jsonl"
    _trace_fixture(other, held_out=(0, 0, 0))
    other_artifact, _ = fit_reuse_trace(other, **options)
    assert artifact.weights == other_artifact.weights


def test_cecar_trace_rejects_incomplete_tampered_and_replaced_inputs(tmp_path):
    from mirai.core.moe.calibration.cecar import ReuseTraceWriter, inspect_reuse_trace, labeled_reuse_samples

    path = tmp_path / "trace.jsonl"
    _trace_fixture(path)
    info = inspect_reuse_trace(path)
    original = path.read_bytes()
    path.write_bytes(original.replace(b'"selected_logical":[0]', b'"selected_logical":[1]', 1))
    with pytest.raises(ValueError):
        inspect_reuse_trace(path)
    with pytest.raises(ValueError, match="changed"):
        list(labeled_reuse_samples(path, info))
    path.write_bytes(original.rsplit(b"\n", 2)[0] + b"\n")
    with pytest.raises(ValueError, match="footer"):
        inspect_reuse_trace(path)
    overlap = tmp_path / "overlap.jsonl"
    duplicate = [{"split": split, "prompt_sha256": "a" * 64, "request_sha256": "b" * 64, "seed": 1}
                 for split in ("train", "held_out")]
    writer = ReuseTraceWriter(overlap, lineage=info.lineage, trajectories=duplicate,
                              transfer_accounting="cache_loads_only", execution=info.execution,
                              max_bytes=100000, max_visits=6)
    writer.close()
    with pytest.raises(ValueError, match="disjoint"):
        inspect_reuse_trace(overlap)
    with pytest.raises(ValueError, match="size or visit bound"):
        ReuseTraceWriter(tmp_path / "too-large.jsonl", lineage=info.lineage, trajectories=duplicate,
                         transfer_accounting="cache_loads_only", execution=info.execution,
                         max_bytes=2**31, max_visits=6)


def test_cecar_trace_uses_physical_aliases_and_branch_local_histories():
    from mirai.core.models.lingbot_video.cecar import CecarTraceRun

    class Router(torch.nn.Module):
        def forward(self, indices, scores, *, valid_token_mask):
            return indices, scores

    class FFN(torch.nn.Module):
        def __init__(self, cache, layout):
            super().__init__()
            self.router, self.cache, self.layout = Router(), cache, layout

        def forward(self, indices, scores, valid):
            selected, weights = self.router(indices, scores, valid_token_mask=valid)
            active = (weights != 0) & valid.reshape(-1, 1)
            for logical in selected[active].unique().tolist():
                physical = self.layout.logical_to_physical[logical]
                for key in self.layout.keys(physical, "cpu"):
                    if self.cache.get(key) is None:
                        self.cache.put(key, (torch.ones(1), torch.ones(1)))
            return weights

    layout = ExpertCacheLayout("layer", ("w1", "w2"), (0, 0, 1))
    cache = ExpertDeviceCache(1024)
    owner = SimpleNamespace(expert_cache_availability=lambda device: capture_cache_availability(cache, layout, device),
                            has_logical_expert_aliases=lambda: True)
    ffn = FFN(cache, layout).eval()
    rows = []
    writer = SimpleNamespace(append=rows.append)
    run = CecarTraceRun([("layer", ffn, owner)], writer=writer, trajectory=0,
                        device=torch.device("cpu"), cache=cache, steps=2, branches=("cond", "uncond"))
    run.attach()
    try:
        with torch.no_grad():
            for step in range(2):
                for branch in ("cond", "uncond"):
                    run.begin_branch(step, branch)
                    indices = torch.tensor([[0, 2], [1, 2]])
                    scores = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
                    valid = torch.tensor([True, branch == "uncond"])
                    ffn(indices, scores, valid)
                    run.end_branch()
        run.finish()
    finally:
        run.close()
    assert rows[0]["selected_logical"] == [0, 1, 2]
    assert rows[0]["executed_physical"] == [0]
    assert rows[1]["executed_physical"] == [0, 1]
    assert rows[1]["features"] == [[0.0, 0.0], [0.0, 0.0]]
    assert rows[1]["hot"] == [True, False]
    assert rows[2]["features"][0] == [1.0, 1.0]
    assert rows[2]["features"][1] == [0.0, 0.0]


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
