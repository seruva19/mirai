"""Behavioral contracts for temporal expert-cache reference components."""

from __future__ import annotations

from dataclasses import replace
import json
import os

import pytest
import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy
from mirai.core.moe.runtime.expert_feature_cache import (
    ReferenceMaskedExpertExecutor,
    TemporalExpertFeatureCache,
)
from mirai.core.moe.runtime.temporal_expert_cache import (
    TemporalExpertLayer,
    TemporalExpertLineage,
    TemporalExpertRun,
    TemporalRouteHistory,
    TemporalWeightPrefetcher,
)
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner


def test_hot_stage_requires_explicit_profile_and_supported_config():
    memory = {
        "expert_device_cache_policy": "mira_hot_stage", "expert_device_cache_gib": 1,
        "frozen_weight_quantization": "int8", "expert_weight_access": "chunked_dequant",
        "expert_dequant_chunk_size": 2, "moe_kernel_backend": "torch",
    }
    assert TrainingConfig.from_dict({}).memory.expert_device_cache_policy == "lru"
    with pytest.raises(ConfigError, match="measured cost profile"):
        TrainingConfig.from_dict({"memory": memory})
    memory["expert_device_cache_cost_profile_path"] = "cost.json"
    cfg = TrainingConfig.from_dict({"memory": memory})
    assert MoEOptimizationPolicy.from_memory_config(cfg.memory).expert_device_cache_cost_profile_path == "cost.json"
    with pytest.raises(ConfigError, match="feature reuse"):
        TrainingConfig.from_dict({"memory": memory, "inference": {
            "temporal_expert_feature_cache": True, "temporal_expert_feature_cache_capacity_gib": 1,
        }})
    with pytest.raises(ConfigError, match="empty profile"):
        TrainingConfig.from_dict({"memory": {"expert_device_cache_cost_profile_path": "cost.json"}})


def test_hot_stage_profile_matches_complete_device_and_physical_layout(tmp_path):
    from mirai.core.moe.runtime.expert_tier_cache import ExpertTierCostProfile, ExpertTierTensorLayout

    pair = (torch.zeros(4, dtype=torch.int8), torch.zeros(1))
    layout = tuple(ExpertTierTensorLayout.from_tensor(tensor) for tensor in pair)
    key0, key1 = ("layer:w1", 0, "cuda:0"), ("layer:w1", 1, "cuda:0")
    rows = [{"namespace": key[0], "expert": key[1], "tensors": [item.mapping() for item in layout],
             "resident_seconds": 0.1, "transfer_seconds": transfer}
            for key, transfer in ((key0, 0.2), (key1, 0.1))]
    payload = {"schema": "mirai.expert_tier_cost.v1", "device_name": "GPU", "capability": [8, 0],
               "entries": rows}
    path = tmp_path / "cost.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    expected = {key0: layout, key1: layout}
    profile = ExpertTierCostProfile.load(path, device="cuda:0", device_name="GPU", capability=(8, 0), layout=expected)
    savings = profile.savings({key0: 1, key1: 3})
    assert savings[key1] > savings[key0]
    with pytest.raises(ValueError, match="device"):
        ExpertTierCostProfile.load(path, device="cuda:0", device_name="other", capability=(8, 0), layout=expected)
    rows[0]["tensors"][0]["stride"] = [2]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="physical layout"):
        ExpertTierCostProfile.load(path, device="cuda:0", device_name="GPU", capability=(8, 0), layout=expected)


def test_hot_stage_promotion_preserves_reservation_and_fenced_readers():
    cache = ExpertDeviceCache(32, admission_policy="mira_hot_stage")
    hot, staged = cache.key("layer:w", 0, "cpu"), cache.key("layer:w", 1, "cpu")
    pair = (torch.ones(2), torch.ones(2))
    cache.configure_mira_layout({hot: 16, staged: 16})
    cache.set_mira_savings({hot: 2.0, staged: 1.0})
    assert cache.put(hot, pair)
    # Model a completed prefetch without CUDA for the admission state contract.
    cache._entries[staged] = (pair, 16)
    cache._tier[staged] = "stage"
    cache._resident_bytes += 16
    assert cache.get(staged) is pair
    assert cache.snapshot()["stage_bytes"] == 16
    lease = cache.acquire(hot)
    assert lease is not None

    class Fence:
        ready = False

        def query(self):
            return self.ready

    fence = Fence()
    lease.release(fence)
    cache.set_mira_savings({hot: 1.0, staged: 3.0})
    assert cache.get(staged) is pair
    assert cache.snapshot()["resident_bytes"] == 32
    fence.ready = True
    assert cache.get(staged) is pair
    snapshot = cache.snapshot()
    assert snapshot["resident_bytes"] == snapshot["hot_bytes"] == 16
    assert snapshot["stage_bytes"] == 0
    assert not cache.contains(hot)


def test_hot_stage_clear_invalidates_pending_tickets_and_layout():
    cache = ExpertDeviceCache(32, admission_policy="mira_hot_stage")
    key = cache.key("layer:w", 0, "cpu")
    cache.configure_mira_layout({key: 16})
    ticket = cache.load_ticket(key)
    cache.clear()
    with pytest.raises(ValueError, match="physical layout"):
        cache.put(key, (torch.ones(2), torch.ones(2)))
    cache.configure_mira_layout({key: 16})
    assert not ticket.publish((torch.ones(2), torch.ones(2)))
    assert cache.put(key, (torch.ones(2), torch.ones(2)))


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_cuda_hot_stage_native_parity_and_generation_rebinding(tmp_path):
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
    from mirai.core.moe.runtime.expert_tier_cache import ExpertTierTensorLayout

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("temporal routed execution requires SM80+")
    torch.manual_seed(29)
    owner = CompressedGroupedExperts.from_empty(
        num_experts=2, group_sizes=4, quant_format="int8",
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
    )
    entries = []
    for projection, shape in (("w1", (2, 12, 8)), ("w3", (2, 12, 8)), ("w2", (2, 8, 12))):
        owner.load_dense_weight(projection, torch.randn(shape) * 0.1)
        for suffix in ("int8", "scale"):
            name = f"{projection}_{suffix}"
            setattr(owner, name, getattr(owner, name).pin_memory())
        for expert in range(2):
            pair = (getattr(owner, f"{projection}_int8")[expert], getattr(owner, f"{projection}_scale")[expert])
            entries.append({"namespace": f"layer:{projection}", "expert": expert,
                            "tensors": [ExpertTierTensorLayout.from_tensor(t).mapping() for t in pair],
                            "resident_seconds": 0.001, "transfer_seconds": 0.001})
    path = tmp_path / "cost.json"
    path.write_text(json.dumps({"schema": "mirai.expert_tier_cost.v1",
                                "device_name": torch.cuda.get_device_name(device),
                                "capability": list(torch.cuda.get_device_capability(device)),
                                "entries": entries}), encoding="utf-8")
    x = torch.randn(4, 8, device=device, dtype=torch.bfloat16)
    routes = torch.tensor([[0, 1], [1, 0], [1, 0], [0, 1]], device=device)
    scores = torch.full((4, 2), 0.5, device=device)
    with torch.inference_mode():
        expected = owner.run_direct_routed(x, scores, routes)
    cache = ExpertDeviceCache(4096, admission_policy="mira_hot_stage")
    owner.bind_expert_device_cache(cache, namespace="layer")
    planner = DeviceResidencyPlanner(1 << 20)
    for _ in range(2):
        run = TemporalExpertRun(
            (TemporalExpertLayer("layer", owner),), model="m", device=device,
            planner=planner, feature_threshold=None, feature_span=0,
            feature_capacity_bytes=0, prefetch_cache=cache, tier_profile_path=str(path),
        )
        owner._temporal_expert_run = run
        try:
            with torch.inference_mode():
                for step in (0, 1):
                    run.begin_branch(step, "cond")
                    actual = owner.run_direct_routed(x, scores, routes)
                    run.end_branch()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                assert cache.snapshot()["resident_bytes"] <= 4096
                assert planner.snapshot()["reservations"]["expert_device_cache"] == 4096
        finally:
            del owner._temporal_expert_run
            run.close()


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_cuda_hot_stage_cross_stream_transfer_and_promotion():
    device = torch.device("cuda", torch.cuda.current_device())
    cache = ExpertDeviceCache(128, admission_policy="mira_hot_stage")
    staged, demand = cache.key("layer:w", 0, device), cache.key("layer:w", 1, device)
    host = (torch.arange(8, dtype=torch.int8).pin_memory(), torch.ones(2).pin_memory())
    cache.configure_mira_layout({staged: 16, demand: 16})
    cache.set_mira_savings({staged: 2.0, demand: 1.0})
    producer = torch.cuda.Stream(device=device)
    assert cache.prefetch(staged, lambda: host, device=device, stream=producer)
    before = cache.snapshot()
    value = cache.get(staged)
    assert value is not None
    assert cache.snapshot()["resident_bytes"] == before["resident_bytes"] == 16
    assert cache.snapshot()["stage_bytes"] == 0
    with torch.cuda.stream(producer):
        source = tuple(tensor.to(device, non_blocking=True) for tensor in host)
        assert cache.put(demand, source)
    cloned = cache.get(demand)
    assert cloned is not None
    torch.cuda.synchronize(device)
    for pair in (value, cloned):
        torch.testing.assert_close(pair[0].cpu(), host[0])
        torch.testing.assert_close(pair[1].cpu(), host[1])
    cache.clear()


def lineage(**changes):
    return replace(TemporalExpertLineage("clip", "model", "layer", "cond", "cpu", "v1", "slots"), **changes)


@pytest.mark.parametrize("depth", [0, -1, 3, True, "2", 2.0])
def test_invalid_temporal_lookahead(depth):
    with pytest.raises(ValueError, match="lookahead_layers"):
        TemporalRouteHistory(max_layers=2, max_experts=3, lookahead_layers=depth)
    with pytest.raises(ConfigError, match="lookahead_layers"):
        TrainingConfig.from_dict({"inference": {"temporal_expert_lookahead_layers": depth}})


def test_temporal_lookahead_config_and_history():
    option = {"temporal_expert_lookahead_layers": 2}
    assert TrainingConfig.from_dict({}).inference.temporal_expert_lookahead_layers == 1
    with pytest.raises(ConfigError, match="oled_temporal"):
        TrainingConfig.from_dict({"inference": option})
    memory = {
        "expert_device_cache_policy": "oled_temporal", "expert_device_cache_gib": 1,
        "frozen_weight_quantization": "int8", "expert_weight_access": "chunked_dequant",
        "expert_dequant_chunk_size": 2, "moe_kernel_backend": "torch",
    }
    cfg = TrainingConfig.from_dict({"memory": memory, "inference": option})
    assert cfg.inference.temporal_expert_lookahead_layers == 2
    with pytest.raises(ConfigError, match="sequential"):
        TrainingConfig.from_dict({"memory": memory, "inference": {**option, "cfg_mode": "batched"}})
    order = ("z", "b", "a")
    for kwargs in ({}, {"lookahead_layers": 1}, {"lookahead_layers": 2}):
        history = TemporalRouteHistory(max_layers=3, max_experts=2, **kwargs)
        history.begin_clip("clip")
        for name in reversed(order):
            history.observe(lineage(layer=name), 0, (1, 5))
        if history.lookahead_layers == 1:
            assert history.predict(step=1, branch="cond") == {
                lineage(layer=name): ((1, 5), (0, 1)) for name in order
            }
    for i, current in enumerate(order):
        args = dict(current_layer=current, layer_order=order)
        assert [x.layer for x in history.predict(step=1, branch="cond", **args)] == list(order[i + 1:])
        assert not history.predict(step=2, branch="cond", **args)
        assert not history.predict(step=1, branch="uncond", **args)
    for invalid in (None, (), ("z", "z"), ("a", "b")):
        with pytest.raises(ValueError, match="layer order"):
            history.predict(step=1, branch="cond", current_layer="z", layer_order=invalid)


def _cpu_prefetch(cache, depth, limit):
    scheduler = TemporalWeightPrefetcher(
        cache, DeviceResidencyPlanner(cache.snapshot()["capacity_bytes"]),
        lookahead_layers=depth, max_prefetch=limit,
    )
    scheduler.begin_clip("clip")
    calls = []
    prefetch = cache.prefetch

    def enqueue(key, source, *, device, stream):
        if cache.contains(key):
            return False
        calls.append(key)
        pair = source()
        return prefetch(key, lambda: pair, device=device, stream=stream, transfer=lambda: pair)

    cache.prefetch = enqueue
    return scheduler, calls


def test_temporal_window_priority_promotion_and_stale_release():
    cache = ExpertDeviceCache(24, admission_policy="oled_temporal")
    scheduler, calls = _cpu_prefetch(cache, 2, 2)
    pair = (torch.ones(1), torch.ones(1))
    current, near, far = (lineage(layer=name) for name in ("current", "near", "far"))

    def key(layer, expert, projection):
        return cache.key(layer.layer, expert, "cpu")

    args = dict(projections=("w",), key_for=key, source=lambda *_: pair, stream=None)
    assert cache.put(key(current, 0, "w"), pair)
    predictions = {near: ((0, 1),), far: ((1, 1000), (0, 900))}
    assert scheduler.schedule(predictions, protected_projections=("current",), **args) == 2
    assert calls == [key(near, 0, "w"), key(far, 1, "w")]
    assert scheduler.schedule({far: ((1, 1),)}, protected_projections=("near",), **args) == 0
    assert len(calls) == 2
    assert cache.get(key(near, 0, "w")) is not None
    from unittest.mock import Mock

    fence = Mock()
    cache._pending[key(far, 1, "w")] = (fence, pair)
    scheduler.end_branch()
    fence.synchronize.assert_called_once_with()
    assert cache.snapshot()["temporal_pending_transfers"] == 0
    assert not cache.contains(key(far, 1, "w"))
    assert cache.contains(key(near, 0, "w"))
    assert cache.snapshot()["resident_bytes"] == 16

    cache = ExpertDeviceCache(16, admission_policy="oled_temporal")
    scheduler, calls = _cpu_prefetch(cache, 2, 2)
    assert cache.put(key(current, 0, "w"), pair)
    assert scheduler.schedule(predictions, protected_projections=("current",), **args) == 1
    assert cache.contains(key(current, 0, "w")) and cache.contains(key(near, 0, "w"))
    assert not cache.contains(key(far, 1, "w"))
    scheduler.schedule({}, protected_projections=("current",), **args)
    assert cache.snapshot()["resident_bytes"] == 8


@pytest.mark.parametrize("unused", ["ready", "leased", "fenced", "pending"])
@pytest.mark.parametrize("demand", ["get", "lease"])
def test_current_layer_only_retains_demanded_predictions(unused, demand):
    from unittest.mock import Mock

    cache = ExpertDeviceCache(16, admission_policy="oled_temporal")
    scheduler, _ = _cpu_prefetch(cache, 2, 2)
    pair = (torch.ones(1), torch.ones(1))
    args = dict(projections=("w",), key_for=lambda layer, e, p: cache.key(p, e, "cpu"),
                source=lambda *_: pair, stream=None)
    demanded, untouched = (cache.key("w", e, "cpu") for e in range(2))
    assert scheduler.schedule({lineage(): ((0, 2), (1, 1))}, **args) == 2
    fence = Mock()
    fence.query.return_value = False
    if unused == "pending":
        cache._pending[untouched] = (fence, pair)
    scheduler.schedule({}, protected_projections=("w",), **args)
    assert cache.contains(untouched)
    if demand == "get":
        assert cache.get(demanded) is not None
    else:
        reader = cache.acquire(demanded)
        assert reader is not None and reader.value == pair
        reader.release()
    cache.discard_temporal_prefetch({demanded})
    assert cache.contains(demanded)
    if unused in ("leased", "fenced"):
        lease = cache.acquire(untouched)
        assert lease is not None
    scheduler.end_branch()
    if unused in ("leased", "fenced"):
        assert cache.contains(untouched)
        lease.release(fence if unused == "fenced" else None)
        if unused == "fenced":
            assert cache.contains(untouched)
            fence.query.return_value = True
    if unused == "pending":
        fence.synchronize.assert_called_once_with()
    assert cache.snapshot()["temporal_pending_transfers"] == 0
    assert not cache.contains(untouched)
    assert cache.contains(demanded)


def test_temporal_transfer_budget_counts_only_new_rows():
    cache = ExpertDeviceCache(32, admission_policy="oled_temporal")
    scheduler, calls = _cpu_prefetch(cache, 2, 1)
    pair = (torch.ones(1), torch.ones(1))
    args = dict(projections=("w",), key_for=lambda layer, e, p: cache.key(p, e, "cpu"),
                source=lambda *_: pair, stream=None)
    resident, predicted, skipped = (cache.key("w", e, "cpu") for e in range(3))
    assert cache.put(resident, pair)
    assert scheduler.schedule({lineage(): ((0, 3), (1, 2), (2, 1))}, **args) == 1
    assert calls == [predicted] and not cache.contains(skipped)
    scheduler.schedule({}, protected_projections=("w",), **args)
    assert cache.contains(predicted)
    scheduler.schedule({}, protected_projections=("next",), **args)
    assert cache.contains(resident) and not cache.contains(predicted)


@pytest.mark.parametrize("score,margin,admitted", [(1000, 4, True), (1, 1, False)])
@pytest.mark.parametrize("projections", [("w",), ("w", "up", "down")])
def test_temporal_hysteresis_uses_token_counts(score, margin, admitted, projections):
    cache = ExpertDeviceCache(8, admission_policy="oled_temporal", hysteresis_margin=margin)
    scheduler, _ = _cpu_prefetch(cache, 2, 6)
    pair = (torch.ones(1), torch.ones(1))
    resident = cache.key("old", 0, "cpu")
    assert cache.put(resident, pair)
    scheduler.schedule(
        {lineage(): ((0, score),)}, projections=projections,
        key_for=lambda layer, e, p: cache.key(p, e, "cpu"), source=lambda *_: pair, stream=None,
    )
    assert cache.contains(cache.key("w", 0, "cpu")) is admitted
    assert cache.contains(resident) is not admitted


@pytest.mark.parametrize("margin,near_score,admitted", [(0, 1, True), (1, 11, False), (1, 12, True)])
def test_near_priority_and_cross_layer_threshold(margin, near_score, admitted):
    cache = ExpertDeviceCache(8, admission_policy="oled_temporal", hysteresis_margin=margin)
    near, far = (cache.key(name, 0, "cpu") for name in ("near", "far"))
    pair = (torch.ones(1), torch.ones(1))
    assert cache.put(far, pair)
    cache.set_temporal_demand({near: near_score, far: 10}, distances={near: 1, far: 2})
    assert cache.put(near, pair) is admitted
    if admitted:
        cache.set_temporal_demand({near: 1, far: 1000}, distances={near: 1, far: 2})
        assert not cache.put(far, pair)
        assert cache.contains(near)


def test_temporal_budget_loan_protects_current_layer_atomically():
    cache = ExpertDeviceCache(16, admission_policy="oled_temporal")
    scheduler, _ = _cpu_prefetch(cache, 2, 2)
    planner = DeviceResidencyPlanner(16)
    planner.replace("expert_device_cache", 16)
    current, far = (cache.key(name, 0, "cpu") for name in ("current", "far"))
    pair = (torch.ones(1), torch.ones(1))
    assert cache.put(current, pair)
    assert scheduler.schedule(
        {lineage(layer="near"): (), lineage(layer="far"): ((0, 1000),)}, projections=("w",),
        key_for=lambda layer, e, p: cache.key(layer.layer, e, "cpu"), source=lambda *_: pair,
        stream=None, protected_projections=("current",),
    ) == 1
    before = cache.snapshot(), planner.snapshot()
    with pytest.raises(MemoryError):
        with cache.lend_vram_budget("attention", 9, planner=planner):
            pytest.fail("Loan displaced the current layer")
    assert before == (cache.snapshot(), planner.snapshot())
    assert cache.contains(current) and cache.contains(far)
    with cache.lend_vram_budget("attention", 8, planner=planner):
        assert cache.contains(current) and not cache.contains(far)


@pytest.mark.parametrize("promotion", ["never", "before", "after"])
@pytest.mark.parametrize("fenced", [False, True])
def test_leased_temporal_cancellation_survives_branch_end(promotion, fenced):
    from unittest.mock import Mock

    cache = ExpertDeviceCache(8, admission_policy="oled_temporal")
    scheduler, _ = _cpu_prefetch(cache, 2, 1)
    key = cache.key("w", 0, "cpu")
    pair = (torch.ones(1), torch.ones(1))
    assert scheduler.schedule({lineage(): ((0, 1),)}, projections=("w",), key_for=lambda *_: key,
                              source=lambda *_: pair, stream=None) == 1
    lease = cache.acquire(key)
    if promotion == "before":
        assert cache.get(key) is not None
    scheduler.end_branch()
    assert cache.contains(key)
    if promotion == "after":
        assert cache.get(key) is not None
    if fenced:
        event = Mock()
        event.query.return_value = False
        lease.release(event)
        assert cache.contains(key)
        event.query.return_value = True
    else:
        lease.release()
    assert cache.contains(key) is (promotion != "never")


def _packed_predictions(cache, mapping, projections):
    from types import SimpleNamespace

    scheduler = TemporalWeightPrefetcher(
        cache, DeviceResidencyPlanner(cache.snapshot()["capacity_bytes"]), lookahead_layers=2,
        max_prefetch=TemporalExpertRun.PREFETCH_LIMIT,
    )
    scheduler.begin_clip("clip")
    for layer in ("near", "far"):
        names = {f"{p}_{s}": f"{layer}.{p}_{s}" for p in projections for s in ("int8", "scale")}
        scheduler.bind_packed_layer(layer, SimpleNamespace(_packed_source=mapping, _packed_tensor_names=names))

    def source(layer, expert, projection):
        return tuple(mapping[f"{layer.layer}.{projection}_{suffix}"][expert] for suffix in ("int8", "scale"))

    return scheduler, dict(projections=projections, stream=None, source=source,
                           key_for=lambda layer, e, p: cache.key(f"{layer.layer}:{p}", e, "cpu"))


def test_rejected_far_prediction_preserves_full_demand_ring():
    from mirai.core.models.compressed_weights.packed.packed_preload_ring import PrefetchedPreloadedPackedTensorMapping

    tensors = {"current": torch.arange(12).view(12, 1), "far.w_int8": torch.ones(1, 4, dtype=torch.int8),
               "far.w_scale": torch.ones(1, 1)}
    cache = ExpertDeviceCache(8, admission_policy="oled_temporal")
    with PrefetchedPreloadedPackedTensorMapping(tensors, prefetch_depth=3, pin_budget_bytes=None) as mapping:
        scheduler, args = _packed_predictions(cache, mapping, ("w",))
        for expert in range(12):
            assert mapping.prefetch_slices_to_device("current", [expert], device="cpu")
        queued = scheduler.schedule({lineage(layer="near"): (), lineage(layer="far"): ((0, 1),)}, **args)
        stats = mapping.snapshot()
        assert stats["prefetch_rejected"] > 0
        assert stats["prefetch_evicted"] == 0
        assert stats["prefetch_queued"] == 12 and stats["prefetch_active"] == 3
        assert queued == 0 and not cache.contains(cache.key("far:w", 0, "cpu"))
        assert torch.equal(mapping.get_slices_to_device("current", [0], device="cpu"), tensors["current"][:1])
        assert mapping.snapshot()["prefetch_consumed"] == 1
        scheduler.end_branch()


@pytest.mark.parametrize("loss", ["cancel_refill", "displace", "cancel", "replace", "invalidate"])
def test_lost_packed_prediction_preserves_demand_and_cache(loss, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from unittest.mock import Mock

    from mirai.core.models.compressed_weights.packed.packed_preload_ring import PrefetchedPreloadedPackedTensorMapping

    tensors = {"current": torch.arange(12).view(12, 1), "far.w_int8": torch.ones(1, 4, dtype=torch.int8),
               "far.w_scale": torch.ones(1, 1)}
    cache = ExpertDeviceCache(8, admission_policy="oled_temporal")
    with PrefetchedPreloadedPackedTensorMapping(tensors, prefetch_depth=3, pin_budget_bytes=None) as mapping:
        scheduler, args = _packed_predictions(cache, mapping, ("w",))
        accepted, resume = threading.Event(), threading.Event()
        submit = mapping.prefetch_slices_to_device

        def pause_after_acceptance(*args, **kwargs):
            result = submit(*args, **kwargs)
            if not accepted.is_set():
                assert result
                accepted.set()
                assert resume.wait(5)
            return result

        monkeypatch.setattr(mapping, "prefetch_slices_to_device", pause_after_acceptance)
        predictions = {lineage(layer="near"): (), lineage(layer="far"): ((0, 1),)}
        with ThreadPoolExecutor(max_workers=1) as pool:
            scheduled = pool.submit(scheduler.schedule, predictions, **args)
            try:
                assert accepted.wait(5)
                if loss == "invalidate":
                    mapping._prefetch.invalidate()
                elif loss != "displace":
                    mapping.cancel_lookahead()
                if loss in ("cancel_refill", "displace"):
                    for expert in range(11):
                        assert submit("current", [expert], device="cpu")
                    if loss == "displace":
                        mapping.get_slices_to_device("current", [11], device="cpu")
                    assert submit("current", [11], device="cpu")
                elif loss == "replace":
                    assert submit("far.w_int8", [0], device="cpu", lookahead_distance=2)
                before = mapping.snapshot()
                assert before["prefetch_evicted"] == 1
                load = Mock(wraps=mapping._get_slices_to_device_now)
                monkeypatch.setattr(mapping, "_get_slices_to_device_now", load)
            finally:
                resume.set()
            assert scheduled.result(timeout=5) == 0
        after = mapping.snapshot()
        assert after["prefetch_evicted"] == before["prefetch_evicted"]
        assert after["prefetch_queued"] == before["prefetch_queued"]
        assert not cache.contains(cache.key("far:w", 0, "cpu"))
        load.assert_not_called()
        if loss in ("cancel_refill", "displace"):
            assert after["prefetch_queued"] == 12
            assert torch.equal(mapping.get_slices_to_device("current", [0], device="cpu"), tensors["current"][:1])
            assert mapping.snapshot()["prefetch_consumed"] == 1
        elif loss == "replace":
            assert after["prefetch_far_outstanding"] == 1
        scheduler.end_branch()


@pytest.mark.parametrize("near_count", [21, 22])
@pytest.mark.parametrize("metadata_limit", [4096, 8])
def test_temporal_resident_score_survives_transfer_limit(near_count, metadata_limit):
    from mirai.core.models.compressed_weights.packed.packed_preload_ring import PrefetchedPreloadedPackedTensorMapping

    projections = ("w1", "w3", "w2")
    cache = ExpertDeviceCache(8, admission_policy="oled_temporal", hysteresis_margin=1,
                              frequency_capacity=metadata_limit)
    tensors = {}
    for layer in ("near", "far"):
        for projection in projections:
            tensors[f"{layer}.{projection}_int8"] = torch.ones(22, 4, dtype=torch.int8)
            tensors[f"{layer}.{projection}_scale"] = torch.ones(22, 1)
    with PrefetchedPreloadedPackedTensorMapping(tensors, prefetch_depth=3, pin_budget_bytes=None) as mapping:
        scheduler, args = _packed_predictions(cache, mapping, projections)
        near, far = lineage(layer="near"), lineage(layer="far")
        resident = cache.key("far:w1", 0, "cpu")
        assert cache.put(resident, args["source"](far, 0, "w1"))
        predictions = {near: tuple((e, 2) for e in range(near_count)), far: ((0, 1000),)}
        assert scheduler.schedule(predictions, **args) == 0
        assert cache.contains(resident) and not cache.contains(cache.key("near:w1", 0, "cpu"))
        assert cache.snapshot()["hysteresis_rejections"] == 1
        assert cache._temporal_demand[resident] == 1000 and cache._distances[resident] == 2
        assert len(cache._temporal_demand) == min(metadata_limit, (near_count + 1) * 3)
        assert mapping.snapshot()["prefetch_submitted"] == 0
        scheduler.end_branch()


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("active", [[1, 0], [1]])
def test_materialized_int8_chunk_consumes_resident_rows(paired, active):
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
    from mirai.core.moe.runtime.specs import active_moe_optimization_policy

    owner = CompressedGroupedExperts.from_empty(num_experts=2, expert_weight_access="chunked_dequant",
                                               expert_dequant_chunk_size=2)
    cache = ExpertDeviceCache(1024, admission_policy="oled_temporal")
    for i, key in enumerate(owner.expert_mlp_spec.tensor_names):
        weights = torch.arange(-4, 4, dtype=torch.int8).reshape(2, 2, 2) + i
        scales = torch.arange(1, 5).reshape(2, 2, 1).float() / 8
        owner.load_quantized_weight(key, weight_int8=weights, weight_scale=scales, group_size=0)
        for expert in range(2):
            assert cache.put(cache.key(f"layer:{key}", expert, "cpu"), (weights[expert], scales[expert]))
    x = torch.tensor([[[1., 2.]], [[3., -1.]]])[:len(active)]
    ids = torch.tensor(active)
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_pair_dequant=paired)), torch.inference_mode():
        expected = owner._run_expert_chunk(x, active, ids, device=x.device)
        owner.bind_expert_device_cache(cache, namespace="layer")
        assert cache.snapshot()["entries"] == 6
        actual = owner._run_expert_chunk(x, active, ids, device=x.device)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert cache.snapshot()["hits"] == 3 * len(active)
        assert cache.snapshot()["transfer_unique_rows"] == 0
        cache.clear()
        torch.testing.assert_close(owner._run_expert_chunk(x, active, ids, device=x.device), expected, rtol=0, atol=0)
        assert cache.snapshot()["transfer_unique_rows"] == 3 * len(active)


def test_temporal_packed_rows_have_one_transfer_owner():
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
    from mirai.core.models.compressed_weights.packed.packed_preload_ring import PrefetchedPreloadedPackedTensorMapping
    from mirai.core.models.compressed_weights.packed.packed_residency import PreloadedPackedTensorMapping

    cache = ExpertDeviceCache(1024, admission_policy="oled_temporal")
    scheduler = TemporalWeightPrefetcher(cache, DeviceResidencyPlanner(1024), lookahead_layers=2, max_prefetch=6)
    scheduler.begin_clip("clip")
    owner = CompressedGroupedExperts.from_empty(num_experts=2, expert_weight_access="chunked_dequant",
                                               expert_dequant_chunk_size=2)
    projections = owner.expert_mlp_spec.tensor_names
    tensors = {}
    for key in projections:
        tensors[f"{key}_int8"] = torch.ones(2, 2, 2, dtype=torch.int8)
        tensors[f"{key}_scale"] = torch.ones(2, 2, 1)
    base = PreloadedPackedTensorMapping({}, tensors)
    with PrefetchedPreloadedPackedTensorMapping(base, prefetch_depth=6, pin_budget_bytes=None) as mapping:
        owner.bind_packed_source(source=mapping, tensor_names={k: k for k in tensors},
                                 group_sizes=dict.fromkeys(projections, 0), shapes=dict.fromkeys(projections, (2, 2, 2)))
        owner.bind_expert_device_cache(cache, namespace="layer")
        scheduler.bind_packed_layer("layer", owner)
        args = dict(projections=projections, stream=None,
                    key_for=lambda layer, e, p: cache.key(f"layer:{p}", e, "cpu"),
                    source=lambda layer, e, p: (tensors[f"{p}_int8"][e], tensors[f"{p}_scale"][e]))
        assert scheduler.schedule({lineage(layer="near"): (), lineage(): ((0, 2), (1, 1))}, **args) == 6
        before = mapping.snapshot()
        assert before["prefetch_far_submitted"] == before["prefetch_consumed"] == 12
        assert scheduler.schedule({lineage(): ((0, 2), (1, 1))}, **args) == 0
        scheduler.schedule({}, protected_projections=tuple(f"layer:{p}" for p in projections), **args)
        x = torch.ones(2, 1, 2)
        out = owner._run_expert_chunk(x, [0, 1], torch.arange(2), device=x.device)
        torch.testing.assert_close(out, 4 * torch.nn.functional.silu(2 * x))
        assert cache.snapshot()["hits"] == 6
        assert mapping.snapshot()["prefetch_submitted"] == before["prefetch_submitted"]
        # Model a single missing row alongside an in-flight hit in the same projection.
        cache._evict([cache.key("layer:w1", 1, "cpu")])
        from unittest.mock import Mock

        pending = Mock()
        pending.query.return_value = False
        cache._pending[cache.key("layer:w1", 0, "cpu")] = (pending, (tensors["w1_int8"], tensors["w1_scale"]))
        torch.testing.assert_close(owner._run_expert_chunk(x, [0, 1], torch.arange(2), device=x.device), out)
        assert cache.snapshot()["hits"] == 11
        assert cache.snapshot()["transfer_unique_rows"] == 1
        assert mapping.snapshot()["prefetch_submitted"] == mapping.snapshot()["prefetch_consumed"] == 14
        for distance in (1, 2):
            assert mapping.prefetch_slices_to_device("w1_int8", [distance - 1], device="cpu",
                                                     lookahead_distance=distance)
        assert mapping.snapshot()["prefetch_active"] == 2
        scheduler.end_branch()
        after = mapping.snapshot()
        assert after["prefetch_queued"] == after["prefetch_active"] == 0
        cache.clear()
        pending.synchronize.assert_called_once_with()


def test_temporal_36_layer_trace():
    # Model NVFP4 payloads with one scale byte per sixteen four-bit weights.
    gib = 1 << 30
    blocks = round(1.858 * gib / (2 * 9))
    payload = torch.empty(1, dtype=torch.uint8)
    pair = (payload.expand(blocks * 8), payload.expand(blocks))
    row_bytes = sum(t.numel() * t.element_size() for t in pair)
    assert 4 * row_bytes / gib == pytest.approx(3.716, abs=0.001)
    assert 8 * gib - 4 * row_bytes >= 3.5 * gib
    order = tuple(f"layer{i}" for i in range(36))

    def replay(depth):
        history = TemporalRouteHistory(max_layers=36, max_experts=3, lookahead_layers=depth)
        history.begin_clip("clip")
        cache = ExpertDeviceCache(8 * gib, admission_policy="oled_temporal")
        scheduler, calls = _cpu_prefetch(cache, depth, 4)
        hits = 0

        def schedule(current):
            window = history.predict(step=step, branch="cond", current_layer=current, layer_order=order)
            calls.clear()
            queued = scheduler.schedule(
                window, projections=("w",), key_for=lambda layer, e, _: cache.key(layer.layer, e, "cpu"),
                source=lambda *_: pair, stream=None, protected_projections=(current,) if current else (),
            )
            assert queued <= 4 and queued * row_bytes <= 8 * gib
            if depth == 2:
                assert len(window) <= 2
                assert [k[0] for k in calls] == sorted((k[0] for k in calls), key=order.index)
                protected = {key for key in cache._speculative if key[0] == current}
                future = cache._speculative - protected
                assert len(protected) <= 2
                assert {key[0] for key in future} <= {layer.layer for layer in window}
                assert len(future) * row_bytes <= 4 * row_bytes
            assert cache.snapshot()["peak_bytes"] <= 8 * gib

        for step in range(4):
            previous_hits = hits
            schedule(None)
            for i, name in enumerate(order):
                keys = [cache.key(name, e, "cpu") for e in range(3)]
                if depth == 2:
                    resident = [k for k in keys if cache.contains(k)]
                    schedule(name)
                    assert all(cache.contains(k) for k in resident)
                counts = (i + 1, 0, i + 1) if i % 6 == 0 and step % 2 else (i + 1, i + 1, 0)
                for key, count in zip(keys, counts):
                    if count:
                        hits += cache.get(key) is not None
                history.observe(lineage(layer=name), step, counts)
            scheduler.end_branch()
            assert not cache._speculative
            if depth == 1:
                # Four transfers per call fill eight resident slots over two predictions.
                assert hits - previous_hits == (0, 4, 8, 8)[step]
        return hits

    hits = {depth: replay(depth) for depth in (1, 2)}
    requests = 4 * len(order) * 2
    print(f"Temporal trace hits {hits} / {requests}, window {4 * row_bytes / gib:.3f} GiB")
    assert hits == {1: 20, 2: 198}


def test_previous_step_demand_is_bounded_and_branch_separated():
    history = TemporalRouteHistory(max_layers=2, max_experts=3)
    history.begin_clip("clip")
    cond, uncond = lineage(), lineage(branch="uncond")
    history.observe(cond, 0, (1, 2, 0))
    history.observe(uncond, 0, (0, 0, 4))
    history.observe(cond, 1, (1, 0, 3))
    assert history.predict(step=2, branch="cond")[cond] == ((2, 3), (0, 2))
    assert history.predict(step=2, branch="uncond") == {}
    with pytest.raises(ValueError, match="host tuple"):
        history.observe(cond, 2, torch.tensor([1, 2, 3]))
    with pytest.raises(ValueError, match="advance"):
        history.observe(cond, 1, (1, 0, 0))
    history.begin_clip("next")
    assert history.predict(step=2, branch="cond") == {}
    with pytest.raises(ValueError, match="clip"):
        history.observe(cond, 2, (1,))


def test_cosine_reuse_skips_only_matching_expert_rows_and_resets():
    planner = DeviceResidencyPlanner(4096)
    cache = TemporalExpertFeatureCache(threshold=0.95, max_reuse_span=1, max_entries=3,
                                      max_bytes=1024, planner=planner)
    cache.reset("clip")
    calls = []

    def expert(expert_id, rows):
        calls.append((expert_id, rows.shape[0]))
        return rows * (expert_id + 1)

    executor = ReferenceMaskedExpertExecutor(expert, output_width=2)
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    with torch.no_grad():
        first = cache.execute(lineage(), step=0, inputs=x, expert_ids=torch.tensor([0, 1]), executor=executor)
        second = cache.execute(lineage(), step=1, inputs=x, expert_ids=torch.tensor([0, 0]), executor=executor)
        third = cache.execute(lineage(), step=2, inputs=x, expert_ids=torch.tensor([0, 0]), executor=executor)
        other = cache.execute(lineage(branch="uncond"), step=0, inputs=x,
                              expert_ids=torch.tensor([0, 0]), executor=executor)
    torch.testing.assert_close(first, torch.tensor([[1.0, 0.0], [0.0, 2.0]]))
    torch.testing.assert_close(second, x)
    torch.testing.assert_close(third, x)
    torch.testing.assert_close(other, x)
    assert calls == [(0, 1), (1, 1), (0, 1), (0, 1), (0, 2)]
    assert planner.snapshot()["reserved_bytes"] > 0
    cache.reset("next")
    assert planner.snapshot()["reserved_bytes"] == 0
    with torch.no_grad(), pytest.raises(ValueError, match="lineage"):
        cache.execute(lineage(), step=0, inputs=x, expert_ids=torch.tensor([0, 1]), executor=executor)


def test_cosine_uses_last_computed_anchor_and_invalidates_weight_lineage():
    cache = TemporalExpertFeatureCache(threshold=0.9, max_reuse_span=10, max_entries=2,
                                      max_bytes=1024, planner=DeviceResidencyPlanner(1024))
    cache.reset("clip")
    calls = []
    executor = ReferenceMaskedExpertExecutor(lambda expert, x: calls.append(expert) or x, 2)
    with torch.no_grad():
        cache.execute(lineage(), step=0, inputs=torch.tensor([[1.0, 0.0]]),
                      expert_ids=torch.tensor([0]), executor=executor)
        cache.execute(lineage(), step=1, inputs=torch.tensor([[0.95, 0.3]]),
                      expert_ids=torch.tensor([0]), executor=executor)
        cache.execute(lineage(), step=2, inputs=torch.tensor([[0.8, 0.6]]),
                      expert_ids=torch.tensor([0]), executor=executor)
        cache.execute(lineage(weight_version="v2"), step=2, inputs=torch.tensor([[0.8, 0.6]]),
                      expert_ids=torch.tensor([0]), executor=executor)
    assert calls == [0, 0, 0]


def test_temporal_feature_cache_enforces_bounds_and_inference():
    cache = TemporalExpertFeatureCache(threshold=0.9, max_reuse_span=1, max_entries=1,
                                      max_bytes=1, planner=DeviceResidencyPlanner(1024))
    cache.reset("clip")
    calls = []
    executor = ReferenceMaskedExpertExecutor(lambda expert, x: calls.append(expert) or x, 2)
    x, ids = torch.ones(1, 2), torch.tensor([0])
    with pytest.raises(RuntimeError, match="inference-only"):
        cache.execute(lineage(), step=0, inputs=x, expert_ids=ids, executor=executor)
    with torch.no_grad(), pytest.raises(MemoryError, match="byte bound"):
        cache.execute(lineage(), step=0, inputs=x, expert_ids=ids, executor=executor)
    assert calls == []
    cache = TemporalExpertFeatureCache(threshold=0.9, max_reuse_span=1, max_entries=1,
                                      max_bytes=1024, planner=DeviceResidencyPlanner(1024))
    cache.reset("clip")
    with torch.no_grad():
        cache.execute(lineage(), step=0, inputs=x, expert_ids=ids, executor=executor)
        with pytest.raises(MemoryError, match="entry bound"):
            cache.execute(lineage(branch="uncond"), step=0, inputs=x, expert_ids=ids, executor=executor)
    assert calls == [0]


def test_temporal_policy_requires_the_supported_packed_configuration():
    assert TrainingConfig.from_dict({}).memory.expert_device_cache_policy == "lru"
    with pytest.raises(ConfigError, match="positive capacity"):
        TrainingConfig.from_dict({"memory": {"expert_device_cache_policy": "oled_temporal"}})
    with pytest.raises(ValueError, match="positive expert device cache"):
        MoEOptimizationPolicy(expert_device_cache_policy="oled_temporal")
    memory = {
        "expert_device_cache_policy": "oled_temporal", "expert_device_cache_gib": 1,
        "frozen_weight_quantization": "int8", "expert_weight_access": "chunked_dequant",
        "expert_dequant_chunk_size": 2, "moe_kernel_backend": "torch",
    }
    assert TrainingConfig.from_dict({"memory": memory}).memory.expert_device_cache_policy == "oled_temporal"
    inference = {"temporal_expert_feature_cache": True,
                 "temporal_expert_feature_cache_capacity_gib": 1}
    combined = TrainingConfig.from_dict({"memory": memory, "inference": inference})
    assert combined.inference.temporal_expert_cpu_max_misses == 0
    cpu = TrainingConfig.from_dict({"memory": memory, "inference": {
        **inference, "temporal_expert_cpu_max_misses": 2,
    }})
    assert cpu.inference.temporal_expert_cpu_max_misses == 2
    with pytest.raises(ConfigError, match="requires temporal feature reuse"):
        TrainingConfig.from_dict({"memory": memory, "inference": {"temporal_expert_cpu_max_misses": 1}})
    with pytest.raises(ConfigError, match="integer in"):
        TrainingConfig.from_dict({"memory": memory, "inference": {
            **inference, "temporal_expert_cpu_max_misses": 11,
        }})
    with pytest.raises(ConfigError, match="oled_temporal weights"):
        TrainingConfig.from_dict({"memory": {**memory, "expert_device_cache_policy": "lru",
                                             "expert_device_cache_gib": 0},
                                  "inference": {**inference, "temporal_expert_cpu_max_misses": 1}})
    with pytest.raises(ConfigError, match="expert_device_cache_policy"):
        TrainingConfig.from_dict({"memory": {**memory, "expert_device_cache_policy": "routing_frequency"},
                                  "inference": inference})


def test_native_loop_places_temporal_boundaries_around_sequential_cfg():
    from types import SimpleNamespace
    from mirai.core.training.preview.preview import run_native_denoise_loop

    events = []

    class Run:
        def begin_branch(self, step, branch):
            events.append(("begin", step, branch))

        def end_branch(self):
            events.append(("end",))

    class Pipeline:
        def __init__(self):
            self.anchor = torch.nn.Linear(1, 1, bias=False)
            self.model_config = SimpleNamespace(params=SimpleNamespace(flow_shift=1.0))

        def get_training_model(self):
            return self.anchor

        def load_text_encoder(self, *, device):
            pass

        def offload_text_encoder(self):
            pass

        def encode_prompt(self, prompt, *, device):
            return torch.ones((1, 1, 1), device=device)

        def preview_latent_geometry(self, **kwargs):
            return (1, 1, 1, 1)

        def resolve_flow_shift_for_latent_shape(self, shape):
            return 1.0

        def forward(self, sample, timestep, text):
            events.append(("forward",))
            return sample * 0.1

    kwargs = dict(
        pipeline=Pipeline(), prompt="a", negative_prompt="b", cfg_scale=3,
        seed=5, step=0, denoise_steps=2, scheduler="euler",
        frame_count=1, height=8, width=8,
    )
    run_native_denoise_loop(cfg_mode="sequential", temporal_expert_run=Run(), **kwargs)
    assert events == [
        ("begin", 0, "cond"), ("forward",), ("end",),
        ("begin", 0, "uncond"), ("forward",), ("end",),
        ("begin", 1, "cond"), ("forward",), ("end",),
        ("begin", 1, "uncond"), ("forward",), ("end",),
    ]
    with pytest.raises(ValueError, match="sequential"):
        run_native_denoise_loop(cfg_mode="batched", temporal_expert_run=Run(), **kwargs)


def test_oled_direct_execution_requires_a_generation_owner():
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts

    owner = CompressedGroupedExperts.from_empty(
        num_experts=2, quant_format="int8", expert_weight_access="chunked_dequant",
        expert_dequant_chunk_size=2,
    )
    owner.bind_expert_device_cache(ExpertDeviceCache(128, admission_policy="oled_temporal"), namespace="layer")
    with pytest.raises(RuntimeError, match="active native inference generation"):
        owner.run_direct_routed(torch.ones(1, 2), torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.long))


def test_temporal_pending_entry_requires_explicit_stream_order_and_lease():
    cache = ExpertDeviceCache(16, admission_policy="oled_temporal")
    key = cache.key("layer:w1", 0, "cpu")
    pair = (torch.ones(2), torch.ones(2))
    assert cache.put(key, pair)

    class Fence:
        ready = False

        def query(self):
            return self.ready

    transfer = Fence()
    cache._pending[key] = (transfer, pair)
    assert cache.acquire(key) is None
    lease = cache.acquire(key, wait_for_pending=True)
    assert lease is not None
    assert not cache.put(key, pair)
    read = Fence()
    lease.release(read)
    assert not cache.put(key, pair)
    read.ready = True
    transfer.ready = True
    assert cache.put(key, pair)


@pytest.mark.parametrize(
    ("mask", "limit", "cpu_counts", "cpu_slots", "gpu_slots"),
    [
        ([True, True, False, True, True, False, True, False], 2,
         [1, 1, 0, 0], [1, 3], [0, 4, 6]),
        ([True, True, True, True, True, True, True, False], 1,
         [0, 0, 0, 0], [], [1, 5, 2, 3, 0, 4, 6]),
        ([False, True, False, True, True, False, False, False], 1,
         [1, 1, 1, 0], [1, 3, 4], []),
        ([False] * 8, 2, [0, 0, 0, 0], [], []),
    ],
)
def test_temporal_cpu_miss_mapping_keeps_sorted_slots_and_disjoint_masks(
    mask, limit, cpu_counts, cpu_slots, gpu_slots,
):
    from mirai.core.models.compressed_weights.execution.dispatch_preprocess import counting_sort_reference
    from mirai.core.models.compressed_weights.execution.temporal import _cpu_miss_layout

    routes = torch.tensor([[2, 0], [1, 1], [2, 0], [2, 3]])
    plan = counting_sort_reference(routes, torch.ones_like(routes, dtype=torch.float32), 4)
    order = plan.sort_positions
    sorted_mask = torch.tensor(mask).index_select(0, order)
    sorted_experts = routes.reshape(-1).index_select(0, order)
    layout = _cpu_miss_layout(plan, sorted_mask, sorted_experts, limit)
    used = sum(cpu_counts)
    assert layout.counts.tolist() == cpu_counts
    assert order.index_select(0, layout.positions[:used]).tolist() == cpu_slots
    assert layout.experts[:used].tolist() == [int(routes.reshape(-1)[slot]) for slot in cpu_slots]
    assert layout.experts[used:].tolist() == [-1] * (layout.experts.numel() - used)
    assert order[layout.gpu_mask].tolist() == gpu_slots
    assert len(set(layout.scatter_positions.tolist())) == layout.scatter_positions.numel()
    assert layout.scatter_positions[:used].tolist() == layout.positions[:used].tolist()
    assert torch.equal(
        sorted_mask,
        layout.gpu_mask | torch.isin(torch.arange(len(mask)), layout.positions[:used]),
    )


def test_temporal_cpu_miss_mapping_handles_empty_routes_and_small_batches():
    from mirai.core.models.compressed_weights.execution.dispatch_preprocess import counting_sort_reference
    from mirai.core.models.compressed_weights.execution.temporal import _cpu_miss_layout, _cpu_staging_bytes

    routes = torch.empty((0, 1), dtype=torch.long)
    plan = counting_sort_reference(routes, torch.empty((0, 1)), 4)
    layout = _cpu_miss_layout(plan, torch.empty(0, dtype=torch.bool), routes.reshape(-1), 2)
    assert layout.counts.tolist() == [0, 0, 0, 0]
    assert layout.positions.numel() == layout.scatter_positions.numel() == 0
    inputs = torch.empty((1, 1024), dtype=torch.bfloat16, device="meta")
    assert _cpu_staging_bytes(inputs, 128, 10, 1024) == 2 * 1024 * 2 + 8


def test_temporal_cpu_reference_uses_compact_expert_groups():
    from types import SimpleNamespace
    from mirai.core.models.compressed_weights.execution.temporal import PackedTemporalExpertExecutor

    def combine(gate, up):
        return torch.nn.functional.silu(gate) * up

    owner = SimpleNamespace(projection_for_role={"gate": "w1", "up": "w3", "down": "w2"}.get,
                            _combine_expert_inputs=combine, w1_group_size=0, w2_group_size=0,
                            w3_group_size=0, expert_rotation=lambda _key: None)
    matrices = torch.tensor([[[1, 0], [0, 1]], [[2, 0], [0, 1]],
                             [[1, 1], [0, 1]], [[1, 0], [1, 1]]], dtype=torch.int8)
    sources = {key: (matrices, torch.ones(4, 2, 1)) for key in ("w1", "w3", "w2")}
    inputs = torch.tensor([[1.0, 2.0], [2.0, -1.0], [0.5, 3.0], [9.0, 9.0]])
    output = torch.zeros_like(inputs)
    calls = []
    transfer = SimpleNamespace(ready=SimpleNamespace(synchronize=lambda: calls.append("ready")),
                               inputs=inputs, experts=torch.tensor([0, 2, 2, -1]), output=output)
    executor = PackedTemporalExpertExecutor(owner, None, host_sources=sources, cpu_max_misses=2)
    executor._cpu_reference(transfer)
    expected = torch.zeros_like(inputs)
    for expert, start, stop in ((0, 0, 1), (2, 1, 3)):
        weight = matrices[expert].float()
        values = torch.nn.functional.linear(inputs[start:stop], weight)
        expected[start:stop] = torch.nn.functional.linear(combine(values, values), weight)
    assert calls == ["ready"]
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_temporal_cpu_reference_applies_learned_expert_rotations():
    from types import SimpleNamespace
    from mirai.core.models.compressed_weights.execution.temporal import PackedTemporalExpertExecutor

    rotation = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    weights = {
        "w1": torch.tensor([[[1, 2], [3, 4]]], dtype=torch.int8),
        "w3": torch.tensor([[[2, 1], [1, 0]]], dtype=torch.int8),
        "w2": torch.tensor([[[1, 1], [0, 2]]], dtype=torch.int8),
    }
    sources = {key: (weight, torch.ones(1, 2, 1)) for key, weight in weights.items()}
    owner = SimpleNamespace(projection_for_role={"gate": "w1", "up": "w3", "down": "w2"}.get,
                            expert_rotation=lambda _key: rotation, w1_group_size=2, w2_group_size=2,
                            w3_group_size=2,
                            _combine_expert_inputs=lambda gate, up: torch.nn.functional.silu(gate) * up)
    inputs = torch.tensor([[0.5, 2.0]])
    output = torch.zeros_like(inputs)
    transfer = SimpleNamespace(ready=SimpleNamespace(synchronize=lambda: None), inputs=inputs,
                               experts=torch.tensor([0]), output=output)
    executor = PackedTemporalExpertExecutor(owner, None, host_sources=sources, cpu_max_misses=1)
    executor._cpu_reference(transfer)
    restored = {key: weight[0].float() @ rotation.T for key, weight in weights.items()}
    gate = torch.nn.functional.linear(inputs, restored["w1"])
    up = torch.nn.functional.linear(inputs, restored["w3"])
    expected = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, restored["w2"])
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_temporal_cpu_reference_rejects_excess_pinned_staging():
    from types import SimpleNamespace
    from mirai.core.models.compressed_weights.execution.temporal import PackedTemporalExpertExecutor

    owner = SimpleNamespace(projection_for_role=lambda _role: "w2",
                            expert_weight_shape=lambda _key: (1, 1024, 1024))
    plan = SimpleNamespace(offsets=torch.empty(32769, dtype=torch.int32, device="meta"))
    executor = PackedTemporalExpertExecutor(owner, plan, host_sources={}, cpu_max_misses=1)
    inputs = torch.empty((32769, 1024), dtype=torch.bfloat16, device="meta")
    mask = torch.empty(32769, dtype=torch.bool, device="meta")
    with pytest.raises(MemoryError, match="64 MiB"):
        executor._enqueue_cpu_transfer(inputs, mask, torch.empty(32769, dtype=torch.long, device="meta"))


def test_temporal_admission_keeps_inflight_entries_and_uses_shared_reservation():
    class Pending:
        def query(self):
            return False

        def synchronize(self):
            pass

    cache = ExpertDeviceCache(16, admission_policy="oled_temporal")
    planner = DeviceResidencyPlanner(16)
    TemporalWeightPrefetcher(cache, planner, max_prefetch=2)
    assert planner.snapshot()["reservations"] == {"expert_device_cache": 16}
    old, candidate = cache.key("x", 0, "cuda:0"), cache.key("x", 1, "cuda:0")
    value = (torch.zeros(2), torch.zeros(1))
    cache.set_temporal_demand({old: 1, candidate: 2})
    assert cache.put(old, value)
    cache._pending[old] = (Pending(), value)
    assert not cache.put(candidate, value)
    assert cache.contains(old)
    cache.clear()


def test_prefetch_plan_uses_shared_physical_keys_and_resets_per_clip(monkeypatch):
    cache = ExpertDeviceCache(128, admission_policy="oled_temporal")
    prefetch = TemporalWeightPrefetcher(cache, DeviceResidencyPlanner(128), max_prefetch=1)
    prefetch.begin_clip("clip")
    key = cache.key("layer:w", 0, "cuda:0")
    calls = []

    def enqueue(cache_key, source, *, device, stream):
        if cache.contains(cache_key):
            return False
        calls.append((device, stream))
        return cache.put(cache_key, source())

    monkeypatch.setattr(cache, "prefetch", enqueue)
    predictions = {lineage(device="cuda:0"): ((0, 1),),
                   lineage(device="cuda:0", branch="uncond"): ((0, 2),)}
    kwargs = {"projections": ("w",), "key_for": lambda _lineage, _expert, _projection: key,
              "source": lambda _lineage, _expert, _projection: (torch.zeros(2), torch.zeros(1)),
              "stream": "test"}
    assert prefetch.schedule(predictions, **kwargs) == 1
    assert prefetch.schedule(predictions, **kwargs) == 0
    assert calls == [("cuda:0", "test")]
    with pytest.raises(ValueError, match="weight lineage"):
        prefetch.schedule({lineage(device="cuda:0", weight_version="v2"): ((0, 1),)}, **kwargs)
    prefetch.begin_clip("next")
    assert not cache.contains(key)
    with pytest.raises(ValueError, match="clip lineage"):
        prefetch.schedule(predictions, **kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_prefetch_waits_across_streams_and_deduplicates():
    device = torch.device("cuda", torch.cuda.current_device())
    cache = ExpertDeviceCache(1024, admission_policy="oled_temporal")
    key = cache.key("layer:w", 0, device)
    cache.set_temporal_demand({key: 1})
    source = (torch.arange(8, dtype=torch.int8).pin_memory(), torch.ones(2).pin_memory())
    calls = []

    def load():
        calls.append(1)
        return source

    transfer, compute = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    assert cache.prefetch(key, load, device=device, stream=transfer)
    assert not cache.prefetch(key, load, device=device, stream=transfer)
    with torch.cuda.stream(compute):
        actual = cache.get(key)
        assert actual is not None
        result = actual[0].clone()
    compute.synchronize()
    torch.testing.assert_close(result.cpu(), source[0])
    assert calls == [1]
    cache.clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_reference_backend_is_rejected_without_masked_skipping():
    device = torch.device("cuda", torch.cuda.current_device())
    cache = TemporalExpertFeatureCache(threshold=0.9, max_reuse_span=1, max_entries=1,
                                      max_bytes=1024, planner=DeviceResidencyPlanner(1024))
    cache.reset("clip")
    with torch.no_grad(), pytest.raises(RuntimeError, match="native device-masked"):
        cache.execute(lineage(device=str(device)), step=0, inputs=torch.ones(1, 2, device=device),
                      expert_ids=torch.zeros(1, dtype=torch.long, device=device),
                      executor=ReferenceMaskedExpertExecutor(lambda _expert, x: x, 2))


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_cuda_temporal_routed_features_preserve_slots_and_current_scores(monkeypatch):
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
    from mirai.core.models.compressed_weights.execution.temporal import PackedTemporalExpertExecutor

    torch.manual_seed(814)
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("temporal routed execution requires SM80+")
    owner = CompressedGroupedExperts.from_empty(
        num_experts=3, group_sizes=4, quant_format="int8",
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
    )
    for key, shape in (("w1", (3, 12, 8)), ("w3", (3, 12, 8)), ("w2", (3, 8, 12))):
        owner.load_dense_weight(key, torch.randn(shape) * 0.1)
    owner = owner.to(device)
    monkeypatch.setattr(owner, "_quantized_expert_batch", lambda *a, **k: pytest.fail("unexpected packed transfer"))
    monkeypatch.setattr(owner, "_load_quantized_expert_pair", lambda *a, **k: pytest.fail("unexpected packed transfer"))
    observed = []
    compute = PackedTemporalExpertExecutor.compute_misses

    def trace(self, inputs, expert_ids, mask):
        observed.append(mask.detach().clone())
        return compute(self, inputs, expert_ids, mask)

    monkeypatch.setattr(PackedTemporalExpertExecutor, "compute_misses", trace)
    run = TemporalExpertRun(
        (TemporalExpertLayer("layer", owner),), model="m", device=device,
        planner=DeviceResidencyPlanner(1 << 20), feature_threshold=0.99,
        feature_span=3, feature_capacity_bytes=1 << 20, prefetch_cache=None,
    )
    owner._temporal_expert_run = run
    x = torch.randn(3, 8, device=device, dtype=torch.bfloat16)
    routes0 = torch.tensor([[0, 1], [1, 2], [2, 0]], device=device)
    routes1 = torch.tensor([[0, 2], [1, 2], [2, 0]], device=device)
    scores0 = torch.tensor([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5]], device=device)
    scores1 = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]], device=device)

    def reference(routes, scores):
        rows = []
        for token in range(3):
            total = torch.zeros(8, device=device, dtype=torch.float32)
            for slot in range(2):
                expert = int(routes[token, slot].item())
                weights = [owner._dequantize_expert(key, expert, dtype=x.dtype, device=device)
                           for key in ("w1", "w3", "w2")]
                gate = torch.nn.functional.linear(x[token:token + 1], weights[0])
                up = torch.nn.functional.linear(x[token:token + 1], weights[1])
                hidden = torch.nn.functional.silu(gate) * up
                value = torch.nn.functional.linear(hidden, weights[2]).squeeze(0)
                total += value.float() * scores[token, slot]
            rows.append(total.to(x.dtype))
        return torch.stack(rows)

    try:
        with torch.inference_mode():
            for step, branch, routes, scores in (
                (0, "cond", routes0, scores0), (0, "uncond", routes0, scores0),
                (1, "cond", routes1, scores1), (1, "uncond", routes0, scores1),
            ):
                run.begin_branch(step, branch)
                actual = owner.run_direct_routed(x, scores, routes)
                run.end_branch()
                torch.testing.assert_close(actual, reference(routes, scores), rtol=3e-2, atol=3e-3)
            assert observed[0].tolist() == [True] * 6
            assert observed[1].tolist() == [True] * 6
            assert observed[2].tolist() == [False, True, False, False, False, False]
            assert observed[3].tolist() == [False] * 6
            for step in (2, 3, 4):
                run.begin_branch(step, "cond")
                actual = owner.run_direct_routed(x, scores1, routes1)
                run.end_branch()
                torch.testing.assert_close(actual, reference(routes1, scores1), rtol=3e-2, atol=3e-3)
            assert observed[6].tolist() == [True, False, True, True, True, True]
            run.begin_branch(5, "cond")
            empty = owner.run_direct_routed(x[:0], scores0[:0], routes0[:0])
            run.end_branch()
            assert empty.shape == (0, 8)
    finally:
        del owner._temporal_expert_run
        run.close()


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
@pytest.mark.parametrize("cpu_limit", [0, 1])
@pytest.mark.parametrize("capacity", [160, 2048])
def test_cuda_temporal_offloaded_reuse_and_cpu_misses(cpu_limit, capacity):
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("temporal routed execution requires SM80+")
    torch.manual_seed(815)
    owner = CompressedGroupedExperts.from_empty(
        num_experts=3, group_sizes=4, quant_format="int8",
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
    )
    for key, shape in (("w1", (3, 12, 8)), ("w3", (3, 12, 8)), ("w2", (3, 8, 12))):
        owner.load_dense_weight(key, torch.randn(shape) * 0.1)
        for suffix in ("int8", "scale"):
            name = f"{key}_{suffix}"
            setattr(owner, name, getattr(owner, name).pin_memory())
    cache = ExpertDeviceCache(capacity, admission_policy="oled_temporal")
    owner.bind_expert_device_cache(cache, namespace="layer")
    planner = DeviceResidencyPlanner(1 << 20)
    run = TemporalExpertRun(
        (TemporalExpertLayer("layer", owner),), model="m", device=device,
        planner=planner, feature_threshold=0.99, feature_span=3,
        feature_capacity_bytes=1 << 18, prefetch_cache=cache, cpu_max_misses=cpu_limit,
    )
    owner._temporal_expert_run = run
    x = torch.randn(4, 8, device=device, dtype=torch.bfloat16)
    routes0 = torch.tensor([[0, 1], [1, 2], [2, 0], [1, 2]], device=device)
    routes1 = torch.tensor([[0, 2], [1, 0], [2, 0], [0, 2]], device=device)
    scores0 = torch.tensor([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5], [0.6, 0.4]], device=device)
    scores1 = 1 - scores0

    def reference(routes, scores):
        result = torch.zeros_like(x, dtype=torch.float32)
        for token in range(x.shape[0]):
            for slot in range(routes.shape[1]):
                expert = int(routes[token, slot].item())
                weights = [owner._dequantize_expert(key, expert, dtype=x.dtype, device=device)
                           for key in ("w1", "w3", "w2")]
                gate = torch.nn.functional.linear(x[token:token + 1], weights[0])
                up = torch.nn.functional.linear(x[token:token + 1], weights[1])
                value = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, weights[2])
                result[token] += value[0].float() * scores[token, slot]
        return result.to(x.dtype)

    try:
        with torch.inference_mode():
            for step, branch, routes, scores in (
                (0, "cond", routes0, scores0), (0, "uncond", routes0, scores0),
                (1, "cond", routes1, scores1), (1, "uncond", routes0, scores1),
            ):
                expected = reference(routes, scores)
                run.begin_branch(step, branch)
                actual = owner.run_direct_routed(x, scores, routes)
                run.end_branch()
                torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-3)
                assert cache.snapshot()["resident_bytes"] <= capacity
            assert planner.snapshot()["reservations"]["expert_device_cache"] == capacity
            assert cache.snapshot()["transfer_request_calls"] > 0
    finally:
        del owner._temporal_expert_run
        run.close()


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
@pytest.mark.parametrize("mask", [
    [True, True, False, True, True, False, True, False],
    [True, True, True, True, True, True, True, False],
    [False, True, False, True, True, False, False, False],
    [False] * 8,
])
@pytest.mark.parametrize("rotated", [False, True])
def test_cuda_temporal_compact_cpu_miss_parity_and_scheduling(mask, rotated, monkeypatch):
    pytest.importorskip("triton")
    from dataclasses import replace
    from mirai.core.models.compressed_weights.execution.dispatch_preprocess import build_dispatch_plan
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
    from mirai.core.models.compressed_weights.execution.temporal import PackedTemporalExpertExecutor

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("temporal routed execution requires SM80+")
    torch.manual_seed(816)
    owner = CompressedGroupedExperts.from_empty(
        num_experts=4, group_sizes=4, quant_format="int8",
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
    )
    sources = {}
    rotation = (torch.tensor([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
                if rotated else None)
    for key, shape in (("w1", (4, 12, 8)), ("w3", (4, 12, 8)), ("w2", (4, 8, 12))):
        owner.load_dense_weight(key, torch.randn(shape) * 0.1, rotation=rotation)
        if rotated:
            name = f"{key}_rotation"
            setattr(owner, name, getattr(owner, name).to(device))
        for suffix in ("int8", "scale"):
            name = f"{key}_{suffix}"
            setattr(owner, name, getattr(owner, name).pin_memory())
        sources[key] = (getattr(owner, f"{key}_int8"), getattr(owner, f"{key}_scale"))
    owner.bind_expert_device_cache(ExpertDeviceCache(1 << 20, admission_policy="oled_temporal"),
                                   namespace="layer")
    route_values = [2, 0, 1, 1, 2, 0, 2, 3]
    routes = torch.tensor(route_values, device=device).reshape(4, 2)
    plan = build_dispatch_plan(routes, torch.ones_like(routes, dtype=torch.float32), 4, backend="device")
    inputs = torch.randn(8, 8, dtype=torch.bfloat16, device=device)
    misses = torch.tensor(mask, dtype=torch.bool, device=device)
    executor = PackedTemporalExpertExecutor(owner, plan, host_sources=sources, cpu_max_misses=0)
    enqueue = PackedTemporalExpertExecutor._enqueue_cpu_transfer
    project = PackedTemporalExpertExecutor._project
    cpu_reference = PackedTemporalExpertExecutor._cpu_reference
    return_output = PackedTemporalExpertExecutor._return_cpu_output
    with monkeypatch.context() as disabled:
        disabled.setattr(PackedTemporalExpertExecutor, "_enqueue_cpu_transfer",
                         lambda *_args: pytest.fail("GPU-only path attempted D2H"))
        with torch.inference_mode():
            baseline = executor.compute_misses(inputs, routes.reshape(-1), misses)

    events = []
    observed_masks = []

    class ObservedEvent:
        def __init__(self, event):
            self.event = event

        def synchronize(self):
            events.append("wait_d2h")
            self.event.synchronize()

    def trace_enqueue(self, values, sorted_mask, experts):
        transfer = enqueue(self, values, sorted_mask, experts)
        assert transfer.stream != torch.cuda.current_stream(values.device)
        assert transfer.inputs.is_pinned() and transfer.experts.is_pinned() and transfer.output.is_pinned()
        assert tuple(transfer.inputs.shape) == (4, 8)
        assert tuple(transfer.experts.shape) == (4,)
        events.append("d2h")
        return replace(transfer, ready=ObservedEvent(transfer.ready))

    def trace_project(self, values, sorted_mask, key, active_experts=None):
        events.append(f"project:{key}")
        observed_masks.append(sorted_mask.clone())
        return project(self, values, sorted_mask, key, active_experts)

    def trace_cpu(self, transfer):
        events.append("cpu")
        return cpu_reference(self, transfer)

    def trace_output(transfer, output_device):
        events.append("h2d")
        result = return_output(transfer, output_device)
        assert transfer.stream.query()
        return result

    monkeypatch.setattr(PackedTemporalExpertExecutor, "_enqueue_cpu_transfer", trace_enqueue)
    monkeypatch.setattr(PackedTemporalExpertExecutor, "_project", trace_project)
    monkeypatch.setattr(PackedTemporalExpertExecutor, "_cpu_reference", trace_cpu)
    monkeypatch.setattr(PackedTemporalExpertExecutor, "_return_cpu_output", staticmethod(trace_output))
    executor.cpu_max_misses = 1
    with torch.inference_mode():
        actual = executor.compute_misses(inputs, routes.reshape(-1), misses)
    assert events == ["d2h", "project:w1", "project:w3", "project:w2", "cpu", "wait_d2h", "h2d"]

    counts = [sum(enabled and expert == target for enabled, expert in zip(mask, route_values))
              for target in range(4)]
    cpu_slots = [index for index, (enabled, expert) in enumerate(zip(mask, route_values))
                 if enabled and counts[expert] == 1]
    gpu_slots = [index for index, (enabled, expert) in enumerate(zip(mask, route_values))
                 if enabled and counts[expert] > 1]
    expected_gpu_mask = torch.tensor([mask[index] and counts[route_values[index]] > 1
                                      for index in plan.sort_positions.tolist()], device=device)
    for observed in observed_masks:
        assert torch.equal(observed, expected_gpu_mask)
    if gpu_slots:
        torch.testing.assert_close(actual[gpu_slots], baseline[gpu_slots], rtol=0, atol=0)
    host_inputs = inputs.cpu()
    for index in cpu_slots:
        expert = route_values[index]
        weights = [owner._dequantize_expert(key, expert, dtype=inputs.dtype, device=torch.device("cpu"))
                   for key in ("w1", "w3", "w2")]
        gate = torch.nn.functional.linear(host_inputs[index:index + 1], weights[0])
        up = torch.nn.functional.linear(host_inputs[index:index + 1], weights[1])
        expected = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, weights[2])
        torch.testing.assert_close(actual[index:index + 1].cpu(), expected, rtol=0, atol=0)
    for index, enabled in enumerate(mask):
        if not enabled:
            assert torch.count_nonzero(actual[index]).item() == 0


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_cuda_temporal_compact_transfer_waits_on_projection_failure(monkeypatch):
    from types import SimpleNamespace
    from mirai.core.models.compressed_weights.execution.dispatch_preprocess import build_dispatch_plan
    from mirai.core.models.compressed_weights.execution.temporal import PackedTemporalExpertExecutor

    device = torch.device("cuda", torch.cuda.current_device())
    routes = torch.tensor([[0, 1]], device=device)
    plan = build_dispatch_plan(routes, torch.ones_like(routes, dtype=torch.float32), 2, backend="device")
    owner = SimpleNamespace(projection_for_role=lambda role: role, expert_weight_shape=lambda _key: (2, 2, 2))
    executor = PackedTemporalExpertExecutor(owner, plan, host_sources={}, cpu_max_misses=1)
    transfers = []
    enqueue = executor._enqueue_cpu_transfer

    def trace_enqueue(*args):
        transfer = enqueue(*args)
        transfers.append(transfer)
        return transfer

    def fail_projection(*_args):
        raise RuntimeError("projection failed")

    monkeypatch.setattr(executor, "_enqueue_cpu_transfer", trace_enqueue)
    monkeypatch.setattr(executor, "_project", fail_projection)
    values = torch.ones((2, 2), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="projection failed"):
        executor.compute_misses(values, routes.reshape(-1), torch.ones(2, dtype=torch.bool, device=device))
    assert len(transfers) == 1 and transfers[0].ready.query()
    torch.testing.assert_close(transfers[0].inputs, torch.ones((2, 2), dtype=torch.bfloat16))


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_cuda_temporal_compact_transfer_waits_after_partial_copy_failures(monkeypatch):
    from types import SimpleNamespace
    from mirai.core.models.compressed_weights.execution.dispatch_preprocess import build_dispatch_plan
    from mirai.core.models.compressed_weights.execution.temporal import PackedTemporalExpertExecutor

    device = torch.device("cuda", torch.cuda.current_device())
    routes = torch.tensor([[0, 1]], device=device)
    plan = build_dispatch_plan(routes, torch.ones_like(routes, dtype=torch.float32), 2, backend="device")
    owner = SimpleNamespace(projection_for_role=lambda role: role, expert_weight_shape=lambda _key: (2, 2, 2))
    executor = PackedTemporalExpertExecutor(owner, plan, host_sources={}, cpu_max_misses=1)
    values = torch.ones((2, 2), dtype=torch.bfloat16, device=device)
    mask = torch.ones(2, dtype=torch.bool, device=device)
    streams = []
    buffers = []
    copy = torch.Tensor.copy_

    def fail_second_d2h(destination, source, *args, **kwargs):
        if destination.device.type == "cpu" and source.device.type == "cuda":
            if streams:
                raise RuntimeError("D2H failed")
            streams.append(torch.cuda.current_stream(source.device))
            buffers.append(destination)
        return copy(destination, source, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", fail_second_d2h)
        with pytest.raises(RuntimeError, match="D2H failed"):
            executor._enqueue_cpu_transfer(values, mask, routes.reshape(-1))
    assert len(streams) == 1 and streams[0].query()
    torch.testing.assert_close(buffers[0], torch.ones((2, 2), dtype=torch.bfloat16))

    stream = torch.cuda.Stream(device=device)
    transfer = SimpleNamespace(stream=stream, output=torch.ones((2, 2), dtype=torch.bfloat16, pin_memory=True))

    class FailedEvent:
        def record(self, _stream):
            raise RuntimeError("H2D event failed")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "Event", FailedEvent)
        with pytest.raises(RuntimeError, match="H2D event failed"):
            executor._return_cpu_output(transfer, device)
    assert stream.query()


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_cuda_temporal_counts_and_prefetch_are_branch_scoped(monkeypatch):
    from types import SimpleNamespace
    from mirai.core.moe.runtime.specs import CANONICAL_PACKED_EXPERT_MLP_SPEC

    device = torch.device("cuda", torch.cuda.current_device())
    owner = SimpleNamespace(
        num_experts=2, expert_mlp_spec=CANONICAL_PACKED_EXPERT_MLP_SPEC,
        _packed_source=None, _packed_tensor_names={}, _expert_device_cache_namespace="layer",
    )
    for key in owner.expert_mlp_spec.tensor_names:
        setattr(owner, f"{key}_int8", torch.ones((2, 2, 2), dtype=torch.int8).pin_memory())
        setattr(owner, f"{key}_scale", torch.ones((2, 2, 1)).pin_memory())
    cache = ExpertDeviceCache(1024, admission_policy="oled_temporal")
    run = TemporalExpertRun(
        (TemporalExpertLayer("layer", owner),), model="m", device=device,
        planner=DeviceResidencyPlanner(2048), feature_threshold=None, feature_span=0,
        feature_capacity_bytes=0, prefetch_cache=cache,
    )
    calls = []
    prefetch = cache.prefetch

    def traced(key, source, **kwargs):
        already_present = cache.contains(key)
        added = prefetch(key, source, **kwargs)
        calls.append((key, already_present, added))
        return added

    monkeypatch.setattr(cache, "prefetch", traced)
    x = torch.ones((2, 2), device=device, dtype=torch.bfloat16)
    routes = torch.tensor([[0], [1]], device=device)
    scores = torch.ones_like(routes, dtype=torch.float32)
    try:
        with torch.inference_mode():
            run.begin_branch(0, "cond")
            assert run.execute(owner, x, scores, routes) is None
            assert not run._pending
            run.end_branch()
            assert list(run._pending) == ["cond"]
            run.begin_branch(0, "uncond")
            assert not calls
            run.execute(owner, x, scores, routes)
            run.end_branch()
            run.begin_branch(1, "cond")
            assert len(calls) == 6 and all(added for _, _, added in calls)
            run.execute(owner, x, scores, routes)
            run.end_branch()
            run.begin_branch(1, "uncond")
            assert all(not added for _, _, added in calls[6:])
            run.execute(owner, x, scores, routes)
            run.end_branch()
    finally:
        run.close()
