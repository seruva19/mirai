"""Behavioral contracts for temporal expert-cache reference components."""

from __future__ import annotations

from dataclasses import replace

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
    TemporalExpertLineage,
    TemporalRouteHistory,
    TemporalWeightPrefetcher,
)
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner


def lineage(**changes):
    return replace(TemporalExpertLineage("clip", "model", "layer", "cond", "cpu", "v1", "slots"), **changes)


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


def test_temporal_policy_is_explicitly_unavailable_to_production_config():
    assert TrainingConfig.from_dict({}).memory.expert_device_cache_policy == "lru"
    with pytest.raises(ConfigError, match="integration.*not available"):
        TrainingConfig.from_dict({"memory": {"expert_device_cache_policy": "oled_temporal"}})
    with pytest.raises(ValueError, match="integration.*not available"):
        MoEOptimizationPolicy(expert_device_cache_policy="oled_temporal")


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
