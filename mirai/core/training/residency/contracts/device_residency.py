"""Behavioral contract for shared single-device residency planning."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier
import unittest

import pytest

import torch
from torch import nn

from mirai.config.hardware_tiers import resolve_hardware_memory_plan
from mirai.config.schema import ConfigError, MemoryConfig, TrainingConfig
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy
from mirai.core.models.compressed_weights.execution.expert_device_cache import (
    ExpertDeviceCache,
)
from mirai.core.training.residency.block_swap import BlockSwapManager
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
from mirai.core.training.residency.device_placement import place_pipeline_on_device
from mirai.core.training.residency.tensor_residency import move_trainable_tensors


class DeviceResidencyPlannerTests(unittest.TestCase):
    def test_device_placement_validates_provider_lineage_before_move(self) -> None:
        class Pipeline:
            def __init__(self) -> None:
                self.model = nn.Linear(2, 2)
                self.validated = False

            def get_training_model(self):
                return self.model

            def validate_device_placement(self, *, device):
                self.validated = True
                raise ValueError(f"lineage mismatch on {device}")

            def set_compute_autocast_dtype(self, dtype):
                raise AssertionError("validation must run before placement mutation")

        pipeline = Pipeline()
        with self.assertRaisesRegex(ValueError, "lineage mismatch"):
            place_pipeline_on_device(
                pipeline,
                device=torch.device("cpu"),
                dtype=torch.float32,
                residency_strategy="disabled",
            )
        self.assertTrue(pipeline.validated)

    def test_disabled_planner_records_without_enforcing_a_ceiling(self) -> None:
        planner = DeviceResidencyPlanner()
        planner.replace("experts", 100)
        self.assertFalse(planner.snapshot()["enabled"])
        self.assertEqual(planner.snapshot()["reserved_bytes"], 100)

    def test_shared_ceiling_is_atomic_across_owners(self) -> None:
        planner = DeviceResidencyPlanner(100)
        planner.replace("experts", 40)
        planner.replace_many({"blocks": 50, "transfer_ring": 10})
        self.assertEqual(planner.snapshot()["reserved_bytes"], 100)
        with self.assertRaisesRegex(MemoryError, "experts=40"):
            planner.replace("blocks", 51)
        self.assertEqual(planner.snapshot()["reservations"]["blocks"], 50)

    def test_replace_many_releases_zero_sized_owners(self) -> None:
        planner = DeviceResidencyPlanner(100)
        planner.replace_many({"blocks": 60, "transfer_ring": 20})
        planner.replace_many({"blocks": 0, "transfer_ring": 10})
        self.assertEqual(
            planner.snapshot()["reservations"], {"transfer_ring": 10}
        )

    def test_invalid_capacity_owner_and_size_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "capacity"):
            DeviceResidencyPlanner(-1)
        planner = DeviceResidencyPlanner(10)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            planner.replace("", 1)
        with self.assertRaisesRegex(ValueError, "must be >= 0"):
            planner.replace("blocks", -1)

    def test_block_swap_reports_resident_and_transfer_promises(self) -> None:
        modules = [(index, nn.Linear(4, 4)) for index in range(4)]
        for _index, module in modules:
            module.requires_grad_(False)
        manager = BlockSwapManager(
            total_blocks=4,
            blocks_to_swap=2,
            mode="sync",
            block_swap_prefetch_depth=1,
        )
        estimated = manager.estimate_device_residency_reservations(modules)
        manager.bind(modules, device=torch.device("cpu"))
        reservations = manager.device_residency_reservations()
        one_block = sum(
            tensor.numel() * tensor.element_size()
            for tensor in modules[0][1].state_dict().values()
        )
        self.assertEqual(reservations["block_resident_set"], 2 * one_block)
        self.assertEqual(reservations["block_transfer_window"], 2 * one_block)
        self.assertEqual(estimated, reservations)

    def test_expert_device_cache_is_byte_bounded_and_lru(self) -> None:
        cache = ExpertDeviceCache(capacity_bytes=16)
        first = cache.key("layer", 0, "cuda:0")
        second = cache.key("layer", 1, "cuda:0")
        value = (torch.zeros(2), torch.zeros(1))
        self.assertTrue(cache.put(first, value))
        self.assertIsNotNone(cache.get(first))
        self.assertTrue(cache.put(second, value))
        self.assertIsNone(cache.get(first))
        snapshot = cache.snapshot()
        self.assertLessEqual(snapshot["resident_bytes"], snapshot["capacity_bytes"])
        self.assertEqual(snapshot["evictions"], 1)

    def test_routing_frequency_admission_protects_hot_experts(self) -> None:
        cache = ExpertDeviceCache(
            capacity_bytes=16,
            admission_policy="routing_frequency",
            frequency_capacity=2,
        )
        hot = cache.key("layer", 0, "cuda:0")
        cold = cache.key("layer", 1, "cuda:0")
        value = (torch.zeros(2), torch.zeros(1))
        self.assertTrue(cache.put(hot, value))
        for _ in range(3):
            self.assertIsNotNone(cache.get(hot))
        self.assertIsNone(cache.get(cold))
        self.assertFalse(cache.put(cold, value))
        self.assertIsNotNone(cache.get(hot))
        snapshot = cache.snapshot()
        self.assertEqual(snapshot["admission_policy"], "routing_frequency")
        self.assertEqual(snapshot["admission_rejections"], 1)
        self.assertLessEqual(
            snapshot["frequency_entries"], snapshot["frequency_capacity"]
        )

    def test_routing_frequency_eventually_admits_repeated_candidate(self) -> None:
        cache = ExpertDeviceCache(16, admission_policy="routing_frequency")
        resident = cache.key("layer", 0, "cuda:0")
        candidate = cache.key("layer", 1, "cuda:0")
        value = (torch.zeros(2), torch.zeros(1))
        self.assertTrue(cache.put(resident, value))
        self.assertIsNone(cache.get(candidate))
        self.assertFalse(cache.put(candidate, value))
        self.assertIsNone(cache.get(candidate))
        self.assertTrue(cache.put(candidate, value))
        self.assertIsNone(cache.get(resident))

    def test_invalid_expert_cache_admission_policy_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "admission policy"):
            ExpertDeviceCache(16, admission_policy="unknown")

    def test_expert_transfer_telemetry_rejects_inconsistent_accounting(self) -> None:
        cache = ExpertDeviceCache(16)
        with self.assertRaisesRegex(ValueError, "equal requested"):
            cache.record_transfer_request(
                requested_rows=2, hit_rows=0, miss_rows=1,
                unique_transferred_rows=1, transferred_bytes=12,
                coalesced=False, fallback=False,
            )

    def test_frequency_admission_improves_skewed_trace_hits(self) -> None:
        value = (torch.zeros(2), torch.zeros(1))
        trace = [0, 0, 0, 1, 0, 2, 0, 3, 0]

        def replay(policy: str) -> int:
            cache = ExpertDeviceCache(16, admission_policy=policy)
            for expert in trace:
                key = cache.key("layer", expert, "cuda:0")
                if cache.get(key) is None:
                    cache.put(key, value)
            return int(cache.snapshot()["hits"])

        self.assertGreater(replay("routing_frequency"), replay("lru"))

    def test_hardware_tier_plan_respects_explicit_memory_values(self) -> None:
        memory = MemoryConfig(
            hardware_policy="tiered",
            frozen_weight_quantization="int8",
            device_residency_budget_gib=7.0,
            expert_device_cache_gib=2.0,
            expert_dequant_chunk_size=3,
        )
        plan = resolve_hardware_memory_plan(memory, profile=((9, 0), 80.0))
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.device_residency_budget_gib, 7.0)
        self.assertEqual(plan.expert_device_cache_gib, 2.0)
        self.assertEqual(plan.expert_dequant_chunk_size, 3)

    def test_trainable_tensor_move_preserves_frozen_residency(self) -> None:
        module = nn.Linear(4, 4)
        module.weight.requires_grad_(False)
        module.bias.requires_grad_(True)
        module.bias.grad = torch.ones_like(module.bias)
        frozen_before = module.weight.data_ptr()
        move_trainable_tensors(module, device="cpu", dtype=torch.float64)
        self.assertEqual(module.weight.data_ptr(), frozen_before)
        self.assertEqual(module.weight.dtype, torch.float32)
        self.assertEqual(module.bias.dtype, torch.float64)
        self.assertEqual(module.bias.grad.device.type, "cpu")


def _row(size=8):
    return torch.zeros(size - 1, dtype=torch.uint8), torch.zeros(1, dtype=torch.uint8)


_A, _B, _C = (ExpertDeviceCache.key("layer", i, "cpu") for i in range(3))
_THRESHOLDS = dict(hysteresis_ratio=1.25, hysteresis_margin=4)


@pytest.mark.parametrize("policy", ["routing_frequency", "oled_temporal", "mira_hot_stage"])
def test_strict_score_threshold(policy):
    cache = ExpertDeviceCache(16 if policy == "mira_hot_stage" else 8, admission_policy=policy, **_THRESHOLDS)
    if policy == "mira_hot_stage":
        cache.configure_mira_layout({_A: 8, _B: 8})
    for _ in range(8):
        cache.get(_A)
    assert cache.put(_A, _row())
    for _ in range(14):
        cache.get(_B)
    for score in (14, 15):
        if policy == "oled_temporal":
            cache.set_temporal_demand({_A: 8, _B: score})
        elif policy == "mira_hot_stage":
            cache.set_mira_savings({_A: 8, _B: score})
        elif score == 15:
            cache.get(_B)
        assert cache.put(_B, _row()) == (score == 15)
        assert cache.contains(_A) == (score == 14)
    assert cache.snapshot()["hysteresis_rejections"] == 1
    for name, value in _THRESHOLDS.items():
        assert deepcopy(cache).snapshot()[name] == value


def test_cache_config_positional_compatibility():
    from inspect import Parameter, signature

    from mirai.config.schema import InferenceConfig

    policy = MoEOptimizationPolicy("auto", 0, 1.0, "routing_frequency", 0.5)
    assert policy.expert_device_cache_hot_fraction == 0.5
    for cls in (MoEOptimizationPolicy, MemoryConfig):
        for suffix in ("ratio", "margin"):
            assert signature(cls).parameters[f"expert_device_cache_hysteresis_{suffix}"].kind == Parameter.KEYWORD_ONLY
    assert signature(InferenceConfig).parameters["temporal_expert_lookahead_layers"].kind == Parameter.KEYWORD_ONLY


def test_cache_hysteresis_config():
    memory = {"expert_device_cache_policy": "routing_frequency", "expert_device_cache_gib": 1,
              "expert_device_cache_hysteresis_ratio": 1.25, "expert_device_cache_hysteresis_margin": 4}
    cfg = TrainingConfig.from_dict({"memory": memory})
    policy = MoEOptimizationPolicy.from_memory_config(cfg.memory)
    assert policy.expert_device_cache_hysteresis_ratio == 1.25
    assert policy.expert_device_cache_hysteresis_margin == 4
    for change in ({"expert_device_cache_policy": "lru"}, {"expert_device_cache_gib": 0},
                   {"expert_device_cache_hysteresis_ratio": False},
                   {"expert_device_cache_hysteresis_margin": float("inf")}):
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict({"memory": {**memory, **change}})


def test_tier_loan_shrinks_then_restores_partitions():
    cache = ExpertDeviceCache(32, admission_policy="mira_hot_stage", **_THRESHOLDS)
    cache.configure_mira_layout({_A: 8, _B: 8})
    cache.set_mira_savings({_A: 20, _B: 1})
    assert cache.put(_A, _row()) and cache.put(_B, _row())
    with cache.lend_vram_budget("attention", 16):
        state = cache.snapshot()
        assert state["hot_capacity_bytes"] == state["stage_capacity_bytes"] == 8
        assert cache.contains(_A) and not cache.contains(_B)
        assert not cache.put(_B, _row())
    assert cache.snapshot()["hot_capacity_bytes"] == 16
    assert cache.put(_B, _row())


def test_frequency_multi_victim_and_native_admission():
    for options in ({}, dict(hysteresis_ratio=1, hysteresis_margin=0), _THRESHOLDS):
        cache = ExpertDeviceCache(16, admission_policy="routing_frequency", **options)
        for key, count in ((_A, 1), (_B, 20), (_C, 10)):
            for _ in range(count):
                cache.get(key)
            if key != _C:
                assert cache.put(key, _row())
        # Native frequency admission compares only the least frequent resident.
        native = options != _THRESHOLDS
        assert cache.put(_C, _row(16)) == native
        assert cache.snapshot()["evictions"] == (2 if native else 0)
        assert cache.availability_snapshot()[1] == ({_C} if native else {_A, _B})


def test_noisy_router_swaps():
    def replay(**options):
        cache = ExpertDeviceCache(8, admission_policy="oled_temporal", **options)
        assert cache.put(_A, _row())
        for step in range(100):
            delta = (4, 5)[step // 2 % 2]
            if step % 10 == 9:
                delta = 16
                winner = _B if step % 20 == 9 else _A
            else:
                winner = _A if step % 2 else _B
            loser = _B if winner == _A else _A
            cache.set_temporal_demand({winner: 40 + delta, loser: 40 - delta})
            if cache.get(winner) is None:
                cache.put(winner, _row())
            if delta == 16:
                assert cache.contains(winner)
        return cache.snapshot()["evictions"]

    baseline = replay()
    swaps = replay(**_THRESHOLDS)
    assert baseline == replay(hysteresis_ratio=1, hysteresis_margin=0)
    assert 0 < swaps <= 0.7 * baseline
    print(f"Router swaps {baseline} -> {swaps}, reduction {1 - swaps / baseline:.1%}")


@pytest.mark.parametrize("pin", ["reader", "fence", "pending"])
def test_protected_rows_block_replacement_and_loan(pin):
    class Event:
        ready = False

        def query(self):
            return self.ready

    event = Event()
    cache = ExpertDeviceCache(16, admission_policy="oled_temporal", **_THRESHOLDS)
    cache.set_temporal_demand({_C: 100})
    assert cache.put(_A, _row()) and cache.put(_B, _row())
    if pin == "pending":
        cache._pending[_B] = (event, _row())
    else:
        lease = cache.acquire(_B)
        if pin == "fence":
            lease.release(event)
    assert not cache.put(_C, _row(16))
    planner = DeviceResidencyPlanner(16)
    planner.replace("rows", 16)
    before = planner.snapshot(), cache.snapshot()
    with pytest.raises(MemoryError):
        with cache.lend_vram_budget("attention", 16, planner=planner, cache_reservation="rows"):
            pytest.fail("Pinned loan succeeded")
    assert before == (planner.snapshot(), cache.snapshot())
    assert cache.contains(_A) and cache.contains(_B)
    if pin == "reader":
        lease.release()
    event.ready = True
    with cache.lend_vram_budget("attention", 16, planner=planner, cache_reservation="rows"):
        assert not cache.put(_C, _row())
        assert cache.snapshot()["resident_bytes"] == 0
        with pytest.raises(ValueError):
            planner.reserve_new("rows", 1)
    assert planner.snapshot() == before[0]


def test_attention_budget_and_exception_restoration():
    gib = 1 << 30
    cache = ExpertDeviceCache(16 * gib)
    # Meta storage exercises byte accounting without allocating the simulated VRAM.
    for key, size in ((_A, 6 * gib), (_B, 10 * gib)):
        pair = tuple(torch.empty(size // 2, dtype=torch.uint8, device="meta") for _ in range(2))
        assert cache.put(key, pair)
    assert cache.snapshot()["resident_bytes"] == 16 * gib
    planner = DeviceResidencyPlanner(32 * gib)
    planner.replace_many({"rows": 16 * gib, "model": 16 * gib})
    before = planner.snapshot()
    with cache.lend_vram_budget("attention", 6 * gib, planner=planner, cache_reservation="rows"):
        assert planner.snapshot()["reservations"] == {"rows": 10 * gib, "model": 16 * gib, "attention": 6 * gib}
        assert cache.snapshot()["effective_capacity_bytes"] == 10 * gib
        assert cache.snapshot()["resident_bytes"] == 10 * gib
        assert cache.contains(_B) and not cache.contains(_A)
        lease = cache.acquire(_B)
        with pytest.raises(MemoryError):
            with cache.lend_vram_budget("workspace", gib, planner=planner, cache_reservation="rows"):
                pytest.fail("Pinned loan succeeded")
        lease.release()
        with pytest.raises(ZeroDivisionError):
            with cache.lend_vram_budget("workspace", gib, planner=planner, cache_reservation="rows"):
                assert planner.snapshot()["peak_reserved_bytes"] == 32 * gib
                assert cache.snapshot()["lent_bytes"] == 7 * gib
                raise ZeroDivisionError
        assert cache.snapshot()["active_lends"] == 1
        assert planner.snapshot()["reservations"]["rows"] == 10 * gib
        with pytest.raises(ValueError):
            planner.release("attention")
    assert planner.snapshot() == before
    assert cache.snapshot()["effective_capacity_bytes"] == 16 * gib


def test_invalid_cache_parameters_and_conflicts():
    for ratio, margin in ((0.9, 0), (1, -1), (float("inf"), 0), (1, float("nan")), (True, 0)):
        with pytest.raises(ValueError):
            ExpertDeviceCache(8, admission_policy="routing_frequency",
                              hysteresis_ratio=ratio, hysteresis_margin=margin)
    cache = ExpertDeviceCache(8)
    assert cache.put(_A, _row())
    planner = DeviceResidencyPlanner(16)
    planner.replace_many({"expert_device_cache": 8, "busy": 1})
    before = cache.snapshot(), planner.snapshot()
    with cache.lend_vram_budget("zero", 0):
        pass
    for name, size in (("", 1), (" ", 0), (1, 1), ("x", -1), ("x", True), ("x", 1.5), ("x", 9), ("busy", 1)):
        with pytest.raises(ValueError):
            with cache.lend_vram_budget(name, size, planner=planner):
                pytest.fail("Invalid loan succeeded")
    assert before == (cache.snapshot(), planner.snapshot())
    with cache.lend_vram_budget("x", 4):
        with pytest.raises(ValueError):
            with cache.lend_vram_budget(" x ", 1):
                pytest.fail("Duplicate loan succeeded")


@pytest.mark.parametrize("policy", ["lru", "routing_frequency", "oled_temporal", "mira_hot_stage"])
def test_failed_row_clone_preserves_residents(monkeypatch, policy):
    cache = ExpertDeviceCache(16 if policy == "mira_hot_stage" else 8, admission_policy=policy,
                              hysteresis_margin=0 if policy == "lru" else 1)
    if policy == "mira_hot_stage":
        cache.configure_mira_layout({_A: 8, _B: 8})
        cache.set_mira_savings({_B: 10})
    if policy == "oled_temporal":
        cache.set_temporal_demand({_B: 10})
    assert cache.put(_A, _row())
    if policy == "routing_frequency":
        for _ in range(3):
            cache.get(_B)
    before = cache.snapshot()
    batch = torch.ones(2, 8, dtype=torch.uint8)

    def fail_clone(self):
        raise RuntimeError("row clone failed")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "clone", fail_clone)
        with pytest.raises(RuntimeError, match="row clone failed"):
            cache.put(_B, (batch[0, :7], batch[0, 7:]))
    assert cache.snapshot() == before
    assert cache.contains(_A) and not cache.contains(_B)


def test_direct_transfer_cannot_overlap_cache_loan():
    planner = DeviceResidencyPlanner(10)
    planner.replace("rows", 10)
    cache = ExpertDeviceCache(10)
    with cache.lend_vram_budget("attention", 4, planner=planner, cache_reservation="rows"):
        before = planner.snapshot()
        with pytest.raises(ValueError, match="coordinator"):
            with planner.lend_reservation("rows", "direct", 3, expected=6):
                pytest.fail("Uncoordinated reservation transfer succeeded")
        assert planner.snapshot() == before
        assert cache.snapshot()["effective_capacity_bytes"] == before["reservations"]["rows"] == 6
        with cache.lend_vram_budget("other", 3, planner=planner, cache_reservation="rows"):
            assert cache.snapshot()["effective_capacity_bytes"] == planner.snapshot()["reservations"]["rows"] == 3
    assert planner.snapshot()["reservations"] == {"rows": 10}


def test_concurrent_cache_loans():
    cache = ExpertDeviceCache(64, admission_policy="routing_frequency", **_THRESHOLDS)
    planner = DeviceResidencyPlanner(64)
    planner.replace("expert_device_cache", 64)
    barrier = Barrier(4, timeout=10)

    def exercise(index):
        for step in range(25):
            with cache.lend_vram_budget(str(index), 8, planner=planner):
                barrier.wait()
                for offset in range(10):
                    key = cache.key("layer", (index + step + offset) % 12, "cpu")
                    if cache.get(key) is None:
                        cache.put(key, _row())
                    state = cache.snapshot()
                    assert state["resident_bytes"] <= state["effective_capacity_bytes"] == 32
                    assert planner.snapshot()["reserved_bytes"] == 64
                barrier.wait()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(exercise, range(4)))
    assert planner.snapshot()["reservations"] == {"expert_device_cache": 64}
    assert cache.snapshot()["lent_bytes"] == 0
    assert cache.snapshot()["lend_count"] == 100


if __name__ == "__main__":
    unittest.main()
