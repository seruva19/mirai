"""Contract tests for non-uniform per-layer slot quotas."""

from __future__ import annotations

import importlib.util
import inspect

from mirai.config.schema import MemoryConfig
from mirai.core.models.compressed_weights.packed import packed_stream_cache


def test_per_layer_quota_allocator_exports() -> None:
    spec = importlib.util.find_spec(
        "mirai.core.models.compressed_weights.packed.eviction_simulator"
    )
    assert spec is not None, "Expected eviction_simulator module for quota allocator"
    from mirai.core.models.compressed_weights.packed import eviction_simulator

    assert hasattr(eviction_simulator, "compute_layer_miss_curves")
    assert hasattr(eviction_simulator, "optimize_per_layer_slots")


def test_per_layer_slot_quotas_schema_and_cache_hook() -> None:
    mem = MemoryConfig()
    assert hasattr(mem, "packed_stream_per_layer_slot_quotas_path"), (
        "Missing memory.packed_stream_per_layer_slot_quotas_path"
    )
    assert mem.packed_stream_per_layer_slot_quotas_path == ""
    sig = inspect.signature(packed_stream_cache.PackedStreamHostCache.__init__)
    assert "layer_slot_quotas" in sig.parameters, (
        "Expected layer_slot_quotas parameter on PackedStreamHostCache"
    )


def test_quota_optimizer_monotone_and_round_trip(tmp_path) -> None:
    from mirai.core.models.compressed_weights.packed import eviction_simulator as sim

    # Layer 0 repeats 4 distinct experts heavily; layer 1 only touches 1 expert.
    trace = [(0, i % 4) for i in range(40)] + [(1, 0) for _ in range(40)]
    curves = sim.compute_layer_miss_curves(trace, max_slots_per_layer=5, policy="lru")
    for curve in curves.values():
        assert all(curve[i] >= curve[i + 1] for i in range(len(curve) - 1))

    manifest = sim.optimize_per_layer_slots(curves, total_slots=5, slot_bytes=16, min_slots_per_layer=1)
    assert manifest["layers"]["0"]["soft_cap"] >= manifest["layers"]["1"]["soft_cap"]
    saved = sim.save_per_layer_quotas(manifest, tmp_path / "quotas.json")
    import json
    parsed = sim.validate_per_layer_quotas(json.loads(saved.read_text(encoding="utf-8")))
    assert parsed[0][0] == 1 and parsed[0][1] >= parsed[1][1]


def test_live_cache_enforces_layer_soft_cap_before_floor() -> None:
    import torch

    # Capacity = 48B (3 x 16B). Layer 0 has floor=1, cap=2; layer 1 has floor=1, cap=1.
    cache = packed_stream_cache.PackedStreamHostCache(
        capacity_bytes=48,
        eviction_policy="lru",
        layer_slot_quotas={0: (1, 2), 1: (1, 1)},
    )
    t = lambda v: (torch.full((4,), float(v), dtype=torch.float32),)
    k = lambda lid, eid: packed_stream_cache.packed_stream_cache_key(f"blocks.{lid}.w1", (eid,))

    assert cache.put(k(1, 0), t(10)) is True
    assert cache.put(k(0, 0), t(1)) is True
    assert cache.put(k(0, 1), t(2)) is True
    # Adding a 3rd entry to layer 0 exceeds cap=2, while layer 1 is at floor=1 -> evict from layer 0, keep k(1, 0).
    assert cache.put(k(0, 2), t(3)) is True
    assert cache.get(k(1, 0)) is not None
    assert cache.snapshot()["cache_layer_quotas_active"] == 2


def test_failed_admission_never_breaches_layer_floor_lru_and_s3_fifo() -> None:
    import torch

    k = lambda lid, eid: packed_stream_cache.packed_stream_cache_key(f"blocks.{lid}.w1", (eid,))
    for policy in ("lru", "s3_fifo"):
        cache = packed_stream_cache.PackedStreamHostCache(
            capacity_bytes=200,
            eviction_policy=policy,
            layer_slot_quotas={0: (1, 1), 1: (1, 1)},
        )
        assert cache.put(k(0, 0), (torch.zeros(50, dtype=torch.uint8),)) is True
        assert cache.put(k(1, 0), (torch.zeros(150, dtype=torch.uint8),)) is True
        # Putting 100B into layer 0 cannot succeed without evicting layer 1 (at floor=1).
        # Preflight must reject without evicting k(0, 0) or breaching layer 0 floor.
        assert cache.put(k(0, 1), (torch.zeros(100, dtype=torch.uint8),)) is False
        assert cache.get(k(0, 0)) is not None
        assert cache.get(k(1, 0)) is not None


def test_s3_fifo_promotion_does_not_burn_incoming_floor_credit() -> None:
    import torch

    k = lambda lid, eid: packed_stream_cache.packed_stream_cache_key(f"blocks.{lid}.w1", (eid,))
    cache = packed_stream_cache.PackedStreamHostCache(
        capacity_bytes=100,
        eviction_policy="s3_fifo",
        layer_slot_quotas={0: (1, 2), 1: (1, 2)},
    )
    assert cache.put(k(0, 0), (torch.zeros(50, dtype=torch.uint8),)) is True
    assert cache.put(k(1, 0), (torch.zeros(50, dtype=torch.uint8),)) is True
    # Hit k(0, 0) twice so it promotes small -> main rather than evicting on first visit.
    assert cache.get(k(0, 0)) is not None
    assert cache.get(k(0, 0)) is not None
    # Promotion must not consume incoming_credit_available; admission of k(0, 1) must succeed.
    assert cache.put(k(0, 1), (torch.zeros(50, dtype=torch.uint8),)) is True
    assert cache.get(k(0, 1)) is not None


def test_quota_byte_eviction_compacts_shared_siblings() -> None:
    import torch

    cache = packed_stream_cache.PackedStreamHostCache(capacity_bytes=48, eviction_policy="lru", share_runs=True)
    keys = tuple(packed_stream_cache.packed_stream_cache_key("blocks.0.w1", (i,)) for i in range(4))
    rows = torch.arange(48, dtype=torch.uint8).reshape(3, 16)
    cache.admit_run(keys[:3], rows, speculative=False, generation=cache.generation)
    assert set(cache._slabs) == set(keys[:3])
    # Dynamic quota admission skips sharing, so seed the slab before enabling quotas.
    cache._layer_slot_quotas[0] = (1, 4)
    for key in keys[:3]:
        cache._inc_layer_occupancy(key)

    assert cache.put(keys[3], (torch.zeros(16, dtype=torch.uint8),))
    assert cache.get(keys[0]) is None
    assert cache.put(keys[1], (torch.ones(16, dtype=torch.uint8),))
    assert not cache._slabs
    assert torch.equal(cache.get(keys[2])[0], rows[2])


def test_admit_run_share_runs_respects_quotas_and_s3_fifo() -> None:
    import torch

    k = lambda lid, eid: packed_stream_cache.packed_stream_cache_key(f"blocks.{lid}.w1", (eid,))
    cache_lru = packed_stream_cache.PackedStreamHostCache(
        capacity_bytes=128,
        eviction_policy="lru",
        share_runs=True,
        layer_slot_quotas={0: (0, 1)},
    )
    rows = torch.zeros((2, 16), dtype=torch.uint8)
    cache_lru.admit_run((k(0, 0), k(0, 1)), rows, speculative=False, generation=cache_lru.generation)
    assert cache_lru._layer_occupancy.get(0, 0) == 1
    assert len(cache_lru._entries) == 1

    cache_s3 = packed_stream_cache.PackedStreamHostCache(
        capacity_bytes=128,
        eviction_policy="s3_fifo",
        share_runs=True,
        layer_slot_quotas={0: (0, 0)},
    )
    cache_s3.admit_run((k(0, 0), k(0, 1)), rows, speculative=False, generation=cache_s3.generation)
    assert len(cache_s3._entries) == 0
    assert len(cache_s3._slabs or {}) == 0
