"""Contract tests for Belady OPT trace simulator and S3-FIFO host cache eviction."""

from __future__ import annotations

import importlib.util

import pytest

from mirai.config.schema import TrainingConfig
from mirai.core.models.compressed_weights.packed import packed_stream_cache


def test_eviction_simulator_module_exists() -> None:
    spec = importlib.util.find_spec(
        "mirai.core.models.compressed_weights.packed.eviction_simulator"
    )
    assert spec is not None, "Expected eviction_simulator module under packed/"


def test_s3_fifo_policy_accepted_by_schema_and_cache() -> None:
    cfg = TrainingConfig.from_dict(
        {"memory": {"packed_stream_cache_eviction": "s3_fifo", "packed_stream_cache_gib": 0.25}}
    )
    assert cfg.memory.packed_stream_cache_eviction == "s3_fifo"
    cache = packed_stream_cache.PackedStreamHostCache(
        capacity_bytes=4096,
        eviction_policy="s3_fifo",
    )
    assert cache._eviction_policy == "s3_fifo"


def test_legacy_lru_packed_stream_cache_control() -> None:
    cache = packed_stream_cache.PackedStreamHostCache(
        capacity_bytes=4096,
        eviction_policy="lru",
    )
    assert cache._eviction_policy == "lru"


def test_eviction_simulator_uint32_opt_and_s3_fifo_scan_resistance() -> None:
    from mirai.core.models.compressed_weights.packed import eviction_simulator as sim

    layers, experts = sim.encode_trace_keys([0, 300], [1, 1024])
    assert layers.typecode == "I" and experts.typecode == "I"
    assert list(layers) == [0, 300] and list(experts) == [1, 1024]
    with pytest.raises(ValueError):
        sim.encode_trace_keys([-1], [0])
    with pytest.raises(ValueError):
        sim.simulate_belady_opt([(0, 0), (0, 1)], 1, slot_bytes=4, item_sizes=[4, 8])

    # Hot set of 4 items interleaved with a one-hit scan stream.
    hot = [(0, i) for i in range(4)]
    scan = [(1, 100 + i) for i in range(20)]
    trace = hot * 3 + scan + hot * 4 + scan + hot * 4
    reports = sim.compare_eviction_policies(trace, capacity_slots=6, slot_bytes=64)
    assert set(reports) == {"belady_opt", "lru", "scan_resistant", "s3_fifo"}
    assert reports["belady_opt"].misses <= reports["lru"].misses
    assert reports["belady_opt"].misses <= reports["s3_fifo"].misses
    assert reports["s3_fifo"].misses <= reports["lru"].misses

    one = sim.simulate_s3_fifo(trace, capacity_slots=1, slot_bytes=64)
    assert one.policy == "s3_fifo"


def test_s3_fifo_live_cache_admission_promotion_eviction_and_clear() -> None:
    import torch

    cache = packed_stream_cache.PackedStreamHostCache(
        capacity_bytes=16 * 16,  # 4 tensors of 16 bytes each? Use 4 bytes per tensor: 4 float32 -> 16B
        eviction_policy="s3_fifo",
    )
    # Use capacity = 64 bytes -> holds 4 tensors of 4 float32 (16B each).
    cache = packed_stream_cache.PackedStreamHostCache(capacity_bytes=64, eviction_policy="s3_fifo")
    t = lambda v: (torch.full((4,), float(v), dtype=torch.float32),)
    k = lambda i: packed_stream_cache.packed_stream_cache_key("blocks.0.w1", (i,))

    for i in range(4):
        assert cache.put(k(i), t(i)) is True
    # Promote k(0) via repeated hits so S3-FIFO keeps it over cold entries.
    assert cache.get(k(0)) is not None
    assert cache.get(k(0)) is not None
    for i in range(4, 9):
        assert cache.put(k(i), t(i)) is True

    snap = cache.snapshot()
    assert snap["cache_eviction_policy"] == "s3_fifo"
    assert snap["cache_evictions"] > 0
    assert snap["cache_resident_bytes"] <= 64
    assert "cache_s3_small_entries" in snap
    assert cache.get(k(0)) is not None

    cache.clear()
    cleared = cache.snapshot()
    assert cleared["cache_entries"] == 0
    assert cleared["cache_s3_small_entries"] == 0
    assert cleared["cache_s3_main_entries"] == 0
    assert cleared["cache_s3_ghost_entries"] == 0
