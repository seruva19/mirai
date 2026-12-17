"""Contracts for MAGI-2 route capture and layer-scoped packed reads."""

import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
from mirai.core.models.compressed_weights.packed.packed_stream_cache import PackedStreamHostCache
from mirai.core.models.magi2_preview.expert_lookahead import _bounded_head_ids
from mirai.core.models.magi2_preview.layerwise_adapter import Magi2LayerwiseAdapter, _encode_route
from mirai.core.models.magi2_preview.quantized_experts import MAGI2_NF4_GROUP_FIELDS, PackedExpertRangeView


@pytest.mark.parametrize("include", [False, True])
def test_prefetch_trace_preserves_submission_phase_and_demand_counts(tmp_path, include):
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        capture_packed_traffic, packed_phase, packed_row_lifetimes, summarize_packed_traffic,
    )

    path = tmp_path / "packed.safetensors"
    weight = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    save_file({"w": weight}, path)
    with StreamingPackedTensorMapping(path, prefetch_depth=2) as reader:
        with capture_packed_traffic(max_rows=1 + int(include), include_prefetch=include) as trace:
            with packed_phase("forward", 8, 0):
                assert reader.prefetch_slices_to_device("w", [2], device="cpu")
            with packed_phase("replay", 8, 1), reader.borrow_packed_fields(["w"], [2], device="cpu") as values:
                assert torch.equal(values[0], weight[[2]])
        summary = summarize_packed_traffic(trace)
        assert summary["replay"].requests == 1
        assert summary["replay"].storage_bytes == 0
        assert [row.requests for row in packed_row_lifetimes(trace).values()] == [1]
        assert ("forward" in summary) == include
        if include:
            assert summary["forward"].prefetches == 1
            assert summary["forward"].requests == summary["forward"].requested_bytes == 0
            assert summary["forward"].prefetched_storage_bytes == summary["forward"].storage_bytes == 32


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("cache,pages", [(False, False), (True, False), (True, True), (False, True)])
def test_packed_traffic_request_attribution(tmp_path, device, cache, pages):
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        capture_packed_demand, capture_packed_traffic, packed_phase, summarize_packed_traffic,
    )

    path = tmp_path / "secret.safetensors"
    weight = torch.arange(8, dtype=torch.int32)[:, None].expand(8, 256).contiguous()
    save_file({"private_field": weight}, path)
    if pages:
        prepare_packed_pages(path, rows_per_page=2)
    with StreamingPackedTensorMapping(
        path, lossless_pages=pages, cache_expert_slices=cache, cache_capacity_bytes=8192 if cache else 0,
    ) as reader:
        before = reader.snapshot()
        with capture_packed_traffic(max_rows=6) as trace, capture_packed_demand(max_rows=12) as demand:
            for phase in ("forward", "backward"):
                with packed_phase(phase, 1, 2):
                    with reader.borrow_packed_fields(["private_field"], [5, 0, 5], device=device) as values:
                        assert len(trace) == len(demand)
                        if device == "cuda":
                            trace[-1].ready.synchronize()
                        assert torch.equal(values[0].cpu(), weight[[5, 0, 5]])
            with pytest.raises(OverflowError), reader.borrow_packed_fields(["private_field"], [1], device=device):
                pass
        after = reader.snapshot()
        assert [r.request_id for r in trace] == [0, 1]
        assert [r.phase for r in trace] == ["forward", "backward"]
        assert [r.demand for r in trace] == demand[:2]
        assert all(r.layer == 1 and r.microbatch == 2 and r.submitted_ns >= r.started_ns for r in trace)
        assert sum(r.storage_bytes for r in trace) == after["storage_read_bytes"] - before["storage_read_bytes"]
        assert sum(r.h2d_bytes for r in trace) == after["h2d_bytes"] - before["h2d_bytes"]
        assert sum(r.h2d_ops for r in trace) == after["h2d_ops"] - before["h2d_ops"]
        assert bool(trace[0].h2d_bytes) == (device == "cuda")
        assert len(trace[0].reads) == 2 and bool(trace[1].reads) != cache
        assert trace[0].decoded_bytes == (4096 if pages else 0)
        summary = summarize_packed_traffic(trace)
        assert summary["forward"].amplification["requested"] == 1.5
        assert summary["forward"].amplification["decoded"] == (2 if pages else 0)
        assert bool(summary["backward"].amplification["storage"]) != cache
        assert "private_field" not in repr(trace) and "secret" not in repr(trace)
        with reader.borrow_packed_fields(["private_field"], [1], device=device):
            pass
        assert len(trace) == 2


@pytest.mark.parametrize("pages", [False, True])
@pytest.mark.parametrize("include", [False, True])
def test_host_warm_trace_separates_misses_and_physical_overread(tmp_path, pages, include):
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        capture_packed_traffic, packed_phase, packed_row_lifetimes, summarize_packed_traffic,
    )

    path = tmp_path / "warm.safetensors"
    weight = torch.zeros((6, 32), dtype=torch.int32)
    save_file({"w": weight}, path)
    if pages:
        prepare_packed_pages(path, rows_per_page=6)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=4096, cache_expert_slices=True, expert_read_gap_bytes=128, lossless_pages=pages,
    ) as reader:
        reader.get_slices_to_device("w", [2], device="cpu")
        before = reader.snapshot()["storage_read_bytes"]
        with capture_packed_traffic(max_rows=11, include_prefetch=include) as records:
            with packed_phase("backward", 5, 3):
                assert reader.warm_expert_cache({"w": list(range(6))})
            reader._warm_future.result(timeout=5)
            with packed_phase("replay", 4, 0), reader.borrow_packed_fields(["w"], range(6), device="cpu") as values:
                assert torch.equal(values[0], weight)
        summary = summarize_packed_traffic(records)
        assert len(packed_row_lifetimes(records)) == 6
        assert summary["replay"].storage_bytes == 0
        assert ("backward" in summary) == include
        if include:
            warm, demand = records
            assert warm.prefetch and warm.host_warm and not demand.host_warm
            assert (warm.layer, warm.microbatch, warm.demand.rows) == (5, 3, (0, 1, 3, 4, 5))
            assert warm.demand.fields == demand.demand.fields
            assert warm.storage_bytes == reader.snapshot()["storage_read_bytes"] - before
            assert summary["backward"].prefetched_storage_bytes == warm.storage_bytes > 0
            assert warm.decoded_bytes == (768 if pages else 0)
            assert warm.reads[0].payload_bytes == 768
            assert warm.h2d_bytes == 0 and warm.ready is None


@pytest.mark.parametrize("limit", ["max_rows", "max_reads"])
def test_host_warm_trace_reports_overflow_and_restores_worker(tmp_path, limit):
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic

    path = tmp_path / "warm.safetensors"
    save_file({"w": torch.arange(16).reshape(4, 4)}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=1024, cache_expert_slices=True) as reader:
        limits = {"max_rows": 2, "max_reads": 2, "include_prefetch": True}
        limits[limit] = 1
        with pytest.raises(OverflowError, match=limit), capture_packed_traffic(**limits):
            assert reader.warm_expert_cache({"w": [0, 3]})
            reader._warm_future.result(timeout=5)
        assert reader._warm_wave is None
        with capture_packed_traffic(max_rows=2, include_prefetch=True) as fresh:
            assert reader.warm_expert_cache({"w": [0, 3]})
            reader._warm_future.result(timeout=5)
        assert len(fresh) == 1 and fresh[0].storage_bytes == 64


@pytest.mark.parametrize("delta", [0, 2048])
def test_disk_comparison_includes_prefetch_and_preserves_signed_difference(tmp_path, monkeypatch, delta):
    import psutil
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_disk_traffic

    path = tmp_path / "weights.safetensors"
    weight = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    save_file({"w": weight}, path)
    samples = iter((0, delta))

    def counters(*, perdisk, nowrap):
        assert perdisk and not nowrap
        current = next(samples)
        return {name: SimpleNamespace(read_bytes=size) for name, size in (
            ("a", 16 + current), ("b", 32 + current // 2), ("unrelated", 100 * current),
        )}

    with StreamingPackedTensorMapping(path, cache_capacity_bytes=1024, cache_expert_slices=True) as reader:
        monkeypatch.setattr(psutil, "disk_io_counters", counters)
        with capture_packed_disk_traffic(disks=["a", "b"], max_rows=3) as sample:
            assert sample.comparison is None
            assert reader.warm_expert_cache({"w": [1]})
            reader._warm_future.result(timeout=5)
            with reader.borrow_packed_fields(["w"], [1, 2], device="cpu") as fields:
                assert torch.equal(fields[0], weight[[1, 2]])
        assert len(sample.records) == 2
        assert sample.comparison.device_bytes == {"a": delta, "b": delta // 2}
        assert sample.comparison.reader_bytes == 64
        assert sample.comparison.difference_bytes == delta + delta // 2 - 64


def test_disk_comparison_rejects_duplicate_missing_or_reset_devices(monkeypatch):
    import psutil
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_disk_traffic

    for names in ([], ["x", "x"], "xy", [""]):
        with pytest.raises(ValueError), capture_packed_disk_traffic(disks=names, max_rows=1):
            pytest.fail("Invalid disk selection")
    for final in ({}, {"x": SimpleNamespace(read_bytes=3)}):
        samples = iter(({"x": SimpleNamespace(read_bytes=4)}, final))
        monkeypatch.setattr(psutil, "disk_io_counters", lambda samples=samples, **kwargs: next(samples))
        with pytest.raises(RuntimeError, match="unavailable|reset"), capture_packed_disk_traffic(
            disks=["x"], max_rows=1,
        ) as sample:
            pass
        assert sample.comparison is None


def test_packed_traffic_read_limit_restores_worker_and_reader(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic, summarize_packed_traffic

    path = tmp_path / "source.safetensors"
    save_file({"field": torch.arange(16).reshape(4, 4)}, path)
    with StreamingPackedTensorMapping(path, read_workers=1) as reader:
        with pytest.raises(OverflowError, match="max_reads"), capture_packed_traffic(max_rows=4, max_reads=1) as failed:
            with reader.borrow_packed_fields(["field"], [0, 3], device="cpu"):
                pass
        with pytest.raises(ValueError, match="incomplete"):
            summarize_packed_traffic(failed)
        with capture_packed_traffic(max_rows=2) as fresh:
            with reader.borrow_packed_fields(["field"], [0, 3], device="cpu"):
                pass
        assert len(failed[0].reads) == 1
        assert summarize_packed_traffic(fresh)["other"].storage_bytes == 64


def test_packed_demand_capture_is_bounded_and_replay_prices_both_lanes(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        ReplayPlan, capture_packed_demand, choose_replay_plan, replay_packed_demand,
    )

    path = tmp_path / "source.safetensors"
    save_file({"private_field": torch.arange(16, dtype=torch.int32).reshape(4, 4)}, path)
    with StreamingPackedTensorMapping(path) as reader:
        def consume(ids):
            with reader.borrow_packed_fields(["private_field"], ids, device="cpu"):
                pass

        with capture_packed_demand(max_rows=6) as trace:
            consume([0, 1, 0])
            with pytest.raises(OverflowError), capture_packed_demand(max_rows=1):
                consume([2, 3])
            consume([1, 2])
            consume([0])
        consume([3])
    assert len(trace) == 3 and "private_field" not in repr(trace)
    assert all(record.field_rows == (4,) for record in trace)
    times = [8, 8, 8]
    cold = ReplayPlan(0, 0, 16, 16)
    base = replay_packed_demand(trace, times, cold)
    assert (base.requested_bytes, base.unique_bytes, base.adjacent_shared_bytes) == (96, 48, 16)
    assert (base.disk_bytes, base.link_bytes, base.disk_requests, base.total_ms) == (80, 80, 3, 34)
    fast = ReplayPlan(48, 0, 16, 16, lookahead=1)
    selected, estimate = choose_replay_plan(trace, times, [cold, fast], staging_bytes=64)
    assert selected == fast and estimate.total_ms == 28 and estimate.disk_bytes == 48
    assert estimate.peak_staging_bytes == 64 and estimate.peak_live_bytes == 48
    assert estimate.on_time_link_bytes == 48 and estimate.late_link_bytes == 32
    assert choose_replay_plan(trace, times, [cold, fast], staging_bytes=32)[0] == cold
    with pytest.raises(ValueError, match="No replay plan"):
        choose_replay_plan(trace, times, [cold, fast], staging_bytes=64, max_pause_ms=3)
    oracle = replay_packed_demand(trace, times, ReplayPlan(0, 32, 16, 16, policy="next_use", segment_bytes=8))
    assert oracle.disk_bytes == oracle.link_bytes == 48 and oracle.disk_requests == 6
    with pytest.raises(ValueError, match="duration"):
        replay_packed_demand(trace, [0], cold)


def test_staging_pressure_delays_only_the_batches_that_do_not_fit():
    from dataclasses import replace

    from mirai.core.models.compressed_weights.packed.packed_trace import (
        PackedDemand, ReplayPlan, choose_replay_plan, replay_packed_demand,
    )

    trace = [PackedDemand(((0, 8),), rows) for rows in [(0, 1), (2, 3), (4,)]]
    times = [10, 10, 10]
    plan = ReplayPlan(0, 0, 8, 8, lookahead=2, staging_capacity=24, link_batch_ms=1)
    result = replay_packed_demand(trace, times, plan)
    # First batch finishes at 15. The second can start staging only then.
    # The third fits alongside it and completes before its compute slot.
    assert (result.total_ms, result.exposed_ms, result.max_pause_ms) == (40, 10, 5)
    assert (result.link_batches, result.link_ms, result.staging_delays) == (3, 8, 1)
    assert (result.peak_staging_bytes, result.on_time_link_bytes) == (24, 8)
    impossible = replace(plan, staging_capacity=15)
    with pytest.raises(ValueError, match="Single demand"):
        replay_packed_demand(trace, times, impossible)
    assert choose_replay_plan(trace, times, [impossible, plan], staging_bytes=24) == (plan, result)
    cached = replay_packed_demand(trace[:1] * 2, times[:2], replace(plan, device_bytes=16))
    assert (cached.link_batches, cached.link_ms, cached.staging_delays) == (1, 3, 0)
    with pytest.raises(ValueError, match="Staging capacity"):
        replace(plan, staging_capacity=-1)
    with pytest.raises(ValueError, match="Request cost"):
        replace(plan, link_batch_ms=float("nan"))


def test_replay_controls_account_for_competing_disk_and_link_work():
    from dataclasses import replace
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        PackedDemand, ReplayPlan, compare_replay_schedules, replay_packed_demand,
    )

    trace = [PackedDemand(((0, 8),), ids, (8,)) for ids in ((0, 4), (2,))]
    plan = ReplayPlan(0, 0, 8, 8, lookahead=1, segment_bytes=16, staging_capacity=24,
                      disk_busy_ms=((1, 3), (3, 4)), link_busy_ms=((4, 6),))
    result = compare_replay_schedules(trace, [5, 1], plan)
    assert result.configured.disk_blocked_ms == 3
    assert result.configured.link_blocked_ms == 1
    assert result.configured.disk_ms == result.configured.link_ms == 3
    assert result.configured.total_ms == 14
    assert result.demand_only.total_ms == 16
    assert result.known_addresses == result.configured
    assert result.relaxed_minimum_ms == 11
    assert result.full_scan.total_ms == 21
    assert (result.full_scan.disk_requests, result.full_scan.disk_bytes, result.full_scan.link_bytes) == (8, 128, 24)
    limited = compare_replay_schedules(trace, [5, 1], replace(plan, staging_capacity=16))
    assert limited.known_addresses.total_ms == limited.demand_only.total_ms
    cached = compare_replay_schedules(trace[:1] * 2, [5, 1], replace(plan, host_bytes=16, staging_capacity=32))
    assert cached.full_scan.disk_bytes == 64
    assert cached.full_scan.link_bytes == 32
    for bad in (((-1, 2),), ((1, 1),), ((1, 4), (3, 6)), ((0, float("inf")),)):
        with pytest.raises(ValueError, match="Busy intervals"):
            replace(plan, disk_busy_ms=bad)
    for bad in ((), (3,), (10, 4)):
        with pytest.raises(ValueError, match="physical row count"):
            replay_packed_demand([replace(trace[0], field_rows=bad)], [1], replace(plan, full_scan=True))


def test_replay_schedule_bound_survives_cache_churn_and_busy_intervals():
    import random
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        PackedDemand, ReplayPlan, compare_replay_schedules,
    )

    rng = random.Random(42)
    for _ in range(60):
        trace = [PackedDemand(((0, 8), (1, 4)), tuple(rng.choices(range(6), k=3)), (6, 6)) for _ in range(12)]
        plan = ReplayPlan(rng.randrange(64), rng.randrange(64), 8, 16, lookahead=rng.randrange(4),
                          policy=rng.choice(("lru", "value", "next_use")), staging_capacity=48,
                          disk_busy_ms=((0, 1), (6, 10)), link_busy_ms=((2, 4), (10, 14)))
        result = compare_replay_schedules(trace, [rng.randrange(6) for _ in trace], plan)
        assert result.relaxed_minimum_ms <= result.known_addresses.total_ms
        assert result.known_addresses.total_ms <= result.configured.total_ms <= result.demand_only.total_ms
        assert result.configured.disk_bytes <= result.full_scan.disk_bytes
        assert result.configured.total_ms <= result.full_scan.total_ms


def test_offline_value_policy_prefers_more_saved_requests_per_byte():
    from mirai.core.models.compressed_weights.packed.packed_trace import PackedDemand, ReplayPlan, replay_packed_demand

    big = PackedDemand(((0, 16),), (0,))
    small = PackedDemand(((1, 4),), (0,))
    trace = [big, small, big, small, small]
    estimates = [
        replay_packed_demand(trace, [0] * len(trace), ReplayPlan(16, 0, 16, 16, policy=policy, disk_request_ms=2))
        for policy in ("next_use", "value")
    ]
    assert estimates[0].disk_bytes == 24
    assert estimates[1].disk_bytes == 36
    assert estimates[1].disk_requests == 3
    assert estimates[1].late_link_bytes == estimates[1].link_bytes


def test_lossless_pages_roundtrip_clustering_and_resume(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_pages import (
        PackedPageReader, cluster_page_order, page_cost, prepare_packed_pages,
    )

    path = tmp_path / "pages.safetensors"
    values = {"codes": torch.randint(0, 256, (8, 1024), dtype=torch.uint8, generator=torch.Generator().manual_seed(7)),
              "scale": torch.ones((8, 256), dtype=torch.bfloat16)}
    save_file(values, path)
    order = cluster_page_order(4, [[3, 0], [3, 0], [1, 2], [3]])
    assert order == (3, 0, 1, 2)
    with pytest.raises(FileNotFoundError):
        StreamingPackedTensorMapping(path, lossless_pages=True)
    with pytest.raises(ValueError, match="permutation"):
        prepare_packed_pages(path, rows_per_page=2, order=[0, 0, 1, 2])
    output = prepare_packed_pages(path, rows_per_page=2, order=order)
    saved = output.stat().st_mtime_ns
    assert prepare_packed_pages(path, rows_per_page=2, order=order) == output
    assert output.stat().st_mtime_ns == saved
    with pytest.raises(ValueError, match="differs"):
        prepare_packed_pages(path, rows_per_page=1)
    with StreamingPackedTensorMapping(
        path, lossless_pages=True, cache_expert_slices=True, cache_capacity_bytes=8192,
    ) as reader:
        physical = reader._shards[path.name]
        assert isinstance(physical, PackedPageReader)
        assert sum(stored < raw for _, _, raw, stored, _ in physical.pages) == 4
        physical_order = [page[0] for page in sorted(physical.pages, key=lambda page: page[1])]
        assert physical_order == [
            reader._region(name).offset + group * 2 * tensor[0].numel() * tensor.element_size()
            for group in order for name, tensor in sorted(values.items())
        ]
        ids = [7, 0, 5, 1, 7]
        for key, tensor in values.items():
            assert torch.equal(reader.get_slices_to_device(key, ids, device="cpu"), tensor[ids])
            assert torch.equal(reader[key], tensor)
        buffers = [memoryview(bytearray(3)), memoryview(bytearray(7))]
        offset = physical.starts[0]
        counts = physical.readinto_batch([(buffers[0], offset + 5), (buffers[1], offset + 1)])
        assert counts == [physical.pages[0][3], 0]
        assert bytes(buffers[0]) == bytes(buffers[1][4:])
        stats = reader.snapshot()
        assert stats["page_source_validation_bytes"] == 8 * (1024 + 512)
        assert stats["page_compressed_reads"] and stats["page_raw_reads"]
        assert stats["page_payload_bytes"] < stats["page_decoded_bytes"]
        assert stats["storage_read_bytes"] == (
            stats["page_source_validation_bytes"] + stats["page_payload_bytes"] + stats["metadata_read_bytes"]
        )
    cost = page_cost(1000, 500, disk_bytes_per_ms=100, decode_bytes_per_ms=250)
    assert (cost.raw_ms, cost.serial_ms, cost.pipelined_ms) == (10, 9, 5)


def test_lossless_field_bundles_share_row_windows_across_page_splits(tmp_path, monkeypatch):
    from mirai.core.models.compressed_weights.packed import packed_pages

    monkeypatch.setattr(packed_pages, "_LIMIT", 32)
    path = tmp_path / "bundled.safetensors"
    values = {name: torch.arange(5 * width, dtype=torch.int32).reshape(5, width)
              for name, width in (("codes", 5), ("offset", 1), ("scale", 2), ("wide", 9))}
    values["shared"] = torch.arange(2)
    save_file(values, path)
    for fields in (("codes",), ("codes", "codes"), ("codes", "shared"), ("codes", "absent")):
        with pytest.raises(ValueError):
            packed_pages.prepare_packed_pages(path, field_bundles=[fields])
    opts = dict(rows_per_page=3, field_bundles=[("wide", "scale"), ("codes", "offset")], order=[1, 0])
    output = packed_pages.prepare_packed_pages(path, **opts)
    assert packed_pages.prepare_packed_pages(path, **opts) == output
    with StreamingPackedTensorMapping(path, lossless_pages=True) as reader:
        physical = reader._shards[path.name]
        regions = {name: reader._region(name) for name in values}
        observed = []
        for logical, _, size, _, _ in sorted(physical.pages, key=lambda page: page[1]):
            name, region = next((name, r) for name, r in regions.items() if r.offset <= logical < r.offset + r.nbytes)
            observed.append((name, logical - region.offset, size))
        assert observed == [
            ("wide", 108, 32), ("wide", 140, 32), ("wide", 172, 8), ("scale", 24, 16),
            ("codes", 60, 20), ("codes", 80, 20), ("offset", 12, 8),
            ("wide", 0, 32), ("wide", 32, 32), ("wide", 64, 32), ("wide", 96, 12), ("scale", 0, 24),
            ("codes", 0, 20), ("codes", 20, 20), ("codes", 40, 20), ("offset", 0, 12), ("shared", 0, 16),
        ]
        for name, tensor in values.items():
            assert torch.equal(reader[name], tensor)
            if name != "shared":
                for ids in ([4, 1, 3, 0, 4], [3, 2, 1]):
                    assert torch.equal(reader.get_slices_to_device(name, ids, device="cpu"), tensor[ids])


def test_lossless_warm_reads_scan_modules_in_both_directions(tmp_path, monkeypatch):
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages
    from mirai.core.moe.runtime.training_prefetch import BackwardExpertOraclePrefetcher

    path = tmp_path / "layers.safetensors"
    bundles = [[f"block.layers.{i}.moe:{name}" for name in ("scale", "codes")] for i in range(3)]
    values = {key: torch.arange(24, dtype=torch.int32).reshape(6, 4) + i * 100
              for i, key in enumerate(key for fields in bundles for key in fields)}
    save_file(values, path)
    with pytest.raises(ValueError, match="bundle_major"):
        prepare_packed_pages(path, bundle_major=True)
    prepare_packed_pages(path, rows_per_page=2, order=[2, 0, 1], field_bundles=bundles, bundle_major=True)
    with StreamingPackedTensorMapping(
        path, lossless_pages=True, cache_capacity_bytes=8192, cache_expert_slices=True,
    ) as reader:
        shard = reader._shards[path.name]
        seen = []
        decode = shard.decode

        def capture(page):
            seen.append(page[1])
            return decode(page)

        monkeypatch.setattr(shard, "decode", capture)
        offsets = sorted(page[1] for page in shard.pages)
        requests = [{key: [4, 0, 2, 1] for key in reversed(fields)} for fields in bundles]
        for backward in (False, True):
            reader.invalidate_cache()
            seen.clear()
            if backward:
                oracle = BackwardExpertOraclePrefetcher(reader, depth=3, budget_bytes=4096)
                for i, fields in enumerate(requests):
                    oracle.record(i, fields)
                oracle._prefetch_for_backward(3)
            else:
                assert reader.warm_expert_cache({key: ids for fields in requests for key, ids in fields.items()})
            reader._warm_future.result(timeout=5)
            order = (2, 1, 0) if backward else (0, 1, 2)
            expected = [addr for layer in order for addr in offsets[layer * 6:layer * 6 + 6]]
            assert seen == expected
            for key, tensor in values.items():
                ids = [2, 1, 4, 0, 2]
                assert torch.equal(reader.get_slices_to_device(key, ids, device="cpu"), tensor[ids])
            assert seen == expected


def test_page_compression_charges_concurrent_gemm_and_preserves_payload(tmp_path):
    from dataclasses import replace

    from mirai.core.models.compressed_weights.packed.packed_pages import (
        OverlappedPageCompression, PageCost, page_cost, prepare_packed_pages,
    )

    cost = page_cost(1000, 500, disk_bytes_per_ms=100, decode_bytes_per_ms=250)
    assert cost.with_gemm(raw_gemm_ms=7, decode_gemm_ms=8) == PageCost(10, 9, 8)
    assert cost.with_gemm(raw_gemm_ms=7, decode_gemm_ms=12) == PageCost(10, 12, 12)
    policy = OverlappedPageCompression(rates=(1024, 4096), raw_gemm_ms_per_mib=256, decode_gemm_ms_per_mib=512)
    with pytest.raises(ValueError, match="calibrated"):
        replace(policy, rates=None)
    with pytest.raises(ValueError, match="boolean"):
        replace(policy, pipelined=1)
    for bad in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="GEMM"):
            replace(policy, decode_gemm_ms_per_mib=bad)

    path = tmp_path / "overlap.safetensors"
    # The second half repeats incompressible bytes. Decode alone costs 80%
    # of raw I/O, so only inter-page overlap can justify compression.
    half = torch.randint(0, 256, (4096,), dtype=torch.uint8, generator=torch.Generator().manual_seed(7))
    repeated = half.repeat(2).reshape(1, -1)
    partial = replace(policy, rates=(1024, 1280))
    policies = {
        "normal": policy, "contended": replace(policy, decode_gemm_ms_per_mib=1300),
        "hidden": replace(policy, raw_gemm_ms_per_mib=1200, decode_gemm_ms_per_mib=1200),
        "serial": partial, "pipelined": replace(partial, pipelined=True),
    }
    save_file({name: repeated.clone() for name in policies}, path)
    prepare_packed_pages(path, field_compression=policies)
    with pytest.raises(ValueError, match="differs"):
        prepare_packed_pages(path, field_compression={**policies, "contended": policy})
    with StreamingPackedTensorMapping(path, lossless_pages=True) as reader:
        for name in policies:
            region = reader._region(name)
            page, = reader._shards[path.name].covering_pages(region.offset, region.nbytes)
            assert (page[3] < page[2]) == (name in {"normal", "pipelined"})
            assert torch.equal(reader[name], repeated)


def test_lossless_field_compression_selects_codec_per_page_and_verifies_resume(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_pages import PageCompression, prepare_packed_pages

    path = tmp_path / "policies.safetensors"
    values = {name: torch.zeros((4, 1024), dtype=dtype) for name, dtype in (
        ("scale", torch.float32), ("bf16", torch.bfloat16), ("mask", torch.bool), ("codes", torch.uint8),
    )}
    values["codes"][2:] = torch.randint(0, 256, (2, 1024), generator=torch.Generator().manual_seed(7),
                                       dtype=torch.uint8)
    save_file(values, path)
    with pytest.raises(ValueError, match="level"):
        PageCompression(level=10)
    with pytest.raises(ValueError, match="Unknown"):
        prepare_packed_pages(path, field_compression={"absent": PageCompression()})
    policies = {"scale": PageCompression(level=5, rates=(100, 1000)), "bf16": PageCompression(rates=(1000, 100)),
                "codes": PageCompression(min_saving=0.25)}
    opts = dict(rows_per_page=2, min_saving=1)
    output = prepare_packed_pages(path, **opts, field_compression=policies)
    assert prepare_packed_pages(path, **opts, field_compression=dict(reversed(list(policies.items())))) == output
    with pytest.raises(ValueError, match="differs"):
        prepare_packed_pages(path, **opts, field_compression={**policies, "scale": PageCompression(level=6)})
    with StreamingPackedTensorMapping(path, lossless_pages=True) as reader:
        physical = reader._shards[path.name]
        for key, expected in {"scale": [True, True], "bf16": [False, False],
                              "mask": [False, False], "codes": [True, False]}.items():
            region = reader._region(key)
            assert [p[3] < p[2] for p in physical.covering_pages(region.offset, region.nbytes)] == expected
            assert torch.equal(reader[key], values[key])


def test_lossless_pages_resume_after_interrupted_shard_and_gate_by_decode_cost(tmp_path, monkeypatch):
    from mirai.core.models.compressed_weights.packed import packed_pages

    sources = [tmp_path / f"{index}.safetensors" for index in range(2)]
    for path in sources:
        save_file({"w": torch.zeros((6, 1024), dtype=torch.uint8)}, path)
    options = dict(rows_per_page=2, rates=(1000, 100))
    first = packed_pages.prepare_packed_pages(sources[0], **options)
    original = first.stat().st_mtime_ns
    compress = packed_pages.zlib.compress
    calls = []

    def interrupt(data, level):
        calls.append(len(data))
        if len(calls) == 2:
            raise OSError("conversion interrupted")
        return compress(data, level)

    with monkeypatch.context() as patch:
        patch.setattr(packed_pages.zlib, "compress", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            packed_pages.prepare_packed_pages(sources[1], **options)
    assert not packed_pages._sidecar(sources[1]).exists()
    for path in sources:
        packed_pages.prepare_packed_pages(path, **options)
        with StreamingPackedTensorMapping(path, lossless_pages=True) as reader:
            assert reader["w"].count_nonzero() == 0
            assert reader.snapshot()["page_raw_reads"] == 3
            assert not reader.snapshot()["page_compressed_reads"]
    assert first.stat().st_mtime_ns == original


@pytest.mark.parametrize("damage", ["source", "payload", "index", "version"])
def test_lossless_pages_fail_closed_on_damage(tmp_path, damage):
    from mirai.core.models.compressed_weights.packed.packed_pages import _FOOTER, prepare_packed_pages

    source = tmp_path / "source.safetensors"
    save_file({"w": torch.zeros((5, 512), dtype=torch.int32)}, source)
    sidecar = prepare_packed_pages(source)
    target = source if damage == "source" else sidecar
    raw = bytearray(target.read_bytes())
    raw[{"payload": 0, "source": -1, "index": -_FOOTER.size - 1, "version": -_FOOTER.size}[damage]] ^= 1
    target.write_bytes(raw)
    with pytest.raises(ValueError, match="checksum|packed page|compressed"):
        with StreamingPackedTensorMapping(source, lossless_pages=True) as reader:
            reader.get_slices_to_device("w", [0], device="cpu")
    if damage != "source":
        with StreamingPackedTensorMapping(source) as reader:
            assert reader["w"].count_nonzero() == 0


def test_oracle_budget_covers_heads_and_redistributes_spare_capacity():
    ids = _bounded_head_ids(tuple(range(3072)), 256, 64)
    assert len(set(ids)) == 64
    assert {i // 256 for i in ids} == set(range(12))
    assert _bounded_head_ids((1, 4, 5, 6, 7), 4, 4) == (1, 4, 5, 6)
    assert _bounded_head_ids((1, 7), 4, 4) == (1, 7)


@pytest.mark.parametrize("width,dtype", [(256, torch.uint8), (257, torch.int16), (32769, torch.int32)])
def test_route_storage_preserves_order_duplicates_and_head_offsets(width, dtype):
    ids = torch.tensor([[[width - 1, 0], [1, 0]], [[0, 0], [width - 1, 0]]])
    encoded, active = _encode_route(ids, width)
    assert encoded.dtype == dtype
    assert torch.equal(encoded.long(), ids)
    assert active.tolist() == [0, 1, width - 1, width, 2 * width - 1]
    with pytest.raises(RuntimeError):
        _encode_route(torch.tensor([[[width]]]), width)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [256, 257, 32769])
def test_route_presence_preserves_width_and_rejects_wrapped_ids(width):
    from mirai.core.models.magi2_preview.layerwise_adapter import _RouteCapture

    ids = torch.tensor([[[width - 1, 0, 0]], [[0, 1, width - 1]]], device="cuda")
    pending = _RouteCapture.stage(ids, width, True)
    assert pending.indices.is_pinned() and pending.presence.is_pinned()
    encoded, active = pending.resolve(width)
    assert not encoded.is_pinned()
    assert torch.equal(encoded.long(), ids.cpu())
    assert active.tolist() == [0, width - 1, width, width + 1, 2 * width - 1]
    for bad in (-1, width, 2**32):
        ids[0, 0, 0] = bad
        with pytest.raises(RuntimeError, match="head-local"):
            _RouteCapture.stage(ids, width, True).resolve(width)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("compact", [False, True])
def test_joint_route_reservation_covers_staging_and_returns_only_scratch(device, compact):
    from mirai.core.models.magi2_preview.layerwise_adapter import _RouteCapture, _route_capture_bytes
    from mirai.core.training.runtime.layerwise_microbatch import LayerwiseBoundaryStore, route_capture_reservation

    ids = torch.tensor([[[1, 0], [1, 0]], [[0, 0], [2, 0]]], device=device)
    aliases = torch.arange(8, device=device)
    size = _route_capture_bytes(ids, 4, compact, aliases, True)
    changes = []
    store = LayerwiseBoundaryStore(num_layers=2, window=1, joint_host_ram_budget_bytes=size * 2,
                                   on_weight_cache_budget_change=changes.append)
    with store.route_capture_scope():
        captures = [_RouteCapture.stage(ids, 4, compact, aliases=aliases, history=True) for _ in range(2)]
        assert changes == [size, 0]
        indices = [capture.resolve(4)[0] for capture in captures]
        assert all(torch.equal(index.long(), ids.cpu()) for index in indices)
        assert size >= captures[0].indices.nbytes + indices[0].nbytes + (10 if compact and device == "cuda" else 0)
        del captures
        store.retain_replay(1, indices)
    assert store.peak_route_capture_bytes == 2 * size
    assert changes[-1] == 2 * size - sum(index.nbytes for index in indices)
    store.release_replay(1)
    with pytest.raises(ValueError, match="routing capture exceeded"), store.route_capture_scope():
        _RouteCapture.stage(ids.repeat(1, 100, 1), 4, compact)
    assert changes[-1] == 2 * size and route_capture_reservation.get() is None


def test_schedule_replacement_wrap_and_failed_multi_victim_admission():
    a, b, c, d = [("slice", "w", (i,)) for i in range(4)]
    cache = PackedStreamHostCache(3, eviction_policy="schedule_opt")
    one = (torch.zeros(1, dtype=torch.uint8),)
    for key in (a, b, c):
        assert cache.put(key, one)
    cache.set_access_schedule([a, b, a, d, c])
    cache.get(a)
    cache.get(b)
    with cache.reservation([c]):
        assert not cache.put(d, (torch.ones(3, dtype=torch.uint8),))
        assert all(cache.contains(k) for k in (a, b, c))
    cache.set_access_schedule([a, d, b, d, c])
    cache.get(a)
    assert cache.get(d) is None
    assert cache.put(d, one)
    assert not cache.contains(a)
    cache.clear()
    assert cache.put(c, one)
    for _ in range(500):
        assert cache.get(c) is not None
    assert len(cache._victims) <= 66


def test_warmup_uses_smallest_gaps_and_does_not_cache_overread(tmp_path):
    source = torch.arange(24, dtype=torch.int32).reshape(12, 2)
    path = tmp_path / "weights.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=1024, cache_expert_slices=True, expert_read_gap_bytes=16,
    ) as reader:
        ids = (0, 1, 4, 5, 7, 8, 10, 11)
        assert reader.warm_expert_cache({"w": ids})
        reader._warm_future.result(timeout=5)
        before = reader.snapshot()
        assert before["merged_read_requests_saved"] == 2
        assert before["merged_read_extra_bytes"] == 16
        assert before["cache_entries"] == len(ids)
        assert before["read_ops"] == 2
        actual = reader.get_slices_to_device("w", ids, device="cpu")
        assert torch.equal(actual, source[list(ids)])
        assert reader.snapshot()["read_ops"] == 2


@pytest.mark.parametrize("new_step", [False, True])
@pytest.mark.parametrize("tail", [0, 3])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_host_head_survives_backward_pressure_until_forward(tmp_path, new_step, tail, device):
    from mirai.core.training.runtime.layerwise_microbatch import RoutingRecord, build_backward_oracle_plan

    path = tmp_path / "head.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    key = "block.layers.2.W_gate_nf4"
    save_file({key: source, "cold": source.clone()}, path)
    record = RoutingRecord(layer_idx=2, microbatch_idx=0, union_experts=frozenset({3}))
    plan = build_backward_oracle_plan([[], [], [record]], num_layers=3, vram_tail_layers=tail)

    def run(policy, depth):
        with StreamingPackedTensorMapping(
            path, cache_capacity_bytes=64, cache_expert_slices=True, cache_eviction=policy,
        ) as reader:
            fixture, _ = _adapter(reader, "cpu")
            pipeline, trainer = fixture.pipeline, fixture.trainer
            pipeline._packed_stream_cache_eviction = policy
            trainer.config.training.layerwise_host_head_layers = depth
            trainer.config.training.layerwise_scoped_weight_borrow = False
            adapter = Magi2LayerwiseAdapter(pipeline, trainer)
            adapter.begin_window_forward(not new_step)
            adapter.set_backward_oracle_plan(plan)
            for layer in (2, 1, 0):
                with adapter.enter_layer_residency(layer, plan.active_experts_for(layer)):
                    if layer == 2:
                        reader.get_slices_to_device(key, [3], device="cpu")
                    else:
                        for _ in range(2):
                            reader.get_slices_to_device("cold", [layer], device="cpu")
            if new_step:
                adapter.release_step_leases()
                assert "cache_tail_protected_keys" not in reader.snapshot()
                adapter = Magi2LayerwiseAdapter(pipeline, trainer)
            adapter.begin_window_forward(False)
            assert bool(reader.snapshot().get("cache_tail_protected_keys")) == bool(depth)
            before = reader.snapshot()
            with adapter.enter_layer_residency(2), reader.borrow_packed_fields([key], [3], device=device) as values:
                assert torch.equal(values[0].cpu(), source[[3]])
            after = reader.snapshot()
            delta = after["read_bytes"] - before["read_bytes"]
            assert after["storage_read_bytes"] - before["storage_read_bytes"] == delta
            assert after["h2d_bytes"] - before["h2d_bytes"] == (32 if device == "cuda" else 0)
            assert not adapter._turnaround and "cache_tail_protected_keys" not in reader.snapshot()
            assert reader.snapshot()["cache_peak_bytes"] <= 64
            assert torch.equal(reader.get_slices_to_device(key, [7], device="cpu"), source[[7]])
            adapter.release_step_leases()
            return delta

    assert run("lru", 0) == run("scan_resistant", 0) == 32
    assert run("scan_resistant", 3) == 0


def test_scan_filter_uses_demand_history_and_releases_backward_tail(tmp_path):
    from mirai.core.training.runtime.layerwise_microbatch import RoutingRecord, build_backward_oracle_plan

    path = tmp_path / "scan.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    key = "block.layers.2.W_gate_nf4"
    save_file({key: source, "cold": source.clone()}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=32, cache_expert_slices=True, cache_eviction="scan_resistant",
    ) as reader:
        adapter, _ = _adapter(reader, "cpu")
        adapter.pipeline._packed_stream_cache_eviction = "scan_resistant"
        adapter._scoped_weight_borrow = False
        reader.get_slices_to_device("cold", [0], device="cpu")
        for _ in range(2):
            assert reader.warm_expert_cache({"cold": (1,)})
            reader._warm_future.result(timeout=5)
        assert reader.snapshot()["cache_ghost_entries"] == 0
        reader.get_slices_to_device("cold", [1], device="cpu")
        assert reader._cache.contains(("slice", "cold", (0,)))
        reader.get_slices_to_device("cold", [1], device="cpu")
        assert reader._cache.contains(("slice", "cold", (1,)))
        record = RoutingRecord(layer_idx=2, microbatch_idx=0, union_experts=frozenset({3}))
        plan = build_backward_oracle_plan([[], [], [record]], num_layers=3, vram_tail_layers=1)
        adapter.set_backward_oracle_plan(plan)
        with adapter.enter_layer_residency(2, record.union_experts):
            assert reader.snapshot()["cache_tail_protected_keys"] > 0
            reader.get_slices_to_device(key, [3], device="cpu")
            assert reader._cache.contains(("slice", key, (3,)))
        assert not adapter._turnaround and "cache_tail_protected_keys" not in reader.snapshot()
        adapter.set_backward_oracle_plan(plan)
        adapter.release_step_leases()
        assert "cache_tail_protected_keys" not in reader.snapshot()


def test_backward_schedule_tracks_consumers_instead_of_speculation(tmp_path):
    from mirai.core.training.runtime.layerwise_microbatch import RoutingRecord, build_backward_oracle_plan

    path = tmp_path / "scheduled.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    key = "block.layers.2.W_gate_nf4"
    save_file({key: source, "cold": source.clone()}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=64, cache_expert_slices=True, cache_eviction="schedule_opt",
    ) as reader:
        adapter, _ = _adapter(reader, "cpu")
        adapter.pipeline._packed_stream_cache_eviction = "schedule_opt"
        adapter.pipeline.transformer.block = SimpleNamespace(layers=[None] * 3)
        adapter._scoped_weight_borrow = False
        record = RoutingRecord(layer_idx=2, microbatch_idx=0, union_experts=frozenset({0, 1}))
        plan = build_backward_oracle_plan([[], [], [record]], num_layers=3)
        adapter.set_backward_oracle_plan(plan)
        assert reader.snapshot()["cache_scheduled_fields"] == 12
        reader.get_slices_to_device(key, [0, 1], device="cpu")
        reader.get_slices_to_device("cold", [2], device="cpu")
        assert reader.snapshot()["cache_opt_skips"] == 1
        with adapter.enter_layer_residency(2, record.union_experts):
            assert torch.equal(reader.get_slices_to_device(key, [1, 0], device="cpu"), source[[1, 0]])
        reader.get_slices_to_device("cold", [2], device="cpu")
        assert reader.snapshot()["cache_evictions"] == 1
        adapter.release_step_leases()
        assert "cache_scheduled_fields" not in reader.snapshot()


@pytest.mark.parametrize("policy", ["lru", "schedule_opt", "pinned_fraction"])
def test_forward_soft_reservation_limits_only_speculation(tmp_path, policy):
    path = tmp_path / "protected.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    key = "block.layers.2.W_gate_nf4"
    save_file({key: source, "next": source.clone()}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=64, cache_expert_slices=True, cache_eviction=policy,
    ) as reader:
        adapter, _ = _adapter(reader, "cpu")
        with pytest.raises(RuntimeError, match="abort"):
            with adapter.enter_layer_residency(2):
                reader.get_slices_to_device(key, [0, 1], device="cpu")
                assert reader.warm_expert_cache({"next": (0, 1)})
                reader._warm_future.result(timeout=5)
                assert reader.snapshot()["speculative_warm_failed"] == 0
                assert all(reader._cache.contains(("slice", key, (i,))) for i in (0, 1))
                if policy != "pinned_fraction":
                    reader.limit_weight_cache(32)
                    assert reader.snapshot()["cache_resident_bytes"] == 32
                assert torch.equal(reader.get_slices_to_device("next", [2], device="cpu"), source[[2]])
                raise RuntimeError("abort")
        assert not reader._cache._active_fields


@pytest.mark.parametrize("policy", ["lru", "schedule_opt", "pinned_fraction"])
def test_device_copies_displace_only_under_pressure_and_charge_returns(policy):
    cache = PackedStreamHostCache(8, eviction_policy=policy)
    a, b, c, d = [("slice", "w", (i,)) for i in range(4)]
    row = (torch.ones(1),)
    if policy == "schedule_opt":
        cache.set_layer_schedule({"next": (1, frozenset({1}))})
    assert cache.put(a, row) and cache.put(b, row)
    with cache.device_copies([b, b]):
        assert cache.contains(a) and cache.contains(b)
        with cache.device_copies([b]):
            assert cache.snapshot()["cache_scoped_device_rows"] == 1
        assert cache.put(c, row) and cache.contains(a) and not cache.contains(b)
    assert cache.snapshot()["cache_displaced_host_bytes"] == 4
    assert cache.put(b, row)
    assert cache.snapshot()["cache_displaced_reload_bytes"] == 4
    with cache.device_copies([b]):
        assert cache.put(d, row)
        assert cache.contains(b) and not cache.contains(c)
    assert cache.snapshot()["cache_scoped_device_rows"] == 0


def test_device_copies_respect_reservations_tail_schedule_and_generation():
    a, b, c = [("slice", "w", (i,)) for i in range(3)]
    row = (torch.ones(1),)
    for mode in ("reserve", "tail", "schedule", "pinned"):
        policy = {"schedule": "schedule_opt", "pinned": "pinned_fraction"}.get(mode, "lru")
        cache = PackedStreamHostCache(8, eviction_policy=policy, pinned_fraction=0.5)
        assert cache.put(a, row) and cache.put(b, row)
        with cache.device_copies([a]):
            if mode == "tail":
                cache.set_tail_protected_keys([a])
            if mode == "schedule":
                cache.set_layer_schedule({"w": (1, frozenset({0}))})
            if mode == "reserve":
                token = cache.reserve([a])
            assert cache.put(c, row) and cache.contains(a)
            if mode == "reserve":
                cache.release(token)
    cache = PackedStreamHostCache(8)
    cache.put(a, row)
    with cache.device_copies([a]):
        cache.clear()
        cache.put(b, row)
        cache.put(a, row)
        with cache.device_copies([a]):
            cache.limit_capacity(4)
            assert cache.contains(b) and not cache.contains(a)
    assert cache.snapshot()["cache_scoped_device_rows"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_device_copy_pressure_preserves_owned_cuda_data_and_cleans_up(tmp_path):
    path = tmp_path / "device.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=64, cache_expert_slices=True) as reader:
        adapter, _ = _adapter(reader, "cuda")
        adapter._reuse_bytes = 32
        adapter._prefer_device = True
        adapter._scoped_weight_borrow = False
        reader.get_slices_to_device("w", [0], device="cpu")
        with pytest.raises(RuntimeError, match="abort"), adapter.enter_layer_residency(2):
            with reader.borrow_packed_fields(["w"], [1], device="cuda") as values:
                assert torch.equal(values[0].cpu(), source[[1]])
            assert reader.snapshot()["cache_scoped_device_rows"] == 1
            reader.get_slices_to_device("w", [2], device="cpu")
            assert reader._cache.contains(("slice", "w", (0,)))
            assert not reader._cache.contains(("slice", "w", (1,)))
            with reader.borrow_packed_fields(["w"], [1], device="cuda") as values:
                assert torch.equal(values[0].cpu(), source[[1]])
            assert reader.snapshot()["read_ops"] == 3
            raise RuntimeError("abort")
        assert reader.snapshot()["cache_scoped_device_rows"] == 0
        assert torch.equal(reader.get_slices_to_device("w", [1], device="cpu"), source[[1]])
        assert reader.snapshot()["cache_displaced_reload_bytes"] == 32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("case", ["fast", "tie", "slow", "busy", "other_stream", "invalidate", "partial"])
def test_costed_device_returns_respect_ownership_and_readiness(tmp_path, monkeypatch, shared, case):
    from contextlib import nullcontext

    path = tmp_path / "device.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=64, cache_expert_slices=True, share_host_runs=shared,
    ) as reader:
        adapter, _ = _adapter(reader, "cuda")
        adapter._reuse_bytes = 64
        adapter._prefer_device = True
        adapter._return_costs = (1, {"tie": 1, "slow": 0.5}.get(case, 2), 0, 0)
        adapter._scoped_weight_borrow = False
        with adapter.enter_layer_residency(2):
            with reader.borrow_packed_fields(["w"], [1, 2], device="cuda") as values:
                assert torch.equal(values[0].cpu(), source[[1, 2]])
            assert reader.snapshot().get("cache_scoped_device_rows", 0) == (0 if case in {"tie", "slow"} else 2)
            reader.get_slices_to_device("w", [4, 5], device="cpu")
            assert not reader._cache.contains(("slice", "w", (1,)))
            if case == "invalidate":
                reader.invalidate_cache()
            if case == "busy":
                monkeypatch.setattr(torch.cuda.Stream, "query", lambda _: False)
            rows = [2, 3] if case == "partial" else [1, 2]
            before = reader.snapshot()["read_bytes"]
            with torch.cuda.stream(torch.cuda.Stream()) if case == "other_stream" else nullcontext():
                actual = reader.get_slices_to_device("w", rows, device="cpu")
            assert torch.equal(actual, source[rows])
            stats = reader.snapshot()
            assert stats["read_bytes"] - before == (0 if case == "fast" else 64)
            assert stats.get("cache_d2h_return_bytes", 0) == (64 if case == "fast" else 0)
            assert stats.get("cache_d2h_return_ops", 0) == int(case == "fast")
        assert reader.snapshot().get("cache_scoped_device_rows", 0) == 0


def test_host_limit_respects_active_users_and_restores_ceiling():
    keys = [("slice", "w", (i,)) for i in range(3)]
    cache = PackedStreamHostCache(3)
    for key in keys:
        assert cache.put(key, (torch.ones(1, dtype=torch.uint8),))
    with cache.reservation(keys[:1]):
        with pytest.raises(RuntimeError, match="Reserved"):
            cache.limit_capacity(0)
        assert cache.snapshot()["cache_entries"] == 3
        cache.limit_capacity(1)
        assert cache.contains(keys[0])
        assert cache.snapshot()["cache_resident_bytes"] == 1
    cache.limit_capacity(0)
    assert not cache.enabled
    assert cache.snapshot()["cache_resident_bytes"] == 0
    cache.limit_capacity(10)
    assert cache.capacity_bytes == 3
    cache.limit_capacity(None)
    assert cache.capacity_bytes == 3


def test_pinned_queue_respects_tail_reservations_and_vram():
    cache = PackedStreamHostCache(3, eviction_policy="pinned_fraction", pinned_fraction=0.4,
                                  exclusive_vram=True)
    a, b, c, d = [("slice", "w", (i,)) for i in range(4)]
    one = (torch.zeros(1, dtype=torch.uint8),)
    for key in (a, b, c):
        assert cache.put(key, one)
    cache.set_tail_protected_keys([b])
    with cache.reservation([c]):
        assert cache.put(d, one)
        assert not cache.contains(b)
        cache.mark_vram_resident([c])
    assert not cache.contains(c)
    assert cache.put(b, one)
    assert cache.contains(a)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_packed_rows_are_owned_bounded_and_layer_local(tmp_path, device):
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "rows.safetensors"
    save_file({"block.layers.2.w": source}, path)
    with StreamingPackedTensorMapping(path) as reader:
        adapter, view = _adapter(reader, device)
        adapter._reuse_bytes = 96

        def check(ids):
            with view.borrow_packed_fields(["w"], ids, device=device) as values:
                assert torch.equal(values[0].cpu(), source[ids])

        with adapter.enter_layer_residency(2):
            check([2, 5, 6])
            check([7])
            check([7])
            check([6, 2, 2])
            check([5, 6])
        assert (adapter.packed_reuse_hits, adapter.packed_reuse_bytes) == (2, 160)
        with pytest.raises(RuntimeError, match="abort"):
            with adapter.enter_layer_residency(2):
                check([5])
                raise RuntimeError("abort")
        with adapter.enter_layer_residency(2):
            check([5])
        assert adapter.packed_reuse_hits == 2


@pytest.mark.parametrize("batch", [False, True])
def test_invalidated_disk_read_cannot_repopulate_host_cache(tmp_path, monkeypatch, batch):
    source = torch.arange(64).reshape(8, 8)
    path = tmp_path / "weights.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=1024, cache_expert_slices=False) as reader:
        original = reader._read_region

        def invalidate(*args, **kwargs):
            stale = original(*args, **kwargs)
            reader.invalidate_cache()
            return stale + 1

        def demand():
            return reader.get_slices_to_device("w", [0, 1], device="cpu") if batch else reader.get_slice("w", 0)

        with monkeypatch.context() as patch:
            patch.setattr(reader, "_read_region", invalidate)
            with pytest.raises(RuntimeError, match="invalidated"):
                demand()
        assert reader.snapshot()["cache_entries"] == 0
        assert torch.equal(demand(), source[:2] if batch else source[0])


@pytest.mark.parametrize("claimed", [False, True])
def test_invalidation_retires_inflight_once_without_reusing_live_slot(monkeypatch, claimed):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(1)
    started, waiting, resume, replacement = Event(), Event(), Event(), Event()
    released = []

    def blocked():
        started.set()
        assert resume.wait(5)
        return "old"

    def fresh():
        assert released == ["old"]
        replacement.set()
        return "fresh"

    with ThreadPoolExecutor(max_workers=2) as workers:
        try:
            assert ring.submit("w", blocked, discard=released.append)
            assert started.wait(3)
            if claimed:
                transfer = ring._entries["w"].future
                result = transfer.result

                def observe():
                    waiting.set()
                    return result()

                monkeypatch.setattr(transfer, "result", observe)
                consumer = workers.submit(ring.take, "w")
                assert waiting.wait(3)
            assert ring.submit("unused", lambda: pytest.fail("stale queued read"))
            workers.submit(ring.invalidate).result(timeout=3)
            assert ring.snapshot()["prefetch_cancelled_pending"] == 1
            assert ring.submit("w", fresh)
            assert ring.snapshot()["prefetch_active"] == 1
            assert not released and not replacement.is_set()
            resume.set()
            if claimed:
                with pytest.raises(RuntimeError, match="invalidated"):
                    consumer.result(timeout=3)
            assert replacement.wait(3)
            assert ring.take("w") == (True, "fresh")
            assert ring.snapshot()["prefetch_active"] == ring.snapshot()["prefetch_queued"] == 0
        finally:
            resume.set()
            ring.close()
    assert released == ["old"]


@pytest.mark.parametrize("consumed", [False, True])
def test_invalidation_revokes_ready_and_borrowed_layer_fields(tmp_path, monkeypatch, consumed):
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import (
        packed_prefetch_identity, reuse_layer_prefetches,
    )

    path = tmp_path / "weights.safetensors"
    source = torch.arange(64).reshape(8, 8)
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, prefetch_depth=2) as reader:
        identity = packed_prefetch_identity("w", (0, 1), device="cpu", dtype=None)
        assert reader.prefetch_slices_to_device("w", [0, 1], device="cpu")
        reader._prefetch._entries[identity].future.result(timeout=5)
        with reuse_layer_prefetches([(reader._prefetch, identity)]):
            if consumed:
                first = reader.get_slices_to_device("w", [1], device="cpu")
                assert torch.equal(first, source[[1]])
            monkeypatch.setattr(reader, "_get_slices_to_device_now",
                                lambda key, ids, **kwargs: source[list(ids)] + 100)
            reader.invalidate_cache()
            assert torch.equal(reader.get_slices_to_device("w", [0, 1], device="cpu"), source[:2] + 100)
            if consumed:
                assert torch.equal(first, source[[1]])
            reader.prefetch_packed_fields(["w"], [1], device="cpu")
            assert reader.snapshot()["prefetch_submitted"] == 2
            assert torch.equal(reader.get_slices_to_device("w", [1], device="cpu"), source[[1]] + 100)


def test_aborted_step_discards_all_layers_even_when_transfer_fails():
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(2, inline=True)
    adapter, _ = _adapter(None, "cpu")
    released = []

    def fail():
        raise RuntimeError("transfer failed")

    try:
        assert ring.submit("active", lambda: "slot", discard=released.append)
        assert ring.submit("failed", fail)
        assert ring.submit("later", lambda: pytest.fail("abandoned read"))
        adapter._packed_prefetches[2].append((ring, "later"))
        adapter._packed_prefetches[1].extend([(ring, "active"), (ring, "failed"), (ring, "active")])
        with pytest.raises(RuntimeError, match="transfer failed"):
            adapter.release_step_leases()
        adapter.release_step_leases()
        assert released == ["slot"]
        assert ring.snapshot()["prefetch_cancelled_pending"] == 1
        assert ring.snapshot()["prefetch_active"] == ring.snapshot()["prefetch_queued"] == 0
        assert ring.submit("next", lambda: 7)
        assert ring.take("next") == (True, 7)
    finally:
        ring.close()


def test_preloaded_ring_obeys_lookahead_reservation_without_disk_metadata():
    from mirai.core.models.compressed_weights.packed.packed_preload_ring import PrefetchedPreloadedPackedTensorMapping
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic

    source = torch.arange(64).reshape(8, 8)
    reader = PrefetchedPreloadedPackedTensorMapping({"w": source}, prefetch_depth=1, pin_budget_bytes=128)
    try:
        with capture_packed_traffic(max_rows=4, include_prefetch=True) as trace:
            assert not reader.prefetch_slices_to_device("w", [0], device="cpu", lookahead=True)
            assert reader.prefetch_slices_to_device("w", [1], device="cpu")
            assert torch.equal(reader.get_slices_to_device("w", [1], device="cpu"), source[[1]])
            assert not trace
    finally:
        reader.close()


def test_stalled_future_layer_reserves_worker_and_promotes_matching_work():
    from threading import Event

    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(2)
    started, release, urgent = Event(), Event(), Event()
    calls = []

    def stall():
        started.set()
        assert release.wait(5)
        return "slow"

    def match():
        calls.append("match")
        urgent.set()
        return "ready"

    try:
        assert ring.submit("slow", stall, lookahead=True)
        assert started.wait(2)
        for i in range(5):
            assert ring.submit(i, lambda i=i: calls.append(i), lookahead=True)
        assert ring.submit("match", match, lookahead=True)
        assert not ring.submit("extra", lambda: None, lookahead=True)
        assert ring.submit("match", lambda: pytest.fail("duplicate"), lookahead=False)
        assert urgent.wait(2)
        assert ring.submit("next", lambda: 42)
        assert ring.take("match") == (True, "ready")
        assert ring.take("next") == (True, 42)
        ring.discard_many(range(5))
        release.set()
        assert ring.take("slow") == (True, "slow")
        stats = ring.snapshot()
        assert stats["prefetch_promoted"] == stats["prefetch_reserved_rejections"] == 1
        assert stats["prefetch_cancelled_pending"] == 5
        assert stats["prefetch_active"] == stats["prefetch_queued"] == 0
        assert calls == ["match"]
    finally:
        release.set()
        ring.close()


@pytest.mark.parametrize("depth", [1, 2])
def test_future_layer_keeps_current_slot_and_drops_unused_queue(tmp_path, depth):
    path = tmp_path / "fields.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    fields = {f"block.layers.2.{key}_{suffix}": source.clone()
              for key in ("W_gate", "W_up", "W_down") for suffix in MAGI2_NF4_GROUP_FIELDS}
    save_file(fields, path)
    with StreamingPackedTensorMapping(path, prefetch_depth=depth) as reader:
        adapter, view = _adapter(reader, "cpu")
        adapter._scoped_weight_borrow = False
        adapter.prefetch_layer(2, frozenset((0, 1)))
        assert reader.snapshot()["prefetch_active"] == depth - 1
        assert view.prefetch_slices_to_device("W_down_nf4", [3], device="cpu")
        assert reader.snapshot()["prefetch_active"] == depth
        assert torch.equal(view.get_slices_to_device("W_down_nf4", [3], device="cpu"), source[[3]])
        adapter.release_step_leases()
        stats = reader.snapshot()
        assert stats["prefetch_queued"] == stats["prefetch_active"] == 0
        assert stats.get("prefetch_cancelled_pending", 0) == (6 if depth == 2 else 0)
        assert stats["read_bytes"] == (3 if depth == 2 else 1) * 32


def _adapter(reader, device):
    view = PackedExpertRangeView(reader, "block.layers.2.")
    store = SimpleNamespace(_packed_range_reader=view, num_groups=8, quant_format="nf4",
                            has_fused_gate_up=False, packed_prefetch_enabled=True)
    pipeline = SimpleNamespace(transformer=SimpleNamespace(pre_adapter=torch.nn.Identity()),
                               _expert_stores={"block.layers.2.moe": store})
    training = SimpleNamespace(noise_offset=0, layerwise_scoped_weight_borrow=True)
    adapter = Magi2LayerwiseAdapter(pipeline, SimpleNamespace(config=SimpleNamespace(training=training)))
    adapter._layer_devices[2] = torch.device(device)
    return adapter, view


@pytest.mark.parametrize("outcome", ["during_step", "between_steps", "write_error", "copy_error", "oversize"])
def test_joint_checkpoint_reservation_follows_async_write(tmp_path, monkeypatch, outcome):
    import threading
    from mirai.core.persistence import checkpoints
    from mirai.core.training.observability.callbacks import CheckpointSaver

    path = tmp_path / "weights.safetensors"
    save_file({"w": torch.zeros((16, 8))}, path)
    entered, finish = threading.Event(), threading.Event()
    original = checkpoints.CheckpointPolicy.save

    def blocked(policy, path, payload):
        entered.set()
        assert finish.wait(timeout=5)
        if outcome == "write_error":
            raise OSError("checkpoint failed")
        return original(policy, path, payload)

    monkeypatch.setattr(checkpoints.CheckpointPolicy, "save", blocked)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=512, cache_expert_slices=True, staging_capacity_bytes=0,
    ) as reader:
        adapter, _ = _adapter(reader, "cpu")
        adapter.trainer.config.training.layerwise_joint_host_budget_gib = 512 / 1024**3
        reader.get_slices_to_device("w", range(16), device="cpu")
        payload = {"model": [torch.ones(129 if outcome == "oversize" else 32)]}
        callback = CheckpointSaver(output_dir=tmp_path, save_every_n_steps=1, build_payload=lambda step: payload,
                                   async_checkpoint=True, async_checkpoint_max_gib=1)
        callback.reserve_snapshot = adapter.reserve_checkpoint_snapshot
        if outcome in ("copy_error", "oversize"):
            def reject(*args):
                assert reader._cache.capacity_bytes == 384
                raise MemoryError("copy failed")

            monkeypatch.setattr(checkpoints, "_immutable_cpu_snapshot", reject)
            with pytest.raises(MemoryError, match="copy failed" if outcome == "copy_error" else "joint host"):
                callback.on_step(step=1, metrics={})
            callback.close()
            assert not entered.is_set()
        else:
            try:
                callback.on_step(step=1, metrics={})
                assert entered.wait(timeout=5)
                assert adapter.pending_snapshot_bytes() == 128
                assert reader.snapshot()["cache_resident_bytes"] == reader._cache.capacity_bytes == 384
                reader.limit_weight_cache(160)
                if outcome != "during_step":
                    reader.limit_weight_cache(None)
                    assert reader._cache.capacity_bytes == 384
            finally:
                finish.set()
                if outcome == "write_error":
                    with pytest.raises(OSError, match="checkpoint failed"):
                        callback.close()
                else:
                    callback.close()
            if outcome == "during_step":
                assert reader._cache.capacity_bytes == 160
                reader.limit_weight_cache(None)
        assert reader._cache.capacity_bytes == 512
        assert adapter.pending_snapshot_bytes() == 0


def test_async_snapshot_cannot_displace_resident_dataset(tmp_path):
    path = tmp_path / "weights.safetensors"
    save_file({"w": torch.zeros((16, 8))}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=512, cache_expert_slices=True, staging_capacity_bytes=0,
    ) as reader:
        adapter, _ = _adapter(reader, "cpu")
        adapter.trainer.config.training.layerwise_joint_host_budget_gib = 512 / 1024**3
        adapter.layerwise_dataset_storage = SimpleNamespace(size=256)
        with pytest.raises(MemoryError, match="joint host"):
            adapter.reserve_checkpoint_snapshot(257)
        release = adapter.reserve_checkpoint_snapshot(128)
        assert reader._cache.capacity_bytes == 128
        release()
        assert reader._cache.capacity_bytes == 512


@pytest.mark.parametrize("pages", [False, True])
def test_joint_warm_reservation_covers_live_wave_and_page_decode(tmp_path, pages):
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages

    path = tmp_path / "weights.safetensors"
    source = torch.zeros((8, 32), dtype=torch.int32)
    save_file({"w": source}, path)
    if pages:
        prepare_packed_pages(path, rows_per_page=8)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=512, cache_expert_slices=True, staging_capacity_bytes=0, lossless_pages=pages,
    ) as reader:
        adapter, _ = _adapter(reader, "cpu")
        assert adapter.reserved_host_warm_bytes() == 0
        adapter._oracle_depth = 1
        expected = 512
        if pages:
            page, = reader._shards[path.name].pages
            assert page[3] < page[2]
            expected = 256 + page[2] + page[3]
        assert adapter.reserved_host_warm_bytes() == expected
        adapter.trainer.config.training.layerwise_joint_host_budget_gib = (expected + 384) / 1024**3
        release = adapter.reserve_checkpoint_snapshot(128)
        assert reader._cache.capacity_bytes == 256
        assert reader.warm_expert_cache({"w": [0, 1]})
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["cache_resident_bytes"] == 256
        assert adapter.reserved_host_warm_bytes() == expected
        release()
        assert reader._cache.capacity_bytes == 512


def test_warm_reservation_includes_indivisible_rows_and_excludes_oversized_fields(tmp_path):
    path = tmp_path / "weights.safetensors"
    save_file({"w": torch.zeros((3, 96)), "oversized": torch.zeros((3, 256))}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=512, cache_expert_slices=True) as reader:
        assert reader.reserved_warm_bytes() == 2 * 384
        assert reader.warm_expert_cache({"oversized": [0], "w": [1]})
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["cache_resident_bytes"] == 384


@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("width", [8, 24])
def test_joint_host_transfer_reserves_wave_per_worker_and_during_snapshot(tmp_path, monkeypatch, depth, width):
    from mirai.core.models.compressed_weights.packed import packed_stream
    from mirai.core.models.magi2_preview.quantized_experts import Magi2Nf4ExpertStore

    monkeypatch.setattr(packed_stream, "_MAX_RANGE_BYTES", 64)
    path = tmp_path / "weights.safetensors"
    save_file({"w": torch.zeros((8, width))}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=512, cache_expert_slices=True, staging_capacity_bytes=0, prefetch_depth=depth,
    ) as reader:
        adapter, view = _adapter(reader, "cpu")
        store = Magi2Nf4ExpertStore(num_groups=8)
        store._packed_range_reader = view
        adapter.pipeline._expert_stores["block.layers.2.moe"] = store
        expected = 2 * max(64, width * 4) * (1 + depth)
        assert adapter.reserved_host_io_bytes() == expected
        adapter.trainer.config.training.layerwise_joint_host_budget_gib = (expected + 320) / 1024**3
        release = adapter.reserve_checkpoint_snapshot(128)
        assert reader._cache.capacity_bytes == 192
        release()
        assert reader._cache.capacity_bytes == 512


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("capacity", [0, 128])
@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("staging", [0, 256])
def test_joint_host_upload_bounds_rows_and_preserves_order(tmp_path, monkeypatch, capacity, prefetch, staging):
    from mirai.core.models.compressed_weights.packed import packed_stream

    monkeypatch.setattr(packed_stream, "_MAX_RANGE_BYTES", 64)
    path = tmp_path / "weights.safetensors"
    weight = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    save_file({"w": weight}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=512, cache_expert_slices=True, staging_capacity_bytes=staging,
        prefetch_depth=int(prefetch),
    ) as reader:
        adapter, _ = _adapter(reader, "cuda")
        assert adapter.reserved_host_io_bytes() == 128 * (1 + int(prefetch)) + reader.reserved_host_io_bytes()
        reader.limit_weight_cache(capacity)
        read = reader._host_expert_slice_tensors
        waves = []

        def capture(key, rows):
            waves.append(tuple(rows))
            return read(key, rows)

        monkeypatch.setattr(reader, "_host_expert_slice_tensors", capture)
        ids = [6, 1, 0, 4, 1, 5]
        if prefetch:
            assert reader.prefetch_slices_to_device("w", ids, device="cuda", dtype=torch.float32)
        actual = reader.get_slices_to_device("w", ids, device="cuda", dtype=torch.float32)
        assert torch.equal(actual.cpu(), weight[ids].float())
        assert waves == [(0, 1), (4, 5), (6,)]
        assert reader.snapshot()["h2d_bytes"] == 5 * 32
        reader.limit_weight_cache(None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_joint_host_upload_rejects_mixed_cache_generations(tmp_path, monkeypatch):
    from mirai.core.models.compressed_weights.packed import packed_stream

    monkeypatch.setattr(packed_stream, "_MAX_RANGE_BYTES", 64)
    path = tmp_path / "weights.safetensors"
    weight = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    save_file({"w": weight}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=512, cache_expert_slices=True, staging_capacity_bytes=256,
    ) as reader:
        reader.reserve_host_transfer_waves()
        upload = reader._upload_packed_slices_to_slot

        def invalidate(*args):
            ops = upload(*args)
            reader.invalidate_cache()
            return ops

        with monkeypatch.context() as patch:
            patch.setattr(reader, "_upload_packed_slices_to_slot", invalidate)
            with pytest.raises(RuntimeError, match="invalidated"):
                reader.get_slices_to_device("w", range(8), device="cuda")
        assert reader.snapshot()["h2d_bytes"] == 64
        assert torch.equal(reader.get_slices_to_device("w", range(8), device="cuda").cpu(), weight)


def test_joint_io_reservation_includes_fixed_buffers_and_rounded_lazy_pool(tmp_path, monkeypatch):
    from mirai.core.models.compressed_weights.packed import packed_stream

    path = tmp_path / "reserved.safetensors"
    save_file({"w": torch.zeros(8)}, path)
    monkeypatch.setattr(packed_stream, "_pin_budget_bytes", lambda: 10_000)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=512, cache_expert_slices=True, staging_capacity_bytes=5000,
    ) as reader:
        adapter, _ = _adapter(reader, "cpu")
        reader._uring_fixed_bytes = 1024
        assert adapter.reserved_host_io_bytes() == 1024 + 4096
        assert reader._staging_pool is None
        reader._staging_unavailable = True
        assert adapter.reserved_host_io_bytes() == 1024


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_layer_union_reused_for_subsets_permutations_and_abort(tmp_path, device):
    path = tmp_path / "fields.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    fields = {f"block.layers.2.{key}_{suffix}": source.clone()
              for key in ("W_gate", "W_up", "W_down") for suffix in MAGI2_NF4_GROUP_FIELDS}
    save_file(fields, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=8192, cache_expert_slices=True,
                                      prefetch_depth=3) as reader:
        adapter, view = _adapter(reader, device)
        union = frozenset((0, 2, 4, 6))
        adapter.prefetch_layer(2, union)
        with pytest.raises(RuntimeError, match="abort"):
            with adapter.enter_layer_residency(2, union):
                assert reader.snapshot()["cache_reserved_keys"] >= 48
                for ids in ([0, 2], [6, 4, 2, 0], [2, 2, 0], [0, 2, 4, 6]):
                    tensor = view.get_slices_to_device("W_gate_nf4", ids, device=device)
                    assert torch.equal(tensor.cpu(), source[ids])
                    tensor.zero_()
                assert reader.snapshot()["prefetch_consumed"] == 1
                assert reader.snapshot()["prefetch_layer_reads"] == 4
                assert reader.snapshot()["prefetch_layer_reuses"] == 3
                assert reader.snapshot()["prefetch_layer_gathers"] == 2
                assert reader.snapshot()["prefetch_misses"] == 0
                raise RuntimeError("abort")
        assert reader.snapshot()["cache_active_reservations"] == 0
        assert reader.snapshot()["prefetch_queued"] == 0
        assert reader.active_cuda_arena_leases() == 0
        assert torch.equal(view.get_slices_to_device("W_gate_nf4", [1], device=device).cpu(), source[[1]])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_invalidation_preserves_live_borrow_and_reloads_after_reset(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import (
        packed_prefetch_identity, reuse_layer_prefetches,
    )

    path = tmp_path / "weights.safetensors"
    source = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    save_file({"w": source}, path)
    device = torch.device("cuda:0")
    ids = (1, 2)
    with StreamingPackedTensorMapping(path, prefetch_depth=2) as reader:
        identity = packed_prefetch_identity("w", ids, device=device, dtype=None)
        assert reader.prefetch_slices_to_device("w", ids, device=device)
        with reuse_layer_prefetches([(reader._prefetch, identity)]):
            with reader.borrow_packed_fields(("w",), ids, device=device) as (first,):
                before = reader.snapshot()["h2d_bytes"]
                assert before == 64
                reader.invalidate_cache()
                reader.prefetch_packed_fields(("w",), ids, device=device)
                with reader.borrow_packed_fields(("w",), ids, device=device) as (fresh,):
                    assert first.data_ptr() != fresh.data_ptr()
                    assert torch.equal(fresh.cpu(), source[1:3])
                assert torch.equal(first.cpu(), source[1:3])
                assert reader.snapshot()["h2d_bytes"] == 2 * before
        assert not reader.active_cuda_arena_leases()
        assert reader.prefetch_slices_to_device("w", ids, device=device)
        reader._prefetch._entries[identity].future.result(timeout=5)
        reader.invalidate_cache()
        assert not reader.active_cuda_arena_leases()
        assert reader.snapshot()["prefetch_queued"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_autograd_worker_reuses_union_only_until_scope_exit(tmp_path):
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import (
        packed_prefetch_identity, reuse_layer_prefetches,
    )
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import packed_grouped_linear

    path = tmp_path / "fields.safetensors"
    source = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    save_file({"w": source}, path)
    device = torch.device("cuda:0")
    with StreamingPackedTensorMapping(path, prefetch_depth=2) as reader:
        def project(x, key, *, transposed):
            with reader.borrow_packed_fields((key,), (4, 2), device=device) as (weight,):
                return x @ (weight.T if transposed else weight)

        ids = (2, 4, 6)
        assert reader.prefetch_slices_to_device("w", ids, device=device)
        identity = packed_prefetch_identity("w", ids, device=device, dtype=None)
        rows = torch.ones((3, 2), device=device, requires_grad=True)
        with reuse_layer_prefetches([(reader._prefetch, identity)]):
            reader.prefetch_packed_fields(("w",), (4, 2), device=device)
            result = packed_grouped_linear(rows, "w", project)
            grad, = torch.autograd.grad(result.sum(), rows, retain_graph=True)
            stats = reader.snapshot()
            assert stats["prefetch_submitted"] == 1
            assert stats["prefetch_layer_reads"] == 2 and stats["prefetch_layer_reuses"] == 1
            assert stats["prefetch_misses"] == 0
        later, = torch.autograd.grad(result.sum(), rows)
        torch.testing.assert_close(grad, source[[4, 2]].sum(1).expand(3, -1).to(device), rtol=0, atol=0)
        torch.testing.assert_close(later, grad, rtol=0, atol=0)
        assert reader.snapshot()["prefetch_layer_reads"] == 2
        assert reader.snapshot()["prefetch_misses"] == 1
        assert not reader.active_cuda_arena_leases()


def test_shared_constants_obey_layer_budget_epoch_and_source_version():
    from mirai.core.models.compressed_weights.packed.packed_stream import layer_shared_tensor, reuse_packed_rows

    source = torch.arange(8, dtype=torch.float32)
    reader = SimpleNamespace(_cache_epoch=object())

    def copy():
        return layer_shared_tensor(source, device="cpu", dtype=torch.float64, reader=reader)

    with reuse_packed_rows(128) as cache:
        assert layer_shared_tensor(source, device="cpu") is source
        first = copy()
        assert copy() is first and cache.remaining == 64
        source.add_(1)
        second = copy()
        assert second is not first and torch.equal(second, source.double())
        assert copy() is second and cache.remaining == 0
        reader._cache_epoch = object()
        assert copy() is not second
        assert cache.hits == 2 and cache.saved_bytes == 128
    assert not cache.shared and copy() is not second
    with reuse_packed_rows(1024) as cache:
        source.requires_grad_()
        assert copy().requires_grad
        assert not cache.shared
        with torch.inference_mode():
            source = torch.arange(8)
            assert torch.equal(copy(), source.double()) and not cache.shared


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_shared_constants_are_scoped_to_consumer_stream():
    from mirai.core.models.compressed_weights.packed.packed_stream import layer_shared_tensor, reuse_packed_rows

    source = torch.arange(8, dtype=torch.float32)
    with reuse_packed_rows(64) as cache:
        first = layer_shared_tensor(source, device="cuda")
        with torch.cuda.stream(torch.cuda.Stream()):
            second = layer_shared_tensor(source, device="cuda")
            assert second is not first and torch.equal(second.cpu(), source)
            assert layer_shared_tensor(source, device=second.device) is second
        assert layer_shared_tensor(source, device=first.device) is first
        assert cache.hits == 2 and cache.remaining == 0


def test_scoped_prefetch_submits_only_unique_missing_rows(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_stream import reuse_packed_rows

    path = tmp_path / "fields.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    keys = ("weights", "scales")
    save_file({keys[0]: source, keys[1]: source + 1}, path)
    with StreamingPackedTensorMapping(path, prefetch_depth=2) as reader, reuse_packed_rows(4096):
        with reader.borrow_packed_fields(keys, (2, 4), device="cpu"):
            pass
        ids = (4, 1, 2, 1, -1)
        reader.prefetch_packed_fields(keys, ids, device="cpu")
        with reader.borrow_packed_fields(keys, ids, device="cpu") as fields:
            for i, tensor in enumerate(fields):
                assert torch.equal(tensor, source[list(ids)] + i)
        assert reader.snapshot()["prefetch_consumed"] == 2
        reader.prefetch_packed_fields(keys, ids, device="cpu")
        assert reader.snapshot()["prefetch_submitted"] == 2
        reader.invalidate_cache()
        reader.prefetch_packed_fields(keys, ids, device="cpu")
        assert reader.snapshot()["prefetch_submitted"] == 4
        with reader.borrow_packed_fields(keys, ids, device="cpu") as fields:
            assert torch.equal(fields[0], source[list(ids)])
        assert reader.snapshot()["prefetch_consumed"] == 4


@pytest.mark.skipif(sys.platform != "win32", reason="Windows unbuffered I/O")
def test_windows_packed_direct_reads_and_shared_workers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from mirai.core.models.compressed_weights.packed.packed_storage_alignment import (
        save_safetensors_with_storage_alignment,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream_io import DirectPackedShardReader

    path = tmp_path / "weights.safetensors"
    source = torch.arange(24 * 1024, dtype=torch.int32).reshape(24, 1024)
    save_file({"w": source}, path)
    with pytest.raises(ValueError, match="aligned"):
        DirectPackedShardReader(path)
    save_safetensors_with_storage_alignment(save_file, {"w": source}, path, metadata=None, alignment_bytes=4096)
    reader = DirectPackedShardReader(path)
    try:
        # A logical read crossing two physical sectors must return only the requested bytes.
        buf = bytearray(32)
        assert reader.readinto(memoryview(buf), 8192 - 16) == 8192
        assert bytes(buf) == path.read_bytes()[8192 - 16:8192 + 16]
    finally:
        reader.close()
    with StreamingPackedTensorMapping(
        path, backend="direct_io", zero_copy_reads=True, staging_capacity_bytes=3 * 16384,
    ) as mapping:
        def read(index):
            ids = [index, 0, index]
            result = mapping.get_slices_to_device("w", ids, device="cpu")
            assert torch.equal(result, source[ids])

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(read, range(1, 24)))
        assert mapping.snapshot()["direct_io_read_bytes"] > 0
        if torch.cuda.is_available():
            actual = mapping.get_slices_to_device("w", [9, 2, 6], device="cuda")
            assert torch.equal(actual.cpu(), source[[9, 2, 6]])
            assert not mapping.snapshot().get("direct_pinned_bytes")
            for _ in range(3):
                whole = mapping.get_slices_to_device("w", range(24), device="cuda")
                assert torch.equal(whole.cpu(), source)
            assert mapping.snapshot()["direct_pinned_bytes"] == 3 * source.numel() * source.element_size()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_async_warm_stages_shared_ids_once(tmp_path, monkeypatch):
    path = tmp_path / "warm.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    save_file({"a": source, "b": source.clone()}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=8192, cache_expert_slices=True) as reader:
        ids = torch.tensor([2, 1, 2], device="cuda")
        offered = []
        streams = []
        original = reader._warm_id_stream

        def stream(device):
            streams.append(device)
            return original(device)

        monkeypatch.setattr(reader, "_warm_id_stream", stream)
        def capture(requests, *, generation):
            assert generation == reader._cache.generation
            offered.append(requests)

        monkeypatch.setattr(reader, "_warm_expert_cache", capture)
        assert reader.warm_expert_cache_async_ids({"a": ids, "b": ids})
        reader._warm_future.result(timeout=5)
        assert len(streams) == 1
        assert offered == [{"a": (1, 2), "b": (1, 2)}]
        with reader._warm_offer_lock:
            assert not reader.warm_expert_cache_async_ids({"a": ids})
        assert len(streams) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_owned_slab_combines_fields_and_accounts_for_alignment(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_stream import reuse_packed_rows

    path = tmp_path / "slab.safetensors"
    fields = {"w": torch.arange(20, dtype=torch.uint8).view(4, 5),
              "scale": torch.arange(8, dtype=torch.float32).view(4, 2)}
    save_file(fields, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=512, cache_expert_slices=True, staging_capacity_bytes=4096,
    ) as reader, torch.cuda.stream(torch.cuda.Stream()), reuse_packed_rows(40) as cache:
        for ids in ([3, 0, 3], [0, 3]):
            with reader.borrow_packed_fields(tuple(fields), ids, device="cuda") as values:
                assert values[0].untyped_storage().data_ptr() == values[1].untyped_storage().data_ptr()
                for actual, expected in zip(values, fields.values(), strict=True):
                    assert torch.equal(actual.cpu(), expected[ids])
        assert cache.hits == 1 and cache.remaining == 0
        assert reader.snapshot()["h2d_ops"] == 1
        assert reader.snapshot()["h2d_bytes"] == 40


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_partial_hits_read_only_new_rows_and_reassemble_across_batches(tmp_path, device, monkeypatch):
    from mirai.core.models.compressed_weights.packed.packed_stream import reuse_packed_rows

    path = tmp_path / "overlap.safetensors"
    fields = {"w": torch.arange(24, dtype=torch.uint8).view(6, 4), "scale": torch.arange(6).float()}
    save_file(fields, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=512, cache_expert_slices=True, staging_capacity_bytes=4096,
    ) as reader, reuse_packed_rows(256) as cache:
        reads = []
        original = reader._host_expert_slice_tensors

        def capture(key, ids):
            reads.append((key, tuple(ids)))
            return original(key, ids)

        monkeypatch.setattr(reader, "_host_expert_slice_tensors", capture)
        for ids in ([0, 3], [3, 5, 5, 0], [5, 0, 2, 3], [2, 5, 0, 2]):
            with reader.borrow_packed_fields(tuple(fields), ids, device=device) as values:
                for actual, expected in zip(values, fields.values(), strict=True):
                    assert torch.equal(actual.cpu(), expected[ids])
        assert cache.hits == 3 and cache.saved_bytes == 9 * 8
        for field in fields:
            assert [ids for key, ids in reads if key == field] == [(0, 3), (5,), (2,)]


@pytest.mark.parametrize("failure", ["begin", "finish"])
def test_gpu_feedback_failure_releases_claimed_transfer(failure):
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import (
        PackedCudaSlotTransfer, PackedStreamPrefetchRing,
    )

    class Feedback:
        def begin_gpu_demand(self, identity):
            if failure == "begin":
                raise RuntimeError("marker creation")
            return object()

        def finish_gpu_demand(self, marker, value):
            raise RuntimeError("marker storage")

    released = []
    transfer = PackedCudaSlotTransfer(None, None, None, lambda: released.append(1))
    ring = PackedStreamPrefetchRing(1, inline=True, backward_cache=Feedback())
    try:
        for i in range(2):
            assert ring.submit(i, lambda: transfer, discard=lambda value: value.release())
            with pytest.raises(RuntimeError, match="marker"):
                ring.take(i)
    finally:
        ring.close()
    assert released == [1, 1]


def test_backward_gemm_window_caps_lead_and_skips_unfinished_events():
    from mirai.core.models.compressed_weights.packed.packed_stream_cache import _BackwardWindow

    class Stamp:
        done = False

        def query(self):
            return self.done

        def elapsed_time(self, other):
            assert self.done and other.done
            return 250

    feedback = _BackwardWindow()
    feedback.rate = 100
    feedback.plan(1, 512, 3)
    start, end = Stamp(), Stamp()
    feedback.gemm_events.append((start, end))
    assert feedback.plan(2, 512, 3) == (1, 100)
    start.done = end.done = True
    assert feedback.plan(3, 512, 3) == (1, 25)
    feedback.late = 64
    assert feedback.plan(4, 512, 3) == (2, 125)
    assert feedback.snapshot()["backward_first_gemm_samples"] == 1
    feedback.observe_gemm(100)
    assert feedback.plan(5, 512, 3) == (2, 131)
    feedback.gemm_seconds = 20
    assert feedback.plan(6, 512, 3) == (2, 300)


def test_backward_gpu_feedback_uses_only_completed_pairs_and_preserves_eviction_priority():
    from mirai.core.models.compressed_weights.packed.packed_stream_cache import _BackwardWindow

    class Stamp:
        def __init__(self, ms, done=True):
            self.ms, self.done = ms, done

        def query(self):
            return self.done

        def elapsed_time(self, other):
            assert self.done and other.done
            return other.ms - self.ms

    feedback = _BackwardWindow()
    waiting = Stamp(9, False)
    feedback.samples.extend([(Stamp(3), waiting, 64), (Stamp(8), Stamp(1), 32)])
    feedback.late = 32
    assert feedback.plan(1, 512, 3) == (1, 512)
    assert feedback.snapshot()["backward_gpu_pending"] == 1
    waiting.done = True
    assert feedback.snapshot()["backward_gpu_lag_ms"] == 6
    assert feedback.plan(2, 512, 3) == (2, 512)
    assert feedback.plan(3, 512, 3) == (2, 512)
    feedback.samples.append((Stamp(10), Stamp(11), 128))
    feedback.evicted = 128
    assert feedback.plan(4, 512, 3) == (1, 512)
    assert feedback.gpu_late == 192 and feedback.gpu_timely == 32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("late", [True, False])
def test_adaptive_oracle_uses_cuda_consumer_deadline(tmp_path, monkeypatch, late):
    from threading import Event

    path = tmp_path / "feedback.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    save_file({"w": source, "v": source.clone()}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=1024, cache_expert_slices=True, adaptive_backward=True, prefetch_depth=2,
    ) as reader:
        layers = [{"w": [0]}, {"v": [0]}]
        assert reader.warm_backward_layers(layers)
        reader._warm_future.result(timeout=5)
        proceed = Event()
        begin = reader._cache.begin_gpu_demand
        loader = reader._prefetch_loader

        def mark(identity):
            marker = begin(identity)
            if late:
                marker[1].synchronize()
                proceed.set()
            return marker

        def wrap(key, requested, target, load):
            def execute():
                if late:
                    assert proceed.wait(5)
                return load()
            return loader(key, requested, target, execute)

        monkeypatch.setattr(reader._cache, "begin_gpu_demand", mark)
        monkeypatch.setattr(reader, "_prefetch_loader", wrap)
        assert reader.prefetch_slices_to_device("w", [0], device="cuda")
        if not late:
            entry = next(iter(reader._prefetch._entries.values()))
            entry.future.result(timeout=5).ready.synchronize()
        assert torch.equal(reader.get_slices_to_device("w", [0], device="cuda").cpu(), source[[0]])
        stats = reader.snapshot()
        assert stats["backward_gpu_pending"] == 0
        assert stats["backward_gpu_late_bytes"] == (32 if late else 0)
        assert stats["backward_gpu_timely_bytes"] == (0 if late else 32)
        assert reader.warm_backward_layers([{"w": [1]}, {"v": [0]}])
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["backward_warm_depth"] == (2 if late else 1)
        reader.invalidate_cache()
        assert reader.snapshot()["backward_gpu_late_bytes"] == 0
        assert reader.snapshot()["backward_gpu_timely_bytes"] == 0


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_storage_counter_includes_compressed_misses_and_skips_cache_hits(tmp_path, prefetch, trace, device):
    from contextlib import nullcontext
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages
    from mirai.core.models.compressed_weights.packed.packed_trace import PackedStorageCounter, capture_packed_traffic

    source = torch.zeros((4, 2048), dtype=torch.int32)
    path = tmp_path / "weights.safetensors"
    save_file({"w": source}, path)
    prepare_packed_pages(path, rows_per_page=2, min_saving=0)
    with StreamingPackedTensorMapping(
        path, cache_expert_slices=True, cache_capacity_bytes=65536, lossless_pages=True, prefetch_depth=2,
    ) as reader:
        size = reader._shards[path.name].pages[0][3]
        assert 0 < size < source[0].nbytes
        cold, warm = PackedStorageCounter(), PackedStorageCounter()
        context = capture_packed_traffic(max_rows=8, include_prefetch=True) if trace else nullcontext()
        with context as events:
            for counter in (cold, warm):
                with counter.measure():
                    if prefetch:
                        assert reader.prefetch_slices_to_device("w", [0], device=device)
                    with reader.borrow_packed_fields(["w"], [0], device=device) as fields:
                        assert torch.equal(fields[0].cpu(), source[:1])
        assert cold.mean_bytes() == size
        assert warm.mean_bytes() == 0
        if trace:
            assert sum(event.storage_bytes for event in events) == size
            assert len(events) == (4 if prefetch else 2)


def test_moe_reconstruction_rank_budget_and_exact_inputs():
    from mirai.core.models.compressed_weights.packed.packed_stream_cache import MoEReconstructionCache
    from mirai.core.models.compressed_weights.packed.packed_trace import PackedStorageCounter

    cache = MoEReconstructionCache(20, [0, 0, 0, 3])
    assert cache.repeats == [2, 1, 0, 0]
    reads = PackedStorageCounter()
    inputs = (torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([3]))
    calls = []

    def compute(module, x, probs, ids):
        calls.append(module)
        reads.add(16)
        return x + probs + ids

    with torch.no_grad(), reads.measure():
        for layer in (2, 1, 0, 1):
            cache.execute(layer, 0, reads, compute, "experts", inputs)
        assert list(cache.entries) == [(0, 0, "experts")]
        assert cache.used == cache.peak == 20
        out = cache.execute(0, 0, None, compute, "experts", inputs)
        out.zero_()
        assert cache.execute(0, 0, None, compute, "experts", inputs).item() == 4
        assert len(calls) == 4 and cache.hits == 2
        for i, changed in enumerate((torch.tensor([-0.0]), torch.tensor([0.5]), torch.tensor([1]))):
            other = (*inputs[:i], changed, *inputs[i + 1:])
            cache.execute(0, 0, None, compute, "experts", other)
        assert len(calls) == 7 and cache.mismatches == 3
        cache.release(0)
        assert cache.used == 0 and not cache.entries
        cache.execute(0, 0, reads, lambda *args: torch.ones(2), "experts", inputs)
        assert not cache.entries


def test_backward_feedback_bounds_rate_and_depth_without_wall_clock():
    from mirai.core.models.compressed_weights.packed.packed_stream_cache import _BackwardWindow

    feedback = _BackwardWindow()
    assert feedback.plan(1.0, 2048, 4) == (1, 2048)
    feedback.pending["x"] = 512
    feedback.demand("x")
    feedback.complete(1024, 2.0)
    assert feedback.plan(1.5, 2048, 4) == (2, 512)
    feedback.ready["x"] = 512
    feedback.discard("x")
    assert feedback.plan(2.0, 2048, 4) == (1, 256)
    assert feedback.plan(100.0, 128, 4) == (1, 128)


@pytest.mark.parametrize("policy", ["lru", "schedule_opt", "pinned_fraction"])
def test_adaptive_oracle_records_first_use_and_unused_eviction(tmp_path, policy):
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "feedback.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=128, cache_expert_slices=True, adaptive_backward=True, cache_eviction=policy,
    ) as reader:
        assert not reader.warm_backward_layers([])
        assert reader.warm_backward_layers([{"w": [0, 1, 2]}], budget_bytes=512)
        reader._warm_future.result(timeout=5)
        for _ in range(2):
            assert torch.equal(reader.get_slices_to_device("w", [0], device="cpu"), source[[0]])
        reader.get_slices_to_device("w", [4, 5, 6, 7], device="cpu")
        snapshot = reader.snapshot()
        assert snapshot["backward_warm_useful_bytes"] == 32
        assert snapshot["backward_warm_evicted_bytes"] == 32
        assert snapshot["backward_warm_late_bytes"] == 0
        assert snapshot["backward_warm_budget_bytes"] == 64
        reader.invalidate_cache()
        assert reader.snapshot()["backward_warm_useful_bytes"] == 0
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=128, cache_expert_slices=True) as reader:
        assert reader._cache._feedback is None
        assert not any(key.startswith("backward_warm_") for key in reader.snapshot())


def test_adaptive_oracle_late_demand_expands_next_offer(tmp_path, monkeypatch):
    import threading

    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "late.safetensors"
    save_file({"a": source, "b": source.clone()}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=1024, cache_expert_slices=True, adaptive_backward=True,
    ) as reader:
        started, resume = threading.Event(), threading.Event()
        original = reader._read_slice_run_batch

        def delayed(key, runs, *, priority):
            if priority == "low":
                started.set()
                assert resume.wait(timeout=5)
            return original(key, runs, priority=priority)

        monkeypatch.setattr(reader, "_read_slice_run_batch", delayed)
        layers = [{"a": [0]}, {"b": [0]}]
        assert reader.warm_backward_layers(layers, budget_bytes=128)
        try:
            assert started.wait(timeout=5)
            assert torch.equal(reader.get_slices_to_device("a", [0], device="cpu"), source[[0]])
        finally:
            resume.set()
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["backward_warm_late_bytes"] == 32
        assert reader.warm_backward_layers(layers, budget_bytes=128)
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["backward_warm_depth"] == 2
        assert reader._cache.contains(("slice", "b", (0,)))
        assert reader.snapshot()["speculative_warm_failed"] == 0


@pytest.mark.parametrize("adaptive", [False, True])
def test_backward_budget_prioritizes_first_microbatch_and_only_missing_fields(tmp_path, adaptive):
    from mirai.core.training.runtime.layerwise_microbatch import RoutingRecord, build_backward_oracle_plan

    path = tmp_path / "priority.safetensors"
    fields = {f"block.layers.2.{key}_{suffix}": torch.arange(8, dtype=torch.int32).reshape(8, 1)
              for key in ("W_gate", "W_up", "W_down") for suffix in MAGI2_NF4_GROUP_FIELDS}
    save_file(fields, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=4096, cache_expert_slices=True, adaptive_backward=adaptive,
    ) as reader:
        adapter, _ = _adapter(reader, "cpu")
        adapter._oracle_depth = 1
        records = [RoutingRecord(2, idx, union_experts=frozenset(ids))
                   for idx, ids in enumerate(((7,), (7, 1), (0,)))]
        assert not adapter.track_backward_first_use
        assert not build_backward_oracle_plan([[], [], records], num_layers=3).layer(2).first_use
        adapter.pipeline._packed_backward_bytes = 4 * (len(fields) - 1)
        plan = build_backward_oracle_plan(
            [[], [], records], num_layers=3, track_first_use=adapter.track_backward_first_use,
        )
        assert plan.layer(2).first_use == (7, 1, 0)
        reader.get_slices_to_device(next(iter(fields)), [7, 1, 0], device="cpu")
        for expected, later in ((7, 1), (1, 0)):
            adapter.set_backward_oracle_plan(plan)
            reader._warm_future.result(timeout=5)
            assert all(reader._cache.contains(("slice", key, (expected,))) for key in fields)
            assert sum(reader._cache.contains(("slice", key, (later,))) for key in fields) == 1


def test_backward_byte_limit_prices_variable_fields_and_prioritizes_nearest(tmp_path):
    from mirai.core.moe.runtime.training_prefetch import BackwardExpertOraclePrefetcher

    path = tmp_path / "variable.safetensors"
    save_file({
        "near": torch.zeros((100, 4), dtype=torch.uint8),
        "scale": torch.zeros((100, 1), dtype=torch.float32),
        "far": torch.zeros((100, 1), dtype=torch.uint8),
    }, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=4096, cache_expert_slices=True) as reader:
        oracle = BackwardExpertOraclePrefetcher(reader, depth=2, budget_bytes=65 * 8 + 1)
        oracle.record(0, {"far": [1, 2]})
        oracle.record(1, {"near": range(100), "scale": range(100)})
        oracle._prefetch_for_backward(2)
        reader._warm_future.result(timeout=5)
        assert oracle.snapshot()["oracle_prefetch_experts"] == 131
        assert reader.snapshot()["cache_entries"] == 131
        for field in ("near", "scale"):
            assert reader._cache.contains(("slice", field, (64,)))
            assert not reader._cache.contains(("slice", field, (65,)))
        assert reader._cache.contains(("slice", "far", (1,)))
        assert not reader.warm_backward_layers([{"near": [70], "scale": [70]}], budget_bytes=7)


def test_window_prediction_prioritizes_early_mass_and_aliases_under_byte_cap(tmp_path):
    from mirai.core.moe.runtime.training_prefetch import WindowRouteHistory

    path = tmp_path / "predict.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    fields = ("w", "scale")
    save_file({"w": source, "scale": source.clone()}, path)
    with StreamingPackedTensorMapping(path, cache_expert_slices=True, cache_capacity_bytes=256) as reader:
        history = WindowRouteHistory()
        epoch = reader.prediction_epoch
        aliases = torch.tensor([0, 1, 2, 3, 4, 5, 6, 6])
        first = torch.tensor([[[1], [3], [3]], [[2], [3], [3]]], dtype=torch.uint8)
        history.observe(1, fields, epoch, first, 4, aliases)
        history.observe(1, fields, epoch, torch.zeros((2, 12, 1), dtype=torch.uint8), 4, aliases)
        history.advance(True)
        history.offer(1, reader, 127)
        reader._warm_future.result(timeout=5)
        assert history.offered == 1
        for field in fields:
            assert reader._cache.contains(("slice", field, (6,)))
        assert reader.snapshot()["read_bytes"] == 64
        history.observe(1, fields, epoch, first, 4, aliases)
        history.observe(1, fields, epoch, first, 4, aliases)
        assert history.first_hits == history.matched == 1
        history.advance(True)
        history.offer(1, reader, 1024)
        reader._warm_future.result(timeout=5)
        assert history.offered == 3 and reader.snapshot()["read_bytes"] == 192
        history.advance(False)
        assert history.first_layer() is None


@pytest.mark.parametrize("policy,expected", [("first_use", 2), ("mass", 0), ("physical", 5)])
def test_window_priority_respects_physical_page_permutation(tmp_path, policy, expected):
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages
    from mirai.core.moe.runtime.training_prefetch import WindowRouteHistory

    path = tmp_path / "predict.safetensors"
    save_file({"w": torch.arange(24).reshape(6, 4)}, path)
    prepare_packed_pages(path, rows_per_page=2, order=[2, 0, 1])
    with StreamingPackedTensorMapping(
        path, cache_expert_slices=True, cache_capacity_bytes=256, lossless_pages=True
    ) as reader:
        history = WindowRouteHistory(policy)
        for ids in ([2, 2, 5], [0, 0, 0]):
            history.observe(0, ("w",), reader.prediction_epoch, torch.tensor([[ids]]), 6)
        history.advance(True)
        history.offer(0, reader, 32)
        reader._warm_future.result(timeout=5)
        assert history.offered == 1
        assert reader._cache.contains(("slice", "w", (expected,)))


@pytest.mark.parametrize("cap,overhead,expected", [(64, 0, 2), (63, 0, 0), (64, 1.1, 0)])
def test_window_page_forecast_charges_shared_reads_once(tmp_path, cap, overhead, expected):
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages
    from mirai.core.moe.runtime.training_prefetch import WindowRouteHistory

    path = tmp_path / "predict.safetensors"
    save_file({"w": torch.arange(24).reshape(6, 4)}, path)
    prepare_packed_pages(path, rows_per_page=2)
    with StreamingPackedTensorMapping(
        path, cache_expert_slices=True, cache_capacity_bytes=256, lossless_pages=True
    ) as reader:
        history = WindowRouteHistory("page_value", [10000, 10000, 1, overhead])
        for ids in ([0, 2, 2], [1], [0], [1]):
            history.observe(0, ("w",), reader.prediction_epoch, torch.tensor([[ids]]), 6)
        history.advance(True)
        history.offer(0, reader, cap)
        assert history.offered == expected
        if expected:
            reader._warm_future.result(timeout=5)
            for group in (0, 1):
                assert reader._cache.contains(("slice", "w", (group,)))
        assert reader.snapshot()["page_decoded_bytes"] == expected * 32


@pytest.mark.parametrize("compressed", [False, True])
def test_page_prefix_reads_only_verified_demanded_tails(tmp_path, compressed):
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic
    from mirai.core.moe.runtime.training_prefetch import WindowRouteHistory

    path = tmp_path / "weights.safetensors"
    source = torch.arange(2048, dtype=torch.int32).reshape(4, 512) if compressed else torch.arange(32).reshape(4, 8)
    save_file({"w": source}, path)
    prepare_packed_pages(path, rows_per_page=2, min_saving=0 if compressed else 1)
    with StreamingPackedTensorMapping(
        path, cache_expert_slices=True, cache_capacity_bytes=16384, lossless_pages=True,
    ) as reader, capture_packed_traffic(max_rows=64, include_prefetch=True) as trace:
        shard = reader._shards[path.name]
        first, second = shard.pages
        assert (first[3] < first[2]) == compressed
        history = WindowRouteHistory("page_prefix")
        history.observe(0, ("w",), reader.prediction_epoch, torch.tensor([[[0, 1, 2]]]), 4)
        history.advance(True)
        history.offer(0, reader, first[3] // 2 + second[3] // 2)
        reader._warm_future.result(timeout=5)
        stats = reader.snapshot()
        assert stats["page_decoded_bytes"] == 0
        assert stats["page_prefix_read_bytes"] == stats["page_prefix_reserved_bytes"] == first[3] // 2 + second[3] // 2
        with reader.borrow_packed_fields(["w"], [0, 1], device="cpu") as fields:
            assert torch.equal(fields[0], source[:2])
        history.finish_layer(0)
        stats = reader.snapshot()
        assert stats["page_prefix_reserved_bytes"] == 0
        assert stats["page_prefix_used_bytes"] == first[3] // 2
        assert stats["page_prefix_discarded_bytes"] == second[3] // 2
        assert stats["page_payload_bytes"] == first[3] + second[3] // 2
        assert sum(record.storage_bytes for record in trace) == stats["page_payload_bytes"]
        assert stats["page_decoded_bytes"] == first[2]


@pytest.mark.parametrize("action", ["share", "invalidate", "fail"])
def test_concurrent_page_rows_share_only_live_decodes(tmp_path, monkeypatch, action):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages

    path = tmp_path / "weights.safetensors"
    source = torch.arange(32).reshape(4, 8)
    save_file({"w": source}, path)
    prepare_packed_pages(path, rows_per_page=2, min_saving=1)
    with StreamingPackedTensorMapping(path, lossless_pages=True) as reader:
        shard = reader._shards[path.name]
        page = shard.pages[0]
        entered, joined, release = Event(), Event(), Event()
        original = shard.decode

        def delayed(page):
            if not entered.is_set():
                entered.set()
                assert release.wait(5)
                if action == "fail":
                    raise OSError("page read failed")
            return original(page)

        monkeypatch.setattr(shard, "decode", delayed)
        first, second = memoryview(bytearray(64)), memoryview(bytearray(64))
        with ThreadPoolExecutor(2) as pool:
            owner = pool.submit(shard.readinto_batch, [(first, page[0])], priority="low")
            try:
                assert entered.wait(5)
                if action == "invalidate":
                    reader.invalidate_cache()
                else:
                    pending = shard._decoding[shard._decode_key(page)]
                    result = pending.result

                    def join():
                        joined.set()
                        return result(timeout=5)

                    monkeypatch.setattr(pending, "result", join)
                other = pool.submit(shard.readinto, second, page[0] + 64)
                if action == "invalidate":
                    assert other.result(timeout=5) == page[3]
                else:
                    assert joined.wait(5)
            finally:
                release.set()
            if action == "fail":
                for task in (owner, other):
                    with pytest.raises(OSError, match="page read failed"):
                        task.result(timeout=5)
                assert shard.readinto(first, page[0]) == page[3]
            else:
                assert owner.result(timeout=5) == [page[3]]
                assert other.result(timeout=5) == (page[3] if action == "invalidate" else 0)
                assert bytes(second) == source[1].numpy().tobytes()
            assert bytes(first) == source[0].numpy().tobytes()
            assert not shard._decoding


@pytest.mark.parametrize("action", ["queued", "timeout", "invalidate", "fail", "bad_prefix", "bad_tail"])
def test_page_prefix_demand_race_and_integrity(tmp_path, monkeypatch, action):
    from threading import Event
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages
    from mirai.core.models.compressed_weights.packed.packed_stream_io import PackedShardReader

    path = tmp_path / "weights.safetensors"
    source = torch.arange(32).reshape(4, 8)
    save_file({"w": source}, path)
    prepare_packed_pages(path, rows_per_page=1, min_saving=1)
    with StreamingPackedTensorMapping(
        path, cache_expert_slices=True, cache_capacity_bytes=1024, lossless_pages=True,
    ) as reader:
        shard = reader._shards[path.name]
        page = shard.pages[0]
        size = page[3] // 2
        entered, release = Event(), Event()
        original = PackedShardReader.readinto

        def delayed(self, buffer, offset):
            if len(buffer) == size:
                if offset == page[1] and action in {"timeout", "invalidate"}:
                    entered.set()
                    assert release.wait(5)
                if action == "fail":
                    raise OSError("synthetic read failure")
            original(self, buffer, offset)
            if action == "bad_prefix" and offset == page[1] or action == "bad_tail" and offset > page[1]:
                buffer[0] ^= 1

        monkeypatch.setattr(PackedShardReader, "readinto", delayed)

        def get():
            return reader.get_slices_to_device("w", [0], device="cpu")

        token = object()
        if action == "queued":
            assert shard.reserve_prefix(page, token)
            assert torch.equal(get(), source[:1])
            shard.read_prefix(page, token)
            assert reader.snapshot()["page_prefix_read_bytes"] == 0
            return
        assert not reader.warm_page_prefixes([(("w",), [0])], size - 1, reader.prediction_epoch, token)
        assert reader.warm_page_prefixes([(("w",), [0])], size, reader.prediction_epoch, token)
        if action in {"timeout", "invalidate"}:
            try:
                assert entered.wait(5)
                if action == "invalidate":
                    reader.invalidate_cache()
                assert torch.equal(get(), source[:1])
            finally:
                release.set()
        reader._warm_future.result(timeout=5)
        if action.startswith("bad"):
            with pytest.raises(ValueError, match="checksum"):
                get()
            assert not reader._cache.contains(("slice", "w", (0,)))
        else:
            assert torch.equal(get(), source[:1])
        stats = reader.snapshot()
        assert stats["page_prefix_reserved_bytes"] == 0
        if action in {"timeout", "invalidate"}:
            assert stats["page_prefix_discarded_bytes"] == size
        if action == "fail":
            assert stats["speculative_warm_failed"] == 1


def test_page_forecast_connects_fields_and_accounts_for_decompression():
    from mirai.core.models.compressed_weights.packed.packed_pages import rank_page_bundles

    raw = ("w", (0, 0, 100, 100))
    packed = ("w", (100, 100, 100, 20))
    candidates = [(0, 10, 3, {raw}), (1, 10, 3, {packed})]
    assert rank_page_bundles(candidates, [100, 1000, 0, 0], 10, 2) == [0]
    assert rank_page_bundles(candidates, [100, 10, 0, 0], 10, 2) == [1]
    candidates.append((2, 10, 3, {raw, packed}))
    assert not rank_page_bundles(candidates, [100, 10, 0, 0], 29, 2)
    assert sorted(rank_page_bundles(candidates, [100, 10, 0, 0], 30, 2)) == [0, 1, 2]


def test_window_coactivation_reaches_second_neighbor_before_disconnected_mass(tmp_path):
    from mirai.core.moe.runtime.training_prefetch import WindowRouteHistory

    path = tmp_path / "predict.safetensors"
    save_file({"w": torch.arange(16).reshape(4, 4)}, path)
    with StreamingPackedTensorMapping(path, cache_expert_slices=True, cache_capacity_bytes=256) as reader:
        history = WindowRouteHistory("coactivation")
        for ids in ([0] * 10, [1, 2], [2, 3], [3]):
            history.observe(0, ("w",), reader.prediction_epoch, torch.tensor([[ids]]), 4)
        history.advance(True)
        history.offer(0, reader, 96)
        reader._warm_future.result(timeout=5)
        assert history.offered == 3
        for group in (1, 2, 3):
            assert reader._cache.contains(("slice", "w", (group,)))
        assert not reader._cache.contains(("slice", "w", (0,)))


def test_window_forecast_is_discarded_on_invalidation_before_offer_or_execution(tmp_path, monkeypatch):
    from mirai.core.moe.runtime.training_prefetch import WindowRouteHistory

    path = tmp_path / "predict.safetensors"
    save_file({"w": torch.arange(16).reshape(4, 4)}, path)
    with StreamingPackedTensorMapping(path, cache_expert_slices=True, cache_capacity_bytes=256) as reader:
        jobs = []
        monkeypatch.setattr(reader, "_offer_warm_job", lambda job: jobs.append(job) or True)
        history = WindowRouteHistory()
        for invalidate_early in (True, False):
            history.observe(0, ("w",), reader.prediction_epoch, torch.tensor([[[1]]]), 4)
            history.advance(True)
            if invalidate_early:
                reader.invalidate_cache()
            history.offer(0, reader, 256)
            if not invalidate_early:
                reader.invalidate_cache()
                jobs.pop()()
            assert not jobs and reader.snapshot()["read_bytes"] == 0


def test_oracle_warms_complete_bundles_within_cache_share(tmp_path):
    from mirai.core.training.runtime.layerwise_microbatch import RoutingRecord, build_backward_oracle_plan

    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "bundles.safetensors"
    fields = {f"block.layers.2.{key}_{suffix}": source.clone()
              for key in ("W_gate", "W_up", "W_down") for suffix in MAGI2_NF4_GROUP_FIELDS}
    save_file(fields, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=2 * 12 * 32 * 2, cache_expert_slices=True,
    ) as reader:
        adapter, _ = _adapter(reader, "cpu")
        adapter._oracle_depth = 1
        record = RoutingRecord(layer_idx=2, microbatch_idx=0, union_experts=frozenset({0, 1, 2, 3}))
        plan = build_backward_oracle_plan([[], [], [record]], num_layers=3)
        adapter.set_backward_oracle_plan(plan)
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["cache_entries"] == 2 * len(fields)
        assert reader.snapshot()["speculative_warm_failed"] == 0
        for key in fields:
            assert reader._cache.contains(("slice", key, (0,)))
            assert reader._cache.contains(("slice", key, (1,)))
            assert not reader._cache.contains(("slice", key, (2,)))
        adapter.release_step_leases()
        assert adapter._oracle_plan is None


@pytest.mark.parametrize("fail", [False, True])
def test_demand_joins_only_current_disk_wave_and_retries_failed_reads(tmp_path, monkeypatch, fail):
    import threading

    path = tmp_path / "overlap.safetensors"
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=8192, cache_expert_slices=True) as reader:
        started, resume = threading.Event(), threading.Event()
        original = reader._read_slice_run_batch
        calls = []

        def read(key, runs, *, priority):
            calls.append(priority)
            if priority == "low":
                started.set()
                assert resume.wait(timeout=5)
                if fail:
                    raise OSError("short read")
            return original(key, runs, priority=priority)

        monkeypatch.setattr(reader, "_read_slice_run_batch", read)
        assert reader.warm_expert_cache({"w": (1, 2)})
        assert started.wait(timeout=5)
        event = reader._warm_wave[2]
        wait = event.wait

        def join(timeout):
            assert 0 < timeout < 1
            resume.set()
            return wait(timeout=5)

        monkeypatch.setattr(event, "wait", join)
        actual = reader.get_slices_to_device("w", [2, 1], device="cpu")
        reader._warm_future.result(timeout=5)
        assert torch.equal(actual, source[[2, 1]])
        assert calls == (["low", "high"] if fail else ["low"])
        assert reader.snapshot()["speculative_warm_joins"] == 1
        assert reader.snapshot()["speculative_warm_failed"] == int(fail)
        assert reader._warm_wave is None


def test_queued_warm_job_cannot_repopulate_invalidated_cache(tmp_path):
    import threading

    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "queued.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=256, cache_expert_slices=True) as reader:
        resume = threading.Event()
        assert reader._offer_warm_job(lambda: None)
        reader._warm_future.result(timeout=5)
        blocker = reader._warm_executor.submit(resume.wait, 5)
        try:
            assert reader.warm_expert_cache({"w": [0, 1]})
            reader.invalidate_cache()
        finally:
            resume.set()
        assert blocker.result(timeout=5)
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["read_bytes"] == reader.snapshot()["cache_entries"] == 0
        assert reader.snapshot()["speculative_warm_failed"] == 0
        assert reader.warm_expert_cache({"w": [0, 1]})
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["read_bytes"] == 64
        assert reader.snapshot()["cache_entries"] == 2


@pytest.mark.parametrize("action", ["demand", "invalidate", "contiguous"])
def test_warm_reads_recheck_demand_and_generation_between_waves(tmp_path, monkeypatch, action):
    import threading

    from mirai.core.models.compressed_weights.packed import packed_stream

    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "waves.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=256, cache_expert_slices=True) as reader:
        if action != "contiguous":
            monkeypatch.setattr(packed_stream, "_MAX_RANGE_BYTES", 128)
        started, resume = threading.Event(), threading.Event()
        read = reader._read_slice_run_batch
        waves = []

        def delayed(key, batch, *, priority):
            if priority == "low":
                waves.append(tuple(batch))
                started.set()
                assert resume.wait(timeout=5)
            return read(key, batch, priority=priority)

        monkeypatch.setattr(reader, "_read_slice_run_batch", delayed)
        assert reader.warm_expert_cache({"w": tuple(range(8))})
        try:
            assert started.wait(timeout=5)
            if action == "invalidate":
                reader.invalidate_cache()
            elif action == "demand":
                assert torch.equal(reader.get_slices_to_device("w", [4, 5], device="cpu"), source[[4, 5]])
        finally:
            resume.set()
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["speculative_warm_failed"] == 0
        assert waves == {
            "demand": [((0, 4),), ((6, 2),)],
            "invalidate": [((0, 4),)],
            "contiguous": [((0, 4),), ((4, 4),)],
        }[action]
        assert reader.snapshot()["read_bytes"] == (128 if action == "invalidate" else 256)
        if action == "invalidate":
            assert not reader.snapshot()["cache_entries"]
        else:
            assert torch.equal(reader.get_slices_to_device("w", list(range(8)), device="cpu"), source)
            assert reader.snapshot()["read_bytes"] == 256


def test_hot_scales_survive_code_sweeps_and_respect_budget_changes(tmp_path):
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "weights.safetensors"
    save_file({"codes": source, "scales": source.clone()}, path)

    def execute(policy):
        with StreamingPackedTensorMapping(
            path, cache_capacity_bytes=128, cache_expert_slices=True, share_host_runs=True,
            cache_eviction=policy, cache_pinned_fraction=0.5, scale_fields=("scales",),
        ) as reader:
            def demand(key, ids):
                assert torch.equal(reader.get_slices_to_device(key, ids, device="cpu"), source[ids])

            assert reader.warm_expert_cache({"scales": (0, 1)})
            reader._warm_future.result(timeout=5)
            demand("scales", [0, 1])
            assert reader.snapshot().get("cache_pinned_bytes", 0) == 0
            demand("scales", [0, 1])
            for index in range(8):
                demand("codes", [index])
                demand("codes", [index])
            before = reader.snapshot()["read_bytes"]
            demand("scales", [1, 0])
            extra = reader.snapshot()["read_bytes"] - before
            if policy == "hot_scales":
                stats = reader.snapshot()
                assert stats["cache_pinned_bytes"] == 64
                assert stats["cache_hot_scale_rows"] == stats["cache_scale_promotions"] == 2
                demand("scales", [2])
                demand("scales", [2])
                assert reader.snapshot()["cache_scale_demotions"] == 1
                reader.limit_weight_cache(64)
                assert reader.snapshot()["cache_pinned_bytes"] == 32
                assert reader.snapshot()["cache_resident_bytes"] == 64
                reader.limit_weight_cache(0)
                assert reader.snapshot()["cache_pinned_bytes"] == reader.snapshot()["cache_hot_scale_rows"] == 0
                reader.limit_weight_cache(None)
                demand("scales", [3])
                demand("scales", [3])
                assert reader.snapshot()["cache_hot_scale_rows"] == 1
                reader.invalidate_cache()
                assert reader.snapshot()["cache_pinned_bytes"] == reader.snapshot()["cache_hot_scale_rows"] == 0
            return extra

    assert execute("lru") == 64
    assert execute("hot_scales") == 0


def test_unused_ring_prefetch_does_not_promote_scale_rows(tmp_path):
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "weights.safetensors"
    save_file({"s": source}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=128, cache_expert_slices=True, prefetch_depth=2,
        cache_eviction="hot_scales", cache_pinned_fraction=0.5, scale_fields=("s",),
    ) as reader:
        for _ in range(2):
            assert reader.prefetch_slices_to_device("s", [0], device="cpu")
            reader._prefetch.discard_many(tuple(reader._prefetch._entries))
        assert reader.snapshot()["cache_hot_scale_rows"] == 0
        for expected in [0, 1]:
            assert reader.prefetch_slices_to_device("s", [0, 0], device="cpu")
            assert torch.equal(reader.get_slices_to_device("s", [0, 0], device="cpu"), source[[0, 0]])
            assert reader.snapshot()["cache_hot_scale_rows"] == expected


def test_hot_scale_reservation_yields_to_demand_but_not_speculation():
    cache = PackedStreamHostCache(64, eviction_policy="hot_scales", pinned_fraction=1, scale_fields=("s",))
    hot = ("slice", "s", (1,))
    cold = ("slice", "codes", (0,))
    row = torch.arange(8, dtype=torch.float32)
    assert cache.put(hot, (row,))
    assert cache.get(hot) is not None
    assert cache.snapshot()["cache_hot_scale_rows"] == 1
    large = torch.zeros(16, dtype=torch.float32)
    assert not cache.put(cold, (large,), speculative=True)
    with cache.reservation((hot,)):
        assert not cache.put(cold, (large,))
    assert cache.contains(hot)
    assert cache.put(cold, (large,))
    assert not cache.contains(hot)
    assert cache.snapshot()["cache_pinned_bytes"] == 0


def _check_host_row_storage(cache, source):
    sizes = {}
    for (_, _, (index,)), ((row,), size) in cache._entries.items():
        storage = row.untyped_storage()
        sizes[storage.data_ptr()] = storage.nbytes()
        assert size == source.element_size() * source.shape[1]
        assert torch.equal(row, source[index])
    assert sum(sizes.values()) == cache.snapshot()["cache_resident_bytes"] <= cache.capacity_bytes
    return len(sizes)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("retain", [0, 1, 3])
def test_shared_host_run_compacts_only_surviving_rows(tmp_path, warm, retain):
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "weights.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=256, cache_expert_slices=True,
                                      share_host_runs=True) as reader:
        if warm:
            assert reader.warm_expert_cache({"w": [0, 1, 2, 3]})
            reader._warm_future.result(timeout=5)
        actual = reader.get_slices_to_device("w", [0, 1, 2, 3], device="cpu")
        assert torch.equal(actual, source[:4])
        assert reader.snapshot()["read_bytes"] == 128
        assert _check_host_row_storage(reader._cache, source) == 1
        assert reader.snapshot()["cache_shared_run_bytes"] == 128
        reader.limit_weight_cache(32 * retain)
        assert _check_host_row_storage(reader._cache, source) == retain
        assert reader.snapshot()["cache_compacted_bytes"] == 32 * retain
        assert reader.snapshot()["cache_shared_rows"] == 0
        reader.limit_weight_cache(None)
        assert torch.equal(reader.get_slices_to_device("w", [2, 1, 0, 3], device="cpu"), source[[2, 1, 0, 3]])
        assert reader.snapshot()["read_bytes"] == 256 - 32 * retain
        reader.invalidate_cache()
        assert reader.snapshot()["cache_shared_rows"] == reader.snapshot()["cache_resident_bytes"] == 0


@pytest.mark.parametrize("policy", ["lru", "schedule_opt", "pinned_fraction", "scan_resistant"])
def test_shared_host_run_eviction_and_replacement_account_for_storage(tmp_path, policy):
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "weights.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=128, cache_expert_slices=True,
                                      cache_eviction=policy, cache_pinned_fraction=0.25, share_host_runs=True) as reader:
        cache = reader._cache
        if policy == "schedule_opt":
            reader.set_cache_access_schedule([("slice", "w", (i,)) for i in range(8)])
        reader.get_slices_to_device("w", [0, 1, 2, 3], device="cpu")
        assert _check_host_row_storage(cache, source) == 1
        for i in (4, 4, 0, 1, 7, 2):
            assert torch.equal(reader.get_slices_to_device("w", [i], device="cpu"), source[[i]])
            _check_host_row_storage(cache, source)
        reader.invalidate_cache()
        reader.get_slices_to_device("w", [0, 1, 2, 3], device="cpu")
        assert cache.put(("slice", "w", (2,)), (source[2].clone(),))
        assert _check_host_row_storage(cache, source) == 4
        assert cache.snapshot()["cache_shared_rows"] == 0


def test_shared_host_compaction_failure_preserves_both_parent_allocations(tmp_path, monkeypatch):
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "weights.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=256, cache_expert_slices=True,
                                      cache_exclusive_vram=True, share_host_runs=True) as reader:
        cache = reader._cache
        reader.get_slices_to_device("w", [0, 1, 4, 5], device="cpu")
        promoted = [("slice", "w", (i,)) for i in (0, 4)]
        clone = torch.Tensor.clone
        calls = 0

        def fail_second(row):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise MemoryError("compaction")
            return clone(row)

        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "clone", fail_second)
            with pytest.raises(MemoryError, match="compaction"):
                cache.mark_vram_resident(promoted)
        assert _check_host_row_storage(cache, source) == 2
        assert cache.snapshot()["cache_shared_rows"] == 4
        assert cache.mark_vram_resident(promoted) == 2
        assert _check_host_row_storage(cache, source) == 2
        assert cache.snapshot()["cache_compacted_bytes"] == 64


@pytest.mark.parametrize("reserved", [False, True])
def test_shared_host_run_vram_promotion_does_not_copy_evicted_rows(tmp_path, reserved):
    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "weights.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=256, cache_expert_slices=True,
                                      cache_exclusive_vram=True, share_host_runs=True) as reader:
        cache = reader._cache
        reader.get_slices_to_device("w", [0, 1, 2, 3], device="cpu")
        promoted = [("slice", "w", (i,)) for i in (0, 2, 3)]
        if reserved:
            with cache.reservation(promoted):
                assert cache.mark_vram_resident(promoted) == 0
                assert _check_host_row_storage(cache, source) == 1
        else:
            assert cache.mark_vram_resident(promoted) == 3
        assert _check_host_row_storage(cache, source) == 1
        assert cache.snapshot()["cache_compacted_bytes"] == 32
        assert list(cache._entries) == [("slice", "w", (1,))]


def test_joint_budget_can_reclaim_warm_rows_during_read(tmp_path, monkeypatch):
    import threading

    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "concurrent.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=256, cache_expert_slices=True) as reader:
        reader.get_slices_to_device("w", [0], device="cpu")
        started, resume = threading.Event(), threading.Event()
        read = reader._read_slice_run_batch

        def delayed(*args, **kwargs):
            started.set()
            assert resume.wait(timeout=5)
            return read(*args, **kwargs)

        monkeypatch.setattr(reader, "_read_slice_run_batch", delayed)
        assert reader.warm_expert_cache({"w": (0, 1, 2)})
        try:
            assert started.wait(timeout=5)
            reader.limit_weight_cache(0)
        finally:
            resume.set()
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["cache_entries"] == 0
        assert reader.snapshot()["speculative_warm_failed"] == 0
        reader.limit_weight_cache(None)
        assert torch.equal(reader.get_slices_to_device("w", [2, 0], device="cpu"), source[[2, 0]])


def test_speculative_insert_does_not_replace_demand_or_advance_schedule():
    cache = PackedStreamHostCache(4, eviction_policy="schedule_opt")
    key = ("slice", "w", (0,))
    cache.set_access_schedule([key, key])
    tensor = torch.ones(1)
    assert cache.put(key, (tensor,), speculative=True)
    assert cache._cursor == -1
    assert cache.get(key)[0] is tensor
    assert not cache.put(key, (tensor.clone(),), speculative=True)
    assert cache._cursor == 0
    assert cache.get(key)[0] is tensor


@pytest.mark.parametrize("outcome", ["success", "failure", "invalidate"])
def test_demand_overlap_shares_uncacheable_rows_and_releases_waiters(tmp_path, monkeypatch, outcome):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "concurrent.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=1, cache_expert_slices=True, cache_eviction="schedule_opt",
    ) as reader, ThreadPoolExecutor(max_workers=2) as workers:
        started, second, resume = threading.Event(), threading.Event(), threading.Event()
        original = reader._read_slice_run_batch
        calls = []

        def delayed(key, runs, *, priority):
            calls.append((priority, tuple(runs)))
            if len(calls) == 1:
                started.set()
                assert resume.wait(timeout=5)
                if outcome == "failure":
                    raise OSError("read failure")
            else:
                second.set()
            return original(key, runs, priority=priority)

        reader.set_cache_access_schedule([("slice", "w", (i,)) for i in [0, 1, 1, 2]])
        monkeypatch.setattr(reader, "_read_slice_run_batch", delayed)
        first = workers.submit(reader.get_slices_to_device, "w", [0, 1], device="cpu")
        try:
            assert started.wait(timeout=5)
            other = workers.submit(reader.get_slices_to_device, "w", [2, 1, 1], device="cpu")
            assert second.wait(timeout=5)
            assert reader.warm_expert_cache({"w": [0, 1]})
            reader._warm_future.result(timeout=5)
            assert calls == [("high", ((0, 2),)), ("high", ((2, 1),))]
            assert reader.snapshot()["cache_joined_rows"] == 1
            if outcome == "invalidate":
                reader.invalidate_cache()
                with pytest.raises(RuntimeError, match="invalidated"):
                    other.result(timeout=5)
        finally:
            resume.set()
        if outcome == "success":
            assert torch.equal(first.result(timeout=5), source[[0, 1]])
            assert torch.equal(other.result(timeout=5), source[[2, 1, 1]])
        else:
            for future in (first, other):
                with pytest.raises(OSError if outcome == "failure" else RuntimeError, match="failure|invalidated"):
                    future.result(timeout=5)
        assert not reader._cache._loading
        assert not reader._cache._pending_misses
        assert reader.snapshot()["cache_reserved_keys"] == 0
        assert torch.equal(reader.get_slices_to_device("w", [1], device="cpu"), source[[1]])


def test_stalled_speculation_cannot_block_demand(tmp_path):
    import threading

    source = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    path = tmp_path / "stalled.safetensors"
    save_file({"w": source}, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=8192, cache_expert_slices=True) as reader:
        reader._warm_wave = ("w", frozenset({3}), threading.Event())
        assert torch.equal(reader.get_slices_to_device("w", [2], device="cpu"), source[[2]])
        assert reader._warm_timeouts == 0
        assert torch.equal(reader.get_slices_to_device("w", [3], device="cpu"), source[[3]])
        assert reader._warm_timeouts == 1
        assert torch.equal(reader.get_slices_to_device("w", [3], device="cpu"), source[[3]])
        assert reader._warm_timeouts == 1


def test_reuse_packed_rows_coexists_with_layer_prefetches_and_chains_autograd_bindings(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from mirai.core.models.compressed_weights.packed.packed_stream import (
        _layer_rows,
        reuse_packed_rows,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import (
        _layer_fields,
        packed_prefetch_identity,
        reuse_layer_prefetches,
        save_packed_reuse,
        with_packed_reuse,
    )

    source_a = torch.arange(64, dtype=torch.int32).reshape(8, 8)
    source_b = source_a + 100
    path = tmp_path / "coexist.safetensors"
    save_file({"block.layers.1.wa": source_a, "block.layers.1.wb": source_b}, path)

    with StreamingPackedTensorMapping(path, prefetch_depth=2) as reader:
        adapter, _view = _adapter(reader, "cpu")
        adapter._reuse_bytes = 4096
        identity_a = packed_prefetch_identity("block.layers.1.wa", (1, 3, 5), device="cpu", dtype=None)
        assert reader.prefetch_slices_to_device("block.layers.1.wa", (1, 3, 5), device="cpu")
        reader._prefetch._entries[identity_a].future.result(timeout=5)
        adapter._packed_prefetches[1].append((reader._prefetch, identity_a))

        ctx = SimpleNamespace()
        seen_in_worker = []

        @with_packed_reuse
        def fake_backward(saved_ctx):
            seen_in_worker.append((_layer_rows.get() is not None, _layer_fields.get() is not None))

        with adapter.enter_layer_residency(1, active_experts=frozenset({1, 3, 5})):
            # Both layer-level prefetch reuse and row reuse remain active together.
            assert _layer_rows.get() is not None
            assert _layer_fields.get() is not None
            cache = _layer_rows.get()
            save_packed_reuse(ctx)
            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(fake_backward, ctx).result(timeout=5)
            assert seen_in_worker == [(True, True)]

            # Union-covered key 'wa' comes from _layer_fields (0 row-cache budget);
            # uncovered key 'wb' is cached in _layer_rows for subsequent reuse.
            budget_before = cache.remaining
            with reader.borrow_packed_fields(("block.layers.1.wa", "block.layers.1.wb"), (1, 3), device="cpu") as vals:
                assert torch.equal(vals[0], source_a[[1, 3]])
                assert torch.equal(vals[1], source_b[[1, 3]])
            row_bytes_wb = source_b[[1, 3]].numel() * source_b.element_size()
            assert budget_before - cache.remaining == row_bytes_wb

            # Second borrow reuses 'wa' from union prefetch and 'wb' from _layer_rows.
            with reader.borrow_packed_fields(("block.layers.1.wa", "block.layers.1.wb"), (1, 3), device="cpu") as vals:
                assert torch.equal(vals[0], source_a[[1, 3]])
                assert torch.equal(vals[1], source_b[[1, 3]])
            assert cache.hits == 1
            assert reader.snapshot()["prefetch_layer_reuses"] >= 1

        # After scope exit, retained ctx cannot resurrect either binding on a worker thread.
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(fake_backward, ctx).result(timeout=5)
        assert seen_in_worker == [(True, True), (False, False)]

        # Owned misses (borrowed=False) are retained directly without cloning.
        with reuse_packed_rows(4096) as cache:
            with reader.borrow_packed_fields(("block.layers.1.wb",), (2, 4), device="cpu") as first:
                first_ptr = first[0].data_ptr()
            with reader.borrow_packed_fields(("block.layers.1.wb",), (2, 4), device="cpu") as second:
                assert second[0].data_ptr() == first_ptr
                assert cache.hits == 1


def test_host_cache_evict_before_admit_slab_and_overread_share_runs(tmp_path):
    source = torch.arange(8 * 16, dtype=torch.int32).reshape(8, 16)
    path = tmp_path / "slab.safetensors"
    save_file({"w": source}, path)

    row_bytes = 16 * 4
    # Capacity fits 4 rows; admitting a 2-row slab after 4 rows must evict the
    # oldest 2-row slab cleanly without exceeding capacity.
    cache = PackedStreamHostCache(4 * row_bytes, eviction_policy="lru", share_runs=True)
    gen = cache.generation
    slab0 = source[0:2].clone()
    slab1 = source[2:4].clone()
    slab2 = source[4:6].clone()
    assert cache.admit_run([("slice", "w", (0,)), ("slice", "w", (1,))], slab0, speculative=False, generation=gen)
    assert cache.admit_run([("slice", "w", (2,)), ("slice", "w", (3,))], slab1, speculative=False, generation=gen)
    assert cache.snapshot()["cache_resident_bytes"] == 4 * row_bytes
    assert cache.admit_run([("slice", "w", (4,)), ("slice", "w", (5,))], slab2, speculative=False, generation=gen)
    assert cache.snapshot()["cache_resident_bytes"] <= 4 * row_bytes
    assert not cache.contains(("slice", "w", (0,))) and not cache.contains(("slice", "w", (1,)))
    assert cache.contains(("slice", "w", (4,))) and cache.contains(("slice", "w", (5,)))

    # Single 4-row slab in a 4-row cache: admitting 2 new rows must stop victim selection
    # once the 2-row deficit is satisfied and compact only the 2 surviving rows instead of
    # evicting the entire slab and leaving half the cache empty.
    single_slab_cache = PackedStreamHostCache(4 * row_bytes, eviction_policy="lru", share_runs=True)
    single_gen = single_slab_cache.generation
    full_slab = source[0:4].clone()
    incoming_slab = source[4:6].clone()
    assert single_slab_cache.admit_run(
        [("slice", "w", (i,)) for i in range(4)], full_slab, speculative=False, generation=single_gen
    )
    assert single_slab_cache.admit_run(
        [("slice", "w", (4,)), ("slice", "w", (5,))], incoming_slab, speculative=False, generation=single_gen
    )
    snap = single_slab_cache.snapshot()
    assert snap["cache_resident_bytes"] == 4 * row_bytes
    assert snap["cache_compacted_bytes"] == 2 * row_bytes
    assert not single_slab_cache.contains(("slice", "w", (0,)))
    assert not single_slab_cache.contains(("slice", "w", (1,)))
    assert single_slab_cache.contains(("slice", "w", (2,)))
    assert single_slab_cache.contains(("slice", "w", (3,)))
    assert single_slab_cache.contains(("slice", "w", (4,)))
    assert single_slab_cache.contains(("slice", "w", (5,)))
    row2 = single_slab_cache.get(("slice", "w", (2,)))[0]
    row3 = single_slab_cache.get(("slice", "w", (3,)))[0]
    assert torch.equal(row2, source[2]) and torch.equal(row3, source[3])
    assert row2.untyped_storage().nbytes() == row_bytes
    assert row3.untyped_storage().nbytes() == row_bytes

    # With share_host_runs=True and expert_read_gap_bytes covering 1 row, reading [0, 1, 2, 3, 5]
    # (1-row gap <= 25% demand budget) overreads row 4 into the shared slab so a follow-up read
    # of [4] causes 0 storage reads.
    with StreamingPackedTensorMapping(
        path,
        cache_capacity_bytes=8 * row_bytes,
        cache_expert_slices=True,
        share_host_runs=True,
        expert_read_gap_bytes=row_bytes,
    ) as reader:
        first = reader.get_slices_to_device("w", [0, 1, 2, 3, 5], device="cpu")
        assert torch.equal(first, source[[0, 1, 2, 3, 5]])
        bytes_after_first = reader.snapshot()["storage_read_bytes"]
        gap = reader.get_slices_to_device("w", [4], device="cpu")
        assert torch.equal(gap, source[[4]])
        assert reader.snapshot()["storage_read_bytes"] == bytes_after_first
        # Warm-hit fast path on strictly increasing indices also does 0 disk reads.
        warm = reader.get_slices_to_device("w", [0, 2, 4, 5], device="cpu")
        assert torch.equal(warm, source[[0, 2, 4, 5]])
        assert reader.snapshot()["storage_read_bytes"] == bytes_after_first


@pytest.mark.parametrize("mode", ["lru", "scan_resistant", "schedule_opt", "exclusive_vram"])
def test_speculative_warmup_overread_respects_gap_admission_policies(tmp_path, mode):
    source = torch.arange(8 * 16, dtype=torch.int32).reshape(8, 16)
    path = tmp_path / "speculative_overread.safetensors"
    save_file({"w": source}, path)

    row_bytes = 16 * 4
    eviction = mode if mode in {"scan_resistant", "schedule_opt"} else "lru"
    exclusive_vram = mode == "exclusive_vram"
    with StreamingPackedTensorMapping(
        path,
        cache_capacity_bytes=12 * row_bytes,
        cache_expert_slices=True,
        cache_eviction=eviction,
        cache_exclusive_vram=exclusive_vram,
        share_host_runs=True,
        expert_read_gap_bytes=row_bytes,
    ) as reader:
        if mode == "schedule_opt":
            reader.set_cache_access_schedule([("slice", "w", (i,)) for i in range(8)])
        if exclusive_vram:
            reader._cache.mark_vram_resident([("slice", "w", (0,))])

        reader._warm_expert_cache({"w": [0, 1, 2, 3, 5]})

        if mode == "lru":
            assert reader._cache.contains(("slice", "w", (4,)))
            assert reader.snapshot()["cache_shared_run_bytes"] == 6 * row_bytes
            for idx in (0, 1, 2, 3, 4, 5):
                assert torch.equal(reader._cache.get(("slice", "w", (idx,)))[0], source[idx])
        else:
            assert not reader._cache.contains(("slice", "w", (4,)))
            assert reader.snapshot()["cache_shared_run_bytes"] == 0
            expected_cached = (1, 2, 3, 5) if exclusive_vram else (0, 1, 2, 3, 5)
            if exclusive_vram:
                assert not reader._cache.contains(("slice", "w", (0,)))
            for idx in expected_cached:
                row = reader._cache.get(("slice", "w", (idx,)))[0]
                assert torch.equal(row, source[idx])
                assert row.untyped_storage().nbytes() == row_bytes
