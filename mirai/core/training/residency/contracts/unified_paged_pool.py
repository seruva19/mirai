"""CPU contracts for page admission, generations, leases, and lookup."""

from __future__ import annotations

from unittest import mock
from types import SimpleNamespace
from collections import deque
import weakref
from dataclasses import FrozenInstanceError

import pytest
import torch

from mirai.config.schema import ConfigError, MemoryConfig, TrainingConfig
from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
from mirai.core.models.magi2_preview.packed_mlp_graph import PackedMlpGraphCache
from mirai.core.moe.runtime.graph_compatible_offload import (
    DirectPageCaptureDescriptor,
    DevicePagedGraphExecutor,
    GraphPageSpec,
    TemporalPagedReference,
    require_paged_graph_executor,
)
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLineage
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
from mirai.core.training.residency.unified_paged_pool import PageKind, UnifiedPagedPool


class Fence:
    def __init__(self, ready: bool = False) -> None:
        self.ready = ready

    def query(self) -> bool:
        return self.ready


def make_pool(pages=8, *, floor=0):
    planner = DeviceResidencyPlanner(pages * 4)
    pool = UnifiedPagedPool(planner=planner, owner="pages", capacity_bytes=pages * 4,
                            page_bytes=4, weight_floor_pages=floor)
    return pool, planner


def weight(pool, key, values):
    tensor = torch.tensor(values, dtype=torch.uint8)
    handle, created = pool.request(key, tensor.numel(), kind=PageKind.WEIGHT)
    assert created
    pool.write_reference(handle, (tensor,))
    return handle


def test_backing_allocation_is_reserved_and_failure_rolls_back():
    planner = DeviceResidencyPlanner(32)
    with mock.patch("torch.empty", side_effect=MemoryError("allocation")):
        with pytest.raises(MemoryError, match="allocation"):
            UnifiedPagedPool(planner=planner, owner="pages", capacity_bytes=32, page_bytes=4)
    assert planner.snapshot()["reserved_bytes"] == 0
    pool = UnifiedPagedPool(planner=planner, owner="pages", capacity_bytes=32, page_bytes=4)
    assert planner.snapshot()["reservations"] == {"pages": 32}
    assert pool._storage.numel() == 32
    with pytest.raises(ValueError, match="already in use"):
        UnifiedPagedPool(planner=planner, owner="pages", capacity_bytes=4, page_bytes=4)
    pool.close()
    assert planner.snapshot()["reserved_bytes"] == 0


def test_atomic_unique_planner_reservation():
    planner = DeviceResidencyPlanner(8)
    planner.reserve_new("owner", 4)
    with pytest.raises(ValueError, match="already in use"):
        planner.reserve_new("owner", 2)
    assert planner.snapshot()["reservations"] == {"owner": 4}


def test_duplicate_requests_and_stale_generations():
    pool, _ = make_pool()
    first, created = pool.request("key", 3, kind=PageKind.WEIGHT)
    assert created
    assert pool.request("key", 3, kind=PageKind.WEIGHT) == (first, False)
    with pytest.raises(ValueError, match="incompatible"):
        pool.request("key", 4, kind=PageKind.WEIGHT)
    with pytest.raises(RuntimeError, match="not ready"):
        pool.acquire(first)
    pool.write_reference(first, (torch.tensor([1, 2, 3], dtype=torch.uint8),))
    pool.invalidate(first)
    second = weight(pool, "key", [4, 5, 6])
    assert second.slot == first.slot and second.generation > first.generation
    with pytest.raises(ValueError, match="stale"):
        pool.acquire(first)
    pool.close()


def test_reference_copy_failure_invalidates_only_the_unpublished_generation():
    pool, _ = make_pool(4)
    resident = weight(pool, "resident", [9, 8, 7, 6])
    pending, _ = pool.request("pending", 6, kind=PageKind.WEIGHT)
    payload = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.uint8)
    with mock.patch.object(torch.Tensor, "copy_", side_effect=RuntimeError("copy failed")):
        with pytest.raises(RuntimeError, match="copy failed"):
            pool.write_reference(pending, (payload,))
    assert pool.current_handle("pending") is None
    assert pool.current_handle("resident") == resident
    with pytest.raises(ValueError, match="stale"):
        pool.acquire(pending)
    replacement = weight(pool, "replacement", [3, 2, 1])
    assert replacement.slot == pending.slot and replacement.generation > pending.generation
    pool.close()


def test_readers_and_transfers_are_independently_protected_and_reaped():
    pool, _ = make_pool(2)
    first = weight(pool, "first", [1, 2, 3, 4])
    second, _ = pool.request("second", 4, kind=PageKind.WEIGHT)
    source = object()
    pool.begin_transfer(second, source=source)
    transfer = Fence()
    pool.finish_transfer(second, transfer, source=source)
    lease = pool.acquire(first)
    reader = Fence()
    lease.release(reader)
    with pytest.raises(MemoryError, match="protected"):
        pool.request("third", 4, kind=PageKind.WEIGHT)
    transfer.ready = True
    pool.reap()
    assert pool.snapshot()["pending_transfers"] == 0
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate(first)
    third, _ = pool.request("third", 4, kind=PageKind.WEIGHT, forecast=("first",))
    assert third.pages == second.pages
    reader.ready = True
    pool.reap()
    pool.invalidate(first)
    pool.close()


def test_reap_checks_all_reader_fences_and_keeps_failed_transfer_quarantined():
    pool, _ = make_pool(3)
    a = weight(pool, "a", [1])
    b = weight(pool, "b", [2])
    la, lb = pool.acquire(a), pool.acquire(b)
    fa, fb = Fence(), Fence(True)
    la.release(fa)
    lb.release(fb)
    pool.reap()
    pool.invalidate(b)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate(a)
    failed, _ = pool.request("failed", 4, kind=PageKind.WEIGHT)
    pool.begin_transfer(failed, source=object())
    pool.fail_transfer(failed)
    pool.reap()
    with pytest.raises(RuntimeError, match="failed transfer"):
        pool.request("failed", 4, kind=PageKind.WEIGHT)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.close()
    done = Fence(True)
    pool.fence_failed_transfer(failed, done)
    pool.reap()
    assert pool.current_handle("failed") is None
    fa.ready = True
    pool.reap()
    pool.close()


def test_ordered_reader_waits_for_pending_transfer_and_blocks_late_failure():
    pool, _ = make_pool(2)
    handle, _ = pool.request("pending", 4, kind=PageKind.WEIGHT)
    pool.begin_transfer(handle, source=object())
    transfer, reader = Fence(), Fence()
    pool.finish_transfer(handle, transfer, source=object())
    stream = mock.Mock()
    lease = pool.acquire_ordered(handle, stream=stream)
    stream.wait_event.assert_called_once_with(transfer)
    with pytest.raises(RuntimeError, match="not ready"):
        pool.acquire(handle)
    with pytest.raises(RuntimeError, match="ordered readers"):
        pool.fail_transfer(handle)
    lease.release(reader)
    transfer.ready = True
    pool.reap()
    assert pool.current_handle("pending") == handle
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate(handle)
    reader.ready = True
    pool.reap()
    pool.invalidate(handle)
    pool.close()


def test_ordered_remap_protects_sources_surplus_and_overwrite_stream():
    class Source:
        pass

    pool, _ = make_pool(2)
    pool.device = torch.device("cuda:0")
    producer = SimpleNamespace(device=pool.device, cuda_stream=11, wait_event=mock.Mock())
    overwrite = SimpleNamespace(device=pool.device, cuda_stream=12, wait_event=mock.Mock())
    other = SimpleNamespace(device=pool.device, cuda_stream=13, wait_event=mock.Mock())
    old, _ = pool.request("old", 8, kind=PageKind.WEIGHT)
    source = Source()
    source_ref = weakref.ref(source)
    pool.begin_transfer(old, source=source)
    transfer, reader = Fence(), Fence()
    pool.finish_transfer(old, transfer, source=source)
    lease = pool.acquire_ordered(old, stream=producer)
    lease.release(reader)
    del source

    new, _ = pool.request_ordered_weight("new", 4, stream=overwrite)
    assert overwrite.wait_event.call_args_list == [mock.call(transfer), mock.call(reader)]
    assert new.pages == old.pages[:1] and new.generation > old.generation
    assert pool.snapshot()["retired_pages"] == 1
    assert source_ref() is not None
    with pytest.raises(ValueError, match="stale"):
        pool.acquire_ordered(old, stream=producer)
    with pytest.raises(MemoryError, match="protected"):
        pool.request("generic", 4, kind=PageKind.WEIGHT)
    with pytest.raises(RuntimeError, match="admission stream"):
        pool.begin_transfer(new, source=object(), stream=other)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate(new)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.close()

    # A second ordered stream can use the surplus only after waiting itself.
    extra, _ = pool.request_ordered_weight("extra", 4, stream=other)
    assert extra.pages == old.pages[1:]
    assert other.wait_event.call_args_list == [mock.call(transfer), mock.call(reader)]
    with pytest.raises(RuntimeError, match="admission stream"):
        pool.begin_transfer(extra, source=object(), stream=overwrite)
    transfer.ready = True
    pool.reap()
    assert source_ref() is None
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate(extra)
    reader.ready = True
    pool.reap()
    pool.invalidate_many((new, extra))
    pool.close()


def test_ordered_admission_is_atomic_and_refuses_unfenced_or_live_uses():
    pool, _ = make_pool(2)
    first = weight(pool, "first", [1, 2, 3, 4])
    second = weight(pool, "second", [5, 6, 7, 8])
    pool.device = torch.device("cuda:0")
    stream = SimpleNamespace(device=pool.device, cuda_stream=21, wait_event=mock.Mock())
    live = pool.acquire(first)
    fenced = pool.acquire(second)
    done = Fence()
    fenced.release(done)
    with pytest.raises(MemoryError, match="protected"):
        pool.request_ordered_weight("too-large", 8, stream=stream)
    assert pool.current_handle("first") == first and pool.current_handle("second") == second
    live.release(Fence())
    before = pool.snapshot()
    stream.wait_event.side_effect = RuntimeError("wait failed")
    with pytest.raises(RuntimeError, match="wait failed"):
        pool.request_ordered_weight("replacement", 8, stream=stream)
    assert pool.snapshot() == before
    assert pool.current_handle("first") == first and pool.current_handle("second") == second
    for _, fence in pool._read_fences:
        fence.ready = True
    pool.reap()
    failed, _ = pool.request("failed", 4, kind=PageKind.WEIGHT)
    pool.begin_transfer(failed, source=object())
    pool.fail_transfer(failed)
    with pytest.raises(MemoryError, match="protected"):
        pool.request_ordered_weight("large", 8, stream=stream, forecast=("first", "second"))
    pool.fence_failed_transfer(failed, Fence(True))
    pool.reap()
    pool.close()


def test_magi_backpressure_waits_only_at_the_fixed_batch_bound():
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding

    binding = object.__new__(Magi2PackedPageBinding)
    first, second = mock.Mock(), mock.Mock()
    first.query.return_value = second.query.return_value = False
    binding._pool = mock.Mock()
    binding._inflight = deque((first,))
    binding._apply_backpressure()
    first.synchronize.assert_not_called()
    binding._inflight.append(second)
    binding._apply_backpressure()
    first.synchronize.assert_called_once_with()
    second.synchronize.assert_not_called()
    assert list(binding._inflight) == [second]
    second.synchronize.side_effect = RuntimeError("completion failed")
    binding._inflight.append(mock.Mock())
    with pytest.raises(RuntimeError, match="completion failed"):
        binding._apply_backpressure()
    assert binding._inflight[0] is second


@pytest.mark.parametrize("values", [(-1, 2, 5), (2, 1, 5), (2, 7, 5), (2, 4, 4)])
def test_magi_invalid_boundaries_are_sanitized_before_replay(values, monkeypatch):
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding

    observed = []
    monkeypatch.setattr(torch, "_assert_async", lambda condition, message: observed.append(bool(condition)))
    ends = torch.tensor(values, dtype=torch.int32)
    safe = Magi2PackedPageBinding._validate_boundaries(ends, 5)
    assert observed == [False]
    assert safe.tolist() == [0, 0, 0]
    safe[-1] = 8
    assert safe.tolist() == [0, 0, 8]
    valid = torch.tensor([2, 2, 5], dtype=torch.int32)
    assert torch.equal(Magi2PackedPageBinding._validate_boundaries(valid, 5), valid)
    assert observed[-1] is True


def test_contiguous_suffix_workspace_is_bounded_and_never_evicts():
    pool, _ = make_pool(6, floor=1)
    workspace, created = pool.request_contiguous_workspace("gather", 8, suffix=True)
    assert created and workspace.pages == (4, 5)
    assert pool.request_contiguous_workspace("gather", 8, suffix=True) == (workspace, False)
    first = weight(pool, "first", [1])
    before = pool.snapshot()
    with pytest.raises(MemoryError, match="contiguous"):
        pool.request_contiguous_workspace("another", 4, suffix=True)
    assert pool.snapshot() == before and pool.current_handle("first") == first
    pool.invalidate(workspace)
    replacement, _ = pool.request_contiguous_workspace("gather", 8, suffix=True)
    assert replacement.generation > workspace.generation
    with pytest.raises(ValueError, match="stale"):
        pool.acquire(workspace)
    pool.close()


def test_contiguous_graph_inputs_evict_only_idle_weights():
    pool, _ = make_pool(6, floor=2)
    gather, _ = pool.request_contiguous_workspace("gather", 8, suffix=True)
    active = weight(pool, "active", [1] * 8)
    cold = weight(pool, "cold", [2] * 8)
    active_lease, cold_lease = pool.acquire(active), pool.acquire(cold)
    before = pool.snapshot()
    with pytest.raises(MemoryError, match="contiguous"):
        pool.request_contiguous_workspace("inputs", 8, evict_weights=True)
    assert pool.snapshot() == before
    cold_lease.release()
    inputs, created = pool.request_contiguous_workspace("inputs", 8, evict_weights=True)
    assert created and inputs.pages == cold.pages
    assert pool.current_handle("cold") is None
    assert pool.current_handle("active") == active
    assert pool.current_handle("gather") == gather
    inputs_lease = pool.acquire_workspace(inputs)
    assert inputs_lease.contiguous_bytes().numel() == 8
    inputs_lease.release()
    with pytest.raises(RuntimeError, match="released"):
        inputs_lease.contiguous_bytes()
    active_lease.release()
    pool.close()


@pytest.mark.parametrize("forecast, expected", [
    (None, (0, 1)),
    (("a", "b", "a"), (2, 3)),
    (("a", "c", "a", "b", "d"), (1, 2)),
    (("c", "d", "a", "b"), (0, 1)),
    (("a", "c"), (1, 2)),
    (("a", "b", "c", "d"), (2, 3)),
])
def test_contiguous_workspace_forecast_breaks_equal_cost_ties(forecast, expected):
    pool, _ = make_pool(4, floor=2)
    handles = {key: weight(pool, key, [1] * 4) for key in ("a", "b", "c", "d")}
    kwargs = {} if forecast is None else {"forecast": forecast}
    workspace, created = pool.request_contiguous_workspace("workspace", 8, evict_weights=True, **kwargs)
    assert created and workspace.pages == expected
    for key, handle in handles.items():
        assert pool.current_handle(key) == (None if handle.pages[0] in expected else handle)
    pool.close()


def test_contiguous_workspace_forecast_keeps_whole_weight_cost_primary():
    pool, _ = make_pool(5)
    distant = weight(pool, "distant", [1] * 12)
    near = weight(pool, "near", [2] * 4)
    nearer = weight(pool, "nearer", [3] * 4)
    workspace, _ = pool.request_contiguous_workspace(
        "workspace", 8, evict_weights=True, forecast=("near", "nearer", "distant"),
    )
    assert workspace.pages == (3, 4)
    assert pool.current_handle("distant") == distant
    assert pool.current_handle("near") is None and pool.current_handle("nearer") is None
    pool.close()


def test_contiguous_workspace_forecast_tracks_fragmented_victims():
    pool, _ = make_pool(6, floor=2)
    a = weight(pool, "a", [1] * 4)
    gap_one = weight(pool, "gap-one", [1] * 4)
    b = weight(pool, "b", [1] * 4)
    gap_two = weight(pool, "gap-two", [1] * 4)
    c = weight(pool, "c", [1] * 4)
    pending, _ = pool.request("pending", 4, kind=PageKind.WEIGHT)
    pool.invalidate(gap_one)
    pool.invalidate(gap_two)
    fragmented = weight(pool, "fragmented", [1] * 8)
    assert fragmented.pages == (1, 3)
    workspace, _ = pool.request_contiguous_workspace(
        "workspace", 8, evict_weights=True, forecast=("a", "b", "c", "fragmented"),
    )
    assert workspace.pages == (3, 4)
    assert pool.current_handle("a") == a and pool.current_handle("b") == b
    assert pool.current_handle("c") is None and pool.current_handle("fragmented") is None
    assert pool.current_handle("pending") == pending and pool.snapshot()["free_bytes"] == 4
    pool.close()


def test_contiguous_workspace_forecast_failure_preserves_pending_and_pinned_weights():
    pool, _ = make_pool(4)
    active = weight(pool, "active", [1] * 4)
    pending, _ = pool.request("pending", 4, kind=PageKind.WEIGHT)
    other = weight(pool, "other", [2] * 4)
    tail, _ = pool.request("tail", 4, kind=PageKind.WEIGHT)
    active_lease, other_lease = pool.acquire(active), pool.acquire(other)
    before = pool.snapshot()
    with pytest.raises(MemoryError, match="contiguous"):
        pool.request_contiguous_workspace("workspace", 8, evict_weights=True, forecast=("pending",))
    assert pool.snapshot() == before
    assert all(pool.current_handle(handle.key) == handle for handle in (active, pending, other, tail))
    active_lease.release()
    other_lease.release()
    pool.close()


def test_workspace_writer_is_exclusive_until_its_fence_completes():
    pool, _ = make_pool(4)
    workspace, _ = pool.request_contiguous_workspace("workspace", 8, suffix=True)
    reader = pool.acquire(workspace)
    with pytest.raises(RuntimeError, match="exclusive"):
        pool.acquire_workspace(workspace)
    reader.release()
    writer = pool.acquire_workspace(workspace)
    with pytest.raises(RuntimeError, match="not ready"):
        pool.acquire(workspace)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate(workspace)
    done = Fence()
    writer.release(done)
    pool.reap()
    with pytest.raises(RuntimeError, match="exclusive"):
        pool.acquire_workspace(workspace)
    done.ready = True
    pool.reap()
    pool.invalidate(workspace)
    pool.close()


def test_workspace_growth_evicts_farthest_forecast_and_failure_is_atomic():
    pool, planner = make_pool(6, floor=1)
    a = weight(pool, "a", [1])
    b = weight(pool, "b", [2])
    c = weight(pool, "c", [3])
    workspace, _ = pool.request("workspace", 4, kind=PageKind.WORKSPACE)
    workspace = pool.resize_workspace(workspace, 13, forecast=("a", "b", "a"))
    assert pool.current_handle("c") is None
    assert pool.current_handle("a") == a and pool.current_handle("b") == b
    with pytest.raises(ValueError, match="stale"):
        pool.acquire(c)
    before = pool.snapshot()
    with pytest.raises(MemoryError, match="floor"):
        pool.resize_workspace(workspace, 24)
    assert pool.snapshot() == before and pool.current_handle("workspace") == workspace
    assert planner.snapshot()["reserved_bytes"] == 24
    pool.close()


def test_reference_gather_uses_noncontiguous_pages_and_zeroes_padding():
    pool, _ = make_pool(9)
    a = weight(pool, "a", [1, 2, 3, 4])
    temporary = weight(pool, "temporary", [99, 99, 99, 99])
    weight(pool, "b", [4, 3, 2, 1])
    pool.invalidate(temporary)
    c = weight(pool, "c", [5, 6, 7, 8, 9, 10])
    assert c.pages == (1, 3)
    assert pool._storage[c.pages[-1]].tolist() == [9, 10, 0, 0]
    workspace, _ = pool.request("workspace", 18, kind=PageKind.WORKSPACE)
    with pool.acquire(a) as la, pool.acquire(c) as lc, pool.acquire(workspace) as output:
        pool.gather_reference((lc, la, lc), output)
        result = [byte for page in pool.reference_views(output) for byte in page.tolist()]
        assert result == [5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0]
        assert pool._storage[workspace.pages[-1]].tolist() == [0, 0, 0, 0]
    pool.close()


def test_invalidation_is_atomic_and_graph_cache_drain_fails_closed():
    pool, _ = make_pool()
    a, b = weight(pool, "a", [1]), weight(pool, "b", [2])
    lease = pool.acquire(b)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate_many((a, b))
    assert pool.current_handle("a") == a and pool.current_handle("b") == b
    lease.release()
    pool.invalidate_many((a, b))
    pool.close()
    cache = PackedMlpGraphCache(2)
    first, second = mock.Mock(), mock.Mock()
    first.failed = second.failed = False
    second.done.synchronize.side_effect = RuntimeError("event failed")
    cache._entries.update({"first": first, "second": second})
    with pytest.raises(RuntimeError, match="event failed"):
        cache.invalidate()
    assert len(cache._entries) == 2
    second.done.synchronize.side_effect = None
    cache.invalidate()
    assert not cache._entries
    cache._entries["failed"] = first
    first.failed = True
    with pytest.raises(RuntimeError, match="completion could not be verified"):
        cache.invalidate()
    assert len(cache._entries) == 1


def test_temporal_reference_reuses_t15_physical_keys_and_deduplicates():
    pool, _ = make_pool()
    prefetch = TemporalPagedReference(pool, max_prefetch=2)
    prefetch.begin_clip("clip")
    cond = TemporalExpertLineage("clip", "m", "l", "cond", "cpu", "v", "r")
    uncond = TemporalExpertLineage("clip", "m", "l", "uncond", "cpu", "v", "r")
    predictions = {cond: ((0, 2),), uncond: ((0, 4), (1, 1))}
    calls = []

    def key_for(lineage, expert, projection):
        return ExpertDeviceCache.key(f"{lineage.layer}:{projection}", expert, lineage.device)

    def source(lineage, expert, projection):
        calls.append(expert)
        return (torch.tensor([expert + 1], dtype=torch.uint8),)

    assert prefetch.schedule(predictions, projections=("w",), key_for=key_for, source=source) == 2
    assert calls == [0, 1]
    assert prefetch.schedule(predictions, projections=("w",), key_for=key_for, source=source) == 0
    assert calls == [0, 1]
    prefetch.begin_clip("next")
    assert pool.snapshot()["weight_bytes"] == 0
    pool.close()


def test_device_executor_rejects_a_cpu_pool():
    pool, _ = make_pool()
    with pytest.raises(RuntimeError, match="requires a CUDA pool"):
        require_paged_graph_executor(pool, GraphPageSpec(2, 2, 4))
    pool.close()


def test_direct_page_capture_descriptor_is_frozen_with_exact_logical_sizes():
    descriptor = DirectPageCaptureDescriptor(
        arena_storage=torch.empty(4096, dtype=torch.uint8),
        page_table=torch.empty(8, dtype=torch.int64), page_bytes=64,
        max_pages_per_handle=2, logical_sizes=(70, 48), capacity_bytes=4096,
    )
    assert descriptor.logical_sizes == (70, 48)
    assert descriptor.max_pages_per_handle == 2
    assert descriptor.capacity_bytes == 4096
    with pytest.raises(FrozenInstanceError):
        descriptor.logical_sizes = (64, 64)


def test_full_table_staging_ring_returns_nonblocking_backpressure():
    executor = object.__new__(DevicePagedGraphExecutor)
    executor.pool = SimpleNamespace(device="cuda:0")
    executor._closed = executor._broken = False
    executor._capture = executor._active_output = None
    executor._host_table_events = [mock.Mock(), mock.Mock()]
    for event in executor._host_table_events:
        event.query.return_value = False
    stream = mock.Mock(device="cuda:0")
    with mock.patch.object(executor, "_validate_handles"):
        with pytest.raises(RuntimeError, match="staging slots are busy"):
            executor.publish((), stream=stream)
    for event in executor._host_table_events:
        event.query.assert_called_once_with()
        event.synchronize.assert_not_called()
    stream.wait_event.assert_not_called()


def test_paged_runtime_config_is_inference_only_and_requires_a_budget():
    from mirai.core.training.runtime.contract import validate_training_runtime_config
    from mirai.core.training.trainer import Trainer

    assert TrainingConfig.from_dict({}).memory.unified_paged_vram_pool is False
    with pytest.raises(ConfigError, match="positive"):
        TrainingConfig.from_dict({"memory": {"unified_paged_vram_pool": True}})
    with pytest.raises(ConfigError, match="must be a boolean"):
        MemoryConfig(unified_paged_vram_pool=1)
    for invalid in (-1, float("inf"), float("nan"), True, "1"):
        with pytest.raises(ConfigError, match="finite and non-negative"):
            MemoryConfig(unified_paged_vram_pool_gib=invalid)
    config = TrainingConfig.from_dict({"memory": {
        "unified_paged_vram_pool": True, "unified_paged_vram_pool_gib": 1,
    }})
    with pytest.raises(ValueError, match="inference-only"):
        validate_training_runtime_config(config)
    with pytest.raises(ValueError, match="inference-only"):
        Trainer(config)


def test_magi_paged_binding_requires_explicit_budget_and_supported_backend():
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEPlan, Magi2GroupedMoEPolicyError, Magi2QuantizedGroupedMoEBackend,
    )
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding

    with pytest.raises(ValueError, match="enabled shared residency planner"):
        Magi2PackedPageBinding(planner=DeviceResidencyPlanner(), owner="probe", max_arena_bytes=4096,
                               page_bytes=256, device="cuda:0")
    planner = DeviceResidencyPlanner(4096)
    with pytest.raises(ValueError, match="arena byte limit"):
        Magi2PackedPageBinding(planner=planner, owner="probe", max_arena_bytes=0,
                               page_bytes=256, device="cuda:0")
    with pytest.raises(ValueError, match="explicit CUDA device index"):
        Magi2PackedPageBinding(planner=planner, owner="probe", max_arena_bytes=4096,
                               page_bytes=256, device="cuda")
    binding = Magi2PackedPageBinding(planner=planner, owner="probe", max_arena_bytes=4096,
                                     page_bytes=256, device="cuda:0")
    backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan())
    assert backend._paged_graph_provider is None
    with pytest.raises(Magi2GroupedMoEPolicyError, match="compatible persistent"):
        Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan(), paged_graph_provider=binding)
    assert planner.snapshot()["reserved_bytes"] == 0
    binding.close()


@pytest.mark.parametrize("backend, pages", [("torch", 15), ("triton", 8)])
def test_magi_graph_workspace_budget_layout_and_release(backend, pages):
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding

    planner = DeviceResidencyPlanner(4096)
    pool = UnifiedPagedPool(planner=planner, owner="graph-buffers", capacity_bytes=4096, page_bytes=64)
    binding = object.__new__(Magi2PackedPageBinding)
    binding._pool_graph_inputs = True
    binding._pool = pool
    binding._input_lease = None
    binding._static_rows = binding._static_ends = binding._mlp_workspace = None
    binding._layout = SimpleNamespace(
        weight_shapes=((4, 3, 7), (4, 3, 7), (4, 7, 3)),
        weight_dtypes=(torch.float16, torch.float16, torch.bfloat16),
    )
    binding.activation_backend = backend
    binding.spare_pages, binding.page_bytes = pages - 1, 64
    rows = torch.empty((5, 3), dtype=torch.float16)
    ends = torch.empty(4, dtype=torch.int64)
    tensors = (torch.tensor([1]), torch.tensor([2]), torch.tensor([3]))
    forecast = binding._field_keys(tensors)
    assert forecast == tuple((id(tensor), tensor.data_ptr(), tensor._version) for tensor in tensors)
    with pytest.raises(MemoryError, match="workspace budget"):
        binding._allocate_graph_inputs(rows, ends, 8, forecast=forecast)
    assert pool.snapshot()["workspace_bytes"] == 0
    binding.spare_pages = pages
    with mock.patch.object(pool, "request_contiguous_workspace", wraps=pool.request_contiguous_workspace) as reserve:
        binding._allocate_graph_inputs(rows, ends, 8, forecast=forecast)
    reserve.assert_called_once_with("magi-graph-inputs", pages * 64, evict_weights=True,
                                    forecast=forecast, allow_alias=True)
    workspace = binding._mlp_workspace
    buffers = (binding._static_rows, binding._static_ends, workspace.gate, workspace.up,
               workspace.hidden, workspace.output, workspace.tile_rows, workspace.tile_ends)
    assert [tensor.shape for tensor in buffers] == [
        (8, 3), (4,), (8, 7), (8, 7), (8, 7), (8, 3), (4,), (4,),
    ]
    assert [tensor.dtype for tensor in buffers] == [
        torch.float16, torch.int64, torch.float16, torch.float16, torch.bfloat16,
        torch.bfloat16, torch.int64, torch.int32,
    ]
    assert (workspace.activation_scratch is not None) == (backend == "torch")
    if workspace.activation_scratch is not None:
        assert all(t.shape == (8, 7) and t.dtype == torch.float32 for t in workspace.activation_scratch)
        buffers += workspace.activation_scratch
    start = binding._input_lease.contiguous_bytes().data_ptr()
    offset = 0
    for tensor in buffers:
        size = tensor.element_size()
        offset = ((offset + size - 1) // size) * size
        assert tensor.data_ptr() == start + offset
        offset += tensor.numel() * size
    assert offset == binding._input_lease.handle.size_bytes == pages * 64
    binding._release_graph_inputs()
    assert pool.snapshot()["workspace_bytes"] == 0
    pool.close()
    assert planner.snapshot()["reserved_bytes"] == 0


def test_magi_paged_binding_rejects_untracked_inference_fields():
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding
    from mirai.core.models.magi2_preview.quantized_experts import (
        MAGI2_ROUTED_EXPERT_TENSOR_NAMES, Magi2PackedExpertStore,
    )

    store = Magi2PackedExpertStore(num_groups=2, quant_format="int4")
    with torch.inference_mode():
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            store.quantize_dense(key, torch.randn(2, 32, 32, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="outside torch.inference_mode"):
        Magi2PackedPageBinding._describe(store)


def test_magi_paged_forecast_follows_packed_field_staging_order():
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding
    from mirai.core.models.magi2_preview.quantized_experts import (
        MAGI2_ROUTED_EXPERT_TENSOR_NAMES, Magi2PackedExpertStore,
    )

    store = Magi2PackedExpertStore(num_groups=2, quant_format="int4")
    for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
        store.quantize_dense(key, torch.randn(2, 32, 32, dtype=torch.bfloat16))
    layout, tensors = Magi2PackedPageBinding._describe(store)
    names = tuple(name for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES for name in store._buffer_names(key))
    assert tuple(field.name for field in layout.fields) == names
    assert all(tensor is getattr(store, name) for tensor, name in zip(tensors, names, strict=True))
    assert Magi2PackedPageBinding._field_keys(tensors) == tuple(
        (id(getattr(store, name)), getattr(store, name).data_ptr(), getattr(store, name)._version)
        for name in names
    )


def test_magi_paged_preflight_checks_all_layers_and_reuses_binding(monkeypatch):
    import importlib
    from mirai.core.models.magi2_preview import pipeline as family
    from mirai.core.models.magi2_preview.quantized_experts import (
        MAGI2_NF4_STORE_ATTR, MAGI2_ROUTED_EXPERT_TENSOR_NAMES, Magi2PackedExpertStore,
    )
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy

    model = torch.nn.Module()
    layers = []
    for name in ("first", "second"):
        layer = torch.nn.Module()
        store = Magi2PackedExpertStore(num_groups=2, quant_format="int4")
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            store.quantize_dense(key, torch.randn(2, 32, 32, dtype=torch.bfloat16))
        layer.add_module(MAGI2_NF4_STORE_ATTR, store)
        model.add_module(name, layer)
        layers.append((name, layer))
    model.eval()
    pipeline = family.Magi2PreviewPipeline.__new__(family.Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = model
    pipeline._expert_stores = {name: getattr(layer, MAGI2_NF4_STORE_ATTR) for name, layer in layers}
    pipeline._persistent_packed_experts = pipeline._fused_int4_experts = True
    pipeline._fused_fp4_experts = pipeline._fused_gguf_experts = False
    pipeline._packed_graph_cache_size = 0
    pipeline._moe_optimization_policy = MoEOptimizationPolicy()
    attached = []
    pipeline._attach_moe_execution = lambda: attached.append(pipeline._paged_expert_binding)
    monkeypatch.setattr(family, "iter_magi2_moe_layers", lambda _: iter(layers))
    real_import = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda name, *args, **kwargs: (
        object() if name.endswith("grouped_fp4_triton") else real_import(name, *args, **kwargs)
    ))
    options = dict(device="cuda:0", arena_bytes=16 * 1024**2, residency_bytes=16 * 1024**2)
    layers[1][1]._mirai_expert_alias_indices = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="adapters or aliases"):
        pipeline.prepare_inference_paged_experts(**options)
    del layers[1][1]._mirai_expert_alias_indices
    pipeline._expert_stores["second"]._dtypes["W_down"] = torch.float32
    with pytest.raises(ValueError, match="projection shapes and dtypes"):
        pipeline.prepare_inference_paged_experts(**options)
    pipeline._expert_stores["second"]._dtypes["W_down"] = torch.bfloat16
    with pytest.raises(MemoryError, match="budget"):
        pipeline.prepare_inference_paged_experts(**{**options, "arena_bytes": 1})
    pipeline.prepare_inference_paged_experts(**options)
    binding = pipeline._paged_expert_binding
    pipeline.prepare_inference_paged_experts(**options)
    assert attached == [binding]
    seen = []
    monkeypatch.setattr(family, "move_tensors_outside_modules", lambda root, **kwargs: seen.append(kwargs))
    pipeline.place_resident_modules(device="cuda:0")
    assert set(seen[0]["excluded_modules"]) == set(pipeline._expert_stores.values())
    pipeline.release_inference_paged_experts()
    pipeline.release_inference_paged_experts()
    assert binding._closed and pipeline._paged_expert_binding is None
    assert binding._pool is binding._capture is binding._static_rows is None
