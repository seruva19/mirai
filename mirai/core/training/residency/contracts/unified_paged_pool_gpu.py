"""Synthetic GPU probes for fixed buffers, remapping, and lease pressure."""

from __future__ import annotations

import pytest
import torch
from unittest import mock

from mirai.core.moe.runtime.graph_compatible_offload import GraphPageSpec, require_paged_graph_executor
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
from mirai.core.training.residency.unified_paged_pool import PageKind, UnifiedPagedPool


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _load(pool, key, value, producer):
    handle, _ = pool.request(key, pool.page_bytes, kind=PageKind.WEIGHT)
    source = torch.full((pool.page_bytes,), value, dtype=torch.uint8, pin_memory=True)
    pool.begin_transfer(handle, source=source)
    with torch.cuda.stream(producer):
        pool._storage[handle.pages[0]].copy_(source, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record(producer)
    pool.finish_transfer(handle, ready, source=source)
    # This probe makes host completion explicit; production publication is not implemented.
    ready.synchronize()
    pool.reap()
    return handle, ready


def test_device_executor_captures_and_replays_remapped_multipage_weights():
    device = torch.device("cuda", torch.cuda.current_device())
    planner = DeviceResidencyPlanner(16 * 64)
    pool = UnifiedPagedPool(planner=planner, owner="graph_probe", capacity_bytes=16 * 64,
                            page_bytes=64, device=device)
    executor = require_paged_graph_executor(pool, GraphPageSpec(2, 2, 64))
    workspace, _ = pool.request_contiguous_workspace("gather", 4 * 64, suffix=True)
    producer, consumer = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    first, _ = pool.request("first", 70, kind=PageKind.WEIGHT)
    second, _ = pool.request("second", 48, kind=PageKind.WEIGHT)
    executor.queue(first, (torch.full((70,), 11, dtype=torch.uint8, pin_memory=True),), stream=producer)
    executor.queue(second, (torch.full((48,), 21, dtype=torch.uint8, pin_memory=True),), stream=producer)
    executor.publish((first, second), stream=consumer)
    with mock.patch("torch.cuda.synchronize", side_effect=AssertionError("unexpected device synchronization")):
        graph = executor.capture((first, second), workspace, stream=consumer)
    assert isinstance(graph.graph, torch.cuda.CUDAGraph)
    pointers = (pool._storage.data_ptr(), executor._device_table.data_ptr(), graph.output.data_ptr())
    first_output = executor.replay(graph, (first, second), stream=consumer)
    with torch.cuda.stream(consumer):
        first_result = first_output.bytes_for(0).clone()
        second_result = first_output.bytes_for(1).clone()
    with pytest.raises(RuntimeError, match="Release"):
        executor.publish((first, second), stream=consumer)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate(first)
    first_output.release()
    with pytest.raises(RuntimeError, match="no longer leased"):
        first_output.bytes_for(0)
    consumer.synchronize()
    pool.reap()
    assert torch.equal(first_result.cpu(), torch.full((70,), 11, dtype=torch.uint8))
    assert torch.equal(second_result.cpu(), torch.full((48,), 21, dtype=torch.uint8))

    pool.invalidate(first)
    filler, _ = pool.request("filler", 64, kind=PageKind.WEIGHT)
    replacement, _ = pool.request("replacement", 70, kind=PageKind.WEIGHT)
    assert replacement.pages != first.pages and len(replacement.pages) == 2
    executor.queue(replacement, (torch.full((70,), 27, dtype=torch.uint8, pin_memory=True),), stream=producer)
    with pytest.raises(ValueError, match="stale"):
        executor.publish((first, second), stream=consumer)
    executor.publish((replacement, second), stream=consumer)
    next_output = executor.replay(graph, (replacement, second), stream=consumer)
    with torch.cuda.stream(consumer):
        replacement_result = next_output.bytes_for(0).clone()
        retained_result = next_output.bytes_for(1).clone()
    next_output.release()
    consumer.synchronize()
    pool.reap()
    assert pointers == (pool._storage.data_ptr(), executor._device_table.data_ptr(), graph.output.data_ptr())
    assert torch.equal(replacement_result.cpu(), torch.full((70,), 27, dtype=torch.uint8))
    assert torch.equal(retained_result.cpu(), torch.full((48,), 21, dtype=torch.uint8))
    assert planner.snapshot()["reserved_bytes"] == 16 * 64
    incompatible, _ = pool.request("incompatible", 71, kind=PageKind.WEIGHT)
    with pytest.raises(ValueError, match="captured byte sizes"):
        executor.publish((incompatible, second), stream=consumer)
    pool.invalidate(incompatible)
    executor.invalidate(graph, stream=consumer)
    with pytest.raises(ValueError, match="stale"):
        executor.replay(graph, (replacement, second), stream=consumer)
    executor.close()
    pool.invalidate(filler)
    pool.close()


def test_failed_transfer_without_fence_is_quarantined_until_recovery():
    device = torch.device("cuda", torch.cuda.current_device())
    planner = DeviceResidencyPlanner(8 * 64)
    pool = UnifiedPagedPool(planner=planner, owner="failure_probe", capacity_bytes=8 * 64,
                            page_bytes=64, device=device)
    executor = require_paged_graph_executor(pool, GraphPageSpec(1, 1, 64))
    handle, _ = pool.request("weight", 64, kind=PageKind.WEIGHT)
    producer = torch.cuda.Stream(device=device)
    source = torch.ones(64, dtype=torch.uint8, pin_memory=True)
    with mock.patch.object(executor, "_event", side_effect=RuntimeError("record failed")):
        with pytest.raises(RuntimeError, match="record failed"):
            executor.queue(handle, (source,), stream=producer)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate(handle)
    fence = torch.cuda.Event()
    fence.record(producer)
    pool.fence_failed_transfer(handle, fence)
    fence.synchronize()
    pool.reap()
    assert pool.current_handle("weight") is None
    executor.close()
    pool.close()


def test_capture_failure_ends_stream_capture_and_fences_workspace():
    device = torch.device("cuda", torch.cuda.current_device())
    planner = DeviceResidencyPlanner(8 * 64)
    pool = UnifiedPagedPool(planner=planner, owner="capture_failure", capacity_bytes=8 * 64,
                            page_bytes=64, device=device)
    executor = require_paged_graph_executor(pool, GraphPageSpec(1, 1, 64))
    workspace, _ = pool.request_contiguous_workspace("gather", 64, suffix=True)
    handle, _ = pool.request("weight", 64, kind=PageKind.WEIGHT)
    producer, consumer = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    executor.queue(handle, (torch.ones(64, dtype=torch.uint8, pin_memory=True),), stream=producer)
    executor.publish((handle,), stream=consumer)
    index_select = torch.index_select
    calls = []

    def fail_inside_capture(*args, **kwargs):
        result = index_select(*args, **kwargs)
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("injected capture failure")
        return result

    with mock.patch("torch.index_select", side_effect=fail_inside_capture):
        with pytest.raises(RuntimeError, match="injected capture failure"):
            executor.capture((handle,), workspace, stream=consumer)
    with torch.cuda.stream(consumer):
        assert not torch.cuda.is_current_stream_capturing()
    consumer.synchronize()
    pool.reap()
    assert pool.snapshot()["writer_leases"] == 1
    graph = executor.capture((handle,), workspace, stream=consumer)
    output = executor.replay(graph, (handle,), stream=consumer)
    with torch.cuda.stream(consumer):
        result = output.bytes_for(0).clone()
    output.release()
    consumer.synchronize()
    assert torch.equal(result.cpu(), torch.ones(64, dtype=torch.uint8))
    executor.invalidate(graph, stream=consumer)
    executor.close()
    pool.close()


def test_gpu_workspace_pressure_respects_inflight_reader_leases():
    device = torch.device("cuda", torch.cuda.current_device())
    planner = DeviceResidencyPlanner(3 * 64)
    pool = UnifiedPagedPool(planner=planner, owner="pressure_probe", capacity_bytes=3 * 64,
                            page_bytes=64, device=device)
    producer = torch.cuda.Stream(device=device)
    first, _ = _load(pool, "first", 1, producer)
    second, _ = _load(pool, "second", 2, producer)
    workspace, _ = pool.request("activation", 64, kind=PageKind.WORKSPACE)
    first_lease, second_lease = pool.acquire(first), pool.acquire(second)
    reader = torch.cuda.Stream(device=device)
    done = torch.cuda.Event()
    done.record(reader)
    first_lease.release(done)
    with pytest.raises(MemoryError, match="protected"):
        pool.resize_workspace(workspace, 128, forecast=("second",))
    done.synchronize()
    pool.reap()
    workspace = pool.resize_workspace(workspace, 128, forecast=("second",))
    assert pool.current_handle("first") is None
    assert pool.current_handle("second") == second
    assert pool.snapshot()["workspace_bytes"] == 128
    finished = torch.cuda.Event()
    finished.record(reader)
    second_lease.release(finished)
    finished.synchronize()
    pool.reap()
    pool.close()
