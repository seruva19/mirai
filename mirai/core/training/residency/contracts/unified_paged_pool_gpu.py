"""Synthetic GPU probes for fixed buffers, remapping, and lease pressure."""

from __future__ import annotations

import pytest
import torch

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


def test_synthetic_graph_replay_remaps_stable_arena_table_and_output():
    device = torch.device("cuda", torch.cuda.current_device())
    planner = DeviceResidencyPlanner(8 * 64)
    pool = UnifiedPagedPool(planner=planner, owner="graph_probe", capacity_bytes=8 * 64,
                            page_bytes=64, device=device)
    table_handle, _ = pool.request("table", 8, kind=PageKind.WORKSPACE)
    output_handle, _ = pool.request("gather", 64, kind=PageKind.WORKSPACE)
    table_lease, output_lease = pool.acquire(table_handle), pool.acquire(output_handle)
    table = pool._storage[table_handle.pages[0], :8].view(torch.int64)
    output = pool._storage[output_handle.pages[0]].view(1, 64)
    # Keep gather inputs disjoint from the table and output slices of the arena.
    source_arena = pool._storage[2:]
    pointers = (pool._storage.data_ptr(), table.data_ptr(), output.data_ptr())
    producer, consumer = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    first, first_ready = _load(pool, "first", 11, producer)
    first_lease = pool.acquire(first)
    with torch.cuda.stream(consumer):
        consumer.wait_event(first_ready)
        table.fill_(first.pages[0] - 2)
        torch.index_select(source_arena, 0, table, out=output)
    consumer.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=consumer):
        torch.index_select(source_arena, 0, table, out=output)
    captured = torch.cuda.Event()
    captured.record(consumer)
    first_lease.release(captured)
    captured.synchronize()
    pool.reap()
    assert torch.equal(output.cpu(), torch.full((1, 64), 11, dtype=torch.uint8))

    second, second_ready = _load(pool, "second", 27, producer)
    second_lease = pool.acquire(second)
    with torch.cuda.stream(consumer):
        consumer.wait_event(second_ready)
        table.fill_(second.pages[0] - 2)
        graph.replay()
        replayed = torch.cuda.Event()
        replayed.record(consumer)
    second_lease.release(replayed)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate(second)
    replayed.synchronize()
    pool.reap()
    assert pointers == (pool._storage.data_ptr(), table.data_ptr(), output.data_ptr())
    assert torch.equal(output.cpu(), torch.full((1, 64), 27, dtype=torch.uint8))
    assert planner.snapshot()["reserved_bytes"] == 8 * 64
    del graph
    ended = torch.cuda.Event()
    ended.record(consumer)
    table_lease.release(ended)
    output_lease.release(ended)
    ended.synchronize()
    pool.reap()
    del table, output, source_arena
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
