"""Synthetic GPU probes for fixed buffers, remapping, and lease pressure."""

from __future__ import annotations

import pytest
import torch
from unittest import mock

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None

from mirai.core.moe.runtime.graph_compatible_offload import (
    DirectPageCaptureDescriptor, GraphPageSpec, require_paged_graph_executor,
)
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
from mirai.core.training.residency.unified_paged_pool import PageKind, UnifiedPagedPool


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_managed_first_read_checks_each_byte_without_timing():
    from scripts.agent import probe_moe_runtime as probe

    with mock.patch.object(probe, "time") as clock:
        clock.perf_counter_ns.side_effect = range(0, 18_000_000, 1_000_000)
        report = probe.benchmark_managed_pages(torch.device("cuda"), size_bytes=65537,
                                               warmup=1, iterations=2)
    if not report["supported"]:
        pytest.skip("CUDA managed memory unavailable")
    for mode in ("pinned", "managed", "prefetch"):
        if mode == "prefetch" and not report["prefetch_supported"]:
            assert mode not in report
        else:
            assert report[mode]["samples"] == 2
            assert report[mode]["median_ms"] == 1


def test_virtual_workspace_alias_and_fenced_retirement():
    page = 2 ** 21
    planner = DeviceResidencyPlanner(3 * page)
    options = dict(planner=planner, owner="virtual", device="cuda", virtual_pages=True)
    with pytest.raises(ValueError, match="aligned"):
        UnifiedPagedPool(capacity_bytes=3, page_bytes=1, **options)
    assert planner.snapshot()["reserved_bytes"] == 0
    pool = UnifiedPagedPool(capacity_bytes=3 * page, page_bytes=page, **options)
    first, _ = pool.request("first", page, kind=PageKind.WORKSPACE)
    pool.request("middle", page, kind=PageKind.WORKSPACE)
    pool.invalidate(first)
    size = page + 1
    with pytest.raises(MemoryError):
        pool.request_contiguous_workspace("graph", size)
    handle, _ = pool.request_contiguous_workspace("graph", size, allow_alias=True)
    assert handle.pages == (0, 2)
    assert pool.request_contiguous_workspace("graph", size, allow_alias=True) == (handle, False)
    lease = pool.acquire_workspace(handle)
    view = lease.contiguous_bytes()
    pool._storage.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        view.fill_(31)
    graph.replay()
    torch.cuda.current_stream().synchronize()
    graph.reset()
    assert pool._storage[:, :2].tolist() == [[31, 31], [0, 0], [31, 0]]
    assert view.numel() == size and view.is_contiguous()
    event = torch.cuda.Event()
    event.record()
    lease.release(event)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.invalidate(handle)
    with pytest.raises(RuntimeError, match="outstanding"):
        pool.close()
    event.synchronize()
    pool.reap()
    pool.invalidate(handle)
    pool.close()
    assert planner.snapshot()["reserved_bytes"] == 0


if triton is not None:
    @triton.jit
    def _copy_direct_pages(
        arena_storage, page_table, output, output_offset: tl.constexpr,
        logical_size: tl.constexpr, page_bytes: tl.constexpr,
        max_pages_per_handle: tl.constexpr, field: tl.constexpr, block: tl.constexpr,
    ):
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        mask = offsets < logical_size
        logical_pages = offsets // page_bytes
        physical_pages = tl.load(
            page_table + field * max_pages_per_handle + logical_pages,
            mask=mask, other=0,
        )
        addresses = physical_pages * page_bytes + offsets % page_bytes
        values = tl.load(arena_storage + addresses, mask=mask, other=0)
        tl.store(output + output_offset + offsets, values, mask=mask)


def _load(pool, key, value, producer):
    handle, _ = pool.request(key, pool.page_bytes, kind=PageKind.WEIGHT)
    source = torch.full((pool.page_bytes,), value, dtype=torch.uint8, pin_memory=True)
    pool.begin_transfer(handle, source=source)
    with torch.cuda.stream(producer):
        pool._storage[handle.pages[0]].copy_(source, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record(producer)
    pool.finish_transfer(handle, ready, source=source)
    # This probe exercises explicit host completion.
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


def test_direct_page_capture_reads_nonadjacent_pages_and_republishes_equal_sizes():
    if triton is None:
        pytest.skip("requires Triton for the direct page-aware operator")

    device = torch.device("cuda", torch.cuda.current_device())
    planner = DeviceResidencyPlanner(12 * 64)
    pool = UnifiedPagedPool(planner=planner, owner="direct_graph_probe", capacity_bytes=12 * 64,
                            page_bytes=64, device=device)
    executor = require_paged_graph_executor(pool, GraphPageSpec(2, 2, 64))
    blocker_a, _ = pool.request("blocker_a", 64, kind=PageKind.WEIGHT)
    spacer, _ = pool.request("spacer", 64, kind=PageKind.WEIGHT)
    blocker_b, _ = pool.request("blocker_b", 64, kind=PageKind.WEIGHT)
    pool.invalidate(blocker_a)
    pool.invalidate(blocker_b)
    first, _ = pool.request("first", 70, kind=PageKind.WEIGHT)
    second, _ = pool.request("second", 48, kind=PageKind.WEIGHT)
    assert first.pages[1] != first.pages[0] + 1

    producer, consumer = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    executor.queue(first, (torch.full((70,), 11, dtype=torch.uint8, pin_memory=True),), stream=producer)
    executor.queue(second, (torch.full((48,), 21, dtype=torch.uint8, pin_memory=True),), stream=producer)
    handles = (first, second)
    executor.publish(handles, stream=consumer)
    output_storage = torch.empty((70 + 48,), dtype=torch.uint8, device=device)
    descriptors = []

    def compute(descriptor):
        assert isinstance(descriptor, DirectPageCaptureDescriptor)
        descriptors.append(descriptor)
        output_offset = 0
        for field, logical_size in enumerate(descriptor.logical_sizes):
            _copy_direct_pages[(triton.cdiv(logical_size, 128),)](
                descriptor.arena_storage, descriptor.page_table, output_storage,
                output_offset, logical_size, descriptor.page_bytes,
                descriptor.max_pages_per_handle, field, 128,
            )
            output_offset += logical_size
        return output_storage

    with mock.patch("torch.index_select", side_effect=AssertionError("direct capture must not gather")):
        graph = executor.capture_direct(handles, stream=consumer, compute=compute)
        assert graph.workspace is None and graph.workspace_lease is None and graph.output is None
        assert graph.direct_descriptor.logical_sizes == (70, 48)
        assert graph.direct_descriptor.max_pages_per_handle == 2
        assert graph.direct_descriptor.page_table is executor._device_table
        assert graph.direct_descriptor.arena_storage.numel() == pool.capacity_bytes
        assert all(descriptor is graph.direct_descriptor for descriptor in descriptors)
        first_output = executor.replay(graph, handles, stream=consumer)
        with torch.cuda.stream(consumer):
            first_result = first_output.result().clone()
            with pytest.raises(RuntimeError, match="no gathered output"):
                first_output.bytes_for(0)
        first_output.release()
    consumer.synchronize()
    assert torch.equal(first_result.cpu(), torch.cat((
        torch.full((70,), 11, dtype=torch.uint8), torch.full((48,), 21, dtype=torch.uint8),
    )))

    pool.reap()
    pool.invalidate(first)
    replacement_blocker, _ = pool.request("replacement_blocker", 64, kind=PageKind.WEIGHT)
    replacement, _ = pool.request("replacement", 70, kind=PageKind.WEIGHT)
    assert replacement.pages != first.pages and replacement.pages[1] != replacement.pages[0] + 1
    executor.queue(replacement, (torch.full((70,), 27, dtype=torch.uint8, pin_memory=True),), stream=producer)
    handles = (replacement, second)
    executor.publish(handles, stream=consumer)
    with mock.patch("torch.index_select", side_effect=AssertionError("direct replay must not gather")):
        replacement_output = executor.replay(graph, handles, stream=consumer)
        with torch.cuda.stream(consumer):
            replacement_result = replacement_output.result().clone()
        replacement_output.release()
    consumer.synchronize()
    assert torch.equal(replacement_result.cpu(), torch.cat((
        torch.full((70,), 27, dtype=torch.uint8), torch.full((48,), 21, dtype=torch.uint8),
    )))

    executor.invalidate(graph, stream=consumer)
    executor.close()
    for handle in (spacer, second, replacement_blocker, replacement):
        pool.invalidate(handle)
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


def test_sequential_packed_graph_records_transfers_and_replays_changed_inputs():
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic
    import copy

    pytest.importorskip("triton")
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEPlan, Magi2QuantizedGroupedMoEBackend,
    )
    from mirai.core.models.magi2_preview.packed_mlp_graph import (
        Magi2PackedPageBinding, Magi2SequentialGraphStaging,
    )
    from mirai.core.models.magi2_preview.quantized_experts import (
        MAGI2_NF4_STORE_ATTR, MAGI2_ROUTED_EXPERT_TENSOR_NAMES, Magi2PackedExpertStore,
    )
    from mirai.core.moe.runtime.graph_compatible_offload import SequentialGraphStaging

    torch.manual_seed(931)
    device = torch.device("cuda", torch.cuda.current_device())
    stores = []
    for _ in range(2):
        store = Magi2PackedExpertStore(num_groups=4, quant_format="int4")
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            shape = (4, 32, 64) if key != "W_down" else (4, 64, 32)
            store.quantize_dense(key, torch.randn(shape, dtype=torch.bfloat16))
        stores.append(store)
    sources = tuple(Magi2PackedPageBinding._describe(store)[1] for store in stores)
    assert any(not torch.equal(a, b) for a, b in zip(*sources, strict=True))
    host_bytes = sum(t.numel() * t.element_size() for source in sources for t in source)
    logical = SequentialGraphStaging._layout(sources[0])[1]
    capacity = ((logical + 255) // 256) * 256
    planner = DeviceResidencyPlanner(capacity)
    pool = UnifiedPagedPool(planner=planner, owner="sequential-packed-contract", capacity_bytes=capacity,
                            page_bytes=256, device=device)
    owner, producer, consumer = (torch.cuda.Stream(device=device) for _ in range(3))
    with pytest.raises(MemoryError, match="host byte limit"):
        Magi2SequentialGraphStaging(pool, tuple(stores), stream=owner, source_epoch=4,
                                    max_pinned_bytes=host_bytes - 1)
    binding = Magi2SequentialGraphStaging(pool, tuple(stores), stream=owner, source_epoch=4,
                                         max_pinned_bytes=host_bytes)
    assert binding.host_bytes == host_bytes
    assert binding.device_bytes == capacity == pool.snapshot()["workspace_bytes"]
    assert planner.snapshot()["reserved_bytes"] == capacity
    assert pool.snapshot()["writer_leases"] == 1
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    eager = Magi2QuantizedGroupedMoEBackend(plan, fused_int4=True, persistent_packed=True)
    references = []
    for store in stores:
        module = torch.nn.Module()
        setattr(module, MAGI2_NF4_STORE_ATTR, copy.deepcopy(store).to(device))
        references.append(module)
    owner.wait_stream(torch.cuda.current_stream(device))
    producer.wait_stream(torch.cuda.current_stream(device))
    results = []
    with torch.no_grad(), torch.cuda.stream(owner):
        rows = torch.randn(13, 32, device=device, dtype=torch.bfloat16)
        ends = torch.tensor([2, 5, 9, 13], device=device, dtype=torch.int32)
        indices = torch.arange(13, device=device)

        def compute():
            first = binding.stage(0, rows, ends)
            second = binding.stage(1, first, ends)
            return first, second

        binding.capture(compute, inputs=(rows, ends), source_epoch=4)
        graph = binding._staging._graph
        assert binding._staging._sequence == [0, 1]
        with pytest.raises(ValueError, match="epoch"):
            binding.replay(source_epoch=5)
        done = None
        for route in ([2, 5, 9, 13], [0, 4, 10, 13]):
            producer.wait_event(binding.completion_event)
            if done is not None:
                producer.wait_event(done)
            with torch.cuda.stream(producer):
                rows.copy_(torch.randn_like(rows))
                ends.copy_(torch.tensor(route, device=device, dtype=torch.int32))
                ready = torch.cuda.Event()
                ready.record(producer)
            records = []
            with capture_packed_traffic(max_rows=24, decodes=records, decode_tiles=True):
                actual_first, actual_second = binding.replay(source_epoch=4, input_ready=ready,
                                                            output_stream=consumer)
            assert [r.store for r in records] == [0, 0, 0, 1, 1, 1]
            assert all(r.graph_replay and r.row_tiles is None for r in records)
            expected_first = eager.branch_features(references[0], rows[:, None, :], indices, ends, "bmm", "bmm")
            expected_second = eager.branch_features(references[1], expected_first[:, None, :], indices, ends,
                                                    "bmm", "bmm")
            done = torch.cuda.Event()
            done.record(owner)
            with torch.cuda.stream(consumer):
                consumed_first, consumed_second = actual_first.clone(), actual_second.clone()
            results.append((consumed_first, consumed_second, expected_first, expected_second))
            assert binding._staging._graph is graph
    with torch.no_grad(), pytest.raises(RuntimeError, match="owning CUDA stream"):
        binding.replay(source_epoch=4)
    first_source = sources[0][0]
    first_source.add_(1)
    with torch.no_grad(), torch.cuda.stream(owner), pytest.raises(RuntimeError, match="source changed"):
        binding.replay(source_epoch=4)
    binding.close()
    consumer.synchronize()
    for actual_first, actual_second, expected_first, expected_second in results:
        torch.testing.assert_close(actual_first, expected_first, rtol=0, atol=0)
        torch.testing.assert_close(actual_second, expected_second, rtol=0, atol=0)
    assert pool.snapshot()["workspace_bytes"] == 0
    pool.close()
    assert planner.snapshot()["reserved_bytes"] == 0


@pytest.mark.parametrize("format,native_layout", [
    ("int4", False), ("nvfp4", False), ("nvfp4", True), ("mxfp4", False),
    ("gguf_iq2", False), ("gguf_iq3", False), ("gguf_iq4", False),
])
@pytest.mark.parametrize("pooled_inputs", [False, True])
@pytest.mark.parametrize("activation_backend", ["torch", "triton"])
@pytest.mark.parametrize("row_dtype,index_dtype", [(torch.bfloat16, torch.int32), (torch.float16, torch.int64)])
def test_magi_grouped_paged_graph_replays_remapped_packed_weights(
    format, native_layout, pooled_inputs, activation_backend, row_dtype, index_dtype,
):
    import copy

    pytest.importorskip("triton")
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEPlan, Magi2QuantizedGroupedMoEBackend,
    )
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding
    from mirai.core.models.magi2_preview.quantized_experts import (
        MAGI2_NF4_STORE_ATTR, MAGI2_ROUTED_EXPERT_TENSOR_NAMES, Magi2PackedExpertStore,
    )

    torch.manual_seed(211)
    device = torch.device("cuda", torch.cuda.current_device())
    stores = []
    for _ in range(2):
        store = Magi2PackedExpertStore(num_groups=4, quant_format=format, native_nvfp4_layout=native_layout)
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            shape = (4, 32, 64) if key != "W_down" else (4, 64, 32)
            store.quantize_dense(key, torch.randn(shape, dtype=torch.bfloat16))
        stores.append(store)
    planner = DeviceResidencyPlanner(16 * 1024**2)
    workspace_pages = 144 if activation_backend == "torch" else 80
    binding = Magi2PackedPageBinding(planner=planner, owner="magi-paged-contract",
                                     max_arena_bytes=16 * 1024**2, page_bytes=256,
                                     spare_pages=workspace_pages if pooled_inputs else 1, device=device,
                                     pool_graph_inputs=pooled_inputs, activation_backend=activation_backend)
    options = dict(fused_int4=format == "int4", fused_fp4=format in {"nvfp4", "mxfp4"},
                   fused_gguf=format.startswith("gguf_"), persistent_packed=True,
                   activation_backend=activation_backend)
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    paged = Magi2QuantizedGroupedMoEBackend(plan, paged_graph_provider=binding, **options)
    eager = Magi2QuantizedGroupedMoEBackend(plan, **options)
    rows = torch.randn(13, 1, 32, device=device, dtype=row_dtype)
    indices = torch.arange(13, device=device)
    ends = torch.tensor([2, 5, 9, 13], device=device, dtype=index_dtype)

    def evaluate(store):
        resident = copy.deepcopy(store).to(device)
        module, reference = torch.nn.Module(), torch.nn.Module()
        setattr(module, MAGI2_NF4_STORE_ATTR, store)
        setattr(reference, MAGI2_NF4_STORE_ATTR, resident)
        with torch.no_grad():
            expected = eager.branch_features(reference, rows, indices, ends, "bmm", "bmm")
            from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic

            records = []
            with capture_packed_traffic(max_rows=12, decodes=records, decode_tiles=True):
                actual = paged.branch_features(module, rows, indices, ends, "bmm", "bmm")
            assert len(records) == 3 and all(r.graph_replay and len(r.row_tiles) == 4 for r in records)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert all(t.device.type == "cpu" for t in store.buffers())
        return actual

    first = evaluate(stores[0])
    first_saved = first.clone()
    input_pointers = (binding._static_rows.data_ptr(), binding._static_ends.data_ptr())
    assert (binding._input_lease is not None) is pooled_inputs
    if pooled_inputs:
        from mirai.core.models.magi2_preview.grouped_moe import _swiglu7_forward

        workspace = binding._mlp_workspace
        buffers = (binding._static_rows, binding._static_ends, workspace.gate, workspace.up,
                   workspace.hidden, workspace.output, workspace.tile_rows, workspace.tile_ends)
        assert (workspace.activation_scratch is not None) == (activation_backend == "torch")
        buffers += workspace.activation_scratch or ()
        lease = binding._input_lease
        start = lease.contiguous_bytes().data_ptr()
        offset = 0
        for tensor in buffers:
            alignment = tensor.element_size()
            offset = ((offset + alignment - 1) // alignment) * alignment
            assert tensor.data_ptr() == start + offset
            assert tensor.data_ptr() % alignment == 0
            offset += tensor.numel() * alignment
        assert lease.handle.size_bytes == offset
        assert offset <= binding.spare_pages * binding.page_bytes
        assert binding._capture.computation is workspace.output
        assert not start <= first.data_ptr() < start + offset
        # rows, ends, gate, up, hidden, output, tile counts, cumulative tiles
        sizes = (16 * 32 * 2, 4 * torch.empty((), dtype=index_dtype).element_size(),
                 16 * 64 * 2, 16 * 64 * 2, 16 * 64 * 2, 16 * 32 * 2,
                 4 * torch.empty((), dtype=index_dtype).element_size(), 4 * 4)
        if activation_backend == "torch":
            sizes += (16 * 64 * 4,) * 2
        expected = 0
        for size, tensor in zip(sizes, buffers, strict=True):
            alignment = tensor.element_size()
            expected = ((expected + alignment - 1) // alignment) * alignment + size
        assert offset == expected
        assert workspace.tile_ends.tolist() == [1, 2, 3, 4]
        resident = copy.deepcopy(stores[0]).to(device)

        def direct(key, values, out=None):
            return resident.fused_packed_projection(
                key, 0, 4, values, binding._static_ends,
                max_group_rows=16, transposed=False, persistent=True,
            ) if out is None else resident.fused_packed_projection_from_fields(
                key, resident._packed_segment(key, 0, 4, device=device), values, binding._static_ends,
                max_group_rows=16, transposed=False, persistent=True, out=out,
            )

        with torch.no_grad():
            expected_gate = direct("W_gate", binding._static_rows)
            expected_up = direct("W_up", binding._static_rows)
            expected_hidden = _swiglu7_forward(
                expected_gate, expected_up, output_dtype=torch.bfloat16, backend=activation_backend,
            )
            expected_output = direct("W_down", expected_hidden)
            for actual, reference in ((workspace.gate, expected_gate), (workspace.up, expected_up),
                                      (workspace.hidden, expected_hidden), (workspace.output, expected_output)):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            separate = torch.empty_like(workspace.gate)
            assert direct("W_gate", binding._static_rows, out=separate) is separate
            torch.testing.assert_close(separate, expected_gate, rtol=0, atol=0)
            alias_storage = torch.empty(16 * 64, dtype=row_dtype, device=device)
            alias_input = alias_storage[:16 * 32].view(16, 32)
            alias_output = alias_storage.view(16, 64)
            with pytest.raises(ValueError, match="overlap"):
                direct("W_gate", alias_input, out=alias_output)
            with pytest.raises(ValueError, match="dtype"):
                direct("W_gate", binding._static_rows, out=workspace.gate.float())
            with pytest.raises(ValueError, match="overlap"):
                _swiglu7_forward(workspace.gate, workspace.up, output_dtype=row_dtype,
                                 backend=activation_backend, out=workspace.gate)
    else:
        assert binding._mlp_workspace is None
    graph = binding._capture
    pool, stream = binding._pool, binding._stream
    stream.synchronize()
    pool.reap()
    first_tensor = getattr(stores[0], stores[0]._buffer_names("W_gate")[0])
    first_key = (id(first_tensor), first_tensor.data_ptr(), first_tensor._version)
    first_handle = pool.current_handle(first_key)
    first_pages = first_handle.pages
    pool.invalidate(first_handle)
    filler, _ = pool.request("remap-filler", pool.page_bytes, kind=PageKind.WEIGHT)
    binding._executor.queue(filler, (torch.zeros(pool.page_bytes, dtype=torch.uint8, pin_memory=True),), stream=stream)
    stream.synchronize()
    pool.reap()
    filler_lease = pool.acquire(filler)
    second = evaluate(stores[1])
    second_tensor = getattr(stores[1], stores[1]._buffer_names("W_gate")[0])
    second_key = (id(second_tensor), second_tensor.data_ptr(), second_tensor._version)
    assert pool.current_handle(second_key).pages != first_pages
    assert binding._capture is graph
    assert (binding._static_rows.data_ptr(), binding._static_ends.data_ptr()) == input_pointers
    assert not torch.equal(first, second)
    torch.testing.assert_close(first, first_saved, rtol=0, atol=0)

    module, reference = torch.nn.Module(), torch.nn.Module()
    module.num_experts = reference.num_experts = 4
    setattr(module, MAGI2_NF4_STORE_ATTR, stores[1])
    setattr(reference, MAGI2_NF4_STORE_ATTR, copy.deepcopy(stores[1]).to(device))
    scores = torch.ones((1, 13, 1), device=device, dtype=torch.float32)
    for route in ([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0], [3] * 13):
        selected = torch.tensor(route, device=device).view(1, 13, 1)
        with torch.no_grad():
            expected = eager.execute(reference, rows, scores, selected)
            actual = paged.execute(module, rows, scores, selected)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert binding._capture is graph
        if pooled_inputs and route == [3] * 13:
            assert binding._mlp_workspace.tile_ends.tolist() == [0, 0, 0, 1]

    assert planner.snapshot()["reserved_bytes"] == pool.capacity_bytes <= binding.max_arena_bytes
    finished = torch.cuda.Event()
    finished.record(stream)
    filler_lease.release(finished)
    finished.synchronize()
    pool.reap()
    if pooled_inputs:
        free = pool.snapshot()["free_bytes"]
        if free:
            cold, _ = pool.request("cold-growth-fill", free, kind=PageKind.WEIGHT)
            payload = torch.zeros(free, dtype=torch.uint8, pin_memory=True)
            binding._executor.queue(cold, (payload,), stream=stream)
            stream.synchronize()
            pool.reap()
        assert pool.snapshot()["free_bytes"] == 0
        before = pool.snapshot()["weight_bytes"]
        reserve = pool.request_contiguous_workspace
        evicted_bytes = []

        def observe_reservation(*args, **kwargs):
            result = reserve(*args, **kwargs)
            evicted_bytes.append(before - pool.snapshot()["weight_bytes"])
            return result

        rows = torch.randn(17, 1, 32, device=device, dtype=row_dtype)
        indices = torch.arange(17, device=device)
        ends = torch.tensor([3, 7, 11, 17], device=device, dtype=index_dtype)
        with mock.patch.object(pool, "request_contiguous_workspace", side_effect=observe_reservation):
            evaluate(stores[1])
        assert len(evicted_bytes) == 1 and evicted_bytes[0] >= 4 * pool.page_bytes
        assert binding._capture is not graph
        grown_graph = binding._capture
        grown_ptrs = (binding._static_rows.data_ptr(), binding._static_ends.data_ptr())
        evaluate(stores[0])
        assert binding._capture is grown_graph
        assert (binding._static_rows.data_ptr(), binding._static_ends.data_ptr()) == grown_ptrs
        assert binding._mlp_workspace.tile_ends.tolist() == [1, 2, 3, 5]
    binding.close()
    assert planner.snapshot()["reserved_bytes"] == 0


@pytest.mark.parametrize("pooled_inputs", [False, True])
def test_magi_paged_replays_across_streams_with_bounded_inflight_work(pooled_inputs):
    import copy

    from mirai.core.models.compressed_weights.packed.packed_trace import PackedTraceOverflow, capture_packed_traffic

    pytest.importorskip("triton")
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEPlan, Magi2QuantizedGroupedMoEBackend,
    )
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding
    from mirai.core.models.magi2_preview.quantized_experts import (
        MAGI2_NF4_STORE_ATTR, MAGI2_ROUTED_EXPERT_TENSOR_NAMES, Magi2PackedExpertStore,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    stores, modules, references = [], [], []
    for _ in range(3):
        store = Magi2PackedExpertStore(num_groups=4, quant_format="int4")
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            shape = (4, 32, 64) if key != "W_down" else (4, 64, 32)
            store.quantize_dense(key, torch.randn(shape, dtype=torch.bfloat16))
        module, reference = torch.nn.Module(), torch.nn.Module()
        setattr(module, MAGI2_NF4_STORE_ATTR, store)
        setattr(reference, MAGI2_NF4_STORE_ATTR, copy.deepcopy(store).to(device))
        stores.append(store)
        modules.append(module)
        references.append(reference)
    planner = DeviceResidencyPlanner(16 * 1024**2)
    binding = Magi2PackedPageBinding(planner=planner, owner="magi-stream-contract",
                                     max_arena_bytes=16 * 1024**2, page_bytes=256, device=device,
                                     spare_pages=72 if pooled_inputs else 0, pool_graph_inputs=pooled_inputs)
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    eager = Magi2QuantizedGroupedMoEBackend(plan, fused_int4=True, persistent_packed=True)
    paged = Magi2QuantizedGroupedMoEBackend(plan, fused_int4=True, persistent_packed=True,
                                            paged_graph_provider=binding)
    streams = [torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream(device))
    results = []
    captured = None
    with torch.no_grad():
        for index in range(8):
            stream = streams[index % len(streams)]
            layer = index % len(stores)
            with torch.cuda.stream(stream):
                rows = torch.randn(13, 1, 32, device=device, dtype=torch.bfloat16)
                indices = torch.arange(13, device=device)
                ends = torch.tensor(([0, 4, 10, 13] if index % 2 else [2, 5, 9, 13]),
                                    device=device, dtype=torch.int32)
                expected = eager.branch_features(references[layer], rows, indices, ends, "bmm", "bmm")
                if index == 0:
                    with pytest.raises(PackedTraceOverflow), capture_packed_traffic(max_rows=1, decodes=[]):
                        paged.branch_features(modules[layer], rows, indices, ends, "bmm", "bmm")
                actual = paged.branch_features(modules[layer], rows, indices, ends, "bmm", "bmm")
                results.append((actual, expected))
            captured = binding._capture if captured is None else captured
            assert binding._capture is captured
            assert len(binding._inflight) <= 2
            assert planner.snapshot()["reserved_bytes"] == binding._pool.capacity_bytes <= binding.max_arena_bytes
    for stream in streams:
        stream.synchronize()
    assert (binding._mlp_workspace is not None) is pooled_inputs
    if pooled_inputs:
        lease = binding._input_lease
        start = lease.contiguous_bytes().data_ptr()
        stop = start + lease.handle.size_bytes
        assert all(not start <= actual.data_ptr() < stop for actual, _ in results)
    binding.close()
    assert planner.snapshot()["reserved_bytes"] == 0
    for actual, expected in results:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_magi_paged_pipeline_placement_release_and_rebind(monkeypatch):
    import copy
    pytest.importorskip("triton")
    from mirai.core.models.magi2_preview import grouped_moe, pipeline as family
    from mirai.core.models.magi2_preview.quantized_experts import (
        MAGI2_NF4_STORE_ATTR, MAGI2_ROUTED_EXPERT_TENSOR_NAMES, Magi2PackedExpertStore,
    )
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy
    from mirai.core.training.residency.device_placement import place_pipeline_on_device

    device = torch.device("cuda", torch.cuda.current_device())
    transformer = torch.nn.Module()
    transformer.ordinary = torch.nn.Linear(32, 32)
    layers = []
    for name in ("first", "second"):
        layer = torch.nn.Module()
        store = Magi2PackedExpertStore(num_groups=4, quant_format="int4")
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            shape = (4, 32, 64) if key != "W_down" else (4, 64, 32)
            store.quantize_dense(key, torch.randn(shape, dtype=torch.bfloat16))
        layer.add_module(MAGI2_NF4_STORE_ATTR, store)
        transformer.add_module(name, layer)
        layers.append((name, layer))
    transformer.eval()
    pipe = family.Magi2PreviewPipeline.__new__(family.Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = transformer
    pipe._expert_stores = {name: getattr(layer, MAGI2_NF4_STORE_ATTR) for name, layer in layers}
    pipe._persistent_packed_experts = pipe._fused_int4_experts = True
    pipe._fused_fp4_experts = pipe._fused_gguf_experts = False
    pipe._packed_graph_cache_size = 0
    pipe._paged_graph_input_workspace_pages = 0
    pipe._moe_optimization_policy = MoEOptimizationPolicy()
    monkeypatch.setattr(family, "iter_magi2_moe_layers", lambda _: iter(layers))

    def attach(_transformer, backend):
        for _, layer in layers:
            layer._mirai_moe_kernel_backend = backend
        return len(layers)

    monkeypatch.setattr(grouped_moe, "attach_grouped_moe_backend", attach)
    options = dict(device=device, arena_bytes=16 * 1024**2, residency_bytes=16 * 1024**2)
    pipe.prepare_inference_paged_experts(**options)
    binding = pipe._paged_expert_binding
    assert all(layer._mirai_moe_kernel_backend._paged_graph_provider is binding for _, layer in layers)
    place_pipeline_on_device(pipe, device=device, dtype=torch.bfloat16, residency_strategy="disabled")
    assert transformer.ordinary.weight.device == device
    assert all(t.device.type == "cpu" for store in pipe._expert_stores.values() for t in store.buffers())

    rows = torch.randn(13, 1, 32, device=device, dtype=torch.bfloat16)
    indices = torch.arange(13, device=device)
    ends = torch.tensor([2, 5, 9, 13], device=device, dtype=torch.int32)
    reference = torch.nn.Module()
    reference.add_module(MAGI2_NF4_STORE_ATTR, copy.deepcopy(pipe._expert_stores["first"]).to(device))
    eager = grouped_moe.Magi2QuantizedGroupedMoEBackend(
        grouped_moe.Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"),
        fused_int4=True, persistent_packed=True,
    )
    with torch.no_grad():
        expected = eager.branch_features(reference, rows, indices, ends, "bmm", "bmm")
        actual = layers[0][1]._mirai_moe_kernel_backend.branch_features(
            layers[0][1], rows, indices, ends, "bmm", "bmm",
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    planner = binding.planner
    pipe.release_base_transformer()
    assert binding._closed and planner.snapshot()["reserved_bytes"] == 0
    assert binding._capture is binding._pool is binding._static_rows is None
    pipe.prepare_inference_paged_experts(**options)
    place_pipeline_on_device(pipe, device=device, dtype=torch.bfloat16, residency_strategy="disabled")
    assert pipe._paged_expert_binding is not binding
    assert transformer.ordinary.weight.device == device
    assert all(t.device.type == "cpu" for store in pipe._expert_stores.values() for t in store.buffers())
    pipe.release_inference_paged_experts()
