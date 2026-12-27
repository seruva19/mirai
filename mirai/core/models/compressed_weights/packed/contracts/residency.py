"""Behavioral contract for packed-state residency and streaming."""

from __future__ import annotations

import unittest
from unittest import mock

import torch

from mirai.config.schema import MemoryConfig
from mirai.core.models.compressed_weights.packed.packed_residency import (
    PackedStateResidencyPolicy,
    PreloadedPackedTensorMapping,
)
from mirai.core.models.compressed_weights.packed.packed_preload_ring import (
    PrefetchedPreloadedPackedTensorMapping,
)
from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedCudaTransfer
from mirai.core.training.residency.memory_safety import configure_memory_safety

_GIB = 1024**3


class PackedStateResidencyPolicyTests(unittest.TestCase):
    def test_gap_reads_preserve_misses_hits_and_request_order(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from safetensors.torch import save_file
        from mirai.core.models.compressed_weights.packed.packed_stream import ExpertReadPlan, StreamingPackedTensorMapping

        self.assertEqual(ExpertReadPlan.build(((0, 1), (2, 1)), 4, 4).extra_bytes, 0)
        self.assertEqual(ExpertReadPlan.build(((0, 4), (5, 4)), 4, 3).extra_bytes, 0)
        self.assertEqual(ExpertReadPlan.build(((0, 4), (5, 4)), 4 << 20, 4 << 20).extra_bytes, 0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "experts.safetensors"
            source = torch.arange(80, dtype=torch.int32).reshape(10, 8)
            save_file({"w": source}, path)
            for gap in (0, 32):
                with StreamingPackedTensorMapping(
                    path, cache_capacity_bytes=4096, cache_expert_slices=True, expert_read_gap_bytes=gap
                ) as reader:
                    ids = [8, 0, 2, 3, 5, 6, 7, 1, 0]
                    result = reader.get_slices_to_device("w", ids, device="cpu")
                    torch.testing.assert_close(result, source[ids], atol=0, rtol=0)
                    snap = reader.snapshot()
                    self.assertEqual(snap["read_ops"], 1 if gap else 2)
                    self.assertEqual(snap["cache_resident_bytes"], 256)
                    self.assertEqual(snap.get("merged_read_extra_bytes", 0), gap)
                    self.assertEqual(snap.get("merged_read_requests_saved", 0), int(bool(gap)))
                    result = reader.get_slices_to_device("w", [4, 8, 4], device="cpu")
                    torch.testing.assert_close(result, source[[4, 8, 4]], atol=0, rtol=0)
                    self.assertEqual(reader.snapshot()["read_ops"], snap["read_ops"] + 1)
            with self.assertRaisesRegex(ValueError, "slice caching"):
                StreamingPackedTensorMapping(path, expert_read_gap_bytes=32)

    def test_read_plans_reprice_changed_coverage_and_keep_lanes_separate(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from safetensors.torch import save_file
        from mirai.core.models.compressed_weights.packed.packed_stream import ExpertReadPlan, StreamingPackedTensorMapping

        # A first join wider than the per-read cap cannot exhaust the only spare row.
        plan = ExpertReadPlan.build(((0, 7), (8, 1), (10, 1)), 4 << 20, 4 << 20, extra_limit=4 << 20)
        self.assertEqual(plan.runs, ((0, 7), (8, 3)))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "experts.safetensors"
            source = torch.arange(16, dtype=torch.int32).reshape(16, 1)
            save_file({"w": source}, path)
            with StreamingPackedTensorMapping(
                path, cache_capacity_bytes=4096, cache_expert_slices=True, expert_read_gap_bytes=4,
            ) as reader:
                def check(ids, lane, ops):
                    before = reader.snapshot()["read_ops"]
                    rows = dict(reader._read_expert_rows("w", ids, 4, priority=lane))
                    self.assertEqual(list(rows), ids)
                    self.assertTrue(torch.equal(torch.stack(list(rows.values())), source[ids]))
                    self.assertEqual(reader.snapshot()["read_ops"] - before, ops)

                dense = [i for i in range(16) if i != 4]
                check([0, 15], "high", 2)
                check([1, 2, 4, 5], "high", 2)
                check(dense, "low", 1)
                check(dense, "high", 1)
                check([0, 1, 3, 4, 15], "high", 2)
                check([1, 15], "high", 2)
                snap = reader.snapshot()
                self.assertEqual([snap[f"expert_read_{m}"] for m in ("sparse", "mixed", "full", "held")],
                                 [3, 1, 2, 1])
                reader.invalidate_cache()
                check(dense, "high", 1)

    def test_preload_close_wakes_waiter_and_drains_late_return(self) -> None:
        from threading import Event, Thread
        from mirai.core.models.compressed_weights.packed.packed_preload_ring import PackedPreloadedHostRing

        ring = PackedPreloadedHostRing(1, pin_budget_bytes=0)
        index, _ = ring.acquire((1,), torch.float32)
        waiting, stopped = Event(), Event()
        original_wait = ring._condition.wait

        def wait():
            waiting.set()
            return original_wait(timeout=3)

        def acquire():
            try:
                ring.acquire((1,), torch.float32)
            except RuntimeError as error:
                if "closed" in str(error):
                    stopped.set()

        with mock.patch.object(ring._condition, "wait", side_effect=wait):
            worker = Thread(target=acquire, daemon=True)
            worker.start()
            self.assertTrue(waiting.wait(3))
            ring.close()
            self.assertTrue(stopped.wait(3))
        event = mock.Mock()
        ring.release(index, copy_event=event)
        event.synchronize.assert_called_once_with()
        worker.join(timeout=3)
        self.assertFalse(worker.is_alive())

    def test_inline_prefetch_runs_outside_queue_lock_and_close_drains_loader(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

        ring = PackedStreamPrefetchRing(1, inline=True)
        started, release = Event(), Event()
        discarded = []

        def load():
            started.set()
            if not release.wait(3):
                raise TimeoutError("Inline loader did not receive release.")
            return 42

        with ThreadPoolExecutor(max_workers=2) as pool:
            submit = pool.submit(ring.submit, "first", load, discard=discarded.append)
            try:
                self.assertTrue(started.wait(3))
                snapshot = pool.submit(ring.snapshot).result(timeout=2)
                self.assertEqual(snapshot["prefetch_active"], 1)
                close = pool.submit(ring.close)
            finally:
                release.set()
            self.assertTrue(submit.result(timeout=3))
            close.result(timeout=3)
        self.assertEqual(discarded, [42])

    def test_preload_failed_resize_rolls_back_and_failed_fence_wakes_waiters(self) -> None:
        from mirai.core.models.compressed_weights.packed import packed_preload_ring as preload

        ring = preload.PackedPreloadedHostRing(1, pin_budget_bytes=32)
        with mock.patch.object(preload, "_allocate_host", return_value=torch.zeros(4)), mock.patch.object(
            torch.Tensor, "is_pinned", return_value=True
        ):
            index, original = ring.acquire((4,), torch.float32)
        ring.release(index, copy_event=None)
        with mock.patch.object(preload, "_allocate_host", side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                ring.acquire((8,), torch.float32)
        self.assertFalse(ring._slots[index].busy)
        self.assertEqual(ring.snapshot()["preload_ring_pinned_bytes"], 16)
        self.assertIs(ring.acquire((4,), torch.float32)[1], original)
        event = mock.Mock()
        event.synchronize.side_effect = RuntimeError("failed fence")
        ring.release(index, copy_event=event)
        with self.assertRaisesRegex(RuntimeError, "failed fence"):
            ring.acquire((4,), torch.float32)
        with mock.patch.object(ring._condition, "wait", side_effect=AssertionError("unbounded wait")):
            with self.assertRaisesRegex(RuntimeError, "quarantined"):
                ring.acquire((4,), torch.float32)
        ring.close()

    def test_pageable_preload_event_failure_fences_pinned_staging(self) -> None:
        from contextlib import nullcontext
        from mirai.core.models.compressed_weights.packed import packed_preload_ring as preload

        for failed in (False, True):
            source = torch.arange(8).view(4, 2)
            host = torch.empty_like(source[:2])
            stream = mock.Mock()
            if failed:
                stream.synchronize.side_effect = RuntimeError("failed sync")
            mapping = PrefetchedPreloadedPackedTensorMapping({"w": source}, prefetch_depth=1, pin_budget_bytes=64)
            with mock.patch.object(preload, "_allocate_host", return_value=host), mock.patch.object(
                torch.Tensor, "is_pinned", lambda tensor, host=host: tensor is host
            ), mock.patch.object(mapping, "_cuda_stream", return_value=stream), mock.patch(
                "torch.cuda.stream", return_value=nullcontext()
            ), mock.patch.object(torch.Tensor, "to", lambda tensor, **kw: tensor.clone()), mock.patch(
                "torch.cuda.Event", side_effect=RuntimeError("event failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "event failed"):
                    mapping._get_slices_to_device_now("w", (0, 1), device="cuda")
            stream.synchronize.assert_called_once_with()
            self.assertEqual(mapping.snapshot()["preload_quarantined_slots"], int(failed))
            if not failed:
                self.assertFalse(mapping._host_ring._slots[0].busy)
            mapping.close()

    def test_prefetch_abandoned_completion_cannot_starve_later_requests(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

        for inline in (True, False):
            ring = PackedStreamPrefetchRing(1, inline=inline)
            discarded = []
            try:
                ring.submit("old", lambda: "old", discard=discarded.append)
                ring._entries["old"].future.result(timeout=3)
                for i in range(100):
                    self.assertTrue(ring.submit(i, lambda i=i: i))
                    found, result = ring.take(i)
                    if found:
                        self.assertEqual(result, i)
                self.assertGreaterEqual(ring.snapshot()["prefetch_consumed"], 99)
                self.assertEqual(discarded, ["old"])
            finally:
                ring.close()
            self.assertEqual(discarded, ["old"])

    def test_gds_borrow_wait_failure_and_consumer_retirement(self) -> None:
        from contextlib import ExitStack
        from types import SimpleNamespace
        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
        from mirai.core.models.compressed_weights.packed.packed_stream_gds import GdsVramLookaheadCache

        for failure in ("wait", "record", "producer", "drain"):
            cache = GdsVramLookaheadCache(1)
            key = ("w", (1,))
            cache.submit_lookahead(key, lambda: PackedCudaTransfer(object(), object()))
            consumer, producer, done = mock.Mock(), mock.Mock(), mock.Mock()
            gds = SimpleNamespace(vram_lookahead_enabled=True, lookahead_cache=mock.Mock(return_value=cache))
            mapping = SimpleNamespace(_gds=gds, _cuda_stream=mock.Mock(return_value=producer))
            if failure == "wait":
                consumer.wait_event.side_effect = RuntimeError("wait")
            elif failure == "producer":
                producer.wait_event.side_effect = RuntimeError("producer")
            else:
                done.record.side_effect = RuntimeError("record")
            if failure == "drain":
                consumer.synchronize.side_effect = RuntimeError("drain")
            with mock.patch("torch.cuda.current_stream", return_value=consumer), mock.patch(
                "torch.cuda.Event", return_value=done
            ), self.assertRaises(RuntimeError), ExitStack() as stack:
                StreamingPackedTensorMapping._try_borrow_gds_field(mapping, "w", (1,), "cuda", stack)
            self.assertIsNone(cache._entries[key].demand_lease)
            if failure != "wait":
                consumer.synchronize.assert_called_once_with()
            if failure == "drain":
                self.assertIsNone(cache.acquire_demand(key))
                with self.assertRaisesRegex(RuntimeError, "drain"):
                    cache.close()
                self.assertEqual(cache.snapshot()["gds_vram_lookahead_active_slots"], 1)
                consumer.synchronize.side_effect = None
            cache.close()
            self.assertEqual(cache.snapshot()["gds_vram_lookahead_active_slots"], 0)

    def test_explicit_staging_budget_respects_pinned_cap_and_slot_rounding(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from safetensors.torch import save_file

        from mirai.core.models.compressed_weights.packed import packed_stream

        def pool(budget, *, slots=3):
            return mock.Mock(pinned_bytes=slots * (1 << ((budget // slots).bit_length() - 1)))

        with TemporaryDirectory() as directory:
            shard = Path(directory) / "experts.safetensors"
            save_file({"experts": torch.zeros(2)}, shard)
            for cap, requested, slots, allocated in ((6, 6, 3, 6), (4, 6, 2, 4), (6, 0, 0, 0)):
                with self.subTest(cap=cap, requested=requested), mock.patch.object(
                    packed_stream, "_pin_budget_bytes", return_value=cap * _GIB,
                ), mock.patch(
                    "mirai.core.training.residency.tensor_residency.PinnedHostStagingPool", side_effect=pool,
                ) as create:
                    with packed_stream.StreamingPackedTensorMapping(shard, staging_capacity_bytes=requested * _GIB) as reader:
                        self.assertEqual(reader.reserved_host_io_bytes(), allocated * _GIB)
                        create.assert_not_called()
                        reader._pinned_staging_pool()
                        self.assertEqual(reader.reserved_host_io_bytes(), allocated * _GIB)
                        self.assertEqual(reader.snapshot()["pinned_in_flight_bytes"], allocated * _GIB)
                        if slots:
                            create.assert_called_once_with(min(cap, requested) * _GIB, slots=slots)
                        else:
                            create.assert_not_called()

    def test_prefetched_slot_waits_for_consumer_and_legacy_read_owns_a_copy(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import (
            PackedCudaSlotTransfer,
            PackedStreamPrefetchHost,
        )

        host = PackedStreamPrefetchHost()
        host._normalize_indices = lambda _key, indices: tuple(indices)
        host._prefetch = mock.Mock()
        weight = torch.tensor([12, 5])
        sequence = mock.Mock()
        release = sequence.release
        release.side_effect = lambda: weight.zero_()
        host._prefetch.take.return_value = (True, PackedCudaSlotTransfer(weight, sequence.ready, sequence.producer, release))
        with mock.patch("torch.cuda.current_stream", return_value=sequence.consumer), mock.patch(
            "torch.cuda.Event", return_value=sequence.done,
        ):
            actual = host.get_slices_to_device("weight", (0,), device="cpu")
        torch.testing.assert_close(actual, torch.tensor([12, 5]))
        self.assertEqual(sequence.mock_calls, [
            mock.call.consumer.wait_event(sequence.ready), mock.call.done.record(sequence.consumer),
            mock.call.producer.wait_event(sequence.done), mock.call.release(),
        ])

    def test_prefetch_claim_has_one_owner_and_close_discards_only_unclaimed_results(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

        ring = PackedStreamPrefetchRing(2)
        release_loader, claimed = Event(), Event()
        taken, abandoned = object(), object()
        discard = mock.Mock()

        def load():
            if not release_loader.wait(timeout=3):
                raise TimeoutError("Test did not release the loader.")
            return taken

        try:
            ring.submit("taken", load, discard=discard)
            ring.submit("abandoned", lambda: abandoned, discard=discard)
            ring._entries["abandoned"].future.result(timeout=3)
            future = ring._entries["taken"].future
            original_result = future.result

            def observe_claim():
                claimed.set()
                return original_result(timeout=3)

            with ThreadPoolExecutor(max_workers=1) as worker, mock.patch.object(
                future, "result", side_effect=observe_claim,
            ):
                result = worker.submit(ring.take, "taken")
                self.assertTrue(claimed.wait(timeout=3))
                self.assertEqual(ring.take("taken"), (False, None))
                release_loader.set()
                self.assertEqual(result.result(timeout=3), (True, taken))
        finally:
            release_loader.set()
            ring.close()
        discard.assert_called_once_with(abandoned)
        self.assertEqual(ring.snapshot()["prefetch_active"], 0)

    def test_nf4_stack_writes_into_supplied_dense_slot_view(self) -> None:
        import sys
        from types import SimpleNamespace

        from mirai.core.models.compressed_weights.quantization import quant

        slot = torch.empty(64, dtype=torch.uint8)
        out = slot[:16].view(torch.float32).view(2, 1, 2)

        def dequantize(_packed, state, *, out, **_kwargs):
            self.assertEqual(out.data_ptr(), slot.data_ptr())
            self.assertEqual(out.shape, state.shape)
            out.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
            return out

        bnb = SimpleNamespace(
            QuantState=SimpleNamespace,
            dequantize_blockwise=mock.Mock(return_value=torch.ones(2)),
            dequantize_4bit=dequantize,
        )
        with mock.patch.dict(sys.modules, {"bitsandbytes.functional": bnb}), mock.patch.object(
            quant, "_import_bnb_functional", return_value=bnb,
        ):
            result = quant.nf4_dequantize_stack(
                packed=torch.zeros(2, dtype=torch.uint8), absmax_q=torch.zeros(2), nested_absmax=torch.ones(2),
                offsets=torch.zeros(2), code=torch.empty(0), nested_code=torch.empty(0),
                num_selected=2, out_features=1, in_features=2, dtype=torch.float32,
                meta=quant._Nf4Meta(64, 256, torch.float32, torch.float32), out=out,
            )
        self.assertEqual(result.data_ptr(), out.data_ptr())
        torch.testing.assert_close(result, torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]]))

    def test_raw_cuda_arena_subdivides_one_allocation_into_aligned_slots(self) -> None:
        from contextlib import nullcontext
        import sys
        from types import SimpleNamespace

        from mirai.core.models.compressed_weights.packed.fixed_cuda_arena import FixedCudaArena

        cuda = SimpleNamespace(
            Device=mock.Mock(side_effect=lambda _: nullcontext()),
            ExternalStream=mock.Mock(side_effect=lambda _: nullcontext()),
            Memory=mock.Mock(return_value=SimpleNamespace(ptr=4099)),
            MemoryPointer=mock.Mock(),
        )
        cupy = SimpleNamespace(cuda=cuda, uint8=object(), ndarray=mock.Mock())
        stream = SimpleNamespace(device=torch.device("cuda:0"), cuda_stream=12)
        storage = torch.zeros(8192, dtype=torch.uint8)
        with mock.patch.dict(sys.modules, {"cupy": cupy}), mock.patch(
            "torch.cuda.current_stream", return_value=stream,
        ), mock.patch("torch.from_dlpack", return_value=storage):
            arena = FixedCudaArena(device="cuda:0", slots=2, slot_bytes=4096, alignment=4096)
        cuda.Memory.assert_called_once_with(8192 + 4095)
        cuda.MemoryPointer.assert_called_once_with(cuda.Memory.return_value, 4093)
        cuda.ExternalStream.assert_called_once_with(12)
        self.assertEqual(arena.slot(1).data_ptr() - arena.slot(0).data_ptr(), 4096)
        self.assertIs(arena.slot(0).untyped_storage(), arena.slot(1).untyped_storage())
        with self.assertRaises(IndexError):
            arena.slot(2)
        producer, consumer = mock.Mock(), mock.Mock()
        first_done, second_done, third_done = mock.Mock(), mock.Mock(), mock.Mock()
        with mock.patch("torch.cuda.Event", side_effect=[first_done, second_done, third_done]):
            with self.assertRaisesRegex(ValueError, "consumer failed"):
                with arena.lease(producer) as first:
                    with arena.lease(producer) as second:
                        self.assertNotEqual(first.data_ptr(), second.data_ptr())
                    raise ValueError("consumer failed")
            with arena.lease(consumer) as reused:
                self.assertEqual(reused.data_ptr(), second.data_ptr())
                consumer.wait_event.assert_called_once_with(first_done)
        first_done.record.assert_called_once_with(producer)
        second_done.record.assert_called_once_with(producer)
        third_done.record.assert_called_once_with(consumer)

    def test_raw_upload_targets_owned_storage(self) -> None:
        from threading import Lock
        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

        reader = StreamingPackedTensorMapping.__new__(StreamingPackedTensorMapping)
        reader._closed = reader._raw_staging = True
        reader._staging_lock = Lock()
        pool = reader._staging_pool = mock.Mock()
        reader._pinned_staging_pool = lambda: pool
        reader._cuda_staging_arena = mock.Mock(side_effect=AssertionError("unexpected arena"))
        stream = mock.Mock()
        source = torch.arange(5, dtype=torch.int32)
        pool.copy_into.side_effect = lambda src, dst, **kw: dst[0].copy_(src[0])
        result, = reader._copy_staged_to_device([source], "cpu", None, stream)
        self.assertEqual(pool.copy_into.call_args.args[1][0].data_ptr(), result.data_ptr())
        torch.testing.assert_close(result, source)
        self.assertNotEqual(result.data_ptr(), source.data_ptr())
        pool.copy_coalesced_into.return_value = 1
        slab, ops = reader._copy_slices_to_contiguous_device([source, source], "cpu", None, stream)
        self.assertEqual(pool.copy_coalesced_into.call_args.args[1].data_ptr(), slab.data_ptr())
        self.assertEqual(ops, 1)
        stream.synchronize.assert_not_called()
        pool.copy_into.side_effect = RuntimeError("transfer")
        with self.assertRaisesRegex(RuntimeError, "transfer"):
            reader._copy_staged_to_device([source], "cpu", None, stream)
        stream.synchronize.assert_called_once()

        reader._staging_pool = None
        reader._pinned_staging_pool = lambda: None
        reader._overlap_telemetry = None
        values = [source[:2], source[2:]]
        slab, ops = reader._copy_slices_to_contiguous_device(values, "cpu", torch.float64, stream, slab_rows=5)
        torch.testing.assert_close(slab, source.double())
        self.assertEqual(ops, 2)

    def test_prefetched_slot_error_synchronizes_owner_before_release(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedCudaSlotTransfer

        for wait_error in (True, False):
            calls = mock.Mock()
            transfer = PackedCudaSlotTransfer(torch.ones(1), calls.ready, calls.producer, calls.release, calls.lease)
            if wait_error:
                calls.consumer.wait_event.side_effect = RuntimeError("wait")
            with mock.patch("torch.cuda.current_stream", return_value=calls.consumer):
                with self.assertRaisesRegex(RuntimeError, "wait" if wait_error else "consume"):
                    with transfer.borrow():
                        raise RuntimeError("consume")
            sync = mock.call.producer.synchronize() if wait_error else mock.call.consumer.synchronize()
            self.assertEqual(calls.mock_calls[-2:], [sync, mock.call.release()])

    def test_raw_borrow_failure_drains_before_release(self) -> None:
        from contextlib import contextmanager, nullcontext
        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

        events = []

        @contextmanager
        def lease(stream):
            try:
                yield torch.empty(64, dtype=torch.uint8)
            finally:
                events.append("release")

        reader = StreamingPackedTensorMapping.__new__(StreamingPackedTensorMapping)
        reader._closed = True
        reader._staging_lock = nullcontext()
        reader._cuda_staging_arena = mock.Mock(return_value=mock.Mock(lease=lease))
        reader._staging_pool = mock.Mock()
        reader._staging_pool.copy_coalesced_into.side_effect = RuntimeError("transfer")
        stream = mock.Mock()
        stream.synchronize.side_effect = lambda: events.append("sync")
        with self.assertRaisesRegex(RuntimeError, "transfer"):
            with reader.borrow_through_cuda_arena([torch.ones(2)], "cpu", None, stream):
                self.fail("failed upload yielded a view")
        self.assertEqual(events, ["sync", "release"])

    def test_raw_borrowed_fields_alias_aligned_slot_during_consumer(self) -> None:
        from contextlib import contextmanager
        from types import SimpleNamespace

        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

        reader = StreamingPackedTensorMapping.__new__(StreamingPackedTensorMapping)
        reader._closed = False
        reader._raw_staging = True
        reader._backend = "staged"
        reader._gds = None
        reader._prefetch = mock.Mock()
        reader._prefetch.take.side_effect = [(True, None), (False, None)]
        reader._prefetch_dense_lock = mock.MagicMock()
        reader._staging_lock = reader._stats_lock = mock.MagicMock()
        reader._h2d_ops = reader._h2d_bytes = 0
        reader._region = mock.Mock(return_value=SimpleNamespace(shape=(2,), nbytes=8))
        first = torch.tensor([7, 5], dtype=torch.int32)
        second = torch.tensor([2.5, 1.5], dtype=torch.float32)
        reader._get_slices_to_device_now = mock.Mock(side_effect=[first, second])
        reader._upload_packed_slot = lambda source, tensor, _target: tensor.copy_(source)
        slot = torch.empty(32, dtype=torch.uint8)
        released = mock.Mock()

        @contextmanager
        def lease(_stream):
            try:
                yield slot
            finally:
                released()

        reader._cuda_staging_arena = mock.Mock(return_value=SimpleNamespace(lease=lease))
        with mock.patch("torch.cuda.current_stream"):
            with reader.borrow_packed_fields(("weights", "scales"), (1, 0), device="cuda:0") as fields:
                released.assert_not_called()
                torch.testing.assert_close(fields[0], first)
                torch.testing.assert_close(fields[1], second)
                self.assertEqual(fields[0].data_ptr(), slot.data_ptr())
                self.assertEqual(fields[1].data_ptr(), slot.data_ptr() + 16)
        released.assert_called_once()
        self.assertEqual(reader._h2d_bytes, 16)
        self.assertEqual(reader._prefetch.take.call_count, 2)
        self.assertEqual(reader._get_slices_to_device_now.call_args_list, [
            mock.call("weights", (1, 0), device="cpu"), mock.call("scales", (1, 0), device="cpu"),
        ])
        reader._closed = True

    def test_prefetched_dense_lease_leaves_staging_lock_available(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import nullcontext
        from threading import RLock

        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

        reader = StreamingPackedTensorMapping.__new__(StreamingPackedTensorMapping)
        reader._closed = False
        reader._raw_staging = True
        reader._prefetch = mock.Mock()
        reader._prefetch_dense_lock = RLock()
        reader._staging_lock = RLock()
        storage = torch.empty(32, dtype=torch.uint8)
        arena = mock.Mock()
        arena.lease.return_value = nullcontext(storage)
        reader._cuda_prefetch_dense_arena = mock.Mock(return_value=arena)

        def stage():
            with reader._staging_lock:
                return True

        with ThreadPoolExecutor(max_workers=1) as worker, mock.patch("torch.cuda.current_stream"):
            with reader.borrow_cuda_weight((2, 2), dtype=torch.float32, device="cuda:0") as weight:
                self.assertTrue(worker.submit(stage).result(timeout=3))
                self.assertEqual(weight.data_ptr(), storage.data_ptr())
        reader._cuda_prefetch_dense_arena.assert_called_once()
        reader._closed = True

    def test_uring_fixed_window_reuses_one_buffer_across_chunks(self) -> None:
        import ctypes
        import threading
        from types import SimpleNamespace

        from mirai.core.models.compressed_weights.packed.packed_stream_io import IoUringPackedShardReader

        reader = IoUringPackedShardReader.__new__(IoUringPackedShardReader)
        reader._FIXED_BYTES = 4096
        reader._fixed = (ctypes.c_ubyte * 4096)()
        reader._ring_lock = threading.Lock()
        reader._handle, reader.fd = 11, 7
        reader.alignment = SimpleNamespace(file_size=16384, alignment_bytes=4096)
        reader._bridge = mock.Mock()
        source = (bytes(range(251)) * 66)[:16384]
        calls = []

        def read_fixed(handle, fd, length, offset):
            calls.append((handle, fd, length, offset))
            ctypes.memmove(reader._fixed, source[offset:offset + length], length)
            return length

        reader._bridge.mirai_uring_read_fixed.side_effect = read_fixed
        output = bytearray(8195)
        self.assertEqual(reader.readinto(memoryview(output), 4093), 12288)
        self.assertEqual(output, source[4093:12288])
        self.assertEqual(calls, [(11, 7, 4096, start) for start in (0, 4096, 8192)])

    def test_explicit_disk_mode_preserves_lazy_source_identity(self) -> None:
        source = {"experts": torch.arange(12).reshape(3, 4)}

        with self.assertLogs(
            "mirai.core.models.compressed_weights.packed.packed_residency", level="WARNING"
        ):
            mapping, info = PackedStateResidencyPolicy("off").materialize(source)

        self.assertIs(mapping, source)
        self.assertEqual(info["requested"], "off")
        self.assertEqual(info["effective"], "off")
        self.assertEqual(info["bytes"], 0)

    def test_ram_mode_materializes_exact_tensor_and_slice_views(self) -> None:
        tensor = torch.arange(12).reshape(3, 4)
        source = {"experts": tensor}

        mapping, info = PackedStateResidencyPolicy("ram").materialize(source)

        self.assertIsInstance(mapping, PreloadedPackedTensorMapping)
        self.assertEqual(info["effective"], "ram")
        self.assertEqual(info["bytes"], tensor.numel() * tensor.element_size())
        self.assertTrue(torch.equal(mapping["experts"], tensor))
        self.assertTrue(torch.equal(mapping.get_slice("experts", 1), tensor[1]))

    def test_invalid_mode_fails_at_policy_boundary(self) -> None:
        with self.assertRaisesRegex(ValueError, "packed_state_preload"):
            PackedStateResidencyPolicy("automatic")

    def test_stream_cache_requires_explicit_disk_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "packed_state_preload='off'"):
            PackedStateResidencyPolicy("ram", stream_cache_gib=1.0)
        with self.assertRaisesRegex(ValueError, "capacity"):
            PackedStateResidencyPolicy("off", stream_cache_gib=-1.0)

    def test_gds_backend_is_explicit_disk_only_and_bypasses_host_cache(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires packed_state_preload='off'"):
            PackedStateResidencyPolicy("ram", stream_backend="gds")
        with self.assertRaisesRegex(ValueError, "0 GiB"):
            PackedStateResidencyPolicy(
                "off",
                stream_cache_gib=1.0,
                stream_backend="gds",
            )

    def test_gds_restores_compatibility_after_opening_or_rejecting_a_handle(self) -> None:
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        from mirai.core.models.compressed_weights.packed import packed_stream_gds

        driver = mock.Mock()
        driver.get.side_effect = {
            "is_gds_available": True,
            "allow_compat_mode": False,
            "force_compat_mode": False,
        }.__getitem__
        defaults = mock.Mock()
        defaults.get.side_effect = {"compat_mode": False}.__getitem__
        context = mock.MagicMock()
        defaults.set.return_value = context
        sync_handle = mock.Mock(spec=["close", "raw_read", "is_direct_io_supported"])
        async_handle = mock.Mock()
        kvikio = SimpleNamespace(
            cufile_driver=driver, defaults=defaults,
            CuFile=mock.Mock(side_effect=[sync_handle, async_handle]),
        )
        shards = {"experts": Path("experts.safetensors")}
        with mock.patch.dict(sys.modules, {
            "kvikio": kvikio, "kvikio.cufile_driver": driver, "kvikio.defaults": defaults,
        }), mock.patch.object(packed_stream_gds, "read_safetensors_storage_alignment"):
            with self.assertRaisesRegex(packed_stream_gds.GdsUnavailableError, "raw_read_async"):
                packed_stream_gds.KvikioGdsReader(shards, slots=1, slot_bytes=4096)
            context.__exit__.assert_called_once()
            reader = packed_stream_gds.KvikioGdsReader(shards, slots=1, slot_bytes=4096)
            try:
                self.assertEqual(context.__exit__.call_count, 2)
                async_handle.close.assert_not_called()
            finally:
                reader.close()
        sync_handle.close.assert_called_once_with()
        sync_handle.raw_read.assert_not_called()
        async_handle.close.assert_called_once_with()
        self.assertEqual(context.__exit__.call_count, 2)

    def test_gds_async_read_awaits_its_stream_and_trims_aligned_bytes(self) -> None:
        import contextlib
        import threading

        from mirai.core.models.compressed_weights.packed.packed_stream_gds import KvikioGdsReader, _GdsSlot
        from mirai.core.models.compressed_weights.packed.packed_trace import _run_read

        reader = KvikioGdsReader.__new__(KvikioGdsReader)
        reader._closed = False
        reader._slots = [_GdsSlot()]
        reader._slot_bytes = 8192
        reader._slot_device = None
        reader._slot_condition = threading.Condition()
        reader._raw_arena = False
        reader._arena = None
        reader._compat_context = None
        reader._stats_lock = threading.Lock()
        for counter in ("_read_ops", "_read_bytes", "_requested_bytes", "_overread_bytes",
                        "_read_seconds", "_trimmed_ops", "_async_ops"):
            setattr(reader, counter, 0)
        handle = mock.Mock()
        reader._files = {"shard": handle}
        reader._file_sizes = {"shard": 8192}
        stream = mock.Mock(cuda_stream=9)
        empty = torch.empty
        pending = mock.Mock()
        fills = []
        pointers = []

        def submit(buffer, *, raw_stream, size, file_offset):
            self.assertEqual((raw_stream, size, file_offset), (9, 8192, 0))
            self.assertEqual(buffer.data_ptr() % 4096, 0)
            pointers.append(buffer.data_ptr())
            fills.append(len(fills) * 7)

            # Simulate the stream-ordered write independently of the host status check.
            buffer.copy_((torch.arange(size, dtype=torch.int64) + fills[-1]).to(torch.uint8))
            pending.check_bytes_done.return_value = size
            return pending

        handle.raw_read_async.side_effect = submit
        ready = mock.Mock()
        consumer = mock.Mock(device=torch.device("cpu"))
        destination = torch.empty(12, dtype=torch.uint8)
        with mock.patch("torch.cuda.Stream", return_value=stream), mock.patch(
            "torch.cuda.stream", side_effect=lambda _: contextlib.nullcontext()
        ), mock.patch("torch.empty", side_effect=lambda size, **_: empty(size, dtype=torch.uint8)) as allocate, mock.patch(
            "torch.cuda.Event", return_value=ready,
        ), mock.patch("torch.cuda.current_stream", return_value=consumer):
            trace = mock.Mock()
            result = _run_read(trace, lambda: reader.read_device("shard", offset=4093, nbytes=12, device="cuda:0"))
            second = reader.read_device("shard", offset=4093, nbytes=12, device="cuda:0")
            borrowed = reader.read_device("shard", offset=4093, nbytes=12, device="cuda:0", destination=destination)
            borrowed.ready.synchronize()
            allocate.assert_called_once()
            trace.read.assert_called_once_with("shard", 0, 12, 8192, mock.ANY)
        torch.testing.assert_close(result.tensor, torch.arange(4093, 4105).to(torch.uint8))
        torch.testing.assert_close(second.tensor, torch.arange(4100, 4112).to(torch.uint8))
        self.assertEqual(pointers[0], pointers[1])
        self.assertIs(borrowed.tensor, destination)
        torch.testing.assert_close(destination, torch.arange(4107, 4119).to(torch.uint8))
        self.assertEqual(pending.check_bytes_done.call_count, 3)
        self.assertEqual(ready.record.call_args_list, [mock.call(stream), mock.call(stream), mock.call(consumer), mock.call(stream)])
        stream.wait_event.assert_called_once_with(ready)
        consumer.wait_event.assert_called_once_with(ready)
        stream.synchronize.assert_not_called()
        handle.read.assert_not_called()
        self.assertEqual(reader._async_ops, 3)
        reader.close()
        stream.synchronize.assert_called_once_with()
        handle.close.assert_called_once_with()

    def test_borrowed_gds_field_assembles_duplicate_indices_in_request_order(self) -> None:
        import threading

        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
        from mirai.core.models.compressed_weights.packed.packed_stream_layout import PackedTensorRegion

        reader = StreamingPackedTensorMapping.__new__(StreamingPackedTensorMapping)
        reader._closed = True
        reader._stats_lock = threading.Lock()
        reader._read_ops = reader._read_bytes = 0
        region = PackedTensorRegion("shard", "I32", (4, 2), 4096, 32)
        reader._region = mock.Mock(return_value=region)
        reader._gds = mock.Mock()
        payload = torch.arange(8, dtype=torch.int32).view(torch.uint8)

        def read(shard, *, offset, nbytes, device, destination):
            self.assertEqual(shard, "shard")
            self.assertEqual(device, "cuda:0")
            start = offset - region.offset
            destination.copy_(payload[start:start + nbytes])

        reader._gds.read_device.side_effect = read
        slot = torch.empty(32, dtype=torch.uint8)
        field = reader._read_borrowed_gds_field("weight", region, (2, 0, 1, 2), slot, "cuda:0")
        self.assertEqual(field.data_ptr(), slot.data_ptr())
        torch.testing.assert_close(field, torch.tensor([[4, 5], [0, 1], [2, 3], [4, 5]], dtype=torch.int32))
        self.assertEqual((reader._read_ops, reader._read_bytes), (2, 32))

    def test_prefetch_ring_supports_disk_and_preloaded_ram(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 0 and 16"):
            PackedStateResidencyPolicy("off", stream_prefetch_depth=17)
        policy = PackedStateResidencyPolicy("off", stream_prefetch_depth=4)
        self.assertEqual(policy.stream_prefetch_depth, 4)
        mapping, info = PackedStateResidencyPolicy(
            "ram", stream_prefetch_depth=2
        ).materialize({"experts": torch.arange(12).reshape(3, 4)})
        self.assertIsInstance(mapping, PrefetchedPreloadedPackedTensorMapping)
        self.assertEqual(info["prefetch_depth"], 2)
        try:
            self.assertTrue(
                mapping.prefetch_slices_to_device(
                    "experts", [2, 0], device="cpu"
                )
            )
            torch.testing.assert_close(
                mapping.get_slices_to_device("experts", [2, 0], device="cpu"),
                torch.tensor([[8, 9, 10, 11], [0, 1, 2, 3]]),
            )
        finally:
            mapping.close()

    def test_cuda_prefetch_waits_for_its_request_only_at_consumption(self) -> None:
        mapping, _ = PackedStateResidencyPolicy(
            "ram", stream_prefetch_depth=2
        ).materialize({"experts": torch.arange(12).reshape(3, 4)})
        ready = mock.sentinel.ready
        tensor = mock.Mock(device=torch.device("cuda:0"))
        stream = mock.Mock()
        request = dict(device="cpu")
        try:
            with mock.patch.object(
                mapping, "_get_slices_to_device_now", return_value=PackedCudaTransfer(tensor, ready)
            ) as load, mock.patch("torch.cuda.current_stream", return_value=stream):
                self.assertTrue(mapping.prefetch_slices_to_device("experts", [2, 0], **request))
                stream.wait_event.assert_not_called()
                tensor.record_stream.assert_not_called()
                self.assertIs(mapping.get_slices_to_device("experts", [2, 0], **request), tensor)
                load.assert_called_once()
                stream.wait_event.assert_called_once_with(ready)
                tensor.record_stream.assert_called_once_with(stream)
        finally:
            mapping.close()

    def test_single_slice_run_avoids_clone_and_uses_coalesced_upload(self) -> None:
        from types import SimpleNamespace

        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import PackedStreamHostCache

        reader = StreamingPackedTensorMapping.__new__(StreamingPackedTensorMapping)
        reader._closed = False
        reader._cache_expert_slices = True
        reader._cache = PackedStreamHostCache(1024 * 1024)
        reader._region = mock.Mock(return_value=SimpleNamespace(shape=(6, 4), nbytes=6 * 4 * 4))
        reader._bounded_runs = lambda _key, idxs: ((idxs[0], 1),) if len(idxs) == 1 else ((0, 2), (4, 1))
        run_0_1 = torch.arange(8, dtype=torch.int32).reshape(2, 4)
        run_4 = torch.arange(16, 20, dtype=torch.int32).reshape(1, 4)
        reader._read_slice_run_batch = mock.Mock(return_value=(run_0_1, run_4))

        slices = reader._host_expert_slice_tensors("experts", (0, 1, 4))
        self.assertEqual(len(slices), 3)
        # Single-slice run (index 4) reuses its exclusive read buffer without cloning.
        self.assertEqual(slices[2].data_ptr(), run_4.data_ptr())
        # Multi-slice run (indices 0, 1) isolates each slice for exact cache eviction accounting.
        self.assertNotEqual(slices[0].data_ptr(), run_0_1.data_ptr())
        self.assertNotEqual(slices[1].data_ptr(), run_0_1.data_ptr())
        torch.testing.assert_close(slices[0], run_0_1[0])
        torch.testing.assert_close(slices[1], run_0_1[1])
        torch.testing.assert_close(slices[2], run_4[0])

    def test_borrow_through_cuda_arena_returns_zero_d2d_views(self) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace

        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

        reader = StreamingPackedTensorMapping.__new__(StreamingPackedTensorMapping)
        reader._closed = True
        reader._staging_arena = None
        reader._staging_arena_device = None
        reader._staging_lock = nullcontext()
        reader._overlap_telemetry = None
        reader._staging_pool = None
        storage = torch.zeros(64, dtype=torch.uint8)
        arena = mock.Mock()
        arena.lease.side_effect = lambda _: nullcontext(storage)
        device = torch.device("cpu")
        stream = SimpleNamespace(device=device)
        a = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        b = torch.tensor([5, 6], dtype=torch.int32)
        module = "mirai.core.models.compressed_weights.packed"
        with mock.patch(f"{module}.fixed_cuda_arena.FixedCudaArena", return_value=arena):
            with reader.borrow_through_cuda_arena([a, b], device, None, stream) as views:
                self.assertEqual(len(views), 2)
                self.assertEqual(views[0].data_ptr(), storage.data_ptr())
                self.assertEqual(views[1].data_ptr(), storage.data_ptr() + 16)
                torch.testing.assert_close(views[0], a)
                torch.testing.assert_close(views[1], b)

    def test_preload_ring_fragmented_pinned_uses_async_coalesced_transfer(self) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace

        source = torch.arange(24, dtype=torch.int32).reshape(6, 4)
        mapping = PrefetchedPreloadedPackedTensorMapping(
            {"experts": source}, prefetch_depth=2, pin_budget_bytes=1024 * 1024
        )
        fake_stream = SimpleNamespace(device=torch.device("cpu"))
        fake_event = mock.Mock()
        try:
            with mock.patch.object(torch.Tensor, "is_pinned", return_value=True), mock.patch.object(
                mapping, "_cuda_stream", return_value=fake_stream
            ), mock.patch("torch.cuda.stream", return_value=nullcontext()), mock.patch(
                "torch.cuda.Event", return_value=fake_event
            ):
                # Emulate CUDA target on CPU by mapping host_batch.to -> cpu tensor.
                real_to = torch.Tensor.to

                def cpu_to(self_t, *args, **kwargs):
                    kwargs = dict(kwargs)
                    kwargs.pop("device", None)
                    kwargs.pop("non_blocking", None)
                    dtype = kwargs.pop("dtype", None)
                    return real_to(self_t, dtype=dtype) if dtype is not None else self_t.clone()

                with mock.patch.object(torch.Tensor, "to", cpu_to):
                    transfer = mapping._copy_fragmented_pinned(
                        source, (4, 0, 2), target=torch.device("cuda:0"), dtype=None, stream=fake_stream
                    )
            self.assertIsInstance(transfer, PackedCudaTransfer)
            self.assertIs(transfer.ready, fake_event)
            fake_event.record.assert_called_once_with(fake_stream)
            torch.testing.assert_close(transfer.tensor, source.index_select(0, torch.tensor([4, 0, 2])))
            snap = mapping.snapshot()
            self.assertEqual(snap["preload_fragmented_bypasses"], 0)
            self.assertEqual(snap["preload_fragmented_coalesced_batches"], 1)
            self.assertEqual(snap["preload_fragmented_pageable_fallbacks"], 0)
            self.assertEqual(snap["h2d_ops"], 1)
        finally:
            mapping.close()

    def test_preload_ring_event_failure_drains_or_quarantines_pinned_slot(self) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace

        source = torch.arange(24, dtype=torch.int32).reshape(6, 4)
        mapping = PrefetchedPreloadedPackedTensorMapping(
            {"experts": source}, prefetch_depth=2, pin_budget_bytes=1024 * 1024
        )
        fake_stream = SimpleNamespace(
            device=torch.device("cpu"),
            synchronize=mock.Mock(side_effect=RuntimeError("cuda sync error")),
        )
        try:
            with mock.patch.object(torch.Tensor, "is_pinned", return_value=True), mock.patch.object(
                mapping, "_cuda_stream", return_value=fake_stream
            ), mock.patch("torch.cuda.stream", return_value=nullcontext()), mock.patch(
                "torch.cuda.Event", side_effect=RuntimeError("event alloc failed")
            ), mock.patch.object(
                torch.Tensor, "to", lambda self_t, *a, **kw: self_t.clone()
            ), mock.patch.object(
                mapping._host_ring, "release", wraps=mapping._host_ring.release
            ) as release_spy:
                with self.assertRaisesRegex(RuntimeError, "event alloc failed"):
                    mapping._copy_fragmented_pinned(
                        source, (4, 0, 2), target=torch.device("cuda:0"), dtype=None, stream=fake_stream
                    )
                fake_stream.synchronize.assert_called_once_with()
                release_spy.assert_not_called()
            self.assertEqual(mapping.snapshot()["preload_quarantined_slots"], 1)
        finally:
            mapping.close()


class PackedStatePinBudgetTests(unittest.TestCase):
    """Packed-state pinning must honor memory.max_pinned_host_gib."""

    def tearDown(self) -> None:
        configure_memory_safety(MemoryConfig())

    def _source(self, n: int, nbytes_each: int) -> dict[str, torch.Tensor]:
        return {
            f"t{i}": torch.zeros(nbytes_each, dtype=torch.uint8) for i in range(n)
        }

    def test_pinning_stops_at_the_budget_cap(self) -> None:
        # The small cap admits the first tensor and stops at the next pair
        # boundary, leaving the remaining tensors pageable.
        configure_memory_safety(
            MemoryConfig(minimum_system_memory_gib=0.0, max_pinned_host_gib=1e-6)
        )
        source = self._source(4, 512)
        total = sum(t.numel() for t in source.values())
        # pin_memory needs no real CUDA here: stub it to identity so the budget
        # accounting (not the allocator) is what we exercise, CPU-only.
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch.object(
            torch.Tensor, "pin_memory", lambda self: self
        ):
            mapping, info = PackedStateResidencyPolicy("pinned").materialize(source)
        self.assertEqual(info["effective"], "pinned")
        self.assertEqual(info["reason"], "budget_capped")
        self.assertGreater(info["pinned_bytes"], 0)
        self.assertLess(info["pinned_bytes"], total)
        # Numerics unchanged: every tensor still equals the source, pinned or not.
        for key, tensor in source.items():
            self.assertTrue(torch.equal(mapping[key], tensor))

    def test_generous_cap_pins_everything(self) -> None:
        configure_memory_safety(
            MemoryConfig(minimum_system_memory_gib=0.0, max_pinned_host_gib=8.0)
        )
        source = self._source(4, 512)
        total = sum(t.numel() for t in source.values())
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch.object(
            torch.Tensor, "pin_memory", lambda self: self
        ):
            _, info = PackedStateResidencyPolicy("pinned").materialize(source)
        self.assertEqual(info["effective"], "pinned")
        self.assertEqual(info["reason"], "ok")
        self.assertEqual(info["pinned_bytes"], total)


class PackedStreamCacheReservationTests(unittest.TestCase):
    def test_reservations_skip_eviction_and_restore_lru_capacity(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import (
            PackedStreamHostCache, packed_stream_cache_key,
        )

        cache = PackedStreamHostCache(8)
        key_a = packed_stream_cache_key("layer0", (0,), access="slice")
        key_b = packed_stream_cache_key("layer0", (1,), access="slice")
        value = (torch.ones(2, dtype=torch.float32),)
        self.assertTrue(cache.put(key_a, value))
        with cache.reservation([key_a]):
            self.assertFalse(cache.put(key_b, value))
            self.assertTrue(cache.contains(key_a))
            self.assertEqual(cache.snapshot()["cache_reservation_skips"], 1)
            self.assertEqual(cache.snapshot()["cache_reserved_keys"], 1)
        self.assertTrue(cache.put(key_b, value))
        snapshot = cache.snapshot()
        self.assertEqual(snapshot["cache_active_reservations"], 0)
        self.assertLessEqual(snapshot["cache_resident_bytes"], 16)

    def test_worst_layer_valley_tracks_miss_rate_and_bytes(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import (
            PackedStreamHostCache, packed_stream_cache_key,
        )

        cache = PackedStreamHostCache(1024)
        shallow = packed_stream_cache_key("shallow", (0,), access="slice")
        deep = packed_stream_cache_key("deep", (0,), access="slice")
        tensor = (torch.ones(1),)
        cache.put(shallow, tensor)
        cache.get(shallow, miss_bytes=4)
        cache.get(deep, miss_bytes=128)
        cache.get(deep, miss_bytes=128)
        layers = cache.layer_snapshot()
        self.assertEqual(layers["deep"]["misses"], 2)
        self.assertEqual(layers["deep"]["miss_bytes"], 256)
        snapshot = cache.snapshot()
        self.assertEqual(snapshot["worst_layer_key"], "deep")
        self.assertEqual(snapshot["worst_layer_miss_rate"], 1.0)
        self.assertEqual(snapshot["worst_layer_miss_bytes"], 256)


class IoUringBatchBridgeContractTests(unittest.TestCase):
    def test_mock_batch_bridge_waves_priority_and_trimming(self) -> None:
        import ctypes
        import threading
        from types import SimpleNamespace

        from mirai.core.models.compressed_weights.packed.packed_stream_io import IoUringPackedShardReader

        payload = bytes(((index * 17) ^ (index >> 8)) % 256 for index in range(8192))
        slots = (ctypes.c_ubyte * (2 * 4096))()
        slot_addresses = [ctypes.addressof(slots), ctypes.addressof(slots) + 4096]
        calls = []

        class Bridge:
            def mirai_uring_fixed_slot(self, _handle, slot_index):
                return slot_addresses[int(slot_index)]

            def mirai_uring_read_batch(self, _handle, ops, count, use_fixed):
                if int(use_fixed) != 1:
                    raise AssertionError("fixed batch flag missing")
                total = int(count)
                for start in range(0, total, 2):
                    wave = min(2, total - start)
                    calls.append((wave, [int(ops[start + index].ioprio) for index in range(wave)]))
                    for index in range(start, start + wave):
                        op = ops[index]
                        ctypes.memmove(op.buffer, payload[op.offset:op.offset + op.length], op.length)
                        op.result = op.length
                return 0

        reader = IoUringPackedShardReader.__new__(IoUringPackedShardReader)
        reader.alignment = SimpleNamespace(file_size=len(payload), alignment_bytes=4096)
        reader.fd = 7
        reader.mode = "batch"
        reader._bridge = Bridge()
        reader._handle = None
        reader._ring_lock = threading.Lock()
        reader._batch_available = True
        reader._fixed_slots = 2
        reader._fixed_slot_bytes = 4096
        reader._queue_depth = 2
        reader._batch_ops = 0
        reader._batch_waves = 0
        reader._stats_lock = threading.Lock()
        reader._read_ops = 0
        reader._read_bytes = 0
        reader._read_seconds = 0.0
        targets = [memoryview(bytearray(4)) for _ in range(3)]
        offsets = [4099, 4101, 3]
        physical = reader.readinto_batch(list(zip(targets, offsets)), priority="low")
        self.assertEqual([len(item) for item in targets], [4, 4, 4])
        self.assertEqual(physical, [4096, 0, 4096])
        for target, offset in zip(targets, offsets):
            self.assertEqual(bytes(target), payload[offset:offset + 4])
        self.assertEqual([wave for wave, _ in calls], [2])
        expected_low_ioprio = (2 << 13) | 7
        self.assertTrue(all(value == expected_low_ioprio for _wave, priorities in calls for value in priorities))
        self.assertEqual(reader._batch_ops, 3)
        self.assertEqual(reader._batch_waves, 1)
        calls.clear()
        high_target = memoryview(bytearray(4))
        reader.readinto_batch([(high_target, 3)], priority="high")
        self.assertEqual(bytes(high_target), payload[3:7])
        self.assertEqual(calls, [(1, [(2 << 13) | 0])])
        # Non-batch modes must remain isolated on their existing readinto path.
        calls.clear()
        reader.mode = "fixed"
        scalar_calls = []
        reader.readinto = lambda buf, off: (scalar_calls.append(off), len(buf))[1]
        reader.readinto_batch([(memoryview(bytearray(4)), 12)], priority="high")
        self.assertEqual(calls, [])
        self.assertEqual(scalar_calls, [12])

    def test_open_batched_falls_back_to_unregistered_on_memlock_enomem(self) -> None:
        import ctypes
        import errno
        from types import SimpleNamespace
        from mirai.core.models.compressed_weights.packed.packed_stream_io import IoUringPackedShardReader

        attempts: list[tuple[int, int, int, int, int]] = []

        def open_batched(handle_ptr, depth, sqpoll, hugepages, fixed_slots, slot_bytes):
            attempts.append((int(depth), int(sqpoll), int(hugepages), int(fixed_slots), int(slot_bytes)))
            if fixed_slots > 0 or hugepages:
                return -errno.ENOMEM
            return 0

        def fixed_slot(_handle, _slot):
            return 0

        def queue_depth(_handle):
            return 32

        def read_batch(_handle, _ops, _count, _use_fixed):
            return 0

        reader = IoUringPackedShardReader.__new__(IoUringPackedShardReader)
        reader._bridge = SimpleNamespace(
            mirai_uring_open_batched=open_batched,
            mirai_uring_fixed_slot=fixed_slot,
            mirai_uring_queue_depth=queue_depth,
            mirai_uring_read_batch=read_batch,
        )
        reader._handle = ctypes.c_void_p()
        reader._batch_available = True
        reader.mode = "batch"
        self.assertEqual(reader._open_batched(32), 0)
        self.assertEqual(reader.queue_depth, 32)
        self.assertEqual(reader._fixed_slots, 0)
        self.assertEqual(reader.fixed_buffer_bytes, 0)
        self.assertEqual(
            attempts,
            [(32, 0, 0, 32, reader._FIXED_BYTES), (32, 0, 0, 0, 0)],
        )
        # Explicit hugepages mode must fail closed on ENOMEM rather than silently downgrading.
        attempts.clear()
        reader.mode = "batch_sqpoll_hugepages"
        self.assertEqual(reader._open_batched(32), -errno.ENOMEM)
        self.assertEqual(len(attempts), 1)


class PackedStreamAsyncWarmIdTests(unittest.TestCase):
    def test_cpu_expert_ids_delegate_to_normal_warmup(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

        mapping = StreamingPackedTensorMapping.__new__(StreamingPackedTensorMapping)
        received = []

        def warm(requests):
            received.append(requests)
            return True

        mapping.warm_expert_cache = warm
        accepted = mapping.warm_expert_cache_async_ids({
            "layer:W_gate": torch.tensor([3, 1, 3], dtype=torch.int32),
            "layer:W_up": (2,),
        })
        self.assertTrue(accepted)
        self.assertEqual(received, [{"layer:W_gate": (3, 1, 3), "layer:W_up": (2,)}])


class PackedStreamOverlapTelemetryTests(unittest.TestCase):
    def test_deferred_event_flush_and_ratio_of_sums_stall_ratio(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream import PackedStreamOverlapTelemetry

        class _FakeEvent:
            def __init__(self, ts_ms: float) -> None:
                self.ts_ms = ts_ms
                self.syncs = 0

            def query(self) -> bool:
                return False

            def synchronize(self) -> None:
                self.syncs += 1

            def elapsed_time(self, other: _FakeEvent) -> float:
                return other.ts_ms - self.ts_ms

        telemetry = PackedStreamOverlapTelemetry()
        e0, e1 = _FakeEvent(0.0), _FakeEvent(12.0)
        e2, e3 = _FakeEvent(12.0), _FakeEvent(32.0)
        telemetry.record_io_wait("block_0", start_event=e0, end_event=e1, stream="stream_0")
        telemetry.record_block_compute("block_0", start_event=e2, end_event=e3, stream="stream_0")
        self.assertEqual(e1.syncs, 0)
        self.assertEqual(e3.syncs, 0)

        telemetry.record_io_wait("block_1", start_s=0.0, end_s=0.010)
        telemetry.record_block_compute("block_1", start_s=0.004, end_s=0.020)

        snap = telemetry.snapshot()
        self.assertEqual(e1.syncs, 0)
        self.assertEqual(e3.syncs, 1)
        self.assertAlmostEqual(snap["t_wait_io_ms"], 22.0, places=5)
        self.assertAlmostEqual(snap["t_block_compute_ms"], 36.0, places=5)
        self.assertAlmostEqual(snap["exposed_io_wait_ms"], 16.0, places=5)
        self.assertAlmostEqual(snap["stall_ratio"], 16.0 / (36.0 + 16.0), places=5)
        self.assertAlmostEqual(snap["blocks"]["block_1"]["exposed_io_wait_ms"], 4.0, places=5)

    def test_disabled_overlap_telemetry_emits_no_overlap_keys(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from safetensors.torch import save_file
        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

        with TemporaryDirectory() as directory:
            shard = Path(directory) / "experts.safetensors"
            save_file({"experts": torch.zeros((4, 8), dtype=torch.float32)}, shard)
            with StreamingPackedTensorMapping(shard) as reader:
                _ = reader.get_slice("experts", 0)
                self.assertNotIn("overlap_stall_ratio", reader.snapshot())
            with StreamingPackedTensorMapping(shard, overlap_telemetry=True) as reader:
                with reader.block_compute_scope("b0"):
                    _ = reader.get_slice("experts", 0)
                self.assertIn("overlap_stall_ratio", reader.snapshot())

    def test_unified_cpu_gpu_timeline_and_non_double_counted_compute(self) -> None:
        from unittest import mock
        from mirai.core.models.compressed_weights.packed import packed_stream as ps_mod
        from mirai.core.models.compressed_weights.packed.packed_stream import PackedStreamOverlapTelemetry

        class _FakeClock:
            def __init__(self) -> None:
                self.now_s = 100.0

            def __call__(self) -> float:
                return self.now_s

        clock = _FakeClock()

        class _FakeCudaEvent:
            def __init__(self, enable_timing: bool = True) -> None:
                self.enable_timing = enable_timing
                self.ts_s = 0.0
                self.completed = False

            def record(self, _stream: object = None) -> None:
                self.ts_s = clock.now_s

            def query(self) -> bool:
                return self.completed

            def synchronize(self) -> None:
                self.completed = True

            def elapsed_time(self, other: _FakeCudaEvent) -> float:
                return (other.ts_s - self.ts_s) * 1000.0

        class _FakeStream:
            device = "cuda:0"

        telemetry = PackedStreamOverlapTelemetry()
        with mock.patch.object(ps_mod.time, "perf_counter", clock), mock.patch.object(
            ps_mod.torch.cuda, "Event", _FakeCudaEvent
        ):
            with telemetry.block_compute_scope("layer_0", stream=_FakeStream()):
                clock.now_s = 100.004
                telemetry.record_io_wait("layer_0", start_s=100.002, end_s=100.008)
                clock.now_s = 100.012
            # Overlapping compute interval on the same block must merge rather than double-count.
            telemetry.record_block_compute("layer_0", start_s=100.000, end_s=100.010)
            snap = telemetry.snapshot()
        self.assertAlmostEqual(snap["blocks"]["layer_0"]["t_block_compute_ms"], 12.0, places=4)
        self.assertAlmostEqual(snap["blocks"]["layer_0"]["exposed_io_wait_ms"], 0.0, places=4)

        # Without an observed completion sync (already-completed events with
        # unknown prior stream backlog), CUDA and CPU timelines stay uncorrelated.
        class _AlreadyDoneEvent(_FakeCudaEvent):
            def query(self) -> bool:
                return True

        uncorr = PackedStreamOverlapTelemetry()
        clock.now_s = 200.0
        with mock.patch.object(ps_mod.time, "perf_counter", clock), mock.patch.object(
            ps_mod.torch.cuda, "Event", _AlreadyDoneEvent
        ):
            with uncorr.block_compute_scope("layer_0", stream=_FakeStream()):
                clock.now_s = 200.004
                uncorr.record_io_wait("layer_0", start_s=200.002, end_s=200.008)
                clock.now_s = 200.012
            uncorr_snap = uncorr.snapshot()
        self.assertAlmostEqual(uncorr_snap["blocks"]["layer_0"]["t_block_compute_ms"], 12.0, places=4)
        self.assertAlmostEqual(uncorr_snap["blocks"]["layer_0"]["exposed_io_wait_ms"], 6.0, places=4)


class PackedStreamWaveArenaAndZeroCopyTests(unittest.TestCase):
    def test_aligned_tensor_and_persistent_wave_arena_reuse(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_io import (
            _PersistentWaveArena,
            allocate_aligned_uint8_tensor,
            is_aligned_buffer,
        )

        tensor = allocate_aligned_uint8_tensor(8192, alignment=4096)
        self.assertEqual(tensor.numel(), 8192)
        self.assertEqual(tensor.data_ptr() % 4096, 0)
        self.assertTrue(is_aligned_buffer(memoryview(tensor.numpy()), 4096))

        arena = _PersistentWaveArena(alignment=4096, max_bytes=1024 * 1024)
        try:
            with arena.lock:
                wave1 = arena.acquire([4096, 8192])
                for view, addr in wave1:
                    self.assertEqual(addr % 4096, 0)
                    view.release()
            with arena.lock:
                wave2 = arena.acquire([4096, 4096])
                for view, addr in wave2:
                    self.assertEqual(addr % 4096, 0)
                    view.release()
            self.assertEqual(arena.allocations, 1)
            self.assertEqual(arena.reuses, 1)
        finally:
            arena.close()

    def test_direct_reader_zero_copy_hit_and_unaligned_fallback(self) -> None:
        import threading
        from types import SimpleNamespace
        from mirai.core.models.compressed_weights.packed.packed_stream_io import (
            DirectPackedShardReader,
            _PersistentWaveArena,
            allocate_aligned_uint8_tensor,
        )

        payload = bytes(range(256)) * 32
        reader = DirectPackedShardReader.__new__(DirectPackedShardReader)
        reader.alignment = SimpleNamespace(alignment_bytes=4096, file_size=len(payload))
        reader._count_lock = threading.Lock()
        reader.read_bytes = 0
        reader._persistent_wave_arena = True
        reader._zero_copy_reads = True
        reader._wave_arena = _PersistentWaveArena(4096)
        reader.zero_copy_ops = 0
        reader.zero_copy_bytes = 0
        reader.zero_copy_fallbacks = 0

        def fake_read_aligned(buf: memoryview, offset: int) -> int:
            chunk = payload[offset:offset + len(buf)]
            buf[:len(chunk)] = chunk
            return len(chunk)

        reader._read_aligned = fake_read_aligned
        try:
            self.assertTrue(reader.supports_zero_copy_window(0, 4096))
            self.assertFalse(reader.supports_zero_copy_window(128, 4096))
            self.assertFalse(reader.supports_zero_copy_window(0, 1024))
            aligned_dst = allocate_aligned_uint8_tensor(4096, alignment=4096)
            got = reader.readinto(memoryview(aligned_dst.numpy()), 0)
            self.assertEqual(got, 4096)
            self.assertEqual(bytes(aligned_dst.numpy()), payload[:4096])
            self.assertEqual(reader.zero_copy_ops, 1)
            self.assertEqual(reader.zero_copy_bytes, 4096)
            self.assertEqual(reader.zero_copy_fallbacks, 0)

            unaligned_dst = torch.empty(128, dtype=torch.uint8)
            got2 = reader.readinto(memoryview(unaligned_dst.numpy()), 16)
            self.assertEqual(got2, 4096)
            self.assertEqual(bytes(unaligned_dst.numpy()), payload[16:144])
            self.assertEqual(reader.zero_copy_fallbacks, 1)
            self.assertGreater(reader.wave_arena_bytes, 0)
        finally:
            reader._wave_arena.close()


class PackedStreamCacheEvictionTests(unittest.TestCase):
    def test_cyclic_scan_pinned_fraction_and_schedule_opt_beat_lru(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import (
            PackedStreamHostCache,
            packed_stream_cache_key,
        )

        keys = [packed_stream_cache_key("layer:W", (i,), access="slice") for i in range(10)]
        tensors = {key: (torch.full((1024,), idx, dtype=torch.uint8),) for idx, key in enumerate(keys)}

        def run_cyclic_passes(cache: PackedStreamHostCache, passes: int = 5) -> float:
            hits_after_warmup = 0
            total_after_warmup = 0
            for p in range(passes):
                for key in keys:
                    hit = cache.get(key)
                    if p > 0:
                        total_after_warmup += 1
                        if hit is not None:
                            hits_after_warmup += 1
                    if hit is None:
                        cache.put(key, tensors[key])
            return hits_after_warmup / max(total_after_warmup, 1)

        lru_rate = run_cyclic_passes(PackedStreamHostCache(4096, eviction_policy="lru"))
        pinned_rate = run_cyclic_passes(
            PackedStreamHostCache(4096, eviction_policy="pinned_fraction", pinned_fraction=1.0)
        )
        opt_cache = PackedStreamHostCache(4096, eviction_policy="schedule_opt")
        opt_cache.set_access_schedule(keys)
        opt_rate = run_cyclic_passes(opt_cache)

        self.assertAlmostEqual(lru_rate, 0.0, places=5)
        self.assertGreaterEqual(pinned_rate, 0.35)
        self.assertGreaterEqual(opt_rate, 0.35)

    def test_overlap_telemetry_subtracts_event_overlap_and_merges_host_waits(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream import PackedStreamOverlapTelemetry

        class _FakeEvent:
            def __init__(self, t_ms: float) -> None:
                self.t_ms = float(t_ms)
                self.synced = 0

            def query(self) -> bool:
                return self.synced > 0

            def synchronize(self) -> None:
                self.synced += 1

            def elapsed_time(self, other: _FakeEvent) -> float:
                return other.t_ms - self.t_ms

        telemetry = PackedStreamOverlapTelemetry()
        w0, w1 = _FakeEvent(0.0), _FakeEvent(10.0)
        c0, c1 = _FakeEvent(0.0), _FakeEvent(10.0)
        telemetry.record_io_wait("layer_0", start_event=w0, end_event=w1)
        telemetry.record_block_compute("layer_0", start_event=c0, end_event=c1)
        # Overlapping host waits with zero compute must merge rather than double-count.
        telemetry.record_io_wait("layer_1", start_s=0.0, end_s=0.010)
        telemetry.record_io_wait("layer_1", start_s=0.0, end_s=0.010)

        snap = telemetry.snapshot()
        self.assertEqual(w1.synced, 1)
        self.assertEqual(c1.synced, 1)
        self.assertEqual(snap["block_order"], ["layer_0", "layer_1"])
        self.assertAlmostEqual(snap["blocks"]["layer_0"]["exposed_io_wait_ms"], 0.0, places=5)
        self.assertAlmostEqual(snap["blocks"]["layer_1"]["exposed_io_wait_ms"], 10.0, places=5)

    def test_schedule_opt_bounded_without_schedule_and_interleaved_misses(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import PackedStreamHostCache

        cache = PackedStreamHostCache(2048, eviction_policy="schedule_opt")
        t = torch.zeros(1024, dtype=torch.uint8)
        for i in range(500):
            key = ("shard", f"w_{i}", (i,))
            self.assertIsNone(cache.get(key))
            cache.put(key, (t,))
        self.assertEqual(len(cache._positions), 0)

        k_a = ("s", "a", (0,))
        k_b = ("s", "b", (1,))
        k_c = ("s", "c", (2,))
        opt = PackedStreamHostCache(4096, eviction_policy="schedule_opt")
        opt.set_access_schedule([k_a, k_b, k_c, k_a])
        self.assertIsNone(opt.get(k_a))
        self.assertIsNone(opt.get(k_b))
        self.assertEqual(opt._cursor, 1)
        opt.put(k_a, (t,))
        opt.put(k_b, (t,))
        # Matching fills must be cursor-neutral.
        self.assertEqual(opt._cursor, 1)

    def test_cache_charges_retained_backing_storage_bytes(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import PackedStreamHostCache
        from mirai.core.models.compressed_weights.packed.packed_stream_io import allocate_aligned_uint8_tensor

        aligned_small = allocate_aligned_uint8_tensor(64, alignment=4096)
        self.assertGreaterEqual(aligned_small.untyped_storage().nbytes(), 4096)
        cache = PackedStreamHostCache(2048, eviction_policy="lru")
        self.assertFalse(cache.put(("s", "k", (0,)), (aligned_small,)))
        self.assertEqual(cache.snapshot()["cache_oversize_rejections"], 1)

    def test_copy_coalesced_into_merges_pointer_contiguous_storage_slices(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        from mirai.core.training.residency.tensor_residency import PinnedHostStagingPool

        class _FakeStream:
            def synchronize(self) -> None:
                pass

        class _FakeEvent:
            def record(self, _stream: object) -> None:
                pass

            def synchronize(self) -> None:
                pass

        pool = PinnedHostStagingPool.__new__(PinnedHostStagingPool)
        pool._batch_copy = None
        pool.batch_submissions = pool.batched_chunks = 0
        pool.write_combined = False
        pool._events = [None, None]
        pool._buffers = [torch.empty(4096, dtype=torch.uint8), torch.empty(4096, dtype=torch.uint8)]
        pool._next_slot = 0
        pool._worker = ThreadPoolExecutor(max_workers=1)
        try:
            slab = torch.arange(64, dtype=torch.int32).reshape(8, 8)
            row_bytes = 8 * 4
            # 4 pointer-contiguous rows from the same storage + 1 separate tensor.
            extra = torch.arange(100, 108, dtype=torch.int32)
            sources = [slab[0], slab[1], slab[2], slab[3], extra]
            offsets = [i * row_bytes for i in range(5)]
            target = torch.zeros(5 * row_bytes, dtype=torch.uint8)

            observed_segments: list[int] = []
            orig_stage = pool._stage_coalesced_chunk

            def spy_stage(slot_idx, segments, chunk_len):
                observed_segments.append(len(segments))
                return orig_stage(slot_idx, segments, chunk_len)

            pool._stage_coalesced_chunk = spy_stage
            with mock.patch("torch.cuda.Event", _FakeEvent):
                ops = pool.copy_coalesced_into(
                    sources, target, offsets, stream=_FakeStream(), total_bytes=5 * row_bytes,
                )
            self.assertEqual(ops, 1)
            # 4 contiguous slices collapse to 1 segment + 1 segment for `extra` = 2 segments total.
            self.assertEqual(observed_segments, [2])
            expected = torch.cat([slab[:4], extra.unsqueeze(0)], dim=0).view(-1).view(torch.uint8)
            torch.testing.assert_close(target, expected)
        finally:
            pool.close()

    def test_speculative_admit_run_respects_tail_protection_with_active_field(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import PackedStreamHostCache

        row_bytes = 8 * 4
        cache = PackedStreamHostCache(2 * row_bytes, eviction_policy="lru", share_runs=True)
        k_tail_0 = ("slice", "layer.0.w", (0,))
        k_tail_1 = ("slice", "layer.0.w", (1,))
        self.assertTrue(cache.put(k_tail_0, (torch.arange(8, dtype=torch.int32),)))
        self.assertTrue(cache.put(k_tail_1, (torch.arange(8, 16, dtype=torch.int32),)))
        cache.set_tail_protected_keys((k_tail_0, k_tail_1))

        # Keep an unrelated field active while speculatively admitting a 2-row slab.
        with cache.protect_active_fields(("layer.99.w",)):
            slab = torch.arange(16, dtype=torch.int32).reshape(2, 8)
            res = cache.admit_run(
                (("slice", "layer.1.w", (0,)), ("slice", "layer.1.w", (1,))),
                slab,
                speculative=True,
                generation=cache.generation,
                fallback=False,
            )
            self.assertIsNone(res)
            self.assertIn(k_tail_0, cache._entries)
            self.assertIn(k_tail_1, cache._entries)
            self.assertGreaterEqual(cache.snapshot()["cache_reservation_skips"], 1)

    def test_partial_gap_fallback_does_not_admit_unrequested_gap_rows(self) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import PackedStreamHostCache

        row_bytes = 8 * 4
        # Capacity holds 2 rows, so a 3-row gap-bridged slab cannot be admitted whole.
        cache = PackedStreamHostCache(2 * row_bytes, eviction_policy="lru", share_runs=True)
        slab = torch.arange(24, dtype=torch.int32).reshape(3, 8)
        loaded = cache.load_rows(
            {0: ("slice", "w", (0,)), 2: ("slice", "w", (2,))},
            row_bytes,
            lambda _owned: iter(((0, slab),)),
        )
        self.assertTrue(torch.equal(loaded[0], slab[0]))
        self.assertTrue(torch.equal(loaded[2], slab[2]))
        self.assertIn(("slice", "w", (0,)), cache._entries)
        self.assertIn(("slice", "w", (2,)), cache._entries)
        self.assertNotIn(("slice", "w", (1,)), cache._entries)

    def test_gds_slot_nonblocking_excludes_unfinished_event_and_quarantines_on_fence_failure(self) -> None:
        import threading
        from mirai.core.models.compressed_weights.packed.packed_stream_gds import (
            GdsUnavailableError,
            KvikioGdsReader,
            _GdsSlot,
        )

        class _Event:
            def __init__(self, *, done: bool = False, fail_record: bool = False, fail_sync: bool = False) -> None:
                self.done = done
                self.fail_record = fail_record
                self.fail_sync = fail_sync
                self.synced = 0

            def query(self) -> bool:
                return self.done

            def record(self, _stream) -> None:
                if self.fail_record:
                    raise RuntimeError("cudaEventRecord failed")

            def synchronize(self) -> None:
                self.synced += 1
                if self.fail_sync:
                    raise RuntimeError("cudaEventSynchronize failed")
                self.done = True

        class _Stream:
            def __init__(self, *, fail_sync: bool = False) -> None:
                self.fail_sync = fail_sync
                self.synced = 0

            def synchronize(self) -> None:
                self.synced += 1
                if self.fail_sync:
                    raise RuntimeError("cudaStreamSynchronize failed")

        reader = KvikioGdsReader.__new__(KvikioGdsReader)
        reader._closed = False
        reader._drain_failed = False
        reader._slot_device = None
        reader._slot_condition = threading.Condition()
        reader._arena_lock = threading.Lock()
        reader._arena = None
        reader._quarantined_arenas = []
        reader._compat_mode_active = False
        reader._lookahead = None
        reader._batch_backend = None
        reader._files = {}
        reader._file_sizes = {}
        reader._slots = [_GdsSlot(), _GdsSlot()]

        # 1) wait=False MUST exclude an idle slot whose released_event has not completed yet.
        unfinished = _Event(done=False)
        reader._slots[0].released_event = unfinished
        reader._slots[1].busy = True
        with reader._acquire_slot(0, wait=False) as acquired:
            self.assertIsNone(acquired)
        self.assertEqual(unfinished.synced, 0)

        # Once the consumer event completes, wait=False may acquire slot 0.
        unfinished.done = True
        with reader._acquire_slot(0, wait=False) as acquired:
            self.assertIsNotNone(acquired)
            assert acquired is not None
            self.assertEqual(acquired[0], 0)

        # 2) Fence record failure synchronizes consumer stream; if consumer sync also fails, slot is quarantined.
        failing_stream = _Stream(fail_sync=True)
        with mock.patch("torch.cuda.Event", return_value=_Event(fail_record=True)):
            with self.assertRaisesRegex(RuntimeError, "cudaEventRecord failed"):
                reader._record_consumer_release_fence(failing_stream, (reader._slots[0],))
        self.assertEqual(failing_stream.synced, 1)
        self.assertTrue(reader._slots[0].quarantined)
        self.assertTrue(reader._slots[0].busy)
        reader._slots[1].quarantined = True
        with self.assertRaises(GdsUnavailableError):
            with reader._acquire_slot(0, wait=True):
                pass

        # 3) close() quarantines arena instead of closing it when synchronization fails.
        from mirai.core.models.compressed_weights.packed.packed_stream_gds import _GDS_DMA_QUARANTINE

        class _FakeArena:
            def __init__(self) -> None:
                self.closed = False

            def close(self) -> None:
                self.closed = True

        arena = _FakeArena()
        reader._arena = arena
        reader._slots = [_GdsSlot(stream=_Stream(fail_sync=True), released_event=_Event(fail_sync=True))]
        with self.assertRaisesRegex(RuntimeError, "cudaEventSynchronize failed"):
            reader.close()
        self.assertFalse(arena.closed)
        self.assertIs(reader._arena, arena)
        self.assertTrue(reader._slots[0].quarantined)
        self.assertTrue(any(entry[1] is arena for entry in _GDS_DMA_QUARANTINE))

    def test_zero_copy_non_batch_borrow_device_enabled_for_single_field(self) -> None:
        import contextlib
        import tempfile
        from pathlib import Path
        from safetensors.torch import save_file
        from mirai.core.models.compressed_weights.packed.packed_stream import (
            PackedCudaTransfer,
            StreamingPackedTensorMapping,
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "single_field.safetensors"
            weight = torch.arange(32, dtype=torch.float32).reshape(4, 8)
            save_file({"w": weight}, path)
            with StreamingPackedTensorMapping(path, backend="staged") as mapping:
                called: list[tuple[str, int, int, bool]] = []
                ready_events: list[object] = []

                class _FakeStream:
                    def __init__(self) -> None:
                        self.device = torch.device("cpu")
                        self.waited: list[object] = []

                    def wait_event(self, event: object) -> None:
                        self.waited.append(event)

                class _FakeGds:
                    vram_lookahead_enabled = False

                    def close(self) -> None:
                        pass

                    @contextlib.contextmanager
                    def borrow_device(self, shard: str, *, offset: int, nbytes: int, device, wait: bool = True):
                        called.append((str(shard), int(offset), int(nbytes), bool(wait)))
                        raw = weight[[1, 2]].contiguous().view(torch.uint8).reshape(-1)
                        sentinel = object()
                        ready_events.append(sentinel)
                        yield PackedCudaTransfer(raw, sentinel)

                fake_stream = _FakeStream()
                mapping._gds = _FakeGds()
                mapping._gds_batch_depth = 0
                mapping._cuda_stream = lambda _target: fake_stream  # type: ignore[method-assign]
                with (
                    mock.patch("torch.cuda.current_stream", return_value=fake_stream),
                    contextlib.ExitStack() as leases,
                ):
                    out = mapping._try_borrow_gds_field("w", (1, 2), torch.device("cpu"), leases)
                self.assertIsNotNone(out)
                assert out is not None
                torch.testing.assert_close(out, weight[[1, 2]])
                self.assertEqual(len(called), 1)
                self.assertFalse(called[0][3])
                self.assertEqual(fake_stream.waited, ready_events)
                self.assertEqual(mapping._read_ops, 1)
                self.assertEqual(mapping._read_bytes, weight[[1, 2]].nbytes)

    def test_gds_close_quarantines_failed_lookahead_and_still_syncs_or_quarantines_main_slots(self) -> None:
        from contextlib import ExitStack
        import threading
        from mirai.core.models.compressed_weights.packed.packed_stream_gds import (
            _GDS_DMA_QUARANTINE,
            _GdsSlot,
            _LookaheadEntry,
            GdsVramLookaheadCache,
            KvikioGdsReader,
        )

        class _Event:
            def __init__(self, *, done: bool = False, fail_sync: bool = False) -> None:
                self.done = done
                self.fail_sync = fail_sync
                self.synced = 0

            def query(self) -> bool:
                return self.done

            def synchronize(self) -> None:
                self.synced += 1
                if self.fail_sync:
                    raise RuntimeError("main event sync failed")
                self.done = True

        class _Stream:
            def __init__(self, *, fail_sync: bool = False, msg: str = "stream sync failed") -> None:
                self.fail_sync = fail_sync
                self.msg = msg
                self.synced = 0

            def synchronize(self) -> None:
                self.synced += 1
                if self.fail_sync:
                    raise RuntimeError(self.msg)

        class _FakeArena:
            def __init__(self) -> None:
                self.synced = 0

            def synchronize(self) -> None:
                self.synced += 1

        # Build a real GdsVramLookaheadCache with a quarantined entry whose consumer sync fails.
        lookahead_arena = _FakeArena()
        lookahead_stream = _Stream()
        lookahead = GdsVramLookaheadCache(
            slots=1,
            arena=lookahead_arena,
            stream=lookahead_stream,
        )
        failing_consumer = _Stream(fail_sync=True, msg="lookahead consumer sync failed")
        q_entry = _LookaheadEntry(
            generation=1,
            resources=ExitStack(),
            cancelled=threading.Event(),
            arena_lease=None,
            state="quarantined",
            pending_consumer=failing_consumer,
        )
        lookahead._entries[("w", (0,))] = q_entry

        main_arena = _FakeArena()
        unfinished_event = _Event(done=False)
        main_stream = _Stream(fail_sync=False)
        reader = KvikioGdsReader.__new__(KvikioGdsReader)
        reader._closed = False
        reader._drain_failed = False
        reader._slot_device = None
        reader._slot_condition = threading.Condition()
        reader._arena_lock = threading.Lock()
        reader._arena = main_arena
        reader._lookahead_slots = 1
        reader._lookahead_lock = threading.Lock()
        reader._lookahead = lookahead
        reader._batch_backend = None
        reader._files = {}
        reader._file_sizes = {}
        reader._slots = [_GdsSlot(stream=main_stream, released_event=unfinished_event)]

        with self.assertRaisesRegex(RuntimeError, "lookahead consumer sync failed"):
            reader.close()

        # 1) Lookahead consumer sync was attempted, lookahead arena was NOT dropped and WAS quarantined.
        self.assertEqual(failing_consumer.synced, 1)
        self.assertIs(lookahead._arena, lookahead_arena)
        self.assertTrue(
            any(
                isinstance(item, tuple) and lookahead_arena in item
                for item in _GDS_DMA_QUARANTINE
            )
        )
        # 2) Main slot synchronization STILL ran despite lookahead.close() failing.
        self.assertEqual(unfinished_event.synced, 1)
        self.assertEqual(main_stream.synced, 1)
        # 3) Main slots & main arena were quarantined and NOT freed/cleared.
        self.assertEqual(len(reader._slots), 1)
        self.assertTrue(reader._slots[0].quarantined)
        self.assertIs(reader._arena, main_arena)


if __name__ == "__main__":
    unittest.main()
