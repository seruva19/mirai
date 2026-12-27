from __future__ import annotations

import ctypes
import errno
import os
import sys
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from safetensors.torch import save_file

from mirai.config.schema import ConfigError, MemoryConfig, TrainingConfig
from mirai.core.models.compressed_weights.packed import packed_stream, packed_stream_gds
from mirai.core.models.compressed_weights.packed.fixed_cuda_arena import ArenaGenerationMismatchError
from mirai.core.models.compressed_weights.packed.packed_residency import PackedStateResidencyPolicy
from mirai.core.models.compressed_weights.packed.packed_storage_alignment import (
    save_safetensors_with_storage_alignment,
)
from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
from mirai.core.models.compressed_weights.packed.packed_stream_gds import (
    CtypesCuFileBatchBackend,
    GdsBatchEvent,
    GdsBatchReadRequest,
    GdsBatchStatus,
    GdsUnavailableError,
    GdsVramLookaheadCache,
    KvikioGdsReader,
    _SpeculationCancelled,
)
from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedCudaTransfer


class MockCuFileBatchBackend:
    allow_mock_device = True

    def __init__(self, *, completions_per_poll: int = 1) -> None:
        self._compat_mode = False
        self.completions_per_poll = completions_per_poll
        self.open_calls = []
        self.fds = []
        self.submissions = []
        self.cancel_calls = 0
        self.close_calls = 0
        self.status_override = None
        self.ret_override = None
        self.poll_error = None
        self.cancel_error = None
        self._pending = []
        self._io_lock = threading.Lock()

    @property
    def compat_mode(self) -> bool:
        return self._compat_mode

    def open(self, max_batch_depth: int, allow_compat: bool) -> None:
        self.open_calls.append((max_batch_depth, allow_compat))

    def register_fd(self, fd: int) -> int:
        self.fds.append(fd)
        return len(self.fds) - 1

    def submit(self, ops) -> int:
        ops = list(ops)
        self.submissions.append(ops)
        assert not self._pending
        self._pending = list(enumerate(ops))
        return len(ops)

    def get_status(self, min_nr: int, max_nr: int, timeout_ms: int):
        if self.poll_error is not None:
            raise self.poll_error
        count = min(max_nr, self.completions_per_poll, len(self._pending))
        events = []
        for index, op in self._pending[:count]:
            status = self.status_override if self.status_override is not None else GdsBatchStatus.COMPLETE
            ret = op.size if self.ret_override is None else self.ret_override
            if status == GdsBatchStatus.COMPLETE:
                with self._io_lock:
                    os.lseek(self.fds[op.file_slot], op.file_offset, os.SEEK_SET)
                    data = os.read(self.fds[op.file_slot], op.size)
                if len(data) != op.size:
                    raise EOFError("mock backend could not read the requested shard bytes")
                ctypes.memmove(op.devptr_base + op.devptr_offset, data, op.size)
            events.append(GdsBatchEvent(index, int(status), ret))
        self._pending = self._pending[count:]
        return events

    def cancel(self) -> None:
        self.cancel_calls += 1
        if self.cancel_error is not None:
            raise self.cancel_error
        self._pending.clear()

    def close(self) -> None:
        self.close_calls += 1
        self._pending.clear()


def _source_tensor(experts: int = 5, slice_bytes: int = 4100) -> torch.Tensor:
    values = torch.arange(experts * slice_bytes, dtype=torch.int32) % 251
    return values.to(torch.uint8).reshape(experts, slice_bytes)


def _write_aligned_shard(tmp_path, tensor: torch.Tensor):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "experts.safetensors"
    save_safetensors_with_storage_alignment(
        save_file,
        {"experts": tensor},
        path,
        metadata={},
        alignment_bytes=4096,
    )
    return path


def _mapping(
    tmp_path,
    *,
    tensor=None,
    batch_depth: int = 2,
    lookahead_slots: int = 0,
    backend=None,
):
    tensor = _source_tensor() if tensor is None else tensor
    shard = _write_aligned_shard(tmp_path, tensor)
    backend = MockCuFileBatchBackend() if backend is None else backend
    mapping = StreamingPackedTensorMapping(
        shard,
        backend="gds",
        gds_batch_depth=batch_depth,
        gds_vram_lookahead_slots=lookahead_slots,
        gds_batch_backend=backend,
    )
    return mapping, backend, tensor


@pytest.mark.parametrize("include", [False, True])
def test_gds_trace_accounts_aligned_waves_and_lookahead_hits(tmp_path, include):
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        capture_packed_traffic, packed_phase, summarize_packed_traffic,
    )

    reader, backend, source = _mapping(tmp_path, batch_depth=2, lookahead_slots=2)
    with reader:
        before = reader.snapshot()
        with capture_packed_traffic(max_rows=8, include_prefetch=include) as records:
            with packed_phase("forward", 1, 0), reader.borrow_packed_fields(
                ["experts"], [4, 0, 2, 4], device="cpu",
            ) as fields:
                assert torch.equal(fields[0], source[[4, 0, 2, 4]])
            with packed_phase("replay", 2, 1):
                assert reader.warm_expert_cache({"experts": [3, 1]})
            reader._warm_future.result(timeout=5)
            with packed_phase("backward", 1, 1), reader.borrow_packed_fields(
                ["experts"], [1, 3], device="cpu",
            ) as fields:
                assert torch.equal(fields[0], source[[1, 3]])
        after = reader.snapshot()
        totals = summarize_packed_traffic(records)
        assert all(r.gds and not r.host_warm and r.h2d_bytes == 0 for r in records)
        assert len(records[0].reads) == 3 and not records[-1].reads
        assert totals["backward"].storage_bytes == 0
        assert after["gds_vram_lookahead_hits"] == 1
        assert ("replay" in totals) == include
        ops = [op for wave in backend.submissions for op in wave]
        reads = [read for record in records for read in record.reads]
        assert [(r.offset, r.storage_bytes) for r in reads] == [(o.file_offset, o.size) for o in ops[:len(reads)]]
        if include:
            assert totals["replay"].prefetches == 1 and totals["replay"].prefetched_storage_bytes > 0
            assert sum(r.storage_bytes for r in reads) == after["storage_read_bytes"] - before["storage_read_bytes"]
            assert sum(r.payload_bytes for r in reads) == after["gds_requested_bytes"]
            assert sum(r.storage_bytes - r.payload_bytes for r in reads) == after["gds_overread_bytes"] > 0


@pytest.mark.parametrize("reverse", [False, True])
def test_gds_cancelled_trace_keeps_only_acknowledged_reads(tmp_path, monkeypatch, reverse):
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic, summarize_packed_traffic

    reader, backend, source = _mapping(tmp_path, batch_depth=2, lookahead_slots=1)
    with reader:
        reader.get_slices_to_device("experts", [0], device="cpu")
        before = reader.snapshot()["gds_read_bytes"]
        poll = backend.get_status

        def cancel_after_one(*args):
            if reverse:
                backend._pending.reverse()
            events = poll(*args)
            reader._gds.invalidate_lookahead()
            return events

        with monkeypatch.context() as patch:
            patch.setattr(backend, "get_status", cancel_after_one)
            with capture_packed_traffic(max_rows=2, include_prefetch=True) as records:
                assert reader.warm_expert_cache({"experts": [1, 3]})
                reader._warm_future.result(timeout=5)
        record, = records
        read, = record.reads
        op = backend.submissions[-1][int(reverse)]
        assert record.cancelled and record.prefetch and record.ready is None
        assert (read.offset, read.storage_bytes, read.payload_bytes) == (op.file_offset, op.size, source.shape[1])
        assert summarize_packed_traffic(records)["other"].storage_bytes == reader.snapshot()["gds_read_bytes"] - before
        assert backend.cancel_calls == 1 and not backend._pending
        assert reader.snapshot()["gds_vram_lookahead_active_slots"] == 0
        assert torch.equal(reader.get_slices_to_device("experts", [1, 3], device="cpu"), source[[1, 3]])


@pytest.mark.parametrize("returned", [100, 4200])
def test_gds_trace_short_completion_excludes_alignment_prefix(tmp_path, returned):
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic, summarize_packed_traffic

    reader, backend, _ = _mapping(tmp_path)
    with reader:
        backend.ret_override = returned
        with pytest.raises(EOFError), capture_packed_traffic(max_rows=1) as records:
            with reader.borrow_packed_fields(["experts"], [1], device="cpu"):
                pass
        record, = records
        read, = record.reads
        assert read.storage_bytes == reader.snapshot()["gds_read_bytes"] == returned
        prefix = reader._region("experts").offset + 4100 - read.offset
        assert read.payload_bytes == max(0, returned - prefix)
        assert not record.cancelled
        with pytest.raises(ValueError, match="incomplete"):
            summarize_packed_traffic(records)


def test_gds_trace_overflow_releases_completed_slots(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic

    reader, backend, source = _mapping(tmp_path, batch_depth=2, lookahead_slots=1)
    with reader:
        with pytest.raises(OverflowError, match="max_reads"), capture_packed_traffic(max_rows=2, max_reads=1):
            with reader.borrow_packed_fields(["experts"], [0, 2], device="cpu"):
                pass
        with pytest.raises(OverflowError, match="max_reads"), capture_packed_traffic(
            max_rows=2, max_reads=1, include_prefetch=True,
        ):
            assert reader.warm_expert_cache({"experts": [0, 2]})
            reader._warm_future.result(timeout=5)
        assert not backend._pending
        assert all(not slot.busy for slot in reader._gds._slots)
        with reader.borrow_packed_fields(["experts"], [0, 2], device="cpu") as fields:
            assert torch.equal(fields[0], source[[0, 2]])


def test_batched_gds_reads_split_waves_and_match_exact_payloads(tmp_path) -> None:
    mapping, backend, source = _mapping(tmp_path, batch_depth=2)
    try:
        actual = mapping.get_slices_to_device("experts", [4, 0, 2, 4], device="cpu")
        expected = torch.stack([source[4], source[0], source[2], source[4]])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(backend.submissions) == 2
        assert [len(wave) for wave in backend.submissions] == [2, 1]
        snapshot = mapping.snapshot()
        assert snapshot["gds_batch_submits"] == 2
        assert snapshot["gds_batch_ops"] == 3
        assert snapshot["gds_batch_partial_polls"] > 0
        assert snapshot["gds_overread_bytes"] > 0
        assert snapshot["gds_trimmed_ops"] == 3
        assert snapshot["gds_compatibility_mode"] == 0
    finally:
        mapping.close()
    assert backend.close_calls == 1
    assert all(not slot.busy for slot in getattr(mapping._gds, "_slots", ()))


def test_batched_gds_matches_single_reads_and_copies_into_destinations(tmp_path) -> None:
    mapping, backend, _source = _mapping(tmp_path, batch_depth=2)
    try:
        reader = mapping._gds
        region = mapping._region("experts")
        requests = [
            GdsBatchReadRequest(region.shard, region.offset + 3, 5000),
            GdsBatchReadRequest(region.shard, region.offset + 4100 * 2 + 17, 4100),
            GdsBatchReadRequest(region.shard, region.offset + 4100 * 4 + 29, 2500),
        ]
        singles = [
            reader.read_batch_device([request], device="cpu")[0].tensor.clone()
            for request in requests
        ]
        batched = reader.read_batch_device(requests, device="cpu")
        assert len(batched) == len(singles)
        for actual, expected in zip(batched, singles, strict=True):
            torch.testing.assert_close(actual.tensor, expected, rtol=0, atol=0)

        destinations = [torch.empty(request.nbytes, dtype=torch.uint8) for request in requests]
        destination_requests = [
            GdsBatchReadRequest(request.shard, request.offset, request.nbytes, destination)
            for request, destination in zip(requests, destinations, strict=True)
        ]
        copied = reader.read_batch_device(destination_requests, device="cpu")
        for transfer, destination, expected in zip(copied, destinations, singles, strict=True):
            assert transfer.tensor is destination
            torch.testing.assert_close(destination, expected, rtol=0, atol=0)
        assert mapping.snapshot()["gds_batch_errors"] == 0
    finally:
        mapping.close()


@pytest.mark.parametrize(
    ("status", "ret_override", "error"),
    [
        (GdsBatchStatus.FAILED, None, GdsUnavailableError),
        (GdsBatchStatus.TIMEOUT, None, GdsUnavailableError),
        (GdsBatchStatus.INVALID, None, GdsUnavailableError),
        (GdsBatchStatus.COMPLETE, 4095, EOFError),
    ],
)
def test_batched_gds_failures_cancel_and_release_slots(tmp_path, status, ret_override, error) -> None:
    backend = MockCuFileBatchBackend()
    mapping, backend, _source = _mapping(tmp_path, batch_depth=2, backend=backend)
    try:
        backend.status_override = status
        backend.ret_override = ret_override
        reader = mapping._gds
        region = mapping._region("experts")
        request = GdsBatchReadRequest(region.shard, region.offset, 4096)
        with pytest.raises(error):
            reader.read_batch_device([request], device="cpu")
        assert backend.cancel_calls == 1
        assert all(not slot.busy for slot in reader._slots)
        snapshot = mapping.snapshot()
        assert snapshot["gds_batch_cancels"] == 1
        assert snapshot["gds_batch_errors"] == 1
    finally:
        mapping.close()


def test_ctypes_batch_backend_fails_closed_without_or_with_invalid_library(monkeypatch) -> None:
    monkeypatch.delenv("MIRAI_PACKED_GDS_BATCH_LIBRARY", raising=False)
    with pytest.raises(GdsUnavailableError, match="MIRAI_PACKED_GDS_BATCH_LIBRARY"):
        CtypesCuFileBatchBackend()

    monkeypatch.setenv("MIRAI_PACKED_GDS_BATCH_LIBRARY", "missing-mirai-gds-batch.so")
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(GdsUnavailableError, match="batched GDS shim|Linux"):
        CtypesCuFileBatchBackend()


def test_failed_batch_drain_quarantines_live_dma(tmp_path, monkeypatch) -> None:
    quarantine = []
    monkeypatch.setattr(packed_stream_gds, "_GDS_DMA_QUARANTINE", quarantine)
    backend = MockCuFileBatchBackend()
    mapping, _, source = _mapping(tmp_path, batch_depth=2, backend=backend)
    reader = mapping._gds
    backend.poll_error = OSError("poll failed")
    backend.cancel_error = TimeoutError("drain timed out")
    region = mapping._region("experts")
    request = GdsBatchReadRequest(region.shard, region.offset, 4096)
    try:
        with pytest.raises(GdsUnavailableError, match="could not be drained") as exc:
            reader.read_batch_device([request], device="cpu")
        assert exc.value.__cause__ is backend.cancel_error
        assert reader._drain_failed
        assert len(backend._pending) == 1
        with pytest.raises(GdsUnavailableError, match="could not be drained"):
            reader.read_batch_device([request], device="cpu")
        assert len(backend.submissions) == 1
    finally:
        mapping.close()
        try:
            assert backend.close_calls == 0
            assert quarantine[0][0] is backend
            assert quarantine[0][2] is reader._slots
            buffer, = reader._quarantined_buffers
            op = backend._pending[0][1]
            assert buffer.data_ptr() == op.devptr_base
            backend.poll_error = None
            assert backend.get_status(1, 1, 100)[0].status == GdsBatchStatus.COMPLETE
            payload_offset = region.offset - op.file_offset
            assert torch.equal(buffer[payload_offset:payload_offset + 4096], source.flatten()[:4096])
        finally:
            for fd in backend.fds:
                os.close(fd)


def _mock_ctypes_functions(monkeypatch):
    functions = {
        name: mock.Mock(return_value=0)
        for name in ("open", "register_fd", "max_op_bytes", "submit", "get_status", "cancel", "close")
    }

    def open_handle(depth, allow_compat, handle, mode):
        handle._obj.value = 123
        return 0

    functions["open"].side_effect = open_handle
    library = SimpleNamespace(**{f"mirai_gds_batch_{name}": fn for name, fn in functions.items()})
    monkeypatch.setattr(ctypes, "CDLL", mock.Mock(return_value=library))
    monkeypatch.setenv("MIRAI_PACKED_GDS_BATCH_LIBRARY", "batch.so")
    monkeypatch.setattr(sys, "platform", "linux")
    return functions


def test_ctypes_batch_backend_rejects_double_open_and_serializes_close(monkeypatch) -> None:
    functions = _mock_ctypes_functions(monkeypatch)
    backend = CtypesCuFileBatchBackend()
    backend.open(2, False)
    with pytest.raises(RuntimeError, match="already open"):
        backend.open(2, False)
    functions["open"].assert_called_once()

    polling = threading.Event()
    release_poll = threading.Event()
    closing = threading.Event()
    closed = threading.Event()

    def poll(handle, *_):
        polling.set()
        assert release_poll.wait(5)
        assert handle.value == 123
        return 0

    def close():
        closing.set()
        backend.close()
        closed.set()

    functions["get_status"].side_effect = poll
    poller = threading.Thread(target=backend.get_status, args=(0, 1, 100))
    closer = threading.Thread(target=close)
    poller.start()
    try:
        assert polling.wait(5)
        closer.start()
        assert closing.wait(5)
        assert not closed.wait(0.1)
        functions["close"].assert_not_called()
    finally:
        release_poll.set()
        poller.join(5)
        if closer.ident is not None:
            closer.join(5)
    assert closed.is_set()
    backend.close()
    functions["close"].assert_called_once()
    assert not backend._handle


@pytest.mark.parametrize(("code", "reason"), [
    (errno.ENOENT, "libcufile could not be loaded"),
    (errno.ENOSYS, "missing a required"),
    (errno.EOPNOTSUPP, "policy is unsupported"),
    (errno.ENOMEM, "allocate the batch handle"),
    (errno.EIO, "batch setup failed"),
])
def test_ctypes_batch_backend_preserves_open_failure(monkeypatch, code, reason) -> None:
    functions = _mock_ctypes_functions(monkeypatch)
    functions["open"].side_effect = None
    functions["open"].return_value = -code
    backend = CtypesCuFileBatchBackend()
    with pytest.raises(GdsUnavailableError, match=reason) as exc:
        backend.open(2, False)
    assert exc.value.__cause__.errno == code


def _fake_kvikio(*, compat: bool, forced=False, default_mode="AUTO", fallback_allowed=False):
    driver = mock.Mock()
    driver.libcufile_version.return_value = (25, 10, 0)
    def get(name):
        values = {
            "is_gds_available": not compat,
            "allow_compat_mode": fallback_allowed,
            "force_compat_mode": forced,
        }
        value = values[name]
        if isinstance(value, Exception):
            raise value
        return value

    driver.get.side_effect = get
    defaults = mock.Mock()
    defaults.get.return_value = SimpleNamespace(name=default_mode)
    defaults.is_compat_mode_preferred.return_value = False
    context = mock.MagicMock()
    defaults.set.return_value = context
    handle = mock.Mock()
    handle.is_direct_io_supported.return_value = True
    kvikio = SimpleNamespace(
        cufile_driver=driver,
        defaults=defaults,
        CuFile=mock.Mock(return_value=handle),
    )
    return kvikio, driver, defaults, handle


@pytest.mark.parametrize("batch_depth", [0, 2])
def test_gds_compat_mode_fails_closed_unless_explicitly_allowed(tmp_path, batch_depth) -> None:
    shard = _write_aligned_shard(tmp_path, _source_tensor(experts=1, slice_bytes=4096))
    kvikio, _driver, _defaults, handle = _fake_kvikio(compat=True, fallback_allowed=True)
    backend = MockCuFileBatchBackend() if batch_depth else None
    if backend is not None:
        backend.allow_mock_device = False
        backend._compat_mode = True
    with mock.patch.dict(sys.modules, {
        "kvikio": kvikio,
        "kvikio.cufile_driver": kvikio.cufile_driver,
        "kvikio.defaults": kvikio.defaults,
    }):
        with pytest.raises(GdsUnavailableError, match="packed_stream_gds_allow_compat"):
            KvikioGdsReader(
                {"experts": shard}, slots=1, slot_bytes=8192, allow_compat=False,
                batch_depth=batch_depth, batch_backend=backend,
            )
        reader = KvikioGdsReader(
            {"experts": shard}, slots=1, slot_bytes=8192, allow_compat=True,
            batch_depth=batch_depth, batch_backend=backend,
        )
        try:
            assert reader.snapshot()["gds_compatibility_mode"] == 1
        finally:
            reader.close()
    assert handle.close.call_count >= 1


@pytest.mark.parametrize("allow_compat", [False, True])
@pytest.mark.parametrize("batch_depth", [0, 2])
def test_gds_native_mode_reports_compatibility_zero(tmp_path, monkeypatch, allow_compat, batch_depth) -> None:
    shard = _write_aligned_shard(tmp_path, _source_tensor(experts=1, slice_bytes=4096))
    kvikio, _driver, _defaults, handle = _fake_kvikio(compat=False, fallback_allowed=allow_compat)
    with mock.patch.dict(sys.modules, {
        "kvikio": kvikio,
        "kvikio.cufile_driver": kvikio.cufile_driver,
        "kvikio.defaults": kvikio.defaults,
    }):
        backend = MockCuFileBatchBackend() if batch_depth else None
        if backend is not None:
            backend.allow_mock_device = False
            monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
        reader = KvikioGdsReader(
            {"experts": shard}, slots=1, slot_bytes=8192, allow_compat=allow_compat,
            batch_depth=batch_depth, batch_backend=backend,
        )
        try:
            snapshot = reader.snapshot()
            assert snapshot["gds_compatibility_mode"] == 0
            assert snapshot["gds_direct_shards"] == 1
        finally:
            reader.close()
    handle.close.assert_called()


@pytest.mark.parametrize("batch_depth", [0, 2])
@pytest.mark.parametrize(("forced", "mode"), [
    (True, "AUTO"), (False, "ON"), (None, "AUTO"), (False, None),
    (RuntimeError("query failed"), "AUTO"), (KeyError("query missing"), "AUTO"),
])
def test_gds_strict_mode_requires_affirmative_native_status(tmp_path, monkeypatch, batch_depth, forced, mode) -> None:
    shard = _write_aligned_shard(tmp_path, _source_tensor(experts=1, slice_bytes=4096))
    kvikio, driver, defaults, _ = _fake_kvikio(compat=False, forced=forced, default_mode=mode)
    backend = MockCuFileBatchBackend() if batch_depth else None
    if backend is not None:
        backend.allow_mock_device = False
    monkeypatch.setattr(packed_stream_gds, "_cufile_force_compat_query", mock.Mock(side_effect=AttributeError))
    with mock.patch.dict(sys.modules, {"kvikio": kvikio, "kvikio.cufile_driver": driver, "kvikio.defaults": defaults}):
        with pytest.raises(GdsUnavailableError, match="packed_stream_gds_allow_compat"):
            KvikioGdsReader(
                {"experts": shard}, slots=1, slot_bytes=8192, batch_depth=batch_depth, batch_backend=backend,
            )
    kvikio.CuFile.assert_not_called()


def test_gds_vram_lookahead_warm_hit_and_clean_close(tmp_path) -> None:
    mapping, _backend, source = _mapping(tmp_path, batch_depth=2, lookahead_slots=2)
    try:
        first = mapping.get_slices_to_device("experts", [0], device="cpu")
        torch.testing.assert_close(first, source[:1], rtol=0, atol=0)
        assert mapping.warm_expert_cache({"experts": [3, 1]}) is True
        assert mapping._warm_future is not None
        mapping._warm_future.result(timeout=5)
        cache = mapping._gds.lookahead_cache(torch.device("cpu"), None)
        assert cache.snapshot()["gds_vram_lookahead_active_slots"] == 1

        actual = mapping.get_slices_to_device("experts", [1, 3], device="cpu")
        torch.testing.assert_close(actual, source[[1, 3]], rtol=0, atol=0)
        snapshot = mapping.snapshot()
        assert snapshot["gds_vram_lookahead_hits"] == 1
        assert snapshot["gds_vram_lookahead_misses"] >= 1
        assert snapshot["gds_vram_lookahead_cancels"] == 0
        mapping.close()
        assert cache.snapshot()["gds_vram_lookahead_active_slots"] == 0
    finally:
        mapping.close()


@pytest.mark.parametrize("requested,missing,hits", [
    ([2], (), 1),
    ([4, 0, 4], (), 1),
    ([1, 0, 4, 2, 1], ((1, 1),), 1),
    ([4, 3, 0, 1, 3], ((1, 1),), 2),
    ([0, 2, 3, 4], (), 2),
])
def test_gds_reuses_intersecting_rows_without_aliasing(tmp_path, requested, missing, hits):
    mapping, _, source = _mapping(tmp_path, lookahead_slots=2)
    with mapping:
        mapping.get_slices_to_device("experts", [0], device="cpu")
        for rows in ([4, 0, 2], [2, 3]):
            assert mapping.warm_expert_cache({"experts": rows})
            mapping._warm_future.result(timeout=5)
        with mock.patch.object(mapping, "_read_gds_run_batch", wraps=mapping._read_gds_run_batch) as read:
            actual = mapping.get_slices_to_device("experts", requested, device="cpu")
            torch.testing.assert_close(actual, source[requested], rtol=0, atol=0)
            if missing:
                read.assert_called_once_with("experts", missing, torch.device("cpu"))
            else:
                read.assert_not_called()
        assert mapping.snapshot()["gds_vram_lookahead_hits"] == hits
        actual.zero_()
        retry = mapping.get_slices_to_device("experts", requested, device="cpu", dtype=torch.float32)
        torch.testing.assert_close(retry, source[requested].float(), rtol=0, atol=0)


@pytest.mark.parametrize("outcome", ["join", "failure", "timeout"])
@pytest.mark.parametrize("partial", [False, True])
def test_gds_demand_joins_matching_pending_transfer_or_retries(tmp_path, monkeypatch, outcome, partial):
    mapping, backend, source = _mapping(tmp_path, batch_depth=2, lookahead_slots=1)
    with mapping:
        mapping.get_slices_to_device("experts", [0], device="cpu")
        cache = mapping._gds.lookahead_cache(torch.device("cpu"), None)
        before = len(backend.submissions)
        started, resume = threading.Event(), threading.Event()
        original = mapping._load_gds_lookahead
        wait = cache._drained.wait

        def delayed(*args, **kwargs):
            started.set()
            assert resume.wait(3)
            if outcome == "failure":
                raise OSError("speculative transfer failed")
            return original(*args, **kwargs)

        def release_producer(timeout=None):
            if outcome != "timeout":
                resume.set()
            return wait(timeout)

        if outcome != "timeout":
            monkeypatch.setattr(packed_stream_gds, "_DEMAND_JOIN_SECONDS", 2.0, raising=False)
        monkeypatch.setattr(cache._drained, "wait", release_producer)
        monkeypatch.setattr(mapping, "_load_gds_lookahead", delayed)
        assert mapping.warm_expert_cache({"experts": [3, 1]})
        try:
            assert started.wait(3)
            requested = [3, 2, 3] if partial else [3, 1, 3]
            actual = mapping.get_slices_to_device("experts", requested, device="cpu")
            torch.testing.assert_close(actual, source[requested], rtol=0, atol=0)
        finally:
            resume.set()
        mapping._warm_future.result(timeout=5)
        stats = mapping.snapshot()
        assert len(backend.submissions) == before + 1 + int(partial and outcome == "join")
        assert stats["gds_vram_lookahead_hits"] == int(outcome == "join")
        assert stats["gds_vram_lookahead_joins"] == int(outcome == "join")
        assert stats["gds_vram_lookahead_timeouts"] == int(outcome == "timeout")
        assert stats["speculative_warm_failed"] == int(outcome == "failure")
        assert stats["gds_vram_lookahead_cancels"] == int(outcome == "timeout")


def test_gds_invalidation_cancels_running_lookahead(tmp_path, monkeypatch):
    import threading

    mapping, _backend, source = _mapping(tmp_path, batch_depth=2, lookahead_slots=1)
    with mapping:
        mapping.get_slices_to_device("experts", [0], device="cpu")
        started, resume = threading.Event(), threading.Event()
        original = mapping._load_gds_lookahead
        visited = []

        def delayed(*args, **kwargs):
            visited.append(args[0])
            started.set()
            assert resume.wait(5)
            return original(*args, **kwargs)

        monkeypatch.setattr(mapping, "_load_gds_lookahead", delayed)
        assert mapping.warm_expert_cache({"experts": [1]})
        try:
            assert started.wait(3)
            mapping.invalidate_cache()
        finally:
            resume.set()
        mapping._warm_future.result(timeout=5)
        assert visited == ["experts"]
        stats = mapping.snapshot()
        assert stats["gds_vram_lookahead_active_slots"] == stats["speculative_warm_failed"] == 0
        assert stats["gds_vram_lookahead_cancels"] == 1
        assert mapping.warm_expert_cache({"experts": [1]})
        mapping._warm_future.result(timeout=5)
        torch.testing.assert_close(mapping.get_slices_to_device("experts", [1], device="cpu"), source[[1]])
        assert mapping.snapshot()["gds_vram_lookahead_hits"] == 1


@pytest.mark.parametrize("pinned", [False, True])
def test_gds_invalidation_revokes_lookahead_without_waiting_for_consumer(tmp_path, pinned):
    mapping, _backend, source = _mapping(tmp_path, batch_depth=2, lookahead_slots=1)
    with mapping:
        mapping.get_slices_to_device("experts", [0], device="cpu")
        assert mapping.warm_expert_cache({"experts": [1]})
        mapping._warm_future.result(timeout=5)
        cache = mapping._gds.lookahead_cache(torch.device("cpu"), None)
        lease = cache.acquire_demand(("experts", (1,))) if pinned else None
        try:
            mapping.invalidate_cache()
            if pinned:
                assert lease is not None
                assert cache.snapshot()["gds_vram_lookahead_active_slots"] == 1
        finally:
            if lease is not None:
                cache.release_slot(lease[2])
        assert cache.snapshot()["gds_vram_lookahead_active_slots"] == 0
        actual = mapping.get_slices_to_device("experts", [1], device="cpu")
        torch.testing.assert_close(actual, source[[1]], rtol=0, atol=0)
        assert cache.snapshot()["gds_vram_lookahead_hits"] == int(pinned)


def test_gds_vram_lookahead_async_ids_and_inert_disabled_mode(tmp_path) -> None:
    mapping, _backend, source = _mapping(tmp_path / "enabled", batch_depth=2, lookahead_slots=1)
    try:
        mapping.get_slices_to_device("experts", [0], device="cpu")
        assert mapping.warm_expert_cache_async_ids({"experts": torch.tensor([2, 1])}) is True
        mapping._warm_future.result(timeout=5)
        actual = mapping.get_slices_to_device("experts", [1, 2], device="cpu")
        torch.testing.assert_close(actual, source[[1, 2]], rtol=0, atol=0)
        assert mapping.snapshot()["gds_vram_lookahead_hits"] == 1
    finally:
        mapping.close()

    disabled, _backend, _source = _mapping(tmp_path / "disabled", batch_depth=2, lookahead_slots=0)
    try:
        disabled.get_slices_to_device("experts", [0], device="cpu")
        assert disabled.warm_expert_cache({"experts": [1]}) is False
        assert disabled.warm_expert_cache_async_ids({"experts": torch.tensor([1])}) is False
        assert disabled.snapshot()["gds_vram_lookahead_active_slots"] == 0
    finally:
        disabled.close()


def test_lookahead_cache_generation_lru_busy_and_close_contracts() -> None:
    cache = GdsVramLookaheadCache(1)
    assert cache.submit_lookahead("first", lambda: PackedCudaTransfer(torch.tensor([1], dtype=torch.uint8), None)) is True
    hit = cache.acquire_demand("first")
    assert hit is not None
    _tensor, _ready, lease = hit
    cache.release_slot(lease)
    with pytest.raises(ArenaGenerationMismatchError):
        cache.release_slot(lease)

    assert cache.submit_lookahead("second", lambda: PackedCudaTransfer(torch.tensor([2], dtype=torch.uint8), None)) is True
    snapshot = cache.snapshot()
    assert snapshot["gds_vram_lookahead_evictions"] == 1
    assert cache.acquire_demand("first") is None
    second = cache.acquire_demand("second")
    assert second is not None
    cache.release_slot(second[2])

    with cache.prioritize_demand():
        assert cache.submit_lookahead("busy", lambda: PackedCudaTransfer(torch.tensor([3], dtype=torch.uint8), None)) is False
    assert cache.snapshot()["gds_vram_lookahead_dropped_busy"] >= 1
    cache.close()
    assert cache.snapshot()["gds_vram_lookahead_active_slots"] == 0


@pytest.mark.parametrize("action", ["unrelated", "invalidate_pending", "invalidate_ready"])
def test_gds_join_protects_only_live_generation(monkeypatch, action):
    from concurrent.futures import ThreadPoolExecutor

    cache = GdsVramLookaheadCache(1)
    started, waiting, resume = threading.Event(), threading.Event(), threading.Event()
    wait = cache._drained.wait
    monkeypatch.setattr(packed_stream_gds, "_DEMAND_JOIN_SECONDS", 3.0)

    def observe(timeout=None):
        waiting.set()
        return wait(timeout)

    def producer():
        started.set()
        assert resume.wait(5)
        return PackedCudaTransfer("old", None)

    monkeypatch.setattr(cache._drained, "wait", observe)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            offered = pool.submit(cache.submit_lookahead, "w", producer)
            assert started.wait(2)
            demand = pool.submit(cache.acquire_demand, "w")
            assert waiting.wait(2)
            if action == "invalidate_pending":
                cache.invalidate()
                assert demand.result(timeout=2) is None
                resume.set()
                assert not offered.result(timeout=2)
            else:
                with cache.prioritize_demand():
                    assert cache.snapshot()["gds_vram_lookahead_cancels"] == 0
                # Interleave eviction with publication before the waiter can reacquire the lock.
                notify = cache._drained.notify_all

                def interleave():
                    monkeypatch.setattr(cache._drained, "notify_all", notify)
                    notify()
                    assert not cache.submit_lookahead("other", lambda: PackedCudaTransfer("other", None))
                    if action == "invalidate_ready":
                        cache.invalidate()
                        assert cache.submit_lookahead("w", lambda: PackedCudaTransfer("replacement", None))

                monkeypatch.setattr(cache._drained, "notify_all", interleave)
                resume.set()
                assert offered.result(timeout=2)
                hit = demand.result(timeout=2)
                if action == "invalidate_ready":
                    assert hit is None
                    hit = cache.acquire_demand("w")
                    assert hit[0] == "replacement"
                else:
                    assert hit[0] == "old"
                cache.release_slot(hit[2])
        finally:
            resume.set()
    cache.close()
    assert cache.snapshot()["gds_vram_lookahead_active_slots"] == 0


def test_lookahead_demand_priority_cancels_pending_without_blocking() -> None:
    cache = GdsVramLookaheadCache(1)
    started = threading.Event()
    errors = []

    def load_into(_storage, cancelled):
        started.set()
        if not cancelled.wait(timeout=3):
            raise AssertionError("demand priority did not cancel the speculative read")
        raise _SpeculationCancelled("cancelled")

    def submit_pending():
        try:
            cache.submit_lookahead("pending", load_into=load_into)
        except _SpeculationCancelled:
            pass
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=submit_pending, daemon=True)
    thread.start()
    assert started.wait(timeout=3)
    with cache.prioritize_demand():
        assert cache.snapshot()["gds_vram_lookahead_cancels"] == 1
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert cache.snapshot()["gds_vram_lookahead_active_slots"] == 0
    cache.close()
    assert not errors


def test_residency_policy_validates_gds_options() -> None:
    with pytest.raises(ValueError, match="backend 'gds'"):
        PackedStateResidencyPolicy("off", stream_backend="staged", gds_batch_depth=2)
    policy = PackedStateResidencyPolicy(
        "off",
        stream_backend="gds",
        gds_batch_depth=2,
        gds_vram_lookahead_slots=1,
        gds_allow_compat=True,
    )
    assert policy.gds_batch_depth == 2
    assert policy.gds_vram_lookahead_slots == 1
    assert policy.gds_allow_compat is True


def test_gds_memory_config_defaults_valid_bounds_and_strict_types() -> None:
    defaults = TrainingConfig.from_dict({})
    assert defaults.memory.packed_stream_gds_batch_depth == 0
    assert defaults.memory.packed_stream_gds_vram_lookahead_slots == 0
    assert defaults.memory.packed_stream_gds_allow_compat is False

    cfg = TrainingConfig.from_dict({"memory": {
        "packed_stream_backend": "gds",
        "packed_stream_gds_batch_depth": 128,
        "packed_stream_gds_vram_lookahead_slots": 64,
        "packed_stream_gds_allow_compat": True,
    }})
    assert cfg.memory.packed_stream_gds_batch_depth == 128
    assert cfg.memory.packed_stream_gds_vram_lookahead_slots == 64
    assert cfg.memory.packed_stream_gds_allow_compat is True
    MemoryConfig(
        packed_stream_backend="gds",
        packed_stream_gds_batch_depth=2,
        packed_stream_gds_vram_lookahead_slots=1,
        packed_stream_gds_allow_compat=True,
    )

    invalid_cases = [
        {"packed_stream_gds_batch_depth": 2},
        {"packed_stream_gds_vram_lookahead_slots": 1},
        {"packed_stream_gds_allow_compat": True},
        {"packed_stream_backend": "gds", "packed_stream_gds_batch_depth": 1},
        {"packed_stream_backend": "gds", "packed_stream_gds_batch_depth": 129},
        {"packed_stream_backend": "gds", "packed_stream_gds_batch_depth": -1},
        {"packed_stream_backend": "gds", "packed_stream_gds_batch_depth": True},
        {"packed_stream_backend": "gds", "packed_stream_gds_batch_depth": 2.0},
        {"packed_stream_backend": "gds", "packed_stream_gds_vram_lookahead_slots": 65},
        {"packed_stream_backend": "gds", "packed_stream_gds_vram_lookahead_slots": -1},
        {"packed_stream_backend": "gds", "packed_stream_gds_vram_lookahead_slots": False},
        {"packed_stream_backend": "gds", "packed_stream_gds_allow_compat": 1},
        {"packed_stream_backend": "gds", "packed_stream_gds_allow_compat": "true"},
    ]
    for memory in invalid_cases:
        with pytest.raises(ConfigError, match="packed_stream_gds"):
            TrainingConfig.from_dict({"memory": memory})


def test_layerwise_rejects_every_enabled_gds_option() -> None:
    layerwise = {"grad_accum_schedule": "layerwise", "gradient_accumulation": 2}
    for key, value in (
        ("packed_stream_gds_batch_depth", 2),
        ("packed_stream_gds_vram_lookahead_slots", 1),
        ("packed_stream_gds_allow_compat", True),
    ):
        memory = {"packed_stream_backend": "gds", key: value}
        with pytest.raises(ConfigError, match="GDS packed streaming"):
            TrainingConfig.from_dict({"training": dict(layerwise), "memory": memory})


def _pipeline_inputs(**memory_overrides):
    memory_values = {
        "weight_residency_strategy": "stream_disk",
        "packed_state_preload": "off",
        "frozen_weight_packed_state_path": "packed-experts",
        "packed_stream_backend": "gds",
    }
    memory_values.update(memory_overrides)
    memory = MemoryConfig(**memory_values)
    params = SimpleNamespace(
        family_params={"expert_prefetch_lookahead": 1},
        expert_quantization_rotation="off",
        expert_precision_calibration="off",
        moe_routing_health=False,
        variant="test",
        denoiser_subfolder="transformer",
    )
    model = SimpleNamespace(path="model", params=params)
    return model, memory


@pytest.mark.parametrize(("name", "value", "message"), [
    ("packed_stream_gds_allow_compat", "false", "allow_compat must be a bool"),
    ("packed_stream_gds_batch_depth", True, "GDS batch depth"),
    ("packed_stream_gds_batch_depth", "2", "GDS batch depth"),
    ("packed_stream_gds_batch_depth", 129, "GDS batch depth"),
    ("packed_stream_gds_vram_lookahead_slots", False, "GDS VRAM lookahead slots"),
    ("packed_stream_gds_vram_lookahead_slots", -1, "GDS VRAM lookahead slots"),
])
def test_magi2_pipeline_validates_raw_gds_options(name, value, message) -> None:
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    model, _ = _pipeline_inputs()
    memory = SimpleNamespace(packed_stream_backend="gds", **{name: value})
    with pytest.raises(ValueError, match=message):
        Magi2PreviewPipeline(model, memory)


def test_magi2_gds_lookahead_requires_positive_vram_slots(monkeypatch) -> None:
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    monkeypatch.setattr(
        Magi2PreviewPipeline,
        "_build_model",
        lambda self: (object(), torch.nn.Module(), object()),
    )
    model, memory = _pipeline_inputs(packed_stream_gds_vram_lookahead_slots=2)
    pipeline = Magi2PreviewPipeline(model, memory)
    assert pipeline._packed_stream_gds_vram_lookahead_slots == 2

    model, memory = _pipeline_inputs(packed_stream_gds_vram_lookahead_slots=0)
    with pytest.raises(ValueError, match="positive VRAM lookahead slots"):
        Magi2PreviewPipeline(model, memory)


def test_magi2_host_lookahead_and_training_prefetch_rules_remain(monkeypatch) -> None:
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    monkeypatch.setattr(
        Magi2PreviewPipeline,
        "_build_model",
        lambda self: (object(), torch.nn.Module(), object()),
    )
    model, memory = _pipeline_inputs(
        packed_stream_backend="direct_io",
        packed_stream_cache_gib=0.01,
    )
    Magi2PreviewPipeline(model, memory)

    model, memory = _pipeline_inputs(packed_stream_backend="direct_io")
    with pytest.raises(ValueError, match="positive host cache"):
        Magi2PreviewPipeline(model, memory)

    with pytest.raises(ConfigError, match="host-backed packed_stream_backend"):
        TrainingConfig.from_dict({"memory": {
            "weight_residency_strategy": "stream_disk",
            "packed_stream_backend": "gds",
            "packed_stream_backward_oracle_depth": 1,
            "packed_stream_cache_gib": 0.01,
        }})


def test_magi2_restore_threads_gds_options_into_packed_loader(monkeypatch) -> None:
    from mirai.core.models.magi2_preview import packed_experts
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    pipeline.model_config = SimpleNamespace(params=SimpleNamespace(variant="test", denoiser_subfolder="transformer"))
    pipeline._packed_expert_state_path = "packed-experts"
    pipeline._nf4_blocksize = 64
    pipeline._frozen_weight_quantization = "fp8"
    pipeline._stream_expert_artifact = True
    pipeline._packed_stream_backend = "gds"
    pipeline._packed_stream_cache_bytes = 0
    pipeline._packed_stream_staging_bytes = None
    pipeline._packed_stream_prefetch_depth = 0
    pipeline._packed_stream_overlap_telemetry = False
    pipeline._packed_stream_persistent_wave_arena = False
    pipeline._packed_stream_zero_copy_reads = False
    pipeline._packed_stream_cache_eviction = "lru"
    pipeline._packed_stream_cache_pinned_fraction = 0.0
    pipeline._packed_stream_gds_batch_depth = 4
    pipeline._packed_stream_gds_vram_lookahead_slots = 3
    pipeline._packed_stream_gds_allow_compat = True
    pipeline._native_nvfp4_layout = False
    pipeline._nvfp4_scale_rule = "standard"
    pipeline._expert_quantization_rotation = "off"
    pipeline._expert_rotation_group_size = 0
    pipeline._expert_fused_iq1 = False
    captured = {}

    def fake_load(*args, **kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(packed_experts, "load_magi2_nf4_packed_state", fake_load)
    pipeline._restore_packed_experts(torch.nn.Module())
    assert captured["stream_gds_batch_depth"] == 4
    assert captured["stream_gds_vram_lookahead_slots"] == 3
    assert captured["stream_gds_allow_compat"] is True


def _reduced_moe() -> torch.nn.Module:
    from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig

    torch.manual_seed(0)
    module = CoreMultiHeadMoE(
        CoreMultiHeadMoEConfig(
            hidden_size=32,
            num_heads=2,
            num_experts=2,
            top_k=1,
            expert_intermediate_size=16,
            num_layers=1,
            params_dtype=torch.float32,
            score_func="sigmoid",
            route_norm=True,
            route_scale=4.9,
        )
    )
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(std=0.1)
            parameter.requires_grad_(False)
    return module


def _container(module: torch.nn.Module) -> torch.nn.Module:
    holder = torch.nn.Module()
    holder.moe_mlp = module
    container = torch.nn.Module()
    container.mlp = holder
    return container


def test_packed_experts_threads_gds_options_into_stream_mapping(tmp_path, monkeypatch) -> None:
    from mirai.core.models.magi2_preview.packed_experts import load_magi2_nf4_packed_state, save_magi2_nf4_packed_state
    from mirai.core.models.magi2_preview.quantized_experts import quantize_magi2_experts_in_place

    from importlib.util import find_spec

    if find_spec("triton") is not None:
        source = _container(_reduced_moe())
        quantize_magi2_experts_in_place(source, quant_format="fp8")
        target = _container(_reduced_moe())
    else:
        from mirai.core.models.magi2_preview import packed_experts
        from mirai.core.models.magi2_preview.quantized_experts import (
            MAGI2_NF4_STORE_ATTR, MAGI2_ROUTED_EXPERT_TENSOR_NAMES, Magi2PackedExpertStore,
        )

        def layer():
            module = torch.nn.Module()
            module.local_num_heads = module.num_experts = 2
            module.local_flatten_num_experts = 4
            module.d_head = module.d_expert = 16
            return module

        monkeypatch.setattr(packed_experts, "iter_magi2_moe_layers", lambda m: [("mlp.moe_mlp", m.mlp.moe_mlp)])
        source, target = _container(layer()), _container(layer())
        store = Magi2PackedExpertStore(num_groups=4, quant_format="fp8")
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            store.quantize_dense(key, torch.ones(4, 16, 16))
        source.mlp.moe_mlp.add_module(MAGI2_NF4_STORE_ATTR, store)
    artifact = save_magi2_nf4_packed_state(tmp_path / "packed", source, storage_alignment_bytes=4096)
    captured = {}

    class FakeStreamingMapping:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured.update(kwargs)

        def close(self):
            pass

    monkeypatch.setattr(packed_stream, "StreamingPackedTensorMapping", FakeStreamingMapping)
    load_magi2_nf4_packed_state(
        artifact,
        target,
        blocksize=64,
        quant_format="fp8",
        range_read_backend="gds",
        stream_gds_batch_depth=6,
        stream_gds_vram_lookahead_slots=5,
        stream_gds_allow_compat=True,
    )
    assert captured["gds_batch_depth"] == 6
    assert captured["gds_vram_lookahead_slots"] == 5
    assert captured["gds_allow_compat"] is True


def test_expert_lookahead_uses_async_warm_ids_for_shared_gds_reader() -> None:
    from mirai.core.models.magi2_preview.expert_lookahead import _warm_residual_experts
    from mirai.core.models.magi2_preview.quantized_experts import (
        MAGI2_NF4_STORE_ATTR,
        Magi2PackedExpertStore,
        PackedExpertRangeView,
    )

    warmed = []

    class Reader:
        def __iter__(self):
            return iter(("mlp.experts_nf4",))

        def warm_expert_cache_async_ids(self, requests):
            warmed.append(requests)
            return True

    experts = torch.nn.Module()
    experts.router = SimpleNamespace(expert_bias=torch.zeros(2))
    experts.num_heads = 2
    experts.num_experts = 2
    experts.d_head = 4
    experts._route = lambda _residual, observe=False: (
        None,
        torch.tensor([[[0]], [[1]]], dtype=torch.long),
    )
    store = Magi2PackedExpertStore(num_groups=1, quant_format="fp8")
    store._packed_range_reader = PackedExpertRangeView(Reader(), "mlp.")
    setattr(experts, MAGI2_NF4_STORE_ATTR, store)
    layer = SimpleNamespace(mlp=SimpleNamespace(moe_mlp=experts))

    _warm_residual_experts(torch.arange(16, dtype=torch.float32).reshape(2, 8), 1, (layer,), 1)

    assert len(warmed) == 1
    assert tuple(warmed[0]) == ("mlp.experts_nf4",)
    assert warmed[0]["mlp.experts_nf4"].dtype == torch.long


def test_native_gds_requires_driver_fallback_disabled(tmp_path):
    shard = _write_aligned_shard(tmp_path, _source_tensor())
    kvikio, driver, defaults, _ = _fake_kvikio(compat=False, fallback_allowed=True)
    with mock.patch.dict(sys.modules, {"kvikio": kvikio, "kvikio.cufile_driver": driver, "kvikio.defaults": defaults}):
        with pytest.raises(GdsUnavailableError, match="packed_stream_gds_allow_compat"):
            KvikioGdsReader({"experts": shard}, slots=2, slot_bytes=8192)
    kvikio.CuFile.assert_not_called()


def test_gds_nonblocking_borrow_releases_locks_before_fallback(tmp_path):
    shard = _write_aligned_shard(tmp_path, _source_tensor())
    reader = KvikioGdsReader(
        {"experts": shard}, slots=2, slot_bytes=8192, batch_depth=2, batch_backend=MockCuFileBatchBackend()
    )
    try:
        request = GdsBatchReadRequest("experts", 4096, 4096, None)
        assert len(reader._slots) == 2
        with reader._acquire_slots(-1, 1):
            with reader.borrow_batch_device([request, request], device="cpu", wait=False) as result:
                assert result is None
                assert reader._batch_lock.acquire(blocking=False)
                reader._batch_lock.release()
                assert not reader._slot_condition._is_owned()
                with reader.borrow_batch_device([request], device="cpu", wait=False) as fallback:
                    assert len(fallback) == 1
    finally:
        reader.close()


def test_gds_borrow_batch_device_yields_zero_d2d_slot_views(tmp_path) -> None:
    tensor = _source_tensor(experts=4, slice_bytes=4096)
    mapping, _backend, source = _mapping(
        tmp_path,
        tensor=tensor,
        batch_depth=2,
        backend=MockCuFileBatchBackend(completions_per_poll=2),
    )
    try:
        region = mapping._region("experts")
        slice_bytes = region.nbytes // region.shape[0]
        reqs = [
            GdsBatchReadRequest(region.shard, region.offset + 0 * slice_bytes, slice_bytes, None),
            GdsBatchReadRequest(region.shard, region.offset + 2 * slice_bytes, slice_bytes, None),
        ]
        reader = mapping._gds
        assert reader is not None
        with reader.borrow_batch_device(reqs, device="cpu") as transfers:
            assert len(transfers) == 2
            slot_ptrs = {slot.buffer.data_ptr() for slot in reader._slots if slot.buffer is not None}
            for transfer, expected_row in zip(transfers, (source[0], source[2]), strict=True):
                assert transfer.tensor.data_ptr() in slot_ptrs
                torch.testing.assert_close(transfer.tensor, expected_row)
        assert reader._batch_stats["borrowed_zero_d2d_ops"] == 2
    finally:
        mapping.close()


def test_rolling_io_uring_miss_ring_generation_tags_short_read_and_cancel() -> None:
    from collections import deque
    import threading
    from mirai.core.models.compressed_weights.packed.packed_stream_io import (
        DeviceScopedIoUringPool,
        RollingIoUringMissRing,
        RollingReadCancelledError,
        decode_rolling_user_data,
        encode_rolling_user_data,
    )

    class _MockRollingBridge:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload
            self.lock = threading.Lock()
            self.pending: deque[tuple[int, int]] = deque()
            self.registered_fds: list[int] = []
            self.inject_stale_once = True
            self.short_read_offset: int | None = None

        def open_rolling(self, **_kwargs: object) -> object:
            return object()

        def register_files(self, _handle: object, fds: list[int]) -> None:
            self.registered_fds = list(fds)

        def submit_one(
            self,
            _handle: object,
            *,
            fd_or_index: int,
            use_fixed_file: bool,
            slot_view: memoryview,
            length: int,
            offset: int,
            slot_index: int,
            use_fixed_buf: bool,
            ioprio: int,
            user_data: int,
        ) -> None:
            _ = (fd_or_index, use_fixed_file, slot_index, use_fixed_buf, ioprio)
            with self.lock:
                if self.inject_stale_once:
                    self.inject_stale_once = False
                    # Emit a stale generation CQE for the same slot before the live completion.
                    s_idx, gen = decode_rolling_user_data(user_data)
                    self.pending.append((encode_rolling_user_data(s_idx, gen + 7), length))
                if self.short_read_offset is not None and offset == self.short_read_offset:
                    slot_view[: length // 2] = self.payload[offset : offset + length // 2]
                    self.pending.append((user_data, length // 2))
                else:
                    slot_view[:length] = self.payload[offset : offset + length]
                    self.pending.append((user_data, length))

        def reap_cqes(
            self, _handle: object, *, max_count: int, wait_min: int
        ) -> list[tuple[int, int]]:
            _ = wait_min
            out: list[tuple[int, int]] = []
            with self.lock:
                while self.pending and len(out) < max_count:
                    out.append(self.pending.popleft())
            if not out:
                threading.Event().wait(0.002)
            return out

        def close(self, _handle: object) -> None:
            pass

    data = bytes((i * 31) % 251 for i in range(4096 * 8))
    bridge = _MockRollingBridge(data)
    ring = RollingIoUringMissRing(
        bridge=bridge, slot_count=3, slot_bytes=4096, alignment=4096, device_id=42
    )
    try:
        mapping = ring.register_files([10, 11])
        assert mapping == {10: 0, 11: 1}
        assert bridge.registered_fds == [10, 11]

        # Rolling wraparound across 6 ops (> 3 slots) with out-of-band stale CQE rejected.
        dests = [bytearray(4096) for _ in range(6)]
        counts = ring.read_batch_rolling(
            [(10, i * 4096, 4096, 0, memoryview(dests[i])) for i in range(6)]
        )
        assert counts == [4096] * 6
        for i in range(6):
            assert bytes(dests[i]) == data[i * 4096 : (i + 1) * 4096]

        # Short-read error propagates cleanly without leaking the slot.
        bridge.short_read_offset = 4096
        t_short = ring.submit(fd=10, offset=4096, read_bytes=4096, target=memoryview(bytearray(4096)))
        with pytest.raises(EOFError, match="2048 of 4096"):
            t_short.wait(timeout=2.0)

        # Cancelled ticket raises RollingReadCancelledError cleanly.
        bridge.short_read_offset = None
        t_cancel = ring.submit(fd=11, offset=0, read_bytes=4096)
        t_cancel.cancel()
        with pytest.raises(RollingReadCancelledError):
            t_cancel.wait(timeout=2.0)

        snap = ring.snapshot()
        assert snap["rolling_stale_cqes"] == 1
        assert snap["rolling_short_read_errors"] == 1
        assert snap["rolling_completed_ops"] == 6

        # Callback error on one ticket must fail only that ticket without stranding later ops.
        def _boom(_view: memoryview, _n: int) -> None:
            raise ValueError("callback exploded")

        t_cb = ring.submit(
            fd=10, offset=0, read_bytes=4096, target=memoryview(bytearray(4096)), on_complete=_boom
        )
        with pytest.raises(ValueError, match="callback exploded"):
            t_cb.wait(timeout=2.0)

        # Subsequent read still succeeds cleanly on the same live worker.
        ok_buf = bytearray(4096)
        assert ring.read_batch_rolling([(10, 0, 4096, 0, memoryview(ok_buf))]) == [4096]
        assert bytes(ok_buf) == data[:4096]

        # Failed read_batch_rolling cancels and drains sibling tickets before returning.
        bridge.short_read_offset = 4096
        sib_a = bytearray(4096)
        sib_b = bytearray(4096)
        with pytest.raises(EOFError, match="2048 of 4096"):
            ring.read_batch_rolling(
                [
                    (10, 4096, 4096, 0, memoryview(sib_a)),
                    (10, 8192, 4096, 0, memoryview(sib_b)),
                ]
            )
        bridge.short_read_offset = None

        # Early ticket.release() before completion must not leak zero-copy slots across wraparound.
        for cycle in range(6):
            t_early = ring.submit(fd=10, offset=(cycle % 4) * 4096, read_bytes=4096)
            t_early.release()
            t_early._wait_settled(timeout=2.0)

        # Pending GPU fence is synchronized and drained cleanly on close().
        class _FakeFence:
            def __init__(self) -> None:
                self.ready = False
                self.synced = False

            def query(self) -> bool:
                return self.ready

            def synchronize(self) -> None:
                self.synced = True
                self.ready = True

        fence = _FakeFence()
        t_zc = ring.submit(fd=10, offset=0, read_bytes=4096)
        view, nread = t_zc.wait(timeout=2.0)
        assert view is not None and nread == 4096
        t_zc.release(fence=fence)
    finally:
        ring.close()
    assert fence.synced is True

    # Fatal reaper error must fail in-flight + backlog + pending tickets and reject future submits.
    fail_gate = threading.Event()
    reap_entered = threading.Event()

    class _FailingReapBridge(_MockRollingBridge):
        def reap_cqes(self, _handle: object, *, max_count: int, wait_min: int):
            reap_entered.set()
            fail_gate.wait(timeout=2.0)
            raise OSError(5, "simulated io_uring reap failure")

    failing_ring = RollingIoUringMissRing(
        bridge=_FailingReapBridge(data), slot_count=2, slot_bytes=4096, device_id=99
    )
    try:
        pending_tickets = [
            failing_ring.submit(fd=10, offset=0, read_bytes=4096, target=memoryview(bytearray(4096)))
            for _ in range(4)
        ]
        assert reap_entered.wait(timeout=2.0)
        fail_gate.set()
        for tk in pending_tickets:
            with pytest.raises(OSError, match="simulated io_uring reap failure"):
                tk.wait(timeout=2.0)
        with pytest.raises(RuntimeError, match="failed"):
            failing_ring.submit(fd=10, offset=0, read_bytes=4096, target=memoryview(bytearray(4096)))
    finally:
        fail_gate.set()
        failing_ring.close()

    # Rolling reader readinto() and oversized readinto_batch() chunk through rolling ring (never null _handle).
    from mirai.core.models.compressed_weights.packed.packed_storage_alignment import (
        PackedStorageAlignment,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream_io import (
        IoUringPackedShardReader,
    )

    chunk_bridge = _MockRollingBridge(data)
    chunk_ring = RollingIoUringMissRing(
        bridge=chunk_bridge, slot_count=3, slot_bytes=4096, alignment=4096, device_id=77
    )
    try:
        reader = IoUringPackedShardReader.__new__(IoUringPackedShardReader)
        reader.fd = 10
        reader.alignment = PackedStorageAlignment(
            alignment_bytes=4096, file_size=len(data), metadata_read_bytes=0
        )
        reader._rolling_ring = chunk_ring
        reader._handle = None
        reader._fixed = None
        reader._batch_ops = 0
        reader._batch_waves = 0
        reader._count_lock = threading.Lock()
        reader.read_bytes = 0

        big_buf = bytearray(4096 * 2 + 128)
        n_phys = reader.readinto(memoryview(big_buf), 100)
        assert n_phys == 4096 * 3
        assert bytes(big_buf) == data[100 : 100 + len(big_buf)]

        b1 = bytearray(4096 * 2 + 64)
        b2 = bytearray(2048)
        batch_phys = reader.readinto_batch(
            [(memoryview(b1), 0), (memoryview(b2), 4096 * 4 + 32)]
        )
        assert batch_phys == [4096 * 3, 4096]
        assert bytes(b1) == data[: len(b1)]
        assert bytes(b2) == data[4096 * 4 + 32 : 4096 * 4 + 32 + len(b2)]
    finally:
        chunk_ring.close()

    # Per-device st_dev pool creates independent rings for distinct block devices.
    created: list[int] = []
    pool = DeviceScopedIoUringPool(
        ring_factory=lambda dev: (
            created.append(dev)
            or RollingIoUringMissRing(
                bridge=_MockRollingBridge(data), slot_count=2, slot_bytes=4096, device_id=dev
            )
        )
    )
    try:
        r1 = pool.ring_for_device(100)
        r2 = pool.ring_for_device(200)
        assert r1 is not r2
        assert pool.ring_for_device(100) is r1
        assert pool.device_count == 2
        assert created == [100, 200]
    finally:
        pool.close()


def test_asymmetric_multi_root_2_to_1_export_and_streaming_readback(tmp_path) -> None:
    from mirai.core.models.compressed_weights.packed.packed_contract import (
        COMPRESSED_WEIGHT_PACKED_STATE_SCHEMA_VERSION,
    )
    from mirai.core.models.compressed_weights.packed.packed_residency import (
        LazyPackedTensorMapping,
    )
    from mirai.core.models.compressed_weights.packed.packed_state import (
        packed_artifact_fingerprint,
        save_compressed_weights_packed_tensors,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream import (
        StreamingPackedTensorMapping,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream_layout import (
        load_packed_regions,
        parse_shard_roots,
        plan_asymmetric_shard_roots,
    )

    root_gen5 = tmp_path / "gen5"
    root_gen4 = tmp_path / "gen4"
    spec = f"{root_gen5}:2,{root_gen4}:1"
    parsed = parse_shard_roots(spec)
    assert parsed == ((root_gen5, 2), (root_gen4, 1))

    # 6 shards under 2:1 -> exactly 4 on gen5, 2 on gen4.
    names = [f"s{i}.safetensors" for i in range(6)]
    planned = plan_asymmetric_shard_roots(names, parsed)
    assert sum(1 for p in planned.values() if p.parent == root_gen5) == 4
    assert sum(1 for p in planned.values() if p.parent == root_gen4) == 2

    tensors = {
        f"layer{i}.experts": torch.arange(i * 16, (i + 1) * 16, dtype=torch.int32).reshape(4, 4)
        for i in range(6)
    }
    manifest = {
        "format": "mirai.compressed_weights.packed_state",
        "schema_version": COMPRESSED_WEIGHT_PACKED_STATE_SCHEMA_VERSION,
        "modules": {},
    }
    index_path = save_compressed_weights_packed_tensors(
        tmp_path / "index_dir" / "model.safetensors",
        tensors,
        manifest,
        shard_roots=spec,
    )
    assert index_path.name.endswith(".index.json")
    # Distributable .index.json must NOT leak absolute workstation paths or shard_roots.
    import json

    index_text = index_path.read_text(encoding="utf-8")
    index_json = json.loads(index_text)
    assert "shard_roots" not in index_json
    assert "shard_locations" not in index_json
    assert "shard_replicas" not in index_json
    assert str(tmp_path.resolve()) not in index_text
    assert packed_artifact_fingerprint(index_path).startswith("sha256:")
    regions, shard_paths = load_packed_regions(index_path)
    assert set(regions) == set(tensors)
    assert len(shard_paths) >= 3
    assert any(p.resolve().parent == root_gen5.resolve() for p in shard_paths.values())
    assert any(p.resolve().parent == root_gen4.resolve() for p in shard_paths.values())

    # A stale local regular file in index_dir must not override the multi-root primary in local_layout.
    stale_shard_name = next(iter(shard_paths))
    stale_local = index_path.parent / stale_shard_name
    if not stale_local.exists() and not stale_local.is_symlink():
        stale_local.write_bytes(b"corrupted stale shard")
        try:
            _r2, resolved_paths = load_packed_regions(index_path)
            assert resolved_paths[stale_shard_name].resolve() == shard_paths[stale_shard_name].resolve()
        finally:
            stale_local.unlink()

    lazy = LazyPackedTensorMapping(index_path)
    for key, expected in tensors.items():
        torch.testing.assert_close(lazy[key], expected)

    reader = StreamingPackedTensorMapping(index_path, backend="staged")
    try:
        for key, expected in tensors.items():
            got = reader.get_slices_to_device(key, [0, 2], device="cpu")
            torch.testing.assert_close(got, expected[[0, 2]])
    finally:
        reader.close()


def test_exclusive_vram_scan_resistant_and_lifo_tail_host_cache() -> None:
    from mirai.core.models.compressed_weights.packed.packed_stream_cache import (
        PackedStreamHostCache,
        packed_stream_cache_key,
    )

    k_hot_a = packed_stream_cache_key("layer0.w", (0,), access="slice")
    k_hot_b = packed_stream_cache_key("layer0.w", (1,), access="slice")
    k_tail = packed_stream_cache_key("layer3.w", (0,), access="slice")
    k_cold_1 = packed_stream_cache_key("layer1.w", (0,), access="slice")
    k_cold_2 = packed_stream_cache_key("layer1.w", (1,), access="slice")

    # Capacity holds exactly 2 entries of 16 bytes each.
    t = lambda v: torch.full((4,), v, dtype=torch.int32)
    cache = PackedStreamHostCache(32, scan_resistant=True, exclusive_vram=True)
    assert cache.put(k_hot_a, (t(1),)) is True
    assert cache.put(k_hot_b, (t(2),)) is True

    # One-shot cold scan must NOT evict hot entries.
    assert cache.put(k_cold_1, (t(3),)) is False
    assert cache.put(k_cold_2, (t(4),)) is False
    assert cache.contains(k_hot_a) and cache.contains(k_hot_b)
    assert cache.snapshot()["cache_scan_rejections"] == 2

    # Second access to k_cold_1 (present in ghost history) gets admitted.
    assert cache.put(k_cold_1, (t(3),)) is True
    assert cache.contains(k_cold_1)

    # Exclusive VRAM admission evicts host copy and blocks duplicate put until unmarked.
    assert cache.mark_vram_resident((k_cold_1,)) == 1
    assert not cache.contains(k_cold_1)
    assert cache.is_vram_resident(k_cold_1)
    assert cache.put(k_cold_1, (t(3),)) is False
    snap = cache.snapshot()
    assert snap["cache_exclusive_evictions"] == 1
    assert snap["cache_exclusive_evicted_bytes"] == 16
    assert snap["cache_exclusive_skips"] == 1
    cache.unmark_vram_resident((k_cold_1,))
    assert not cache.is_vram_resident(k_cold_1)

    # Reserved entry marked VRAM-resident must evict immediately once last reservation releases.
    assert cache.put(k_cold_1, (t(5),)) is True
    token = cache.reserve((k_cold_1,))
    assert cache.mark_vram_resident((k_cold_1,)) == 0
    assert cache.contains(k_cold_1)
    cache.release(token)
    assert not cache.contains(k_cold_1)
    assert cache.snapshot()["cache_exclusive_evictions"] == 2
    cache.unmark_vram_resident((k_cold_1,))

    # LIFO tail protection keeps tail key resident while non-tail entries evict first.
    cache.clear()
    cache_tail = PackedStreamHostCache(32)
    cache_tail.set_tail_protected_keys((k_tail,))
    assert cache_tail.put(k_tail, (t(9),)) is True
    assert cache_tail.put(k_hot_a, (t(1),)) is True
    # Touch k_hot_a so k_tail is older in LRU order, yet tail protection keeps k_tail.
    assert cache_tail.get(k_hot_a) is not None
    assert cache_tail.put(k_hot_b, (t(2),)) is True
    assert cache_tail.contains(k_tail)
    assert cache_tail.contains(k_hot_b)
    assert not cache_tail.contains(k_hot_a)


def _striped_source(tmp_path, *, aligned=False):
    import json
    import shutil

    weight = torch.arange(8 * 16384, dtype=torch.int32).reshape(8, 16384)
    shard = tmp_path / "weights.safetensors"
    if aligned:
        save_safetensors_with_storage_alignment(save_file, {"w": weight}, shard, metadata=None, alignment_bytes=4096)
    else:
        save_file({"w": weight}, shard)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    shutil.copyfile(shard, mirror / shard.name)
    index = tmp_path / "model.index.json"
    index.write_text(json.dumps({"weight_map": {"w": shard.name}}), encoding="utf-8")
    lane = {"bandwidth_gbps": 1, "latency_us": 0, "controller": "a", "controller_gbps": 4}
    profile = {"extent_bytes": 65536, "roots": {".": lane, "mirror": {**lane, "controller": "b"}}}
    sidecar = tmp_path / "model.local_layout.json"
    sidecar.write_text(json.dumps({
        "shard_replicas": {shard.name: ["mirror/" + shard.name]}, "replica_io": profile,
    }), encoding="utf-8")
    return index, sidecar, weight


@pytest.mark.parametrize("cache", [False, True])
def test_replica_extents_overlap_and_preserve_order(tmp_path, monkeypatch, cache):
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic

    index, _, weight = _striped_source(tmp_path)
    with StreamingPackedTensorMapping(
        index, read_workers=1, cache_expert_slices=cache, cache_capacity_bytes=2**20 if cache else 0,
    ) as reader:
        barrier = threading.Barrier(2, timeout=5)

        def intercept(shard):
            original = shard.readinto_batch

            def batch(parts, *, priority):
                barrier.wait()
                return original(parts, priority=priority)

            monkeypatch.setattr(shard, "readinto_batch", batch)

        for shard in reader._all_shard_readers():
            intercept(shard)
        assert torch.equal(reader["w"], weight)
        ids = [5, 0, 3, 4, 1, 0, 2]
        with capture_packed_traffic(max_rows=8) as trace:
            with reader.borrow_packed_fields(["w"], ids, device="cpu") as fields:
                assert torch.equal(fields[0], weight[ids])
        assert len(trace[0].reads) == 6 and trace[0].storage_bytes == 6 * 65536
        assert {read.replica_lane for read in trace[0].reads} == {0, 1}
        snap = reader.snapshot()
        assert snap["replica_lane_0_bytes"] == snap["replica_lane_1_bytes"] == 7 * 65536
        assert snap["replica_inflight_bytes"] == 0


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows IOCP")
def test_windows_iocp_wave_order_and_cancellation(tmp_path, monkeypatch):
    import mmap
    from mirai.core.models.compressed_weights.packed.packed_stream_io import DirectPackedShardReader
    from mirai.core.models.compressed_weights.packed.packed_stream_windows import WindowsDirectFile

    path = tmp_path / "aligned.safetensors"
    save_safetensors_with_storage_alignment(
        save_file, {"w": torch.arange(4096, dtype=torch.int32)}, path, metadata=None, alignment_bytes=4096,
    )
    raw = path.read_bytes()
    monkeypatch.setenv("MIRAI_PACKED_IOCP_DEPTH", "65")
    with pytest.raises(ValueError, match="IOCP_DEPTH"):
        WindowsDirectFile(path)
    monkeypatch.setenv("MIRAI_PACKED_IOCP_DEPTH", "3")
    reader = DirectPackedShardReader(path, persistent_wave_arena=True, zero_copy_reads=True)
    file = reader._windows_file
    try:
        targets = [memoryview(bytearray(n)) for n in (15, 70, 5, 23)]
        offsets = [8193, 4095, 17, 8194]
        requests = list(zip(targets, offsets, strict=True))
        assert reader.readinto_batch(requests) == [4096, 8192, 4096, 4096]
        for target, offset in requests:
            assert target == raw[offset:offset + len(target)]
        assert reader.read_bytes == 5 * 4096
        with mmap.mmap(-1, 8192) as buf, memoryview(buf) as view:
            first, second = view[:4096], view[4096:]
            try:
                assert reader.readinto_batch([(first, 8192), (second, 4096)]) == [4096, 4096]
                assert reader.zero_copy_bytes == 8192
                assert first == raw[8192:12288] and second == raw[4096:8192]
                assert reader.readinto_batch([(second, 4096), (second, 8192)]) == [4096, 4096]
                assert second == raw[8192:12288]
                with mock.patch.object(file, "_cancel", wraps=file._cancel) as cancel:
                    with pytest.raises(OSError):
                        file.read_wave([(first, 0), (second, 1)])
                    cancel.assert_called_once()
                assert file.read_wave([(second, 4096)]) == [4096]
                assert second == raw[4096:8192]
            finally:
                first.release()
                second.release()
    finally:
        reader.close()
    with pytest.raises(RuntimeError, match="closed"):
        file.read_wave([(targets[0], 0)])


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows I/O rings")
def test_windows_registered_ring_reads(tmp_path, monkeypatch):
    from mirai.core.models.compressed_weights.packed.packed_stream_io import DirectPackedShardReader

    if not hasattr(ctypes.windll.kernelbase, "CreateIoRing"):
        pytest.skip("Windows I/O ring API unavailable")
    path = tmp_path / "aligned.safetensors"
    save_safetensors_with_storage_alignment(
        save_file, {"w": torch.arange(4096, dtype=torch.int32)}, path, metadata=None, alignment_bytes=4096,
    )
    raw = path.read_bytes()
    monkeypatch.setenv("MIRAI_PACKED_IOCP_DEPTH", "2")
    monkeypatch.setenv("MIRAI_PACKED_IORING_DEPTH", "3")
    with pytest.raises(ValueError, match="cannot combine"):
        DirectPackedShardReader(path)
    monkeypatch.setenv("MIRAI_PACKED_IOCP_DEPTH", "0")
    reader = DirectPackedShardReader(path, persistent_wave_arena=True)
    try:
        targets = [memoryview(bytearray(n)) for n in (15, 70, 5, 23)]
        requests = list(zip(targets, (8193, 4095, 17, 8194), strict=True))
        assert reader.readinto_batch(requests) == [4096, 8192, 4096, 4096]
        for target, offset in requests:
            assert target == raw[offset:offset + len(target)]
        with reader._scratch_wave([4096, 4096]) as views:
            first, second = (buf for buf, _ in views)
            with pytest.raises((OSError, EOFError)):
                reader._windows_file.read_wave([(first, len(raw)), (second, 4096)])
            assert reader._windows_file.read_wave([(first, 4096)]) == [4096]
            assert first == raw[4096:8192]
    finally:
        reader.close()


@pytest.mark.parametrize("depth,ring", [(0, 0), (4, 0), (0, 4)])
@pytest.mark.skipif(sys.platform != "win32" or not torch.cuda.is_available(), reason="requires Windows CUDA")
def test_replica_windows_direct_pinned_reads(tmp_path, monkeypatch, depth, ring):
    if ring and not hasattr(ctypes.windll.kernelbase, "CreateIoRing"):
        pytest.skip("Windows I/O ring API unavailable")
    monkeypatch.setenv("MIRAI_PACKED_IORING_DEPTH", str(ring))
    monkeypatch.setenv("MIRAI_PACKED_IOCP_DEPTH", str(depth))
    index, _, weight = _striped_source(tmp_path, aligned=True)
    with StreamingPackedTensorMapping(
        index, backend="direct_io", zero_copy_reads=True, staging_capacity_bytes=3 * 524288,
    ) as reader:
        result = reader.get_slices_to_device("w", range(8), device="cuda")
        assert torch.equal(result.cpu(), weight)
        stats = reader.snapshot()
        assert stats["direct_pinned_bytes"] == weight.nbytes
        assert stats["replica_lane_0_bytes"] == stats["replica_lane_1_bytes"] == weight.nbytes // 2
        assert stats["replica_inflight_bytes"] == 0


def test_replica_page_reads_reassemble_independent_physical_layouts(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic

    index, _, weight = _striped_source(tmp_path)
    prepare_packed_pages(tmp_path / "weights.safetensors", rows_per_page=2)
    prepare_packed_pages(tmp_path / "mirror" / "weights.safetensors", rows_per_page=2, order=[3, 1, 0, 2])
    with StreamingPackedTensorMapping(index, lossless_pages=True, cache_expert_slices=True,
                                      cache_capacity_bytes=2**20) as reader:
        before = reader.snapshot()
        with capture_packed_traffic(max_rows=8) as trace:
            with reader.borrow_packed_fields(["w"], range(8), device="cpu") as fields:
                assert torch.equal(fields[0], weight)
        assert trace[0].storage_bytes == reader.snapshot()["storage_read_bytes"] - before["storage_read_bytes"]
        assert all(r.page for r in trace[0].reads)
        assert {read.replica_lane for read in trace[0].reads} == {0, 1}
        assert len(trace[0].reads) == 4
        assert reader.snapshot()["page_decoded_bytes"] == weight.numel() * weight.element_size()


@pytest.mark.parametrize("invalidate", [False, True])
def test_replica_page_decode_shares_only_matching_generations(tmp_path, monkeypatch, invalidate):
    from concurrent.futures import ThreadPoolExecutor
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages

    index, _, weight = _striped_source(tmp_path)
    prepare_packed_pages(tmp_path / "weights.safetensors", rows_per_page=2)
    prepare_packed_pages(tmp_path / "mirror" / "weights.safetensors", rows_per_page=2, order=[3, 1, 0, 2])
    with StreamingPackedTensorMapping(index, lossless_pages=True) as reader:
        primary = reader._shards["weights.safetensors"]
        replica, = reader._replica_readers
        page = primary.pages[0]
        assert page[1] != replica.pages[0][1]
        decode = replica.decode
        started, release, joined = threading.Event(), threading.Event(), threading.Event()

        def delayed(page):
            started.set()
            assert release.wait(5)
            return decode(page)

        monkeypatch.setattr(replica, "decode", delayed)
        first, second = memoryview(bytearray(65536)), memoryview(bytearray(65536))
        with ThreadPoolExecutor(2) as pool:
            owner = pool.submit(replica.readinto, first, page[0])
            try:
                assert started.wait(5)
                assert not primary.reserve_prefix(page, object())
                pending = primary._decoding[primary._decode_key(page)]
                result = pending.result

                def join():
                    joined.set()
                    return result(timeout=5)

                monkeypatch.setattr(pending, "result", join)
                if invalidate:
                    reader.invalidate_cache()
                demand = pool.submit(primary.readinto, second, page[0] + 65536)
                if invalidate:
                    assert demand.result(timeout=5) == page[3]
                    assert not joined.is_set()
                else:
                    assert joined.wait(5)
            finally:
                release.set()
            assert owner.result(timeout=5) == replica.pages[0][3]
            assert demand.result(timeout=5) == (page[3] if invalidate else 0)
        assert first.tobytes() == weight[0].numpy().tobytes()
        assert second.tobytes() == weight[1].numpy().tobytes()
        assert not primary._decoding


def test_replica_page_different_boundaries_preserve_extent_dispatch(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages

    index, _, weight = _striped_source(tmp_path)
    prepare_packed_pages(tmp_path / "weights.safetensors", rows_per_page=2)
    prepare_packed_pages(tmp_path / "mirror" / "weights.safetensors", rows_per_page=4)
    with StreamingPackedTensorMapping(index, lossless_pages=True, cache_expert_slices=True,
                                      cache_capacity_bytes=2**20) as reader:
        ids = [6, 1, 0, 7, 3, 5]
        assert torch.equal(reader.get_slices_to_device("w", ids, device="cpu"), weight[ids])
        assert reader.snapshot()["replica_dispatches"] == len(ids)
        assert reader.snapshot()["replica_inflight_bytes"] == 0


def test_replica_page_prefix_uses_primary_and_disjoint_rows_decode_once(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages

    index, _, weight = _striped_source(tmp_path)
    prepare_packed_pages(tmp_path / "weights.safetensors", rows_per_page=4)
    prepare_packed_pages(tmp_path / "mirror" / "weights.safetensors", rows_per_page=4, order=[1, 0])
    with StreamingPackedTensorMapping(index, lossless_pages=True, cache_expert_slices=True,
                                      cache_capacity_bytes=2**20) as reader:
        primary = reader._shards["weights.safetensors"]
        page = primary.pages[1]
        token = object()
        assert primary.reserve_prefix(page, token)
        primary.read_prefix(page, token)
        ids = [0, 2, 4, 6]
        assert torch.equal(reader.get_slices_to_device("w", ids, device="cpu"), weight[ids])
        stats = reader.snapshot()
        assert stats["page_prefix_used_bytes"] == page[3] // 2
        assert stats["page_decoded_bytes"] == sum(p[2] for p in primary.pages)
        assert stats["replica_inflight_bytes"] == 0


def test_replica_failures_drain_reservations_and_validate_before_dispatch(tmp_path, monkeypatch):
    import json

    index, sidecar, weight = _striped_source(tmp_path)
    with StreamingPackedTensorMapping(index, read_workers=1) as reader:
        with monkeypatch.context() as patch:
            def fail(*args, **kwargs):
                raise OSError("striped read failed")

            patch.setattr(reader._replica_readers[0], "readinto_batch", fail)
            with pytest.raises(OSError, match="striped read failed"):
                reader["w"]
        assert reader.snapshot()["replica_inflight_bytes"] == 0
        assert torch.equal(reader["w"], weight)
    layout = json.loads(sidecar.read_text(encoding="utf-8"))
    for bad in (0, 65537, True, 2**26):
        layout["replica_io"]["extent_bytes"] = bad
        sidecar.write_text(json.dumps(layout), encoding="utf-8")
        with pytest.raises(ValueError, match="extent_bytes"):
            StreamingPackedTensorMapping(index)
    layout["replica_io"]["extent_bytes"] = 65536
    sidecar.write_text(json.dumps(layout), encoding="utf-8")
    (tmp_path / "mirror" / "weights.safetensors").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="byte-identical"):
        StreamingPackedTensorMapping(index)


def test_replica_alignment_tail_balances_across_separate_waves(tmp_path):
    from contextlib import ExitStack
    from mirai.core.models.compressed_weights.packed.packed_stream_io import ReplicaAwareDeviceDispatcher
    from mirai.core.models.compressed_weights.packed.packed_stream_layout import ReplicaIOPlan, ReplicaLane

    lanes = {i: ReplicaLane(1, 0, str(i), 4) for i in range(2)}
    dispatch = ReplicaAwareDeviceDispatcher(plan=ReplicaIOPlan(65536, {}, lanes))
    choices = [(i, tmp_path / str(i)) for i in lanes]
    with ExitStack() as reservations:
        for size in [65536] * 7 + [61440]:
            reservations.enter_context(dispatch.dispatch(choices, size))
    with dispatch.dispatch(choices, 4096) as (lane, _):
        assert lane == 1
    stats = dispatch.snapshot()
    assert stats["replica_lane_0_bytes"] == stats["replica_lane_1_bytes"] == 262144


def test_replica_scheduler_prices_setup_and_shared_controller(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_stream_io import ReplicaAwareDeviceDispatcher
    from mirai.core.models.compressed_weights.packed.packed_stream_layout import ReplicaIOPlan, ReplicaLane

    lanes = {0: ReplicaLane(8, 40, "chipset", 4), 1: ReplicaLane(4, 5, "chipset", 4),
             2: ReplicaLane(2, 1, "other", 2)}
    dispatch = ReplicaAwareDeviceDispatcher(plan=ReplicaIOPlan(65536, {}, lanes))
    choices = [(1, tmp_path / "fast"), (2, tmp_path / "slow")]
    with dispatch.dispatch(choices, 1024) as (dev, _):
        assert dev == 2
    with dispatch.dispatch(choices, 65536) as (dev, _):
        assert dev == 1
    with dispatch.dispatch([(0, tmp_path / "busy")], 2**20):
        with dispatch.dispatch(choices, 65536) as (dev, _):
            assert dev == 2
    assert dispatch.snapshot()["replica_inflight_bytes"] == 0


def test_straggler_replica_export_load_and_dynamic_dispatch(tmp_path, monkeypatch) -> None:
    from mirai.core.models.compressed_weights.packed.packed_contract import (
        COMPRESSED_WEIGHT_PACKED_STATE_SCHEMA_VERSION,
    )
    from mirai.core.models.compressed_weights.packed.packed_state import (
        save_compressed_weights_packed_tensors,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream_io import (
        ReplicaAwareDeviceDispatcher,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream_layout import (
        load_packed_regions,
        load_packed_shard_replicas,
        plan_asymmetric_shard_roots,
        plan_straggler_replicas,
    )

    root_gen5 = tmp_path / "gen5"
    root_gen4 = tmp_path / "gen4"
    spec = f"{root_gen5}:2,{root_gen4}:1"

    # Reject replica fraction > 5%.
    with pytest.raises(ValueError, match="0.05"):
        plan_straggler_replicas(["a.safetensors"], {"a.safetensors": root_gen4 / "a.safetensors"}, spec, replica_budget_fraction=0.10)

    # Small artifact (2 shards) at 5% must NOT replicate 50% -> strict floor cap returns {}.
    small_names = ["s00.safetensors", "s01.safetensors"]
    small_primary = plan_asymmetric_shard_roots(small_names, spec)
    assert plan_straggler_replicas(small_names, small_primary, spec, replica_budget_fraction=0.05) == {}

    # Plan 5% replicas across 20 shards -> exactly 1 shard from slow gen4 replicated to fast gen5.
    names = [f"s{i:02d}.safetensors" for i in range(20)]
    primary = plan_asymmetric_shard_roots(names, spec)
    replicas = plan_straggler_replicas(names, primary, spec, replica_budget_fraction=0.05)
    assert len(replicas) == 1
    rep_name, rep_path = next(iter(replicas.items()))
    assert primary[rep_name].parent == root_gen4
    assert rep_path.parent == root_gen5

    # Export 20 shards with straggler_replica_fraction=0.05 -> 1 bit-identical replica, wired into streaming + fingerprint.
    from mirai.core.models.compressed_weights.packed.packed_state import (
        packed_artifact_fingerprint,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream import (
        StreamingPackedTensorMapping,
    )

    tensors = {
        f"layer{i:02d}.w": torch.arange(i * 8, (i + 1) * 8, dtype=torch.int32).reshape(2, 4)
        for i in range(20)
    }
    manifest = {
        "format": "mirai.compressed_weights.packed_state",
        "schema_version": COMPRESSED_WEIGHT_PACKED_STATE_SCHEMA_VERSION,
        "modules": {},
    }
    monkeypatch.setattr(
        "mirai.core.models.compressed_weights.packed.packed_state.resolve_packed_shard_size_bytes",
        lambda: 32,
    )
    index_path = save_compressed_weights_packed_tensors(
        tmp_path / "idx" / "model.safetensors",
        tensors,
        manifest,
        shard_roots=spec,
        straggler_replica_fraction=0.05,
    )
    _regions, primary_paths = load_packed_regions(index_path)
    loaded_replicas = load_packed_shard_replicas(index_path)
    assert len(loaded_replicas) == 1
    for sname, rpaths in loaded_replicas.items():
        assert len(rpaths) == 1
        assert rpaths[0].is_file()
        assert rpaths[0].read_bytes() == primary_paths[sname].read_bytes()

    # StreamingPackedTensorMapping loads replicas into its replica dispatcher and reads cleanly.
    stream_reader = StreamingPackedTensorMapping(index_path, backend="staged")
    try:
        for key, expected in tensors.items():
            torch.testing.assert_close(stream_reader[key], expected)
        stream_snap = stream_reader.snapshot()
        assert stream_snap["replica_shards"] == 1
        assert stream_snap["replica_dispatches"] >= 1
    finally:
        stream_reader.close()

    # Modifying a replica file must invalidate packed_artifact_fingerprint().
    fp_before = packed_artifact_fingerprint(index_path)
    rep_file = next(iter(loaded_replicas.values()))[0]
    original_bytes = rep_file.read_bytes()
    rep_file.write_bytes(original_bytes[:-1] + bytes([original_bytes[-1] ^ 0xFF]))
    try:
        fp_after = packed_artifact_fingerprint(index_path)
        assert fp_after != fp_before
    finally:
        rep_file.write_bytes(original_bytes)

    # Removing an optional replica must NOT break fingerprinting or streaming reads.
    rep_file.unlink()
    try:
        fp_missing = packed_artifact_fingerprint(index_path)
        assert fp_missing != fp_before
        with StreamingPackedTensorMapping(index_path, backend="staged") as degraded_reader:
            for key, expected in tensors.items():
                torch.testing.assert_close(degraded_reader[key], expected)
    finally:
        rep_file.write_bytes(original_bytes)

    # Dynamic dispatcher routes away from congested primary Gen4 onto free Gen5 replica.
    dispatcher = ReplicaAwareDeviceDispatcher(device_bandwidth_gbps={1: 7.0, 2: 14.0})
    candidates = [(1, root_gen4 / "s0.safetensors"), (2, root_gen5 / "s0.safetensors")]
    # Saturate device 1 (Gen4).
    dispatcher.select_and_reserve([(1, root_gen4 / "busy.safetensors")], read_bytes=10_000_000)
    with dispatcher.dispatch(candidates, read_bytes=1_000_000) as (chosen_dev, chosen_path):
        assert chosen_dev == 2
        assert chosen_path == root_gen5 / "s0.safetensors"
    dispatcher.release(1, 10_000_000)
    snap = dispatcher.snapshot()
    assert snap["replica_redirects"] == 1
    assert snap["replica_inflight_bytes"] == 0


def test_johnson_two_stage_expert_order_minimizes_makespan() -> None:
    import itertools
    from mirai.core.moe.routing.dispatch import (
        ExpertStageCost,
        estimate_two_stage_makespan,
        johnson_two_stage_expert_order,
    )

    items = (
        ExpertStageCost(0, transfer_time=5.0, compute_time=2.0),
        ExpertStageCost(1, transfer_time=1.0, compute_time=6.0),
        ExpertStageCost(2, transfer_time=4.0, compute_time=4.0),
        ExpertStageCost(3, transfer_time=3.0, compute_time=1.0),
        ExpertStageCost(4, transfer_time=2.0, compute_time=5.0),
        ExpertStageCost(5, transfer_time=6.0, compute_time=3.0),
    )
    costs = {item.expert_id: item for item in items}
    johnson_order = johnson_two_stage_expert_order(items)
    assert set(johnson_order) == set(costs.keys())
    johnson_makespan = estimate_two_stage_makespan(johnson_order, costs)
    optimal_makespan = min(
        estimate_two_stage_makespan(perm, costs)
        for perm in itertools.permutations(costs.keys())
    )
    assert johnson_makespan == pytest.approx(optimal_makespan)

    # NaN, inf, and negative durations are rejected by both entry points.
    for bad in (
        ExpertStageCost(0, transfer_time=float("nan"), compute_time=1.0),
        ExpertStageCost(0, transfer_time=1.0, compute_time=float("inf")),
        ExpertStageCost(0, transfer_time=-1.0, compute_time=1.0),
    ):
        with pytest.raises(ValueError, match="finite"):
            johnson_two_stage_expert_order((bad,))
        with pytest.raises(ValueError, match="finite"):
            estimate_two_stage_makespan((0,), {0: bad})


def test_rolling_io_uring_hardening_edge_cases(tmp_path) -> None:
    import collections
    import threading
    import time
    from mirai.core.models.compressed_weights.packed.packed_contract import (
        COMPRESSED_WEIGHT_PACKED_STATE_SCHEMA_VERSION,
    )
    from mirai.core.models.compressed_weights.packed.packed_state import (
        save_compressed_weights_packed_tensors,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream import (
        StreamingPackedTensorMapping,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream_io import (
        DeviceScopedIoUringPool,
        RollingIoUringMissRing,
    )

    class _EdgeMockBridge:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload
            self.lock = threading.Lock()
            self.pending: collections.deque[tuple[int, int]] = collections.deque()
            self.fail_register = False
            self.submissions: list[tuple[int, bool]] = []
            self.closed_count = 0
            self.release_gate: threading.Event | None = None
            self.block_reap_until_gate = False
            self.reap_blocked = threading.Event()

        def open_rolling(self, **_kwargs: object) -> object:
            return object()

        def register_files(self, _handle: object, fds: list[int]) -> None:
            if self.fail_register:
                raise OSError(22, "simulated register_files failure")
            _ = fds

        def submit_one(
            self,
            _handle: object,
            *,
            fd_or_index: int,
            use_fixed_file: bool,
            slot_view: memoryview,
            length: int,
            offset: int,
            slot_index: int,
            use_fixed_buf: bool,
            ioprio: int,
            user_data: int,
        ) -> None:
            _ = (slot_index, use_fixed_buf, ioprio)
            with self.lock:
                self.submissions.append((fd_or_index, use_fixed_file))
                slot_view[:length] = self.payload[offset : offset + length]
                self.pending.append((user_data, length))

        def reap_cqes(
            self, _handle: object, *, max_count: int, wait_min: int
        ) -> list[tuple[int, int]]:
            _ = wait_min
            gate = self.release_gate
            if gate is not None and not gate.is_set():
                if self.block_reap_until_gate:
                    self.reap_blocked.set()
                    gate.wait(timeout=5.0)
                else:
                    gate.wait(timeout=0.005)
                if not gate.is_set():
                    return []
            out: list[tuple[int, int]] = []
            with self.lock:
                while self.pending and len(out) < max_count:
                    out.append(self.pending.popleft())
            if not out:
                threading.Event().wait(0.002)
            return out

        def close(self, _handle: object) -> None:
            self.closed_count += 1

    class _BrokenFence:
        def query(self) -> bool:
            raise RuntimeError("broken cuda event query")

    data = bytes((i * 17) % 251 for i in range(4096 * 4))

    # 1. Fence query failure on early release settles ticket, keeps worker alive, and quarantines handle.
    bridge_fence = _EdgeMockBridge(data)
    bridge_fence.release_gate = threading.Event()
    ring_fence = RollingIoUringMissRing(bridge=bridge_fence, slot_count=2, slot_bytes=4096, device_id=1)
    t_early = ring_fence.submit(fd=10, offset=0, read_bytes=4096)
    t_early.release(fence=_BrokenFence())
    bridge_fence.release_gate.set()
    assert t_early._wait_settled(timeout=2.0) is True
    # Other slot still works -> worker thread stayed healthy.
    buf_ok = bytearray(4096)
    assert ring_fence.read_batch_rolling([(10, 4096, 4096, 0, memoryview(buf_ok))]) == [4096]
    assert bytes(buf_ok) == data[4096:8192]
    with pytest.raises(RuntimeError, match="quarantined"):
        ring_fence.close()
    assert bridge_fence.closed_count == 0

    # 2. Cancelled backlog and post-barrier tickets settle promptly even with 0 free slots.
    bridge_batch = _EdgeMockBridge(data)
    ring_batch = RollingIoUringMissRing(bridge=bridge_batch, slot_count=2, slot_bytes=4096, device_id=2)
    lease0 = ring_batch.submit(fd=10, offset=0, read_bytes=4096)
    lease1 = ring_batch.submit(fd=10, offset=4096, read_bytes=4096)
    lease_view0, lease_n0 = lease0.wait(timeout=2.0)
    lease_view1, lease_n1 = lease1.wait(timeout=2.0)
    assert lease_view0 is not None and lease_n0 == 4096
    assert lease_view1 is not None and lease_n1 == 4096
    t_backlog = ring_batch.submit(fd=10, offset=0, read_bytes=4096, target=memoryview(bytearray(4096)))
    threading.Event().wait(0.02)
    t_backlog.cancel()
    assert t_backlog._wait_settled(timeout=2.0) is True
    # Live read in backlog + pending register_files barrier + cancelled batch behind the barrier.
    live_buf = bytearray(4096)
    t_live = ring_batch.submit(fd=10, offset=0, read_bytes=4096, target=memoryview(live_buf))
    reg_result: dict[str, object] = {}

    def _run_reg() -> None:
        reg_result["mapping"] = ring_batch.register_files([10, 11])

    reg_thread = threading.Thread(target=_run_reg, daemon=True)
    reg_thread.start()
    threading.Event().wait(0.02)
    with pytest.raises(ValueError, match="must be in 1..4096"):
        ring_batch.read_batch_rolling(
            [
                (10, 0, 4096, 0, memoryview(bytearray(4096))),
                (10, 0, 8192, 0, memoryview(bytearray(4096))),
            ]
        )
    # Release leases -> live read and registration barrier complete cleanly.
    lease0.release()
    lease1.release()
    assert t_live.wait(timeout=2.0)[1] == 4096
    assert bytes(live_buf) == data[:4096]
    reg_thread.join(timeout=2.0)
    assert not reg_thread.is_alive()
    assert reg_result["mapping"] == {10: 0, 11: 1}

    # 2b. Unrelated stalled in-flight read + registration barrier never strands a cancelled post-barrier ticket.
    bridge_stalled = _EdgeMockBridge(data)
    bridge_stalled.release_gate = threading.Event()
    bridge_stalled.block_reap_until_gate = True
    ring_stalled = RollingIoUringMissRing(bridge=bridge_stalled, slot_count=2, slot_bytes=4096, device_id=22)
    try:
        stalled_buf = bytearray(4096)
        t_stalled = ring_stalled.submit(fd=10, offset=0, read_bytes=4096, target=memoryview(stalled_buf))
        assert bridge_stalled.reap_blocked.wait(timeout=2.0) is True
        assert len(bridge_stalled.submissions) == 1
        reg_done: dict[str, object] = {}

        def _run_stalled_reg() -> None:
            reg_done["mapping"] = ring_stalled.register_files([10, 11])

        stalled_reg_thread = threading.Thread(target=_run_stalled_reg, daemon=True)
        stalled_reg_thread.start()
        deadline = time.monotonic() + 2.0
        while ring_stalled._pending.qsize() < 1 and time.monotonic() < deadline:
            threading.Event().wait(0.002)
        assert ring_stalled._pending.qsize() >= 1

        cancelled_buf = bytearray(4096)
        batch_exc: list[BaseException] = []

        def _run_failing_batch() -> None:
            try:
                ring_stalled.read_batch_rolling(
                    [
                        (10, 4096, 4096, 0, memoryview(cancelled_buf)),
                        (10, 0, 8192, 0, memoryview(bytearray(4096))),
                    ]
                )
            except BaseException as exc:
                batch_exc.append(exc)

        batch_thread = threading.Thread(target=_run_failing_batch, daemon=True)
        batch_thread.start()
        batch_thread.join(timeout=2.0)
        assert not batch_thread.is_alive()
        assert len(batch_exc) == 1 and isinstance(batch_exc[0], ValueError)

        bridge_stalled.release_gate.set()
        assert t_stalled.wait(timeout=2.0)[1] == 4096
        assert bytes(stalled_buf) == data[:4096]
        stalled_reg_thread.join(timeout=2.0)
        assert not stalled_reg_thread.is_alive()
        assert reg_done["mapping"] == {10: 0, 11: 1}
        # Cancelled post-barrier ticket was never submitted and never mutated caller memory.
        assert len(bridge_stalled.submissions) == 1
        assert bytes(cancelled_buf) == b"\x00" * 4096
    finally:
        bridge_stalled.release_gate.set()
        ring_stalled.close()
    # 3. Retryable and concurrent close(): first close quarantines under lease; concurrent retries close handle once.
    lease2 = ring_batch.submit(fd=10, offset=0, read_bytes=4096)
    lease2.wait(timeout=2.0)
    with pytest.raises(RuntimeError, match="quarantined"):
        ring_batch.close()
    assert bridge_batch.closed_count == 0
    lease2.release()
    close_errors: list[BaseException] = []

    def _close_concurrent() -> None:
        try:
            ring_batch.close()
        except BaseException as exc:
            close_errors.append(exc)

    closers = [threading.Thread(target=_close_concurrent) for _ in range(4)]
    for th in closers:
        th.start()
    for th in closers:
        th.join(timeout=2.0)
    assert close_errors == []
    assert bridge_batch.closed_count == 1

    # 4. DeviceScopedIoUringPool.close() closes sibling rings, retries quarantined rings, and rejects new admissions.
    bridge_p1 = _EdgeMockBridge(data)
    bridge_p2 = _EdgeMockBridge(data)
    pool = DeviceScopedIoUringPool(
        ring_factory=lambda dev: RollingIoUringMissRing(
            bridge=bridge_p1 if dev == 1 else bridge_p2, slot_count=2, slot_bytes=4096, device_id=dev
        )
    )
    r_p1 = pool.ring_for_device(1)
    _r_p2 = pool.ring_for_device(2)
    p1_lease = r_p1.submit(fd=10, offset=0, read_bytes=4096)
    p1_lease.wait(timeout=2.0)
    with pytest.raises(RuntimeError, match="quarantined"):
        pool.close()
    assert bridge_p1.closed_count == 0
    assert bridge_p2.closed_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        pool.ring_for_device(3)
    p1_lease.release()
    pool.close()
    assert bridge_p1.closed_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        pool.ring_for_device(4)

    # 5. Failed register_files replacement clears _fixed_fds so later reads fall back to raw fd.
    bridge_reg = _EdgeMockBridge(data)
    ring_reg = RollingIoUringMissRing(bridge=bridge_reg, slot_count=2, slot_bytes=4096, device_id=3)
    try:
        assert ring_reg.register_files([10, 11]) == {10: 0, 11: 1}
        bridge_reg.fail_register = True
        with pytest.raises(OSError, match="simulated register_files failure"):
            ring_reg.register_files([20, 21])
        assert ring_reg.snapshot()["rolling_registered_fds"] == 0
        out_raw = bytearray(4096)
        assert ring_reg.read_batch_rolling([(10, 0, 4096, 0, memoryview(out_raw))]) == [4096]
        assert bridge_reg.submissions[-1] == (10, False)
    finally:
        ring_reg.close()

    # 6. StreamingPackedTensorMapping.close() closes sibling readers on error and supports retry.
    tensors = {
        "a.w": torch.arange(8, dtype=torch.int32),
        "b.w": torch.arange(8, 16, dtype=torch.int32),
    }
    manifest = {
        "format": "mirai.compressed_weights.packed_state",
        "schema_version": COMPRESSED_WEIGHT_PACKED_STATE_SCHEMA_VERSION,
        "modules": {},
    }
    index_path = save_compressed_weights_packed_tensors(tmp_path / "m" / "model.safetensors", tensors, manifest)
    mapping = StreamingPackedTensorMapping(index_path, backend="staged")
    orig_readers = list(mapping._shards.values())
    fail_once = {"failed": False}
    sibling_closed = {"count": 0}

    class _RetryReader:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def close(self) -> None:
            if not fail_once["failed"]:
                fail_once["failed"] = True
                raise RuntimeError("transient close quarantine")
            self._inner.close()  # type: ignore[attr-defined]

    class _SiblingReader:
        def close(self) -> None:
            sibling_closed["count"] += 1

    mapping._shards = {"s0": _RetryReader(orig_readers[0]), "s1": _SiblingReader()}  # type: ignore[assignment]
    arena_sync = {"calls": 0}

    class _FlakyArena:
        def synchronize(self) -> None:
            arena_sync["calls"] += 1
            if arena_sync["calls"] == 1:
                raise RuntimeError("transient arena sync error")

    mapping._prefetch_dense_arena = _FlakyArena()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="transient arena sync error"):
        mapping.close()
    # Pre-reader sync failure must NOT skip executor shutdown or close readers early.
    assert mapping._executor_closed is False
    assert sibling_closed["count"] == 0
    assert mapping._teardown_complete is False
    with pytest.raises(RuntimeError, match="transient close quarantine"):
        mapping.close()
    assert arena_sync["calls"] == 2
    assert mapping._executor_closed is True
    assert sibling_closed["count"] == 1
    assert mapping._teardown_complete is False
    mapping.close()
    assert sibling_closed["count"] == 1
    assert mapping._teardown_complete is True


@pytest.mark.parametrize("completion", [False, True])
def test_rolling_zero_submit_quarantines_until_completion_or_close(completion):
    from mirai.core.models.compressed_weights.packed.packed_stream_io import RollingIoUringMissRing

    class Bridge:
        def open_rolling(self, **kwargs):
            return self

        def submit_one(self, handle, **op):
            self.op = op
            return 0

        def reap_cqes(self, handle, **kwargs):
            if completion:
                self.op["slot_view"][:4] = b"data"
                return [(self.op["user_data"], 4)]
            return []

        def close(self, handle):
            assert self.op["slot_view"].nbytes == 4096

    bridge = Bridge()
    ring = RollingIoUringMissRing(bridge=bridge, slot_count=2, slot_bytes=4096)
    ring._PREPARED_TIMEOUT = 0.02
    target = bytearray(4)
    try:
        ticket = ring.submit(fd=3, offset=0, read_bytes=4, target=memoryview(target))
        if completion:
            assert ticket.wait(timeout=2) == (None, 4)
            assert target == b"data"
            assert ring.snapshot()["rolling_submitted_ops"] == 1
        else:
            with pytest.raises(TimeoutError, match="submission"):
                ticket.wait(timeout=2)
            assert bridge.op["slot_index"] not in ring._free_slots
            assert ring.snapshot()["rolling_submitted_ops"] == 0
            assert target == bytes(4)
            with pytest.raises(RuntimeError, match="failed"):
                ring.submit(fd=3, offset=0, read_bytes=4)
    finally:
        ring.close()


@pytest.mark.skipif(sys.platform != "win32" or not torch.cuda.is_available(), reason="requires Windows CUDA")
def test_directstorage_control_verifies_ranges_and_distinguishes_failure(tmp_path, monkeypatch):
    import subprocess
    from scripts.agent.probe_packed_storage import directstorage_control

    path = tmp_path / "synthetic.bin"
    path.write_bytes(bytes(range(256)) * 128 + bytes(32768))
    plan = {"size": 32768, "rounds": 2}
    missing = tmp_path / "missing.exe"
    with pytest.raises(ValueError, match="range"):
        directstorage_control(path, missing, dict(plan, offset=3))
    fallback = directstorage_control(path, missing, plan)
    assert fallback["fallback"] == "missing_executable" and fallback["staged"]["verified_bytes"] == 65536
    if exe := os.environ.get("MIRAI_DIRECTSTORAGE_PROBE"):
        from pathlib import Path

        actual = directstorage_control(path, Path(exe), plan)
        assert actual["backend"] == "directstorage"
        assert actual["directstorage"]["verified_bytes"] == 65536
        assert actual["directstorage"]["read_wait_ms"] is None
        assert actual["directstorage"]["fence_value"] == 2
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr="payload mismatch"))
    with pytest.raises(RuntimeError, match="payload mismatch"):
        directstorage_control(path, missing, plan)


@pytest.mark.parametrize("backend", ["staged", "direct_io"])
def test_storage_matrix_verified_bytes_and_group_geometry(tmp_path, monkeypatch, backend):
    import itertools
    from scripts.agent import probe_packed_storage as probe

    if backend == "direct_io" and sys.platform != "win32":
        pytest.skip("local direct read contract requires a Windows volume")
    ticks = itertools.count()
    monkeypatch.setattr(probe, "time", SimpleNamespace(perf_counter_ns=lambda: next(ticks)))
    path = tmp_path / "aligned.safetensors"
    save_safetensors_with_storage_alignment(
        save_file, {"codes": torch.arange(16 * 16384).byte().reshape(16, 16384),
                    "scales": torch.arange(16 * 64).float().reshape(16, 64)},
        path, metadata=None, alignment_bytes=4096,
    )
    before = path.read_bytes()
    report = probe.storage_matrix(path, {
        "modes": [backend], "sample_mib": 1, "depths": [1, 4], "blocks_kib": [64, 512],
        "trace": [[4095, 90], [32, 3], [4095, 90]], "fields": ["codes", "scales"],
        "expert_ids": [0, 1, 1, 9], "rounds": 2, "warmup": 1,
    })
    assert path.read_bytes() == before
    assert len(report["cells"]) == 20
    for cell in report["cells"]:
        if cell["kind"] == "block":
            assert cell["skipped"] == "block exceeds shard size"
            continue
        assert cell["verified"] and cell["backend"] == backend
        assert cell["reader_bytes"] >= cell["requested_bytes"]
        if cell["kind"] == "experts":
            stride = 16384 if cell["field"] == "codes" else 256
            assert cell["useful_bytes"] == 6 * stride
            assert cell["requested_bytes"] == (16 if cell["span"] == 4 else 32) * stride
        elif cell["kind"] == "trace":
            assert cell["requested_bytes"] == 366
        else:
            assert cell["requested_bytes"] == 2 << 20
            assert cell["waves"] == 32 // cell["requested_depth"]


def test_storage_matrix_refuses_invalid_requests_and_caps_allocations(tmp_path):
    from scripts.agent import probe_packed_storage as probe

    path = tmp_path / "test.safetensors"
    save_file({"w": torch.ones(8, 65536)}, path)
    for plan in ({"depths": [0]}, {"blocks_kib": [True]}, {"trace": [[-1, 8]]},
                 {"trace": [[2 << 20, 2000]]}, {"fields": ["w"], "expert_ids": [8]}, {"typo": 1}):
        with pytest.raises(ValueError):
            probe.storage_matrix(path, {"blocks_kib": [4096], "depths": [1], **plan})
    report = probe.storage_matrix(path, {
        "blocks_kib": [1024], "depths": [2], "max_wave_mib": 1, "sample_mib": 2,
    })
    assert all(case["skipped"] == "destination byte limit" for case in report["cells"])


def _mapped_adapter_step(path, seed):
    with StreamingPackedTensorMapping(path) as reader:
        assert reader.snapshot()["shared_mmap"]
        base = reader["weight"]
        initial = base.clone()
        shard, = reader._shards.values()
        assert not shard.evict_file_cache()
        with pytest.raises(TypeError):
            shard.mapping[0] = 0
        with pytest.raises(EOFError):
            shard.readinto(memoryview(bytearray(2)), len(shard.mapping) - 1)
        base.zero_()
        assert torch.equal(reader["weight"], initial)
        result = _adapter_gradient(initial, seed)
    assert shard.mapping.closed
    return result


def _adapter_gradient(base, seed):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(4, 3, generator=rng, requires_grad=True)
    a = torch.randn(3, 1, generator=rng, requires_grad=True)
    b = torch.randn(1, 2, generator=rng, requires_grad=True)
    y = x @ base + (x @ a) @ b
    y.square().mean().backward()
    return [t.tolist() for t in (y, x.grad, a.grad, b.grad, torch.rand(3, generator=rng))]


def test_shared_mapping_across_independent_adapters(tmp_path, monkeypatch):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    path = tmp_path / "base.safetensors"
    weight = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    save_file({"weight": weight}, path)
    original = path.read_bytes()
    monkeypatch.delenv("MIRAI_PACKED_SHARED_MMAP", raising=False)
    with StreamingPackedTensorMapping(path) as reader:
        assert not reader.snapshot()["shared_mmap"]
    monkeypatch.setenv("MIRAI_PACKED_SHARED_MMAP", "1")
    with pytest.raises(ValueError, match="SHARED_MMAP"):
        StreamingPackedTensorMapping(path, backend="direct_io")
    with StreamingPackedTensorMapping(path) as parent:
        assert torch.equal(parent["weight"], weight)
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            peer = pool.submit(_mapped_adapter_step, path, 123)
            local = _adapter_gradient(parent["weight"], 321)
            assert peer.result(timeout=60) == _adapter_gradient(weight, 123)
        assert local == _adapter_gradient(weight, 321)
        assert torch.equal(parent.get_slice("weight", 1), weight[1])
    assert path.read_bytes() == original


def test_aggregate_lora_runs():
    from scripts.agent.probe_packed_storage import aggregate_lora_runs

    a = dict(run="a", checkpoint="base", start_ns=0, end_ns=2_000_000_000, examples=5)
    b = dict(a, run="b", start_ns=1_000_000_000, end_ns=3_000_000_000, examples=7)
    result = aggregate_lora_runs([a, b])
    assert result["examples_per_second"] == 4 and result["common_ns"] == 1_000_000_000
    for bad in (a, dict(b, checkpoint="other"), dict(b, examples=True), dict(b, start_ns=b["end_ns"])):
        with pytest.raises(ValueError):
            aggregate_lora_runs([a, bad])


def test_packed_cpu_locality_limits_and_topology(tmp_path, monkeypatch):
    from mirai.core.training.residency import worker_affinity as affinity

    monkeypatch.delenv("MIRAI_PACKED_IO_CPUS", raising=False)
    assert affinity.worker_affinity("IO") is None
    for spec in ("1--2", "7-2", "0-65536", "1,", "-1", "pci:../../"):
        monkeypatch.setenv("MIRAI_PACKED_IO_CPUS", spec)
        with pytest.raises(ValueError):
            affinity.worker_affinity("IO")
    monkeypatch.setattr(affinity.sys, "platform", "linux")
    # A single character followed by a colon can be parsed as a Windows drive.
    monkeypatch.setattr(os, "major", lambda dev: 80, raising=False)
    monkeypatch.setattr(os, "minor", lambda dev: dev, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1, 3, 5}, raising=False)
    monkeypatch.setenv("MIRAI_PACKED_IO_CPUS", "local")
    # Redirect synthetic device numbers to portable directory names.
    resolve = type(tmp_path).resolve

    def device_path(path, strict=False):
        if path.parent == tmp_path / "dev/block":
            path = path.with_name(path.name.replace(":", "_"))
        return resolve(path, strict=strict)

    monkeypatch.setattr(type(tmp_path), "resolve", device_path)
    for i, mask in enumerate(("0-3", "4-7")):
        (tmp_path / f"devices/system/node/node{i}").mkdir(parents=True)
        device = tmp_path / f"dev/block/80_{i}"
        device.mkdir(parents=True)
        (device / "local_cpulist").write_text(mask)
        if i == 0:
            assert affinity.worker_affinity("IO", devices=[0], sysfs=tmp_path) is None
    assert affinity.worker_affinity("IO", devices=[0], sysfs=tmp_path).cpus == (1, 3)
    assert affinity.worker_affinity("IO", devices=[0, 1], sysfs=tmp_path) is None
    assert affinity.worker_affinity("IO", devices=[9], sysfs=tmp_path) is None
    pci = tmp_path / "bus/pci/devices/0000:01:00.0"
    # Windows path components cannot contain colons, so mock the sysfs leaf.
    monkeypatch.setenv("MIRAI_PACKED_STAGING_CPUS", "pci:0000:01:00.0")
    with mock.patch.object(type(pci), "read_text", return_value="4-7"):
        assert affinity.worker_affinity("STAGING", sysfs=tmp_path).cpus == (5,)
    monkeypatch.setenv("MIRAI_PACKED_STAGING_CPUS", "1-5")
    with pytest.raises(ValueError, match="process mask"):
        affinity.worker_affinity("STAGING")


@pytest.mark.skipif(sys.platform not in {"linux", "win32"}, reason="requires worker affinity support")
def test_packed_affinity_applies_to_workers_only(tmp_path, monkeypatch):
    from mirai.core.training.residency.worker_affinity import _windows_mask

    if sys.platform == "win32":
        allowed = _windows_mask()
        if not allowed:
            pytest.skip("no group-local process mask")

        def current():
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentThread.restype = ctypes.c_void_p
            data = (ctypes.c_size_t * 2)()
            kernel.GetThreadGroupAffinity.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            assert kernel.GetThreadGroupAffinity(kernel.GetCurrentThread(), ctypes.byref(data))
            return {i for i in range(64) if data[0] & (1 << i)}
    else:
        def current():
            return os.sched_getaffinity(0)

        allowed = current()
    before = current()
    cpu = min(allowed)
    monkeypatch.setenv("MIRAI_PACKED_IO_CPUS", str(cpu))
    monkeypatch.setenv("MIRAI_PACKED_STAGING_CPUS", str(max(allowed)))
    path = tmp_path / "workers.safetensors"
    weight = torch.arange(64).reshape(8, 8)
    save_file({"w": weight}, path)
    with StreamingPackedTensorMapping(path) as reader:
        assert reader._executor.submit(current).result(timeout=3) == {cpu}
        assert torch.equal(reader["w"], weight)
        assert current() == before
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(2)
    try:
        assert ring._executor.submit(current).result(timeout=3) == {max(allowed)}
    finally:
        ring.close()
    assert current() == before


def test_rolling_native_dispatch_reuses_slots_and_propagates_errors():
    from mirai.core.models.compressed_weights.packed.packed_stream_io import RollingIoUringMissRing

    with pytest.raises(RuntimeError, match="mirai_uring_dispatch"):
        RollingIoUringMissRing(bridge=object(), dispatch="native")
    with pytest.raises(ValueError, match="dispatch"):
        RollingIoUringMissRing(bridge=object(), dispatch="invalid")

    class Bridge:
        def open_rolling(self, **kwargs):
            return self

        def submit_one(self, handle, **op):
            self.op = op
            return 1

        def dispatch(self, handle, tags, capacity, ready, stale, wait_min):
            slot = self.op["slot_index"]
            assert tags[slot] == self.op["user_data"]
            tags[slot] = 0
            self.op["slot_view"][:4] = b"data"
            ready[0].slot = slot
            ready[0].result = {4: -errno.EIO, 8: 2}.get(self.op["offset"], 4)
            ctypes.cast(stale, ctypes.POINTER(ctypes.c_uint32))[0] = 1
            return 1

        def close(self, handle):
            pass

    bridge = Bridge()
    bridge.mirai_uring_dispatch = mock.Mock(side_effect=bridge.dispatch)
    ring = RollingIoUringMissRing(bridge=bridge, slot_count=2, slot_bytes=4096, dispatch="native")
    try:
        for index, error in enumerate((None, OSError, EOFError, None)):
            target = bytearray(4)
            ticket = ring.submit(fd=3, offset=index * 4, read_bytes=4, target=memoryview(target))
            if error is None:
                assert ticket.wait(timeout=2) == (None, 4)
                assert target == b"data"
            else:
                with pytest.raises(error):
                    ticket.wait(timeout=2)
                assert target == bytes(4)
        stats = ring.snapshot()
        assert stats["rolling_native_dispatch"]
        assert stats["rolling_dispatch_batches"] == stats["rolling_stale_cqes"] == 4
        assert stats["rolling_dispatch_peak"] == 2
        assert stats["rolling_completed_ops"] == 2
    finally:
        ring.close()


@pytest.mark.skipif(sys.platform != "linux" or not os.getenv("MIRAI_PACKED_IO_URING_LIBRARY"),
                    reason="requires a Linux io_uring bridge")
def test_rolling_native_dispatch_order_and_generation(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_stream_io import (
        MiraiUringCqeItem, RollingIoUringMissRing, _RollingReady,
    )

    bridge = ctypes.CDLL(os.environ["MIRAI_PACKED_IO_URING_LIBRARY"])
    if not hasattr(bridge, "mirai_uring_dispatch"):
        pytest.skip("legacy bridge without native dispatch")
    tags = (ctypes.c_uint64 * 6)(*range(65536, 65542))
    items = (MiraiUringCqeItem * 6)(*(MiraiUringCqeItem(tag, result, 0) for tag, result in (
        (65538, -5), (65538, 777), (9, 14), (65537, 32), (131072, 42), (65543, 18),
    )))
    ready = (_RollingReady * 6)()
    assert bridge.mirai_uring_route_batch(items, 6, tags, 6, ready) == 2
    assert [(r.slot, r.result) for r in ready[:2]] == [(2, -5), (1, 32)]
    assert list(tags) == [65536, 0, 0, 65539, 65540, 65541]
    assert bridge.mirai_uring_route_batch(items, 7, tags, 6, ready) == -errno.EINVAL
    path = tmp_path / "synthetic.bin"
    data = b"".join(bytes([i]) * 4096 for i in range(64))
    path.write_bytes(data)
    with path.open("rb") as stream:
        ring = RollingIoUringMissRing(bridge=bridge, slot_count=8, slot_bytes=4096, dispatch="native")
        try:
            ring.register_files([stream.fileno()])
            bufs = [bytearray(4096) for _ in range(64)]
            tickets = [ring.submit(fd=stream.fileno(), offset=i * 4096, read_bytes=4096, target=memoryview(buf))
                       for i, buf in enumerate(bufs)]
            for ticket in tickets:
                assert ticket.wait(timeout=3) == (None, 4096)
            assert b"".join(bufs) == data
            assert ring.snapshot()["rolling_completed_ops"] == 64
        finally:
            ring.close()


def test_rolling_microbatch_scatter_and_demand_flush():
    from mirai.core.models.compressed_weights.packed.packed_stream_io import (
        IoUringPackedShardReader, RollingIoUringMissRing,
    )

    data = bytes(range(251)) * 512
    calls = []
    pending = []

    class Bridge:
        def open_rolling(self, **kwargs):
            return self

        def submit_batch(self, handle, ops, count):
            calls.append(count)
            for op in ops:
                read = op.read
                ctypes.memmove(read.buffer, data[read.offset:read.offset + read.length], read.length)
                pending.append((op.user_data, read.length))
            return count

        def reap_cqes(self, handle, **kwargs):
            result = pending[::-1]
            pending.clear()
            return result

    ring = RollingIoUringMissRing(bridge=Bridge(), slot_count=12, slot_bytes=8192)
    reader = IoUringPackedShardReader.__new__(IoUringPackedShardReader)
    reader.fd = 3
    reader._rolling_ring = ring
    reader.alignment = SimpleNamespace(alignment_bytes=4096, file_size=len(data))
    reader._batch_ops = reader._batch_waves = 0
    try:
        requests = [(memoryview(bytearray(n)), off) for off, n in [(8191, 7), (0, 9000), (9, 20), (12300, 4)]]
        assert reader.readinto_batch(requests) == [0, 12288, 0, 4096]
        for target, offset in requests:
            assert bytes(target) == data[offset:offset + len(target)]
        assert sum(calls) == 2
        calls.clear()
        entered, release = threading.Event(), threading.Event()

        def hold_reaper(*args):
            entered.set()
            assert release.wait(timeout=3)

        first = ring.submit(fd=3, offset=0, read_bytes=16, target=memoryview(bytearray(16)), on_complete=hold_reaper)
        try:
            assert entered.wait(timeout=2)
            calls.clear()
            tickets = [
                ring.submit(fd=3, offset=i, read_bytes=16, target=memoryview(bytearray(16))) for i in range(10)
            ]
        finally:
            release.set()
        first.wait(timeout=2)
        for i, ticket in enumerate(tickets):
            assert ticket.wait(timeout=2) == (None, 16)
            assert bytes(ticket.target) == data[i:i + 16]
        assert calls == [8, 2]
        assert reader.readinto(memoryview(bytearray(7)), 11) == 4096
        assert calls[-1] == 1
    finally:
        ring.close()


@pytest.mark.parametrize(("mode", "expected"), [("rolling", "batch"), ("rolling_sqpoll", "batch_sqpoll")])
def test_rolling_abi_fallback_separates_large_windows(monkeypatch, tmp_path, mode, expected):
    from mirai.core.models.compressed_weights.packed import packed_stream_io as io

    data = bytes(range(251)) * 256
    slots = (ctypes.c_ubyte * (2 * 8192))()
    calls = []

    def read_batch(handle, ops, count, fixed):
        calls.append((fixed, [(op.offset, op.length) for op in ops]))
        for op in ops:
            ctypes.memmove(op.buffer, data[op.offset:op.offset + op.length], op.length)
            op.result = op.length
        return 0

    bridge = mock.Mock(spec=[
        "mirai_uring_open", "mirai_uring_read", "mirai_uring_close", "mirai_uring_open_batched",
        "mirai_uring_fixed_slot", "mirai_uring_queue_depth", "mirai_uring_read_batch",
    ])
    bridge.mirai_uring_open_batched.return_value = 0
    bridge.mirai_uring_queue_depth.return_value = 2
    bridge.mirai_uring_fixed_slot.side_effect = lambda handle, slot: ctypes.addressof(slots) + slot * 8192
    bridge.mirai_uring_read_batch.side_effect = read_batch
    monkeypatch.setenv("MIRAI_PACKED_IO_URING_MODE", mode)
    monkeypatch.setenv("MIRAI_PACKED_IO_URING_LIBRARY", "mock")
    monkeypatch.setenv("MIRAI_PACKED_IO_URING_DEPTH", "2")
    monkeypatch.setattr(io.IoUringPackedShardReader, "_FIXED_BYTES", 8192)
    with mock.patch.object(io.DirectPackedShardReader, "__init__", return_value=None), mock.patch.object(
        io.ctypes, "CDLL", return_value=bridge
    ):
        reader = io.IoUringPackedShardReader(tmp_path)
    assert reader.mode == expected
    assert bridge.mirai_uring_open_batched.call_args.args[2] == (mode == "rolling_sqpoll")
    reader.fd = 3
    reader.alignment = SimpleNamespace(alignment_bytes=4096, file_size=len(data))
    requests = [(memoryview(bytearray(n)), off) for off, n in [(16384, 10000), (4098, 8), (2, 5), (3, 5)]]
    assert reader.readinto_batch(requests) == [12288, 4096, 4096, 0]
    assert calls == [(1, [(0, 8192)]), (0, [(16384, 12288)])]
    for target, offset in requests:
        assert bytes(target) == data[offset:offset + len(target)]


def test_packed_distance_reserves_demand_and_near_slots_and_retires_far():
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    loaded, released = [], []
    ring = PackedStreamPrefetchRing(3, inline=True)

    def offer(name, distance):
        return ring.submit(name, lambda: loaded.append(name) or name,
                           discard=released.append, lookahead_distance=distance)

    try:
        for bad in (-1, 3, True, "2"):
            with pytest.raises(ValueError, match="distance"):
                offer("invalid", bad)
        for i in range(10):
            assert offer(i, 2)
        assert not offer(10, 2)
        assert offer("near", 1)
        assert offer("demand", 0)
        assert loaded == [0, "near", "demand"]
        ring.cancel_lookahead()
        assert released == [0]
        assert ring.take("demand") == (True, "demand")
        assert ring.take("near") == (True, "near")
        snapshot = ring.snapshot()
        assert snapshot["prefetch_far_cancelled"] == 10
        assert snapshot["prefetch_cancelled_pending"] == 9
        assert snapshot["prefetch_far_outstanding"] == 0
        assert snapshot["prefetch_active"] == snapshot["prefetch_queued"] == 0
        assert offer("next", 0) and ring.take("next") == (True, "next")
    finally:
        ring.close()


@pytest.mark.parametrize("inline", [True, False])
def test_packed_discard_cannot_wait_on_its_own_claim(inline):
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(3, inline=inline)
    try:
        assert ring.submit("far", lambda: 1, discard=lambda _: ring.close(), lookahead_distance=2)
        with pytest.raises(RuntimeError, match="own discard callback"):
            ring.cancel_lookahead()
        stats = ring.snapshot()
        assert stats["prefetch_active"] == stats["prefetch_queued"] == 0
        assert ring.submit("current", lambda: 2)
        assert ring.take("current") == (True, 2)
    finally:
        ring.close()


@pytest.mark.parametrize("inline", [True, False])
def test_packed_close_waits_for_detached_cancellation(inline, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(3, inline=inline)
    entered, release, closing = threading.Event(), threading.Event(), threading.Event()
    wait = ring._drained.wait

    def observe_wait(*args, **kwargs):
        closing.set()
        return wait(*args, **kwargs)

    def discard(value):
        assert value == 1 and ring.snapshot()["prefetch_active"] == 1
        entered.set()
        assert release.wait(5)

    def close():
        ring.close()
        stats = ring.snapshot()
        closing.set()
        return stats

    monkeypatch.setattr(ring._drained, "wait", observe_wait)
    assert ring.submit("far", lambda: 1, discard=discard, lookahead_distance=2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        cancel = pool.submit(ring.cancel_lookahead)
        try:
            assert entered.wait(5)
            closed = pool.submit(close)
            assert closing.wait(5)
            assert not closed.done()
        finally:
            release.set()
        cancel.result(timeout=5)
        stats = closed.result(timeout=5)
    assert stats["prefetch_active"] == stats["prefetch_queued"] == 0


@pytest.mark.parametrize("inline", [True, False])
def test_packed_loader_cannot_wait_on_its_own_cancellation(inline, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(3, inline=inline)
    entered, detached, closing = threading.Event(), threading.Event(), threading.Event()
    released = []
    wait = ring._drained.wait

    def load():
        nonlocal loader_thread
        loader_thread = threading.current_thread()
        entered.set()
        assert closing.wait(5)
        assert ring._closed and ring._claimed == 1
        with pytest.raises(RuntimeError, match="loader callback"):
            ring.close()
        return 1

    def observe_wait(*args, **kwargs):
        if threading.current_thread() is loader_thread:
            pytest.fail("Loader waited on its own cancellation")
        closing.set()
        return wait(*args, **kwargs)

    loader_thread = None
    monkeypatch.setattr(ring._drained, "wait", observe_wait)
    if not inline:
        shutdown = ring._executor.shutdown

        def observe_shutdown(**kwargs):
            closing.set()
            return shutdown(**kwargs)

        monkeypatch.setattr(ring._executor, "shutdown", observe_shutdown)

    with ThreadPoolExecutor(max_workers=3) as pool:
        submitted = pool.submit(ring.submit, "far", load, discard=released.append, lookahead_distance=2)
        assert entered.wait(5)
        with ring._lock:
            future = ring._entries["far"].future
        result = future.result

        def observe_result():
            detached.set()
            return result()

        monkeypatch.setattr(future, "result", observe_result)
        cancel = pool.submit(ring.cancel_lookahead)
        assert detached.wait(5)
        closed = pool.submit(ring.close)
        assert submitted.result(timeout=5)
        cancel.result(timeout=5)
        closed.result(timeout=5)
    assert released == [1]
    stats = ring.snapshot()
    assert stats["prefetch_active"] == stats["prefetch_queued"] == 0


@pytest.mark.parametrize("inline", [True, False])
@pytest.mark.parametrize("operation", ["cancel_lookahead", "discard_many", "take"])
def test_packed_loader_cannot_wait_on_its_own_entry(inline, operation, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(3, inline=inline)
    entered, ready, rejected, closing = (threading.Event() for _ in range(4))
    released = []

    def check_rejection():
        with pytest.raises(RuntimeError, match="loader callback"):
            if operation == "cancel_lookahead":
                ring.cancel_lookahead()
            elif operation == "discard_many":
                ring.discard_many(["far"])
            else:
                ring.take("far")

    def load():
        entered.set()
        assert ready.wait(5)
        check_rejection()
        rejected.set()
        assert closing.wait(5)
        # Close has detached the entry but still waits for this loader.
        if operation == "take":
            assert ring.take("far") == (False, None)
        else:
            check_rejection()
        return 1

    with ThreadPoolExecutor(max_workers=2) as pool:
        submitted = pool.submit(ring.submit, "far", load, discard=released.append, lookahead_distance=2)
        assert entered.wait(5)
        with ring._lock:
            future = ring._entries["far"].future
        result = future.result
        wait_for_loader = future.exception if inline else ring._executor.shutdown

        def checked_result():
            assert future.done(), "Loader waited on its own future"
            return result()

        def observe_wait(**kwargs):
            closing.set()
            return wait_for_loader(**kwargs)

        monkeypatch.setattr(future, "result", checked_result)
        if inline:
            monkeypatch.setattr(future, "exception", observe_wait)
        else:
            monkeypatch.setattr(ring._executor, "shutdown", observe_wait)
        before = ring.snapshot()
        ready.set()
        try:
            if not rejected.wait(5):
                result(timeout=1)
                pytest.fail("Loader did not reject the nested wait")
            assert ring.snapshot() == before and ring._claimed == 0
        finally:
            closed = pool.submit(ring.close)
        assert submitted.result(timeout=5)
        closed.result(timeout=5)
    assert released == [1]
    stats = ring.snapshot()
    assert stats["prefetch_active"] == stats["prefetch_queued"] == ring._claimed == 0


def test_packed_distance_promotes_queued_and_active_without_reload():
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(3, inline=True)
    loaded = []
    try:
        for name in ("active", "pending"):
            assert ring.submit(name, lambda name=name: loaded.append(name) or name, lookahead_distance=2)
        assert ring.submit("pending", lambda: pytest.fail("duplicate near"), lookahead=True)
        assert ring.submit("active", lambda: pytest.fail("duplicate demand"))
        ring.cancel_lookahead()
        assert ring.take("pending") == (True, "pending")
        assert ring.take("active") == (True, "active")
        assert loaded == ["active", "pending"]
        assert ring.snapshot()["prefetch_promoted"] == 2
        assert ring.snapshot()["prefetch_queued"] == 0
    finally:
        ring.close()


def test_preloaded_mapping_distance_and_branch_cleanup():
    from mirai.core.models.compressed_weights.packed.packed_preload_ring import PrefetchedPreloadedPackedTensorMapping

    tensor = torch.arange(8).view(4, 2)
    with PrefetchedPreloadedPackedTensorMapping({"w": tensor}, prefetch_depth=3, pin_budget_bytes=None) as mapping:
        assert mapping.prefetch_slices_to_device("w", [0], device="cpu", lookahead=True, lookahead_distance=2)
        assert mapping.prefetch_slices_to_device("w", [0], device="cpu", lookahead=True)
        mapping.cancel_lookahead()
        assert torch.equal(mapping.get_slices_to_device("w", [0], device="cpu"), tensor[:1])
        assert mapping.prefetch_slices_to_device("w", [1], device="cpu", lookahead_distance=2)
        mapping.cancel_lookahead(minimum_distance=1)
        snapshot = mapping.snapshot()
        assert snapshot["prefetch_submitted"] == 2
        assert snapshot["prefetch_consumed"] == snapshot["prefetch_far_cancelled"] == 1
        assert snapshot["prefetch_active"] == snapshot["prefetch_queued"] == 0


def test_queued_demand_retires_farthest_completed_request_first():
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(4, inline=True)
    released = []
    try:
        for name, distance in (("current A", 0), ("far", 2), ("near", 1), ("current B", 0), ("current C", 0)):
            assert ring.submit(name, lambda name=name: name, discard=released.append, lookahead_distance=distance)
        assert ring.take("current C") == (False, None)
        assert released == ["far"]
        assert ring.take("far") == (False, None)
        for name in ("current A", "near", "current B"):
            assert ring.take(name) == (True, name)
    finally:
        ring.close()


def test_single_layer_promotion_counts_only_queued_requests():
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing

    ring = PackedStreamPrefetchRing(2, inline=True)
    try:
        for key in ("active", "queued"):
            assert ring.submit(key, lambda: 1, lookahead=True)
        assert ring.submit("active", lambda: 2)
        assert ring.snapshot().get("prefetch_promoted", 0) == 0
        assert ring.submit("queued", lambda: 2)
        assert ring.snapshot()["prefetch_promoted"] == 1
        assert ring.take("active") == ring.take("queued") == (True, 1)
    finally:
        ring.close()


def test_io_uring_opt_flags_parsing_fallback_and_sm120_probe(monkeypatch):
    from mirai.core.models.compressed_weights.packed.packed_stream_io import (
        IO_URING_OPT_FLAG_BITS,
        IoUringPackedShardReader,
        parse_io_uring_opt_flags,
        supports_sm120_dual_register,
    )

    assert parse_io_uring_opt_flags(()) == 0
    assert parse_io_uring_opt_flags("") == 0
    expected = IO_URING_OPT_FLAG_BITS["single_issuer"] | IO_URING_OPT_FLAG_BITS["coop_taskrun"]
    assert parse_io_uring_opt_flags(("single_issuer", "coop_taskrun")) == expected
    assert parse_io_uring_opt_flags("SINGLE_ISSUER, coop_taskrun") == expected
    with pytest.raises(ValueError, match="Unsupported io_uring opt flag"):
        parse_io_uring_opt_flags(("bogus_flag",))

    calls = []

    def open_batched_ex(handle_ptr, depth, sqpoll, hugepages, fixed_slots, slot_bytes, opt_flags):
        calls.append(("ex", int(fixed_slots), int(opt_flags)))
        return -errno.EINVAL

    def open_batched(handle_ptr, depth, sqpoll, hugepages, fixed_slots, slot_bytes):
        calls.append(("base", int(fixed_slots), 0))
        return 0

    reader = IoUringPackedShardReader.__new__(IoUringPackedShardReader)
    reader._bridge = SimpleNamespace(
        mirai_uring_open_batched_ex=open_batched_ex,
        mirai_uring_open_batched=open_batched,
        mirai_uring_fixed_slot=lambda _h, _s: 0,
        mirai_uring_queue_depth=lambda _h: 8,
        mirai_uring_read_batch=lambda _h, _o, _c, _f: 0,
    )
    reader._handle = ctypes.c_void_p()
    reader._batch_available = True
    reader._requested_opt_flags = expected
    reader._active_opt_flags = 0
    reader._opt_flags_fallback = False
    reader.mode = "batch"
    assert reader._open_batched(8) == 0
    assert reader._opt_flags_fallback is True
    assert reader._active_opt_flags == 0
    assert calls[0] == ("ex", 8, IO_URING_OPT_FLAG_BITS["coop_taskrun"])
    assert calls[1] == ("base", 8, 0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (12, 0))
    assert supports_sm120_dual_register() is True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (9, 0))
    assert supports_sm120_dual_register() is False


def test_io_uring_deferred_iopoll_eopnotsupp_probe_downgrades_preserving_other_flags(
    monkeypatch, tmp_path
):
    from mirai.core.models.compressed_weights.packed import packed_stream_io as io_mod

    path = tmp_path / "aligned.safetensors"
    path.write_bytes(b"\x00" * 8192)
    open_calls = []
    close_calls = []
    active_by_handle = {}
    next_handle = [100]

    def open_batched_ex(handle_ptr, depth, sqpoll, hugepages, fixed_slots, slot_bytes, opt_flags):
        next_handle[0] += 1
        h = next_handle[0]
        handle_ptr._obj.value = h
        active_by_handle[h] = int(opt_flags)
        open_calls.append(("ex", int(opt_flags)))
        return 0

    def open_batched(handle_ptr, depth, sqpoll, hugepages, fixed_slots, slot_bytes):
        next_handle[0] += 1
        h = next_handle[0]
        handle_ptr._obj.value = h
        active_by_handle[h] = 0
        open_calls.append(("base", 0))
        return 0

    def query_flags(handle):
        return active_by_handle.get(int(handle.value if hasattr(handle, "value") else handle), 0)

    def read_op(handle, fd, addr, nbytes, offset):
        h = int(handle.value if hasattr(handle, "value") else handle)
        if active_by_handle.get(h, 0) & io_mod.IO_URING_OPT_IOPOLL:
            return -getattr(errno, "EOPNOTSUPP", 95)
        return int(nbytes)

    def close_op(handle):
        h = int(handle.value if hasattr(handle, "value") else handle)
        close_calls.append(h)

    bridge = SimpleNamespace(
        mirai_uring_open=lambda _hp: 0,
        mirai_uring_close=close_op,
        mirai_uring_read=read_op,
        mirai_uring_open_batched_ex=open_batched_ex,
        mirai_uring_open_batched=open_batched,
        mirai_uring_active_opt_flags=query_flags,
        mirai_uring_fixed_slot=lambda _h, _s: 0,
        mirai_uring_queue_depth=lambda _h: 4,
        mirai_uring_read_batch=lambda _h, _o, _c, _f: 0,
    )

    def fake_direct_init(self, shard_path, *, persistent_wave_arena=False, zero_copy_reads=False):
        self.path = shard_path
        self.fd = 42
        self.alignment = SimpleNamespace(alignment_bytes=4096, file_size=8192)
        self._lock = threading.Lock()
        self.noatime = False
        self.random_advice = False
        self._persistent_wave_arena = bool(persistent_wave_arena)
        self._zero_copy_reads = bool(zero_copy_reads)
        self._wave_arena = None

    monkeypatch.setattr(io_mod.DirectPackedShardReader, "__init__", fake_direct_init)
    monkeypatch.setattr(io_mod.DirectPackedShardReader, "close", lambda self: None)
    monkeypatch.setattr(io_mod.ctypes, "CDLL", lambda _lib: bridge)
    monkeypatch.setenv("MIRAI_PACKED_IO_URING_LIBRARY", "mock_liburing.so")
    monkeypatch.setenv("MIRAI_PACKED_IO_URING_MODE", "batch")
    monkeypatch.setenv("MIRAI_PACKED_IO_URING_DEPTH", "4")

    reader = io_mod.IoUringPackedShardReader(
        path, opt_flags=("iopoll", "coop_taskrun"), dual_register_cuda=False
    )
    try:
        expected_req = io_mod.IO_URING_OPT_IOPOLL | io_mod.IO_URING_OPT_COOP_TASKRUN
        assert reader._requested_opt_flags == expected_req
        assert reader._active_opt_flags == io_mod.IO_URING_OPT_COOP_TASKRUN
        assert reader._opt_flags_fallback is True
        assert open_calls == [
            ("ex", expected_req),
            ("ex", io_mod.IO_URING_OPT_COOP_TASKRUN),
        ]
        assert len(close_calls) == 1
        bridge.mirai_uring_is_ready = lambda _: False
        reader._ensure_ready()
        assert open_calls[-1] == ("ex", io_mod.IO_URING_OPT_COOP_TASKRUN)
        assert reader._requested_opt_flags == expected_req
        assert reader._opt_flags_fallback
    finally:
        reader.close()


@pytest.fixture
def cpu_borrow_reader():
    from mirai.core.models.compressed_weights.packed.packed_stream_gds import KvikioGdsReader

    data = (torch.arange(16384, dtype=torch.int64) % 251).to(torch.uint8)

    class _FakeGdsHandle:
        def raw_read(self, buffer, *, size, file_offset):
            buffer[:size].copy_(data[file_offset:file_offset + size])
            return size

        def close(self):
            pass

    gds = KvikioGdsReader.__new__(KvikioGdsReader)
    gds._closed = False
    gds._allow_mock_device = True
    gds._compat_mode_active = True
    gds.batch_depth = 0
    gds._batch_backend = None
    gds._batch_fds = {}
    gds._batch_file_slots = {}
    gds._batch_lock = threading.Lock()
    gds._batch_stats = {"borrowed_zero_d2d_ops": 0}
    gds._drain_failed = False
    gds._quarantined_buffers = ()
    gds._lookahead_slots = 0
    gds._lookahead_lock = threading.Lock()
    gds._lookahead = None
    gds._speculative_slot = None
    gds._slot_bytes = 16384
    gds._raw_arena = False
    gds._arena = None
    gds._arena_lock = threading.Lock()
    gds._slot_device = None
    gds._slot_condition = threading.Condition()
    gds._borrowed_slots_by_thread = {}
    gds._files = {"shard": _FakeGdsHandle()}
    gds._file_sizes = {"shard": len(data)}
    gds._slots = [packed_stream_gds._GdsSlot()]
    gds._stats_lock = threading.Lock()
    gds._read_bytes = gds._read_ops = gds._async_ops = gds._requested_bytes = 0
    gds._overread_bytes = gds._trimmed_ops = gds._metadata_read_bytes = 0
    gds._read_seconds = 0.0
    gds._allocate_slot = lambda _index, _target: torch.empty(16384, dtype=torch.uint8)

    try:
        yield gds, data
    finally:
        gds.close()


def test_gds_borrow_device_zero_copy_and_wait_false_contention(cpu_borrow_reader):
    gds, data = cpu_borrow_reader
    with gds.borrow_device("shard", offset=17, nbytes=4100, device="cpu", wait=True) as transfer:
        assert transfer is not None
        slot = gds._slots[0]
        assert slot.busy is True
        assert slot.buffer is not None
        base_ptr = slot.buffer.data_ptr()
        end_ptr = base_ptr + slot.buffer.numel()
        assert base_ptr <= transfer.tensor.data_ptr() < end_ptr
        torch.testing.assert_close(transfer.tensor, data[17:17 + 4100], rtol=0, atol=0)
        with gds.borrow_device("shard", offset=4096, nbytes=4100, device="cpu", wait=False) as contended:
            assert contended is None
    assert gds._slots[0].busy is False


def test_prefetch_expert_tensors_all_formats_and_staging_pool_opt_in(monkeypatch):
    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import prefetch_expert_tensors
    from mirai.core.training.residency.tensor_residency import PinnedHostStagingPool

    calls = []

    class _Source:
        def prefetch_slices_to_device(self, name, indices, *, device, dtype=None):
            calls.append((name, tuple(indices), str(device), dtype))
            return True

    format_samples = [
        ("fp8", {"w1_fp8": "t.fp8", "w1_fp8_scale": "t.fp8_scale"}),
        ("fp8_blockwise", {"w1_codes": "t.codes", "w1_scales": "t.scales"}),
        ("mxfp8_e4m3", {"w1_codes": "t.codes", "w1_scales": "t.scales", "w1_global_scales": "t.g"}),
        ("nvfp4", {"w1_mx": "t.mx", "w1_mx_scale": "t.mxs", "w1_mx_global": "t.mxg"}),
        ("mxfp4", {"w1_codes": "t.codes", "w1_scales": "t.scales"}),
        ("int4", {"w1_codes": "t.codes", "w1_scales": "t.scales"}),
        ("gguf_q4_k", {"w1_gguf": "t.gguf"}),
        ("w4a8", {"w1_w4a8_packed": "t.p", "w1_w4a8_scale": "t.s"}),
        ("nf4", {"w1_nf4": "t.nf4", "w1_nf4_absmax": "t.a"}),
        ("int8", {"w1_int8": "t.i8", "w1_scale": "t.sc"}),
    ]
    for fmt, names in format_samples:
        calls.clear()
        count = prefetch_expert_tensors(
            _Source(),
            names,
            quant_format=fmt,
            keys=("w1",),
            expert_indices=[0, 2],
            device="cpu",
        )
        assert count == len(names), f"Format {fmt} expected {len(names)} prefetches, got {count}"

    # Verify PinnedHostStagingPool respects explicit opt-in kwargs without touching env.
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *args, **kwargs: torch.zeros(args[0], dtype=kwargs.get("dtype", torch.uint8)),
    )
    pool = PinnedHostStagingPool(4096, slots=2, write_combined=False, batch_copy=False)
    try:
        assert pool.write_combined is False
        assert pool.batch_copy_requested is False
    finally:
        pool.close()


def test_schema_io_optimization_flags_default_off_and_fail_closed():
    from mirai.config.schema import ConfigError, TrainingConfig

    cfg = TrainingConfig.from_dict({})
    assert cfg.memory.packed_stream_io_uring_flags == []
    assert cfg.memory.packed_stream_write_combined_staging is False
    assert cfg.memory.packed_stream_cuda_batch_copy is False
    assert cfg.memory.packed_stream_prefetch_depth == 0

    enabled = TrainingConfig.from_dict({
        "memory": {
            "packed_stream_io_uring_flags": ["single_issuer", "coop_taskrun"],
            "packed_stream_write_combined_staging": True,
            "packed_stream_cuda_batch_copy": True,
        },
    })
    assert enabled.memory.packed_stream_io_uring_flags == ["single_issuer", "coop_taskrun"]
    assert enabled.memory.packed_stream_write_combined_staging is True
    assert enabled.memory.packed_stream_cuda_batch_copy is True

    with pytest.raises(ConfigError, match="packed_stream_io_uring_flags"):
        TrainingConfig.from_dict({"memory": {"packed_stream_io_uring_flags": ["invalid_flag"]}})
    with pytest.raises(ConfigError, match="packed_stream_write_combined_staging"):
        TrainingConfig.from_dict({"memory": {"packed_stream_write_combined_staging": "yes"}})
    with pytest.raises(ConfigError, match="packed_stream_cuda_batch_copy"):
        TrainingConfig.from_dict({"memory": {"packed_stream_cuda_batch_copy": 1}})


def test_registered_ring_reuses_slots_and_recovers(monkeypatch):
    from mirai.core.models.compressed_weights.packed import packed_stream_windows as win

    api = mock.Mock()
    queue = []
    addresses = []
    handles = []
    failure = None
    delayed = False

    def query(caps):
        caps[:4] = [1, 64, 128, 0]
        return 0

    def create(version, flags, capacity, completions, out):
        handles.append(100 + len(handles))
        out._obj.value = handles[-1]
        return 0

    def register(ring, count, buffers, tag):
        addresses[:] = [buffers[i].address for i in range(count)]
        assert all(address % 4096 == 0 for address in addresses)
        queue.append((tag, 0, 0))
        return 0

    def read(ring, file, ref, size, offset, tag, flags):
        assert ring.value == handles[-1]
        address = addresses[ref.value] if ref.kind else ref.value
        ctypes.memset(address, offset // 4096, size)
        queue.insert(0, (tag, -1 if failure == "read" and tag == 1 else 0,
                         size - int(failure == "short")))
        return 0

    def submit(ring, count, timeout, out):
        nonlocal delayed
        if failure == "partial":
            queue.pop()
        if failure == "submit" and delayed:
            delayed = False
            return 0
        out._obj.value = len(queue)
        if failure == "cancel":
            raise InterruptedError("cancelled")
        if failure == "submit":
            delayed = True
            return -1
        return 0

    def pop(ring, out):
        if delayed:
            return 1
        if failure == "pop":
            return -1
        entry = out._obj
        entry.user_data, entry.result, entry.information = queue.pop(0)
        return 0

    def close(ring):
        if failure == "pop":
            queue.clear()
        assert not queue
        return 0

    for name, func in (("QueryIoRingCapabilities", query), ("CreateIoRing", create),
                       ("BuildIoRingRegisterBuffers", register), ("BuildIoRingReadFile", read),
                       ("SubmitIoRing", submit), ("PopIoRingCompletion", pop), ("CloseIoRing", close)):
        getattr(api, name).side_effect = func
    monkeypatch.setattr(win.ct, "WinDLL", lambda *a, **kw: api, raising=False)
    ring = win._RegisteredRing(2)

    def wave(direct=None):
        targets = [memoryview(bytearray(4096)) for _ in range(2)]
        assert ring.read_wave(19, [(targets[0], 4096), (targets[1], 8192)], direct=direct) == [4096, 4096]
        assert targets == [bytes([1]) * 4096, bytes([2]) * 4096]

    wave()
    wave()
    wave([True, False])
    assert len(handles) == api.BuildIoRingRegisterBuffers.call_count == 1
    api.CloseIoRing.assert_not_called()
    large = memoryview(bytearray(131072))
    assert ring.read_wave(19, [(large, 12288)]) == [len(large)]
    assert large == bytes([3]) * len(large)
    wave()
    assert len(handles) == 1 and api.BuildIoRingRegisterBuffers.call_count == 2
    for failure, error in (("cancel", InterruptedError), ("read", OSError), ("short", EOFError), ("submit", OSError),
                           ("partial", RuntimeError), ("pop", OSError)):
        with pytest.raises(error):
            wave()
        assert not queue
        failure = None
        wave()
    assert len(handles) == 5
    ring.close()
    ring.close()
    assert api.CloseIoRing.call_count == 5
    with pytest.raises(RuntimeError, match="closed"):
        wave()


def test_windows_ring_unavailable_falls_back_to_positional_io(monkeypatch, tmp_path):
    from mirai.core.models.compressed_weights.packed import packed_stream_windows as win

    kernel = mock.Mock()
    kernel.CreateFileW.return_value = 23
    monkeypatch.setenv("MIRAI_PACKED_IOCP_DEPTH", "0")
    monkeypatch.setenv("MIRAI_PACKED_IORING_DEPTH", "2")
    monkeypatch.setattr(win.ct, "WinDLL", lambda name, **kw: kernel if name == "kernel32" else object(),
                        raising=False)
    file = win.WindowsDirectFile(tmp_path / "aligned")
    assert file.depth == 0
    file.close()
    file.close()
    kernel.CloseHandle.assert_called_once_with(23)


@pytest.mark.parametrize("done", [True, False])
def test_gds_wave_reuse_fence(tmp_path, monkeypatch, done):
    from contextlib import nullcontext

    mapping, backend, _ = _mapping(tmp_path)
    reader = mapping._gds
    slot = reader._slots[0]
    slot.stream = mock.Mock()
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    events = [mock.Mock(), mock.Mock()]
    events[0].query.return_value = done
    monkeypatch.setattr(torch.cuda, "Event", mock.Mock(side_effect=events))
    shard = next(iter(reader._batch_file_slots))
    try:
        for index in range(2):
            start = 4096 + index
            transfer, = reader.read_batch_device([GdsBatchReadRequest(shard, start, 8)], device="cpu")
            events[index].record.assert_called_once_with(slot.stream)
            assert slot.d2d_event is events[index]
            assert bytes(transfer.tensor) == (tmp_path / "experts.safetensors").read_bytes()[start:start + 8]
        assert events[0].synchronize.call_count == int(not done)
        slot.stream.synchronize.assert_not_called()
        events[1].query.return_value = False
        backend.poll_error = OSError("poll failed")
        with pytest.raises(OSError):
            reader.read_batch_device([GdsBatchReadRequest(shard, 0, 8)], device="cpu")
        events[1].synchronize.assert_called_once()
        slot.stream.synchronize.assert_called_once()
    finally:
        mapping.close()
    assert slot.stream.synchronize.call_count == 2


@pytest.mark.parametrize("completion", ["short", "sync", "close", "wait"])
def test_gds_deferred_direct_read(tmp_path, monkeypatch, completion):
    from contextlib import nullcontext

    mapping, _, _ = _mapping(tmp_path)
    reader = mapping._gds
    reader.batch_depth = 0
    handle = mock.Mock()
    reader._files["x"] = handle
    reader._file_sizes["x"] = 4096
    stream = mock.Mock(cuda_stream=42)
    event = mock.Mock()
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda n, **kw: empty(n, dtype=torch.uint8))
    pending = handle.raw_read_async.return_value
    pending.check_bytes_done.return_value = 4096 - int(completion == "short")
    try:
        result = reader.read_device("x", offset=0, nbytes=4096, device="cuda:0")
        pending.check_bytes_done.assert_not_called()
        stream.synchronize.assert_not_called()
        buffer = handle.raw_read_async.call_args.args[0]
        assert buffer.data_ptr() == result.tensor.data_ptr()
        buffer.fill_(17)
        if completion == "short":
            with pytest.raises(EOFError):
                result.ready.synchronize()
        else:
            if completion == "close":
                reader.close()
            elif completion == "wait":
                result.ready.wait(stream)
                event.wait.assert_called_once_with(stream)
            else:
                event.query.return_value = False
                assert not result.ready.query()
                pending.check_bytes_done.assert_not_called()
                result.ready.synchronize()
            assert bytes(result.tensor) == bytes([17]) * 4096
        pending.check_bytes_done.assert_called_once()
    finally:
        mapping.close()
    handle.close.assert_called_once()


@pytest.mark.parametrize("wait", [True, False])
def test_gds_short_read_belongs_to_original_transfer(wait, cpu_borrow_reader):
    from unittest.mock import Mock

    pending = Mock()
    pending.check_bytes_done.return_value = 31
    event = Mock()
    event.query.return_value = False

    def validate(count):
        if count != 32:
            raise EOFError("short read")

    completion = packed_stream_gds._GdsCompletion(event, pending, None, validate)
    gds, data = cpu_borrow_reader
    gds._slots[0].completion = completion
    if not wait:
        with gds.borrow_device("shard", offset=0, nbytes=32, device="cpu", wait=False) as busy:
            assert busy is None
        pending.check_bytes_done.assert_not_called()
        with pytest.raises(EOFError):
            completion.check()
    event.query.return_value = True
    with gds.borrow_device("shard", offset=0, nbytes=32, device="cpu", wait=wait) as transfer:
        assert transfer is not None
        torch.testing.assert_close(transfer.tensor, data[:32])
    with pytest.raises(EOFError, match="short read"):
        completion.check()
    pending.check_bytes_done.assert_called_once_with()


@pytest.mark.parametrize("requested", [None, 128])
def test_batch_copy_staging_plan(requested):
    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

    store = object.__new__(StreamingPackedTensorMapping)
    store._cuda_batch_copy = True
    store._staging_capacity_bytes = requested
    store._pin_cap_bytes = 128
    store._staging_unavailable = False
    assert store._host_staging_plan() == (128, 4)
    store._pin_cap_bytes = 3
    assert store._host_staging_plan() == (3, 3)
    if requested is None:
        store._pin_cap_bytes = 128 << 20
        assert store._host_staging_plan() == (128 << 20, 4)
        store._cuda_batch_copy = False
        assert store._host_staging_plan() == (96 << 20, 3)


def test_staging_allocates_and_copies_in_requested_stream(monkeypatch):
    from contextlib import contextmanager
    from mirai.core.training.residency.tensor_residency import PinnedHostStagingPool

    class Stream:
        pass

    stream = Stream()
    active = []
    calls = []

    @contextmanager
    def scope(value):
        assert value is stream
        active.append(value)
        try:
            yield
        finally:
            active.pop()

    empty = torch.empty
    source = torch.arange(4, dtype=torch.uint8)
    target = empty(4, dtype=torch.uint8)
    with mock.patch.object(torch, "empty", side_effect=lambda n, **kw: empty(n, dtype=kw["dtype"])):
        pool = PinnedHostStagingPool(1024, slots=2, batch_copy=False)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", scope)
    monkeypatch.setattr(torch.cuda, "Event", mock.Mock())
    for module, name in ((torch, "empty"), (torch, "empty_like"), (torch.Tensor, "copy_")):
        method = getattr(module, name)

        def track(*args, original=method, **kwargs):
            if threading.current_thread() is threading.main_thread():
                calls.append(bool(active))
            return original(*args, **kwargs)
        monkeypatch.setattr(module, name, track)
    try:
        pool.copy_into([source], [target], stream=stream)
        pool.copy_coalesced_into([source], target, [0], stream=stream)
        pool.copy_to_device([source], device="cpu", stream=stream)
        pool.copy_coalesced_to_device([source], device="cpu", stream=stream)
        assert calls == [True] * 6
        for other in (None, object()):
            pool.copy_into([source], [target], stream=other)
        assert torch.equal(source, target)
    finally:
        pool.close()


def test_rolling_release_wakes_blocked_backlog():
    from mirai.core.models.compressed_weights.packed.packed_stream_io import RollingIoUringMissRing

    class Bridge:
        def open_rolling(self, **kwargs):
            return self

        def submit_one(self, handle, **op):
            self.op = op
            return 1

        def reap_cqes(self, handle, **kwargs):
            return [(self.op["user_data"], 4)]

    ring = RollingIoUringMissRing(bridge=Bridge(), slot_count=2, slot_bytes=4096)
    tickets = []
    try:
        for _ in range(2):
            tickets.append(ring.submit(fd=3, offset=0, read_bytes=4))
            tickets[-1].wait(timeout=2)
        waiting = threading.Event()
        wait = ring._state_changed.wait
        wakes = []

        def observe(timeout):
            assert 0 < timeout < 0.1
            waiting.set()
            wakes.append(wait(timeout))

        ring._state_changed.wait = observe
        tickets.append(ring.submit(fd=3, offset=0, read_bytes=4))
        assert waiting.wait(2)
        tickets[0].release()
        tickets[-1].wait(timeout=2)
        assert any(wakes)
        waiting.clear()
        blocked = ring.submit(fd=3, offset=0, read_bytes=4)
        assert waiting.wait(2)
        with pytest.raises(TimeoutError):
            blocked.wait(timeout=0)
        blocked.cancel()
        assert blocked._wait_settled(timeout=2)
        fence = threading.Event()
        tickets[1].release(fence=SimpleNamespace(query=fence.is_set))
        tickets.append(ring.submit(fd=3, offset=0, read_bytes=4))
        fence.set()
        tickets[-1].wait(timeout=2)
    finally:
        for ticket in tickets:
            ticket.release()
        ring.close()
