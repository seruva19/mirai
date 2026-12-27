"""Contract tests for zero-copy io_uring READV slot bank and native victim selector."""

from __future__ import annotations

from pathlib import Path

import pytest

from mirai.config.schema import MemoryConfig
from mirai.core.models.compressed_weights.packed import packed_stream_io


def test_readv_slot_bank_schema_defaults() -> None:
    mem = MemoryConfig()
    assert hasattr(mem, "packed_stream_readv_slot_bank"), "Missing memory.packed_stream_readv_slot_bank"
    assert hasattr(mem, "packed_stream_native_victim_select"), "Missing memory.packed_stream_native_victim_select"
    assert hasattr(mem, "packed_stream_caller_worker"), "Missing memory.packed_stream_caller_worker"
    assert mem.packed_stream_readv_slot_bank is False
    assert mem.packed_stream_native_victim_select is False
    assert mem.packed_stream_caller_worker is False


def test_readv_contiguous_run_splitter_and_slot_bank_exports() -> None:
    assert hasattr(packed_stream_io, "split_contiguous_read_runs"), (
        "Expected split_contiguous_read_runs helper in packed_stream_io"
    )
    assert hasattr(packed_stream_io, "PinnedSlotBank"), (
        "Expected PinnedSlotBank lifetime manager in packed_stream_io"
    )


def test_native_c_source_declares_readv_and_victim_selector() -> None:
    c_path = (
        Path(__file__).resolve().parent.parent
        / "mirai"
        / "core"
        / "models"
        / "compressed_weights"
        / "packed"
        / "packed_io_uring.c"
    )
    text = c_path.read_text(encoding="utf-8")
    assert "IORING_OP_READV" in text, "Expected IORING_OP_READV support in packed_io_uring.c"
    assert "mirai_select_victim" in text, "Expected mirai_select_victim in packed_io_uring.c"


def test_contiguous_run_splitter_and_slot_bank_lifecycle(tmp_path) -> None:
    import os
    import pytest

    extents = [
        packed_stream_io.ReadExtent("a", 0, 8),
        packed_stream_io.ReadExtent("b", 8, 8),
        packed_stream_io.ReadExtent("c", 24, 4),
    ]
    runs = packed_stream_io.split_contiguous_read_runs(extents, file_size=32)
    assert len(runs) == 2
    assert runs[0].file_offset == 0 and runs[0].total_bytes == 16
    assert runs[1].file_offset == 24 and runs[1].total_bytes == 4

    with pytest.raises(ValueError, match="Overlapping"):
        packed_stream_io.split_contiguous_read_runs([
            packed_stream_io.ReadExtent("a", 0, 10),
            packed_stream_io.ReadExtent("b", 8, 4),
        ])
    with pytest.raises(ValueError, match="exceeds file size"):
        packed_stream_io.split_contiguous_read_runs(extents, file_size=20)

    payload = bytes(range(32))
    path = tmp_path / "shard.bin"
    path.write_bytes(payload)
    bank = packed_stream_io.PinnedSlotBank(slot_count=2, slot_bytes=20)
    idx = bank.acquire_for_io()
    assert bank.state(idx) == packed_stream_io.SlotState.FILLING_IO
    with pytest.raises(RuntimeError):
        bank.begin_h2d(idx)

    fd = os.open(path, os.O_RDONLY | int(getattr(os, "O_BINARY", 0)))
    try:
        n = bank.read_runs_fallback(fd, idx, runs)
        assert n == 20
        assert bank.state(idx) == packed_stream_io.SlotState.READY
        view = bank.begin_h2d(idx)
        assert bank.state(idx) == packed_stream_io.SlotState.IN_USE_H2D
        assert bytes(view[:20]) == payload[:16] + payload[24:28]
        bank.release(idx)
        assert bank.state(idx) == packed_stream_io.SlotState.FREE

        idx2 = bank.acquire_for_io()
        with pytest.raises(OSError, match="Short read"):
            bank.mark_ready(idx2, bytes_read=4, expected_bytes=16)
        assert bank.state(idx2) == packed_stream_io.SlotState.FREE

        # Repeated cancel_or_fail(..., io_done=False) must NOT free slot until io_done=True or release().
        idx3 = bank.acquire_for_io()
        bank.cancel_or_fail(idx3, cancelled=True, io_done=False)
        assert bank.state(idx3) == packed_stream_io.SlotState.CANCELLED
        bank.cancel_or_fail(idx3, cancelled=True, io_done=False)
        assert bank.state(idx3) == packed_stream_io.SlotState.CANCELLED
        bank.cancel_or_fail(idx3, cancelled=True, io_done=True)
        assert bank.state(idx3) == packed_stream_io.SlotState.FREE

        with pytest.raises(IndexError):
            bank.mark_ready(-1, bytes_read=0, expected_bytes=0, expected_generation=0)
    finally:
        os.close(fd)


def test_uring_mixed_wave_dispatch():
    import ctypes
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock

    io = packed_stream_io
    reader = io.IoUringPackedShardReader.__new__(io.IoUringPackedShardReader)
    reader.fd = 3
    reader._handle = 7
    reader._queue_depth = 4
    reader._ring_lock = threading.Lock()
    reader._count_lock = threading.Lock()
    reader._batch_waves = reader._batch_ops = 0
    reader._fixed_slot_bytes = 0
    reader.mode = "batch"
    reader._batch_available = reader._zero_copy_reads = True
    reader.zero_copy_ops = reader.zero_copy_bytes = reader.zero_copy_fallbacks = 0
    reader.alignment = SimpleNamespace(alignment_bytes=4096, file_size=12288)
    data = bytes(x % 251 for x in range(12288))
    targets = [memoryview(io.allocate_aligned_uint8_tensor(4096).numpy()) for _ in range(2)]
    tail = memoryview(bytearray(13))

    def batch(handle, ops, count, fixed):
        for op in ops[:count]:
            ctypes.memmove(op.buffer, data[op.offset:op.offset + op.length], op.length)
            op.result = op.length
        return 0

    def readv(handle, fd, vectors, count, offset):
        assert (handle, fd, count, offset) == (7, 3, 3, 0)
        for idx, vector in enumerate(vectors):
            if idx < 2:
                assert vector.iov_base == io.buffer_address(targets[idx])
            else:
                assert vector.iov_base != io.buffer_address(tail)
            assert vector.iov_len == 4096
            ctypes.memmove(vector.iov_base, data[offset:offset + vector.iov_len], vector.iov_len)
            offset += vector.iov_len
        return offset

    reader._bridge = SimpleNamespace(mirai_uring_read_batch=Mock(side_effect=batch),
                                     mirai_uring_readv_contiguous=Mock(side_effect=readv))
    requests = [(targets[0], 0), (tail, 8201), (targets[1], 4096)]
    reader.readinto_batch(requests)
    assert (reader.zero_copy_ops, reader.zero_copy_fallbacks) == (2, 1)
    assert bytes(tail) == data[8201:8214]
    assert bytes(targets[0]) + bytes(targets[1]) == data[:8192]
    reader._fixed_slot_bytes = 4096
    reader._fixed_slots = 4
    scratch = memoryview(io.allocate_aligned_uint8_tensor(4096).numpy())
    reader._bridge.mirai_uring_fixed_slot = Mock(return_value=io.buffer_address(scratch))
    reader.readinto_batch(requests)
    reader._bridge.mirai_uring_fixed_slot.assert_called_once()
    assert (reader.zero_copy_ops, reader.zero_copy_fallbacks) == (4, 2)
    assert bytes(tail) == data[8201:8214]
    reader._readv_slot_bank = True
    tail[:] = bytes(len(tail))
    reader.readinto_batch(requests)
    reader._bridge.mirai_uring_readv_contiguous.assert_called_once()
    assert bytes(tail) == data[8201:8214]
    assert (reader.zero_copy_ops, reader.zero_copy_fallbacks) == (6, 3)


def test_uring_failed_submission_quiesces():
    src = Path(packed_stream_io.__file__).with_name("packed_io_uring.c").read_text()
    flush = src.split("static int flush_prepared(")[1].split("int mirai_uring_submit_batch")[0]
    rolling = src.split("int mirai_uring_submit_rolling(")[1].split("int mirai_uring_submit_one")[0]
    assert "state->inflight_ops +=" in flush
    assert "return flush_prepared(state, count)" in rolling
    assert "quiesce_failed" in flush
    drain = src.split("static int quiesce_failed(")[1].split("static int flush_prepared")[0]
    assert drain.index("state->ready = 0") < drain.index("io_uring_wait_cqe") < drain.index("io_uring_queue_exit")
    assert "state->inflight_ops--" in drain


def test_readv_fallback_parity_and_slot_retirement(monkeypatch):
    import os
    import threading
    from types import SimpleNamespace

    import pytest

    io = packed_stream_io
    reader = io.IoUringPackedShardReader.__new__(io.IoUringPackedShardReader)
    reader._bridge = SimpleNamespace()
    reader._ring_lock = threading.Lock()
    reader._count_lock = threading.Lock()
    reader.fd = 17
    reader._readv_slot_bank = True
    reader._batch_waves = 0
    reader.alignment = SimpleNamespace(alignment_bytes=4096)
    data = bytes(x % 251 for x in range(8192))
    dest = [memoryview(bytearray(23)) for _ in range(2)]
    windows = [io._PhysicalRead(k * 4096, 4096, [(9, dst)]) for k, dst in enumerate(dest)]

    def preadv(fd, views, offset):
        assert (fd, offset) == (17, 0)
        for k, view in enumerate(views):
            assert io.is_aligned_buffer(view, 4096)
            view[:] = data[4096 * k:4096 * (k + 1)]
        return 8192

    monkeypatch.setattr(os, "preadv", preadv, raising=False)
    assert reader._readv_runs(windows) == []
    assert [bytes(dst) for dst in dest] == [data[9:32], data[4105:4128]]
    bank = reader._readv_bank
    assert bank.state(0) == io.SlotState.FREE
    monkeypatch.setattr(os, "preadv", lambda *_: 23)
    with pytest.raises(EOFError):
        reader._readv_runs(windows)
    assert reader._readv_bank is bank and bank.state(0) == io.SlotState.FREE


def test_failed_ring_reopens_under_shared_lock():
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import Mock

    io = packed_stream_io
    reader = io.IoUringPackedShardReader.__new__(io.IoUringPackedShardReader)
    handle = ctypes.c_void_p(42)
    reader._handle = handle
    reader._queue_depth = 8
    reader.mode = "batch"
    closed = []
    reader._bridge = SimpleNamespace(
        mirai_uring_close=lambda h: closed.append(h.value),
        mirai_uring_is_ready=lambda h: h.value == 43,
    )

    def reopen(depth):
        assert depth == 8 and handle.value is None
        handle.value = 43
        return 0

    reader._open_batched = Mock(side_effect=reopen)
    shared = io.IoUringPackedShardReader.__new__(io.IoUringPackedShardReader)
    shared._handle = handle
    shared._ring_owner = reader
    shared._bridge = reader._bridge
    shared._ensure_ready()
    reader._ensure_ready()
    assert closed == [42] and shared._handle.value == 43
    reader._open_batched.assert_called_once()


def test_native_eviction_preserves_reserved_entries():
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from mirai.core.models.compressed_weights.packed.packed_stream_cache import PackedStreamHostCache

    def select(order, pinned, freq, count, fifo):
        assert (count, fifo, freq) == (2, 0, None)
        assert list(pinned[:2]) == [1, 0]
        return order[1]

    reader = packed_stream_io.IoUringPackedShardReader.__new__(packed_stream_io.IoUringPackedShardReader)
    reader._bridge = SimpleNamespace()
    assert reader.victim_selector() is None
    reader._bridge.mirai_select_victim = Mock(side_effect=select)
    cache = PackedStreamHostCache(8)
    cache.victim_selector = reader.victim_selector()
    keys = [("shard", "field", (n,)) for n in range(3)]
    for key in keys[:2]:
        assert cache.put(key, (torch.zeros(4, dtype=torch.uint8),))
    cache._reserved_counts[keys[0]] = 1
    assert cache.put(keys[2], (torch.zeros(4, dtype=torch.uint8),))
    assert list(cache._entries) == [keys[0], keys[2]]
    reader._bridge.mirai_select_victim.assert_called_once()


@pytest.mark.parametrize("flag", ["packed_stream_readv_slot_bank", "packed_stream_native_victim_select"])
def test_ring_flags_require_io_uring(flag):
    from mirai.config.schema import ConfigError

    with pytest.raises(ConfigError, match=flag):
        MemoryConfig(**{flag: True})
    assert getattr(MemoryConfig(packed_stream_backend="io_uring", **{flag: True}), flag)


@pytest.mark.parametrize("budget, failure", [(0, None), (126, None), (127, RuntimeError), (127, MemoryError), (127, None)])
def test_aligned_slot_pin_budget(monkeypatch, budget, failure):
    import torch

    empty = torch.empty
    attempts = []

    def allocate(size, **kwargs):
        if kwargs.pop("pin_memory", False):
            attempts.append(size)
            if failure:
                raise failure()
        return empty(size, **kwargs)

    monkeypatch.setattr(packed_stream_io, "pin_budget_bytes", lambda: budget)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "empty", allocate)
    bank = packed_stream_io.PinnedSlotBank(2, 64, alignment=64)
    assert attempts == ([127] * (2 if failure else 1) if budget >= 127 else [])
    for i in range(2):
        assert len(bank.buffer(i)) == 64
        assert packed_stream_io.is_aligned_buffer(bank.buffer(i), 64)


def test_failed_readv_quarantines_only_unsettled_bank(monkeypatch):
    import ctypes
    import errno
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock

    io = packed_stream_io
    monkeypatch.setattr(io, "_URING_DMA_QUARANTINE", [], raising=False)
    reader = object.__new__(io.IoUringPackedShardReader)
    reader._ring_lock = threading.Lock()
    reader._handle = ctypes.c_void_p(1)
    reader._FIXED_BYTES = 128
    reader.fd = 17
    reader._batch_waves = 0
    reader.alignment = SimpleNamespace(alignment_bytes=64)
    reader.mode = "batch"
    reader._queue_depth = 2
    reader._bridge = SimpleNamespace(
        mirai_uring_close=Mock(),
        mirai_uring_is_ready=Mock(side_effect=[True, True, True, False, False]),
        mirai_uring_readv_contiguous=Mock(side_effect=[-errno.EINVAL, -errno.EIO, 128]),
    )
    reader._open_batched = Mock(return_value=0)
    windows = [io._PhysicalRead(i * 64, 64, [(1, memoryview(bytearray(8)))]) for i in range(2)]
    with pytest.raises(OSError):
        reader._readv_runs(windows)
    bank = reader._readv_bank
    assert bank.state(0) == io.SlotState.FREE
    with pytest.raises(OSError):
        reader._readv_runs(windows)
    assert bank.state(0) == io.SlotState.ERROR
    assert reader._readv_bank is None and io._URING_DMA_QUARANTINE == [bank]
    assert reader._readv_runs(windows) == []
    reader._open_batched.assert_called_once_with(2)
    assert reader._readv_bank is not bank
