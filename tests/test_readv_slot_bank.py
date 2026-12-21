"""Contract tests for zero-copy io_uring READV slot bank and native victim selector."""

from __future__ import annotations

from pathlib import Path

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
