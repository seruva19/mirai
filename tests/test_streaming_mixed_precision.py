"""Contract tests for streaming mixed-precision calibration and host RAM budget checks."""

from __future__ import annotations

import pytest

from mirai.config.schema import ConfigError, MemoryConfig, TrainingConfig
from mirai.core.moe.calibration import precision
from mirai.core.training.residency import residency_plan


def test_streaming_precision_calibrator_and_budget_exports() -> None:
    assert hasattr(precision, "StreamingPrecisionCalibrator"), (
        "Expected StreamingPrecisionCalibrator in mirai.core.moe.calibration.precision"
    )
    assert hasattr(residency_plan, "estimate_model_payload_bytes"), (
        "Expected estimate_model_payload_bytes in residency_plan"
    )
    assert hasattr(residency_plan, "validate_host_ram_budget"), (
        "Expected validate_host_ram_budget in residency_plan"
    )


def test_streaming_budget_config_gate_reuses_existing_plan_path() -> None:
    mem = MemoryConfig()
    assert hasattr(mem, "expert_precision_plan_path")
    assert not hasattr(mem, "streaming_precision_plan_path"), (
        "Must reuse memory.expert_precision_plan_path instead of duplicating"
    )
    assert hasattr(mem, "require_disk_streaming_budget"), (
        "Missing default-off memory.require_disk_streaming_budget flag"
    )
    assert mem.require_disk_streaming_budget is False


def _make_expert_rows(module_name: str, expert_id: int, base_err: float = 0.01) -> list[precision.TensorPrecisionEvidence]:
    return [
        precision.TensorPrecisionEvidence(
            module_name=module_name,
            expert_id=expert_id,
            projection=proj,
            weight_numel=2048,
            format_error={"nvfp4": base_err, "gguf_iq2": base_err * 5.0},
            format_bytes={"nvfp4": 1024, "gguf_iq2": 512},
        )
        for proj in ("w1", "w2", "w3")
    ]


def test_legacy_tensor_precision_plan_round_trip_control(tmp_path) -> None:
    ev = _make_expert_rows("blocks.0.mlp", 0, 0.01) + _make_expert_rows("blocks.0.mlp", 1, 0.02)
    plan = precision.allocate_tensor_precision(
        ev,
        budget_bytes=4608,
        allowed_formats=("nvfp4", "gguf_iq2"),
        dataset_snapshot_id="ds-0",
        model_snapshot_id="m-0",
        config_snapshot_id="c-0",
        source_weight_fingerprint="fp-0",
    )
    path = tmp_path / "plan.json"
    plan.save(path)
    loaded = precision.load_precision_plan(path)
    assert loaded.schema_version == 2
    assert len(loaded.assignments) == len(plan.assignments)


def test_streaming_calibrator_sequential_shards_and_round_trip(tmp_path) -> None:
    shards = [tmp_path / "layer0.bin", tmp_path / "layer1.bin"]
    for p in shards:
        p.write_bytes(b"\x00")
    cal = precision.StreamingPrecisionCalibrator(
        formats=("nvfp4", "gguf_iq2"),
        dataset_snapshot_id="ds-s4",
        model_snapshot_id="m-s4",
        config_snapshot_id="c-s4",
        source_weight_fingerprint="fp-s4",
    )
    cal.calibrate_shards(
        shards,
        lambda path, _fmts: _make_expert_rows(f"blocks.{path.stem[-1]}.mlp", 0, 0.01),
    )
    assert cal.layers_seen == 2
    out = cal.save_plan(tmp_path / "stream_plan.json", budget_bytes=4608)
    loaded = precision.load_precision_plan(out)
    assert loaded.estimated_bytes <= 4608
    assert len(loaded.assignments) == 6
    with pytest.raises(ValueError):
        precision.StreamingPrecisionCalibrator(formats=("invalid_q0",))


def test_host_ram_budget_gate_independent_of_vram() -> None:
    est = residency_plan.estimate_model_payload_bytes(
        num_parameters=1_000_000,
        bits_per_weight=4.0,
        metadata_bytes=100_000,
        scales_bytes=50_000,
        padding_bytes=10_000,
        staging_bytes=200_000,
        os_headroom_bytes=140_000,
    )
    assert est.raw_payload_bytes == 500_000
    assert est.host_required_bytes == 1_000_000
    advisory = residency_plan.validate_host_ram_budget(
        est,
        available_host_ram_bytes=800_000,
        packed_state_preload="ram",
        require_disk_streaming_budget=False,
    )
    assert advisory["fits_host_ram"] is False
    assert advisory["requires_disk_streaming"] is True
    assert advisory["packed_state_preload"] == "ram"
    with pytest.raises(ValueError, match="Explicit disk streaming"):
        residency_plan.validate_host_ram_budget(
            est,
            available_host_ram_bytes=800_000,
            packed_state_preload="ram",
            require_disk_streaming_budget=True,
        )
    ok = residency_plan.validate_host_ram_budget(
        est,
        available_host_ram_bytes=800_000,
        packed_state_preload="off",
        require_disk_streaming_budget=True,
    )
    assert ok["packed_state_preload"] == "off"
