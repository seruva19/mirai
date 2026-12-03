"""CLI persistence and lineage contracts for offline PACT calibration."""

from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from mirai.core.models.compressed_weights.quantization.pact_gptq import (
    PactCalibrationArtifact,
    pact_calibration_fingerprint,
)
from scripts.tools import calibrate_pact_gptq


ROOT = Path(__file__).resolve().parents[5]
SCRIPT = ROOT / "scripts/tools/calibrate_pact_gptq.py"


def test_cli_saves_named_inputs_and_reloads_with_lineage(tmp_path):
    torch.manual_seed(44)
    weight = torch.randn(16, 16)
    activations = torch.randn(24, 16)
    capture = tmp_path / "capture.safetensors"
    output = tmp_path / "projection.pt"
    save_file({
        "block.2.experts.1.w1": weight,
        "block.2.experts.1.rows": activations,
        "weight": torch.zeros_like(weight),
        "activations": torch.ones_like(activations),
    }, str(capture))
    command = [
        sys.executable, str(SCRIPT), "--input", str(capture), "--output", str(output),
        "--weight-key", "block.2.experts.1.w1",
        "--activations-key", "block.2.experts.1.rows", "--damping-fraction", "0.02",
    ]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    state = torch.load(output, map_location="cpu", weights_only=True)
    source = pact_calibration_fingerprint(weight)
    calibration = pact_calibration_fingerprint(activations)
    artifact = PactCalibrationArtifact.from_state(
        state, expected_source_digest=source, expected_calibration_digest=calibration,
    )
    assert artifact.sample_count == 24
    assert artifact.damping_fraction == 0.02
    assert artifact.payload.meta.shape == (16, 16)
    with pytest.raises(ValueError, match="lineage"):
        PactCalibrationArtifact.from_state(
            state, expected_source_digest="0" * 64, expected_calibration_digest=calibration,
        )

    previous = output.read_bytes()
    second = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert second.returncode != 0
    assert "already exists" in second.stderr
    assert output.read_bytes() == previous


def test_cli_save_failure_does_not_publish_partial_state(tmp_path, monkeypatch):
    capture = tmp_path / "capture.safetensors"
    output = tmp_path / "projection.pt"
    save_file({"weight": torch.randn(16, 16), "activations": torch.randn(24, 16)}, str(capture))

    def fail_save(_state, handle):
        handle.write(b"partial")
        raise OSError("save failed")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="save failed"):
        calibrate_pact_gptq.main(["--input", str(capture), "--output", str(output)])
    assert not output.exists()
    assert set(tmp_path.iterdir()) == {capture}
