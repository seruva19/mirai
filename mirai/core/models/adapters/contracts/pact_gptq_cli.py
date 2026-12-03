"""CLI persistence and lineage contracts for offline PACT calibration."""

from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.compressed_weights.quantization.pact_capture import PactExpertActivationCapture
from mirai.core.models.compressed_weights.quantization.pact_gptq import (
    PactCalibrationArtifact,
    pact_calibration_fingerprint,
)
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy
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


def _capture_host():
    host = CompressedGroupedExperts.from_empty(
        num_experts=2, quant_format="int8", expert_weight_access="active_dequant",
    )
    weights = {
        "w1": torch.stack((torch.eye(16), torch.eye(16) * 0.5)),
        "w3": torch.stack((torch.eye(16) * 0.25, torch.eye(16) * 0.75)),
        "w2": torch.stack((torch.eye(16), torch.eye(16) * 2)),
    }
    for key, weight in weights.items():
        host.load_dense_weight(key, weight)
    return host, weights


@pytest.mark.parametrize("projection", ["w1", "w3"])
def test_capture_duplicate_routes_budget_and_cli_lineage(tmp_path, projection):
    host, weights = _capture_host()
    tokens = torch.arange(1, 49, dtype=torch.float32).reshape(3, 16) / 32
    scores = torch.tensor([[0.0, 1.0], [0.4, 0.6], [0.2, 0.8]])
    first = torch.tensor([[1, 1], [0, 1], [0, 0]])
    second = torch.tensor([[0, 0], [0, 1], [1, 1]])
    capture = PactExpertActivationCapture(
        host, expert=1, projection=projection, source_weight=weights[projection][1], max_rows=4,
    )
    path = tmp_path / "inputs.safetensors"
    with torch.no_grad():
        expected = host.run_direct_routed(tokens, scores, first)
        with capture:
            actual = host.run_direct_routed(tokens, scores, first)
            host.run_direct_routed(tokens, scores, second)
            with pytest.raises(RuntimeError, match="exit successfully"):
                capture.export(path)
        torch.testing.assert_close(actual, expected)
    capture.export(path)
    saved = load_file(str(path))
    torch.testing.assert_close(saved["weight"], weights[projection][1])
    torch.testing.assert_close(saved["activations"], tokens[[0, 0, 1, 1]])
    with pytest.raises(FileExistsError):
        capture.export(path)
    with pytest.raises(RuntimeError, match="single-use"):
        with capture:
            pass
    output = tmp_path / "state.pt"
    calibrate_pact_gptq.main(["--input", str(path), "--output", str(output)])
    state = torch.load(output, map_location="cpu", weights_only=True)
    artifact = PactCalibrationArtifact.from_state(
        state,
        expected_source_digest=pact_calibration_fingerprint(weights[projection][1]),
        expected_calibration_digest=pact_calibration_fingerprint(saved["activations"]),
    )
    assert artifact.sample_count == 4


def test_capture_down_projection_observes_hidden_inputs(tmp_path):
    host, weights = _capture_host()
    tokens = torch.arange(1, 49, dtype=torch.float32).reshape(3, 16) / 32
    indices = torch.tensor([[1, 1], [0, 1], [1, 0]])
    scores = torch.ones_like(indices, dtype=torch.float32)
    capture = PactExpertActivationCapture(
        host, expert=1, projection="w2", source_weight=weights["w2"][1], max_rows=3,
    )
    with torch.no_grad(), capture:
        host.run_direct_routed(tokens, scores, indices)
    capture.export(tmp_path / "down.safetensors")
    rows = tokens[[0, 0, 1]]
    gate = host._dequantize_expert("w1", 1, dtype=rows.dtype, device=rows.device)
    up = host._dequantize_expert("w3", 1, dtype=rows.dtype, device=rows.device)
    expected = F.silu(F.linear(rows, gate)) * F.linear(rows, up)
    saved = load_file(str(tmp_path / "down.safetensors"))
    torch.testing.assert_close(saved["activations"], expected)
    torch.testing.assert_close(saved["weight"], weights["w2"][1])


@pytest.mark.parametrize("bypass", [
    lambda host, x, scores, indices: host.run_for_loop(x, torch.tensor([2, 1])),
    lambda host, x, scores, indices: host.run_batched(x, torch.tensor([2, 1])),
    lambda host, x, scores, indices: host.grouped_linear("w1", x, offsets=torch.tensor([2, 3])),
    lambda host, x, scores, indices: host.batched_linear("w1", x),
    lambda host, x, scores, indices: host.megablocks_linear("w1", x, counts=torch.tensor([2, 1]), grouped_gemm_ops=None),
    lambda host, x, scores, indices: host.run_megablocks_grouped(x, torch.tensor([2, 1]), grouped_gemm_ops=None),
    lambda host, x, scores, indices: host.run_direct_routed_flashinfer(x, scores, indices),
    lambda host, x, scores, indices: host.run_direct_routed_rotated_int8(x, scores, indices),
    lambda host, x, scores, indices: host.run_direct_routed_w4a8(x, scores, indices),
    lambda host, x, scores, indices: host.run_expert_choice_routed(x, scores, indices, tokens_per_sample=3),
    lambda host, x, scores, indices: host.evaluate_all_experts(x),
    lambda host, x, scores, indices: host.w1,
])
def test_capture_rejects_bypassed_execution_even_after_valid_rows(tmp_path, bypass):
    host, weights = _capture_host()
    capture = PactExpertActivationCapture(
        host, expert=1, projection="w1", source_weight=weights["w1"][1], max_rows=4,
    )
    x = torch.ones(3, 16)
    indices = torch.tensor([[1], [0], [1]])
    scores = torch.ones(3, 1)
    with torch.no_grad(), capture:
        host.run_direct_routed(x, scores, indices)
        with pytest.raises(RuntimeError, match="direct per-expert"):
            bypass(host, x, scores, indices)
    with pytest.raises(RuntimeError, match="exit successfully"):
        capture.export(tmp_path / "invalid.safetensors")


def test_capture_empty_and_mutated_source_fail_closed(tmp_path):
    host, weights = _capture_host()
    capture = PactExpertActivationCapture(
        host, expert=1, projection="w1", source_weight=weights["w1"][1], max_rows=4,
    )
    with torch.no_grad(), capture:
        host.run_direct_routed(torch.ones(2, 16), torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.long))
    with pytest.raises(ValueError, match="no activation rows"):
        capture.export(tmp_path / "empty.safetensors")

    capture = PactExpertActivationCapture(
        host, expert=1, projection="w1", source_weight=weights["w1"][1], max_rows=4,
    )
    with torch.no_grad(), capture:
        host.run_direct_routed(torch.ones(2, 16), torch.ones(2, 1), torch.ones(2, 1, dtype=torch.long))
        host.w1_int8.add_(1)
        with pytest.raises(RuntimeError, match="owner tensors changed"):
            host.run_direct_routed(torch.ones(2, 16), torch.ones(2, 1), torch.ones(2, 1, dtype=torch.long))
    with pytest.raises(RuntimeError, match="exit successfully"):
        capture.export(tmp_path / "mutated.safetensors")


def test_capture_rejects_reference_override_and_invalid_selection(tmp_path):
    host, weights = _capture_host()
    with pytest.raises(ValueError, match="expert index"):
        PactExpertActivationCapture(host, expert=2, projection="w1", source_weight=weights["w1"][0], max_rows=4)
    with pytest.raises(ValueError, match="max_rows"):
        PactExpertActivationCapture(host, expert=0, projection="w1", source_weight=weights["w1"][0], max_rows=16385)
    with pytest.raises(ValueError, match="source weight"):
        PactExpertActivationCapture(host, expert=0, projection="w1", source_weight=torch.ones(16, 32), max_rows=4)
    capture = PactExpertActivationCapture(
        host, expert=0, projection="w1", source_weight=weights["w1"][0], max_rows=4,
    )
    with torch.no_grad(), capture:
        with pytest.raises(RuntimeError, match="direct per-expert"):
            host.run_direct_routed(torch.ones(2, 16), torch.ones(2, 1),
                                   torch.zeros(2, 1, dtype=torch.long), _force_reference=True)
    with pytest.raises(RuntimeError, match="exit successfully"):
        capture.export(tmp_path / "override.safetensors")


@pytest.mark.parametrize("mode", ["batched", "native"])
def test_capture_rejects_alternative_direct_dispatch(tmp_path, mode):
    host, weights = _capture_host()
    if mode == "batched":
        host.set_expert_weight_access_policy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2)
    policy = MoEOptimizationPolicy(
        moe_gemm_backend_forward="grouped_fp8_fp4_ref" if mode == "native" else ""
    )
    capture = PactExpertActivationCapture(
        host, expert=0, projection="w1", source_weight=weights["w1"][0], max_rows=4,
    )
    with torch.no_grad(), active_moe_optimization_policy(policy), capture:
        with pytest.raises(RuntimeError, match="direct per-expert"):
            host.run_direct_routed(torch.ones(2, 16), torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.long))
    with pytest.raises(RuntimeError, match="exit successfully"):
        capture.export(tmp_path / "alternative.safetensors")


def test_capture_detaches_and_invalidates_on_scope_exception(tmp_path):
    host, weights = _capture_host()
    capture = PactExpertActivationCapture(
        host, expert=0, projection="w1", source_weight=weights["w1"][0], max_rows=4,
    )
    with pytest.raises(ValueError, match="interrupted"):
        with torch.no_grad(), capture:
            host.run_direct_routed(torch.ones(2, 16), torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.long))
            raise ValueError("interrupted")
    assert host._pact_calibration_capture is None
    with pytest.raises(RuntimeError, match="exit successfully"):
        capture.export(tmp_path / "interrupted.safetensors")


def test_capture_snapshots_supplied_source_and_detects_later_owner_changes(tmp_path):
    host, weights = _capture_host()
    original = weights["w1"][0].clone()
    capture = PactExpertActivationCapture(
        host, expert=0, projection="w1", source_weight=weights["w1"][0], max_rows=4,
    )
    weights["w1"][0].zero_()
    with torch.no_grad(), capture:
        host.run_direct_routed(torch.ones(2, 16), torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.long))
    capture.export(tmp_path / "source.safetensors")
    torch.testing.assert_close(load_file(str(tmp_path / "source.safetensors"))["weight"], original)
    host.w3_int8.add_(1)
    with pytest.raises(RuntimeError, match="owner tensors changed"):
        capture.export(tmp_path / "changed.safetensors")
