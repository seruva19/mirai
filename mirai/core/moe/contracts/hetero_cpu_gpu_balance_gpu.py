"""Remote CUDA contracts for heterogeneous expert execution."""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import asdict, replace

import pytest
import torch

from mirai.core.moe.contracts.hetero_cpu_gpu_balance import (
    _bound_checkpoint_pipeline, _roofline_policy, _write_fp8_checkpoint_fixture, profile,
)
from mirai.core.moe.runtime.hetero_cpu_gpu_balance import canonical_slot_reduce, load_hetero_expert_profile


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
@pytest.mark.parametrize("training", [False, True])
def test_checkpoint_calibration_writes_loadable_measured_profile(tmp_path, monkeypatch, training):
    from scripts.agent import calibrate_hetero_experts as calibration

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("BF16 requires SM80+")
    path = tmp_path / "packed"
    _write_fp8_checkpoint_fixture(path)
    output = tmp_path / "profile.json"
    monkeypatch.setattr(sys, "argv", [
        "calibrate_hetero_experts.py", "--device", str(device), "--packed-state", str(path),
        "--layer", "block.moe", "--group", "1", "--rows", "1,4,16", "--holdout-rows", "2,8",
        "--warmup", "1", "--samples", "3", "--cpu-threads", "1",
        "--max-fit-relative-error", "10", "--output", str(output),
        *(["--training-lora-rank", "2"] if training else []),
    ])
    previous_threads = torch.get_num_threads()
    assert calibration.main() == 0
    assert torch.get_num_threads() == previous_threads
    result = load_hetero_expert_profile(output)
    if training:
        assert result.training_lora_rank == 2
        assert [point[0] for point in result.training_seconds] == [1, 2, 4, 8, 16]
    protocol = json.loads(result.protocol)
    _, source = calibration._load_checkpoint_expert(path, "block.moe", 1, max_rows=16)
    assert protocol["source"] == source
    assert result.expert_format == "fp8" and result.projection_shapes == ((4, 8), (4, 8), (8, 4))
    assert result.expert_bytes == protocol["h2d_bytes"] == 108
    assert protocol["h2d_seconds"] > 0 and result.h2d_bytes_per_second > 0
    assert len(result.cpu_curve) == len(result.gpu_curve) == 4
    assert result.cpu_curve[-1][1] > 0 and result.gpu_curve[-1][1] > 0
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        calibration.main()
    assert output.read_bytes() == original


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_checkpoint_profile_binds_to_streamed_magi_expert_execution(tmp_path):
    from mirai.core.models.magi2_preview.grouped_moe import _hybrid_expert_features
    from scripts.agent.calibrate_hetero_experts import _load_checkpoint_expert

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("BF16 requires SM80+")
    packed = tmp_path / "packed"
    _write_fp8_checkpoint_fixture(packed)
    _, source = _load_checkpoint_expert(packed, "block.moe", 1, max_rows=16)
    measured = replace(profile(), gpu_name=torch.cuda.get_device_name(device),
                       cpu_name=platform.processor() or platform.machine(), cpu_threads=torch.get_num_threads(),
                       expert_bytes=108, protocol=json.dumps({"source": source}))
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(asdict(measured)), encoding="utf-8")
    pipeline, layer = _bound_checkpoint_pipeline(packed)
    store = pipeline._expert_stores["block.moe"]
    try:
        pipeline.configure_moe_optimization_policy(_roofline_policy(path))
        backend = layer._mirai_moe_kernel_backend
        assert backend.cpu_roofline_profile == measured
        x = torch.randn(4, 1, 4, dtype=torch.bfloat16, device=device)
        rows = torch.arange(4, device=device)
        offsets = torch.tensor([2, 4], dtype=torch.int32, device=device)
        with torch.inference_mode():
            actual = backend.branch_features(layer, x, rows, offsets, "bmm", "bmm")
            reference = _hybrid_expert_features(
                x.reshape(4, 4), offsets, store, cpu_max_tokens=0, forward_backend="bmm",
                dx_backend="bmm", activation_backend="torch",
            )
        torch.testing.assert_close(actual, reference, rtol=0.03, atol=0.01)
        broken = {**source, "group_payload_sha256": "0" * 64}
        path.write_text(json.dumps(asdict(replace(measured, protocol=json.dumps({"source": broken})))),
                        encoding="utf-8")
        with pytest.raises(ValueError, match="payload fingerprint"):
            pipeline.configure_moe_optimization_policy(_roofline_policy(path))
        assert layer._mirai_moe_kernel_backend is backend
    finally:
        store._packed_range_reader.reader.close()


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_mixed_and_gpu_experts_preserve_rows_and_input_gradients():
    from mirai.core.models.magi2_preview.grouped_moe import _hybrid_expert_features
    from mirai.core.models.magi2_preview.quantized_experts import Magi2PackedExpertStore

    torch.manual_seed(303)
    device = torch.device("cuda", torch.cuda.current_device())
    store = Magi2PackedExpertStore(num_groups=3, quant_format="fp8")
    for key, shape in (("W_gate", (3, 4, 8)), ("W_up", (3, 4, 8)), ("W_down", (3, 8, 4))):
        store.quantize_dense(key, torch.randn(shape) * 0.1)
    offsets = torch.tensor([1, 9, 11], device=device, dtype=torch.int32)
    initial = torch.randn(11, 4, device=device)
    x_mixed = initial.detach().clone().requires_grad_()
    x_gpu = initial.detach().clone().requires_grad_()
    kwargs = dict(cpu_max_tokens=0, forward_backend="bmm", dx_backend="bmm", activation_backend="torch")
    mixed = _hybrid_expert_features(x_mixed, offsets, store, roofline_profile=profile(), **kwargs)
    all_gpu = _hybrid_expert_features(x_gpu, offsets, store, **kwargs)
    torch.testing.assert_close(mixed, all_gpu, rtol=5e-3, atol=1e-4)
    mixed.square().sum().backward()
    all_gpu.square().sum().backward()
    torch.testing.assert_close(x_mixed.grad, x_gpu.grad, rtol=5e-3, atol=1e-4)


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_canonical_reduction_is_exact_for_identical_expert_values_across_placements():
    device = torch.device("cuda", torch.cuda.current_device())
    features = torch.arange(10 * 4 * 3, device=device, dtype=torch.float32).reshape(10, 4, 3) / 8
    scores = torch.tensor([[0.5, 0.25, 0.125, 0.125]] * 10, device=device)
    expected = canonical_slot_reduce(features, scores)
    for resident in (2, 5, 10):
        # Identical expert values are a precondition for an exact comparison.
        host = features.detach().cpu().to(device)
        supplied = torch.cat((features[:resident], host[resident:]), dim=0)
        assert torch.equal(canonical_slot_reduce(supplied, scores), expected)
