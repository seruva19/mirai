"""CPU contracts for heterogeneous scheduling and FP8 reference execution."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
import sys

import pytest
import torch

from mirai.core.models.compressed_weights.execution.fp8_cpu import NativeCpuFp8, reference_fp8_matmul
from mirai.core.models.compressed_weights.quantization.blockwise_fp8 import (
    dequantize_blockwise_fp8_weight,
    quantize_blockwise_fp8_weight,
)
from mirai.core.moe.runtime.hetero_cpu_gpu_balance import (
    HeteroExpertProfile,
    canonical_slot_reduce,
    load_hetero_expert_profile,
    plan_hetero_experts,
)


def profile() -> HeteroExpertProfile:
    return HeteroExpertProfile(
        schema="mirai.hetero_expert_profile.v1", gpu_name="fixture GPU", cpu_name="fixture CPU",
        expert_format="fp8", cpu_backend="torch_bf16", cpu_threads=1,
        projection_shapes=((4, 8), (4, 8), (8, 4)), expert_bytes=100,
        h2d_bytes_per_second=100.0, cpu_read_bytes_per_second=100.0,
        cpu_curve=((0, 0), (10, 1)), gpu_curve=((0, 0), (10, 0.1)),
        cpu_overhead_seconds=0.0, gpu_overhead_seconds=0.0, transfer_cpu_fraction=0.0,
        protocol="synthetic fixture; seconds and bytes are not measured hardware results",
    )


def _write_fp8_checkpoint_fixture(path, *, invalid_scales=False):
    from safetensors.torch import save_file

    from mirai.core.models.magi2_preview.packed_experts import MAGI2_PACKED_EXPERT_SCHEMA

    path.mkdir()
    buffers = {}
    shapes = {"W_gate": [2, 4, 8], "W_up": [2, 4, 8], "W_down": [2, 8, 4]}
    for key, shape in shapes.items():
        codes = torch.empty(shape, dtype=torch.uint8)
        codes[0].fill_(1)
        codes[1].fill_(2)
        buffers[f"{key}_codes"] = codes
        buffers[f"{key}_scales"] = torch.ones((2, 1, 1), dtype=torch.float32)
    if invalid_scales:
        buffers["W_gate_scales"][1, 0, 0] = 0
    save_file(buffers, str(path / "layer_000.safetensors"))
    spec = {"shard": "layer_000.safetensors", "num_groups": 2, "expert_shapes": shapes,
            "expert_dtypes": {key: "bfloat16" for key in shapes}, "buffers": sorted(buffers),
            "fused_gate_up": False}
    manifest = {"schema": MAGI2_PACKED_EXPERT_SCHEMA, "schema_version": 4, "quant_format": "fp8",
                "metadata": {}, "layers": {"block.moe": spec}}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_calibration_selects_and_validates_one_packed_checkpoint_group(tmp_path):
    from scripts.agent.calibrate_hetero_experts import _load_checkpoint_expert

    path = tmp_path / "packed"
    _write_fp8_checkpoint_fixture(path)
    first, first_source = _load_checkpoint_expert(path, "block.moe", 0, max_rows=16)
    second, second_source = _load_checkpoint_expert(path, "block.moe", 1, max_rows=16)
    assert first.num_groups == second.num_groups == 1
    assert first.expert_weight_shape("W_gate") == (1, 4, 8)
    assert torch.all(first.W_gate_codes == 1) and torch.all(second.W_gate_codes == 2)
    assert first_source["manifest_sha256"] == second_source["manifest_sha256"]
    assert first_source["group_payload_sha256"] != second_source["group_payload_sha256"]
    assert len(second_source["manifest_sha256"]) == len(second_source["group_payload_sha256"]) == 64
    assert second_source["physical_group"] == 1
    assert str(path) not in json.dumps(second_source)
    assert _load_checkpoint_expert(path, "block.moe", 1, max_rows=16)[1] == second_source
    with pytest.raises(ValueError, match="groups"):
        _load_checkpoint_expert(path, "block.moe", 2, max_rows=16)
    with pytest.raises(ValueError, match="layer"):
        _load_checkpoint_expert(path, "missing", 0, max_rows=16)


def test_calibration_rejects_invalid_selected_fp8_payload(tmp_path):
    from scripts.agent.calibrate_hetero_experts import _load_checkpoint_expert

    path = tmp_path / "packed"
    _write_fp8_checkpoint_fixture(path, invalid_scales=True)
    _load_checkpoint_expert(path, "block.moe", 0, max_rows=16)
    with pytest.raises(ValueError, match="scales"):
        _load_checkpoint_expert(path, "block.moe", 1, max_rows=16)


@pytest.mark.parametrize("mutation, message", [
    ("format", "uniform"), ("shape", "projection shapes"), ("oversized", "bounded"),
    ("inventory", "inventory"), ("shard", "shard"),
])
def test_calibration_rejects_unsupported_or_malformed_checkpoint(tmp_path, mutation, message):
    from scripts.agent.calibrate_hetero_experts import _load_checkpoint_expert

    path = tmp_path / "packed"
    manifest = _write_fp8_checkpoint_fixture(path)
    spec = manifest["layers"]["block.moe"]
    if mutation == "format":
        manifest["quant_format"] = "nf4"
    elif mutation == "shape":
        spec["expert_shapes"]["W_up"] = [2, 4, 7]
    elif mutation == "oversized":
        spec["expert_shapes"] = {"W_gate": [2, 4096, 4096], "W_up": [2, 4096, 4096],
                                 "W_down": [2, 4096, 4096]}
    elif mutation == "inventory":
        spec["buffers"][-1] = "unknown"
    else:
        spec["shard"] = "../layer_000.safetensors"
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _load_checkpoint_expert(path, "block.moe", 0, max_rows=16)


def test_calibration_timer_and_profile_output_contract(tmp_path, monkeypatch):
    from scripts.agent import calibrate_hetero_experts as calibration

    times = iter((0.0, 0.3, 1.0, 1.1, 2.0, 2.2))
    with monkeypatch.context() as timing:
        timing.setattr(calibration.time, "perf_counter", lambda: next(times))
        calls = []
        elapsed = calibration._median_seconds(lambda: calls.append(1), warmup=1, samples=3, gpu=False)
    assert elapsed == pytest.approx(0.2) and len(calls) == 4
    monkeypatch.setattr(calibration, "calibrate", lambda _args: profile())
    output = tmp_path / "profile.json"
    monkeypatch.setattr(sys, "argv", ["calibrate_hetero_experts.py", "--output", str(output)])
    assert calibration.main() == 0
    assert load_hetero_expert_profile(output) == profile()
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        calibration.main()
    assert output.read_bytes() == original


def test_calibration_rejects_mixed_source_modes_before_gpu_access(tmp_path, monkeypatch):
    from argparse import Namespace

    from scripts.agent import calibrate_hetero_experts as calibration

    def unexpected_gpu_check():
        pytest.fail("invalid source options must fail before touching CUDA")

    monkeypatch.setattr(calibration.torch.cuda, "is_available", unexpected_gpu_check)
    common = dict(rows="1,4", holdout_rows="2", input_width=None, hidden_width=None,
                  packed_state=tmp_path, layer="block.moe", group=0)
    with pytest.raises(ValueError, match="omit synthetic dimensions"):
        calibration.calibrate(Namespace(**{**common, "input_width": 4}))
    with pytest.raises(ValueError, match="both --layer and --group"):
        calibration.calibrate(Namespace(**{**common, "group": None}))
    with pytest.raises(ValueError, match="require --packed-state"):
        calibration.calibrate(Namespace(**{**common, "packed_state": None}))


def test_calibration_rejects_gpu_without_bf16_support(tmp_path, monkeypatch):
    from argparse import Namespace

    from scripts.agent import calibrate_hetero_experts as calibration

    monkeypatch.setattr(calibration.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(calibration.torch.cuda, "get_device_capability", lambda _device: (7, 5))
    args = Namespace(rows="1,4", holdout_rows="2", input_width=4, hidden_width=8,
                     packed_state=None, layer=None, group=None, warmup=1, samples=1, cpu_threads=1,
                     max_fit_relative_error=1.0, device="cuda:0", output=tmp_path / "profile.json")
    with pytest.raises(ValueError, match="SM80"):
        calibration.calibrate(args)


def test_prefix_search_handles_residency_ties_and_empty_groups():
    placement = plan_hetero_experts((1, 8, 2, 0), (False, False, False, False), profile())
    assert placement.transferred_gpu == (1,)
    assert set(placement.cpu) == {0, 2}
    assert placement.cached_gpu == ()
    cached = plan_hetero_experts((1, 8, 2, 0), (False, True, False, True), profile())
    assert cached.cached_gpu == (1,)
    assert not set(cached.cpu) & set(cached.transferred_gpu)
    assert set(cached.cpu + cached.cached_gpu + cached.transferred_gpu) == {0, 1, 2}
    tie = plan_hetero_experts((1, 1, 1), (False, False, False), profile())
    assert tie.transferred_gpu == tuple(sorted(tie.transferred_gpu))
    empty = plan_hetero_experts((0, 0), (False, True), profile())
    assert empty.cpu == empty.cached_gpu == empty.transferred_gpu == ()
    assert empty.predicted_seconds == 0


def test_profile_roundtrip_and_rejects_malformed_input(tmp_path):
    path = tmp_path / "profile.json"
    payload = asdict(profile())
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_hetero_expert_profile(path) == profile()
    payload["cpu_curve"] = [[0, 0], [1, -1]]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_hetero_expert_profile(path)
    with pytest.raises(ValueError):
        plan_hetero_experts((1, -1), (False, False), profile())
    with pytest.raises(ValueError):
        plan_hetero_experts((1,), (1,), profile())


def test_canonical_reduction_preserves_slot_order_and_gradients():
    values = torch.tensor([[[1e8], [-1e8], [1.0]]], requires_grad=True)
    scores = torch.ones((1, 3), requires_grad=True)
    result = canonical_slot_reduce(values, scores)
    assert result.item() == 1.0
    result.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))
    torch.testing.assert_close(scores.grad, values.detach().squeeze(-1))
    with pytest.raises(ValueError):
        canonical_slot_reduce(values, scores[:, :2])


def test_cpu_fp8_reference_handles_partial_blocks_and_host_known_temporal_misses():
    from mirai.core.moe.runtime.expert_feature_cache import ReferenceMaskedExpertExecutor, TemporalExpertFeatureCache
    from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLineage
    from mirai.core.training.residency.device_residency import DeviceResidencyPlanner

    torch.manual_seed(301)
    weight = torch.randn(7, 129)
    codes, scales, meta = quantize_blockwise_fp8_weight(weight)
    inputs = torch.randn(3, 7, dtype=torch.bfloat16)
    expected_weight = dequantize_blockwise_fp8_weight(codes, scales, meta, dtype=inputs.dtype, device=inputs.device)
    executor = ReferenceMaskedExpertExecutor(lambda _expert, x: reference_fp8_matmul(x, codes, scales), 129)
    output = executor.compute_misses(inputs, torch.tensor([0, 1, 0]), torch.tensor([True, False, True]))
    torch.testing.assert_close(output[[0, 2]], inputs[[0, 2]] @ expected_weight)
    assert torch.count_nonzero(output[1]) == 0
    cache = TemporalExpertFeatureCache(threshold=0.99, max_reuse_span=2, max_entries=1, max_bytes=8192,
                                      planner=DeviceResidencyPlanner(8192))
    cache.reset("clip")
    lineage = TemporalExpertLineage("clip", "model", "layer", "cond", "cpu", "weights", "slots")
    with torch.no_grad():
        first = cache.execute(lineage, step=0, inputs=inputs, expert_ids=torch.tensor([0, 1, 0]), executor=executor)
        second = cache.execute(lineage, step=1, inputs=inputs, expert_ids=torch.tensor([0, 2, 0]), executor=executor)
    torch.testing.assert_close(first, inputs @ expected_weight)
    torch.testing.assert_close(second, first)


@pytest.mark.skipif(not os.environ.get("MIRAI_CPU_FP8_LIBRARY"), reason="requires an explicitly built CPU library")
def test_native_cpu_fp8_agrees_with_reference():
    torch.manual_seed(302)
    inputs = torch.randn(3, 131, dtype=torch.bfloat16)
    codes, scales, _ = quantize_blockwise_fp8_weight(torch.randn(131, 135) * 0.1)
    native = NativeCpuFp8(os.environ["MIRAI_CPU_FP8_LIBRARY"])
    if not native.available:
        pytest.skip("CPU does not expose AVX-512F and FMA")
    actual = native.matmul(inputs, codes, scales)
    expected = reference_fp8_matmul(inputs, codes, scales)
    torch.testing.assert_close(actual, expected, rtol=0.06, atol=0.04)


def test_config_defaults_and_opt_in_require_profile():
    from mirai.config.schema import ConfigError, TrainingConfig
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEPolicyError,
        resolve_magi2_moe_execution,
    )
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy

    assert TrainingConfig.from_dict({}).memory.expert_cpu_offload_policy == "static_tokens"
    assert MoEOptimizationPolicy().expert_cpu_roofline_profile_path == ""
    with pytest.raises(ConfigError, match="requires a profile"):
        TrainingConfig.from_dict({"memory": {"expert_cpu_offload_policy": "roofline"}})
    with pytest.raises(ValueError, match="requires a profile"):
        MoEOptimizationPolicy(expert_cpu_offload_policy="roofline")
    opt_in = MoEOptimizationPolicy(expert_cpu_offload_policy="roofline",
                                   expert_cpu_roofline_profile_path="profile.json",
                                   moe_expert_autograd="segmented_recompute")
    with pytest.raises(Magi2GroupedMoEPolicyError, match="expert_cpu"):
        resolve_magi2_moe_execution(opt_in, quantized_experts=True, packed_stream_bound=False)
    assert resolve_magi2_moe_execution(opt_in, quantized_experts=True, packed_stream_bound=True) is not None
