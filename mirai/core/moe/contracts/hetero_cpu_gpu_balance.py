"""CPU contracts for heterogeneous scheduling and FP8 reference execution."""

from __future__ import annotations

from dataclasses import asdict, replace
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
    TrainingExpertProfile,
    canonical_slot_reduce,
    hetero_checkpoint_source,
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


def _write_fp8_checkpoint_fixture(path, *, invalid_scales=False, second_code=2):
    from safetensors.torch import save_file

    from mirai.core.models.magi2_preview.packed_experts import MAGI2_PACKED_EXPERT_SCHEMA

    path.mkdir()
    buffers = {}
    shapes = {"W_gate": [2, 4, 8], "W_up": [2, 4, 8], "W_down": [2, 8, 4]}
    for key, shape in shapes.items():
        codes = torch.empty(shape, dtype=torch.uint8)
        codes[0].fill_(1)
        codes[1].fill_(second_code)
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


def _bound_checkpoint_pipeline(path, *, cache_bytes=0):
    from mirai.core.models.magi2_preview.packed_experts import load_magi2_nf4_packed_state
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig

    layer = CoreMultiHeadMoE(CoreMultiHeadMoEConfig(
        hidden_size=4, num_heads=1, num_experts=2, top_k=1, expert_intermediate_size=8,
        num_layers=1, params_dtype=torch.bfloat16, score_func="sigmoid", route_norm=True, route_scale=4.9,
    ))
    transformer = torch.nn.Module()
    transformer.block = torch.nn.Module()
    transformer.block.moe = layer
    stores = load_magi2_nf4_packed_state(path, transformer, blocksize=64, quant_format="fp8",
                                         range_read_backend="staged", stream_cache_bytes=cache_bytes)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = transformer
    pipeline._expert_stores = stores
    pipeline._cpu_expert_max_tokens = 0
    pipeline._stream_expert_artifact = True
    pipeline._packed_expert_state_path = str(path)
    pipeline._packed_stream_backend = "staged"
    return pipeline, layer


def _write_roofline_profile(path, protocol):
    path.write_text(json.dumps(asdict(replace(profile(), protocol=protocol))), encoding="utf-8")


def _roofline_policy(path):
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy

    return MoEOptimizationPolicy(expert_cpu_offload_policy="roofline",
                                 expert_cpu_roofline_profile_path=str(path),
                                 moe_expert_autograd="segmented_recompute")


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


def test_checkpoint_profile_verifies_the_bound_reader_before_policy_attachment(tmp_path, monkeypatch):
    from mirai.core.models.magi2_preview.quantized_experts import MAGI2_NF4_STORE_ATTR
    from scripts.agent.calibrate_hetero_experts import _load_checkpoint_expert

    bound, other = tmp_path / "bound", tmp_path / "other"
    _write_fp8_checkpoint_fixture(bound)
    _write_fp8_checkpoint_fixture(other, second_code=3)
    _, correct = _load_checkpoint_expert(bound, "block.moe", 1, max_rows=16)
    _, incorrect = _load_checkpoint_expert(other, "block.moe", 1, max_rows=16)
    pipeline, layer = _bound_checkpoint_pipeline(bound)
    pipeline._packed_expert_state_path = str(other)
    attached, reads = [], []
    monkeypatch.setattr(pipeline, "_attach_moe_execution", lambda: attached.append(pipeline._cpu_roofline_profile))
    view = pipeline._expert_stores["block.moe"]._packed_range_reader
    get_slice = view.get_slice

    def record_slice(name, group):
        reads.append((name, group))
        return get_slice(name, group)

    monkeypatch.setattr(view, "get_slice", record_slice)
    path = tmp_path / "profile.json"
    try:
        _write_roofline_profile(path, json.dumps({"source": correct}))
        pipeline.configure_moe_optimization_policy(_roofline_policy(path))
        assert len(attached) == 1
        assert set(reads) == {(f"{key}_{suffix}", 1) for key in ("W_gate", "W_up", "W_down")
                              for suffix in ("codes", "scales")}
        assert len(reads) == 6
        for bad, message in (
            ({**correct, "manifest_sha256": "0" * 64}, "manifest fingerprint"),
            (incorrect, "payload fingerprint"),
            ({**correct, "physical_group": 0}, "payload fingerprint"),
            ({**correct, "physical_group": 2}, "physical group"),
            ({**correct, "layer": "missing"}, "layer"),
        ):
            _write_roofline_profile(path, json.dumps({"source": bad}))
            with pytest.raises(ValueError, match=message):
                pipeline.configure_moe_optimization_policy(_roofline_policy(path))
        assert len(attached) == 1
        setattr(layer, MAGI2_NF4_STORE_ATTR, None)
        _write_roofline_profile(path, json.dumps({"source": correct}))
        with pytest.raises(ValueError, match="bound packed artifact"):
            pipeline.configure_moe_optimization_policy(_roofline_policy(path))
    finally:
        view.reader.close()


@pytest.mark.parametrize("protocol", [
    "old free-form hardware measurement",
    "[benchmark] legacy measurement",
    '{"rows":[1,4],"samples":3}',
    '{"source":{"kind":"synthetic","seed":813}}',
])
def test_legacy_and_synthetic_protocols_do_not_require_checkpoint_io(tmp_path, monkeypatch, protocol):
    path = tmp_path / "profile.json"
    _write_roofline_profile(path, protocol)
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._cpu_expert_max_tokens = 0
    pipeline._stream_expert_artifact = True
    pipeline._packed_expert_state_path = "bound"
    pipeline._packed_stream_backend = "staged"
    monkeypatch.setattr(pipeline, "_attach_moe_execution", lambda: None)
    pipeline.configure_moe_optimization_policy(_roofline_policy(path))
    assert pipeline._cpu_roofline_profile.protocol == protocol


@pytest.mark.parametrize("protocol", [
    '{"source":{"kind":"packed_checkpoint_group"',
    '{"source":{"kind":"packed_checkpoint_group"}}',
    '{"source":{"kind":"packed_checkpoint_group","kind":"synthetic"}}',
    '{"source":{"kind":"synthetic","manifest_sha256":"abc"}}',
    '{"source":null}',
    '{"source":{"kind":"unknown"}}',
    '{"manifest_sha256":"abc"}',
    '[{"kind":"packed_checkpoint_group"}]',
    '{"source":{"kind":"packed_checkpoint_group","layer":"x","physical_group":true,'
    '"manifest_sha256":"' + "0" * 64 + '","group_payload_sha256":"' + "1" * 64 + '"}}',
    '{"source":{"kind":"packed_checkpoint_group","layer":"x","physical_group":0,'
    '"manifest_sha256":"' + "A" * 64 + '","group_payload_sha256":"' + "1" * 64 + '"}}',
])
def test_malformed_or_ambiguous_checkpoint_protocols_are_rejected(protocol):
    with pytest.raises(ValueError):
        hetero_checkpoint_source(protocol)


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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_training_placement_skips_missing_scale_and_rechecks_after_invalidation(tmp_path, device, monkeypatch):
    from mirai.core.models.magi2_preview import grouped_moe

    path = tmp_path / "weights"
    _write_fp8_checkpoint_fixture(path)
    pipeline, _ = _bound_checkpoint_pipeline(path, cache_bytes=4096)
    store = pipeline._expert_stores["block.moe"]
    view = store._packed_range_reader
    data = asdict(profile())
    del data["schema"]
    measured = TrainingExpertProfile(**data, training_lora_rank=0, training_seconds=[(1, 0.1, 0.2)])
    rows = torch.randn(4, 4, device=device, dtype=torch.bfloat16, requires_grad=True)
    offsets = torch.tensor([1, 4], device=device, dtype=torch.int32)
    submitted = []
    executor = grouped_moe._cold_expert_executor()
    submit = executor.submit

    def observe(*args, **kwargs):
        submitted.append(True)
        return submit(*args, **kwargs)

    def run():
        out = grouped_moe._hybrid_expert_features(
            rows, offsets, store, cpu_max_tokens=0, forward_backend="bmm", dx_backend="bmm",
            activation_backend="torch", roofline_profile=measured,
        )
        return out, torch.autograd.grad(out.sum(), rows)[0]

    monkeypatch.setattr(executor, "submit", observe)
    with view.reader as reader:
        for field in view:
            if field != "W_gate_scales":
                view.get_slices_to_device(field, [0], device="cpu")
        expected = run()
        assert not submitted
        actual = run()
        assert submitted == [True]
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.01)
        reader.invalidate_cache()
        run()
        assert submitted == [True]


def test_training_profile_rejects_mismatched_adapter_rank_in_both_orders(tmp_path):
    from types import SimpleNamespace

    path = tmp_path / "weights"
    _write_fp8_checkpoint_fixture(path)
    pipeline, _ = _bound_checkpoint_pipeline(path, cache_bytes=4096)
    data = asdict(profile())
    del data["schema"]
    measured = TrainingExpertProfile(**data, training_lora_rank=4, training_seconds=[(1, 0.1, 0.2)])
    filename = tmp_path / "profile.json"
    filename.write_text(json.dumps(asdict(measured)), encoding="utf-8")
    with pipeline._expert_stores["block.moe"]._packed_range_reader.reader:
        pipeline._cpu_roofline_profile = measured
        with pytest.raises(ValueError, match="training profile rank"):
            pipeline.set_adapter_config(SimpleNamespace(rank=2))
        pipeline._cpu_roofline_profile = None
        pipeline._configured_lora_rank = 2
        with pytest.raises(ValueError, match="training profile rank"):
            pipeline.configure_moe_optimization_policy(_roofline_policy(filename))


def test_training_comparisons_alternate_order_and_ignore_warmup(monkeypatch):
    from scripts.agent import calibrate_hetero_experts as calibration

    calls = []
    monkeypatch.setattr(calibration, "_training_pair", lambda *args: calls.append)
    timestamps = iter((0, 0, 1, 3, 4, 5, 6, 9, 11, 15))
    with monkeypatch.context() as timing:
        timing.setattr(calibration.time, "perf_counter", lambda: next(timestamps))
        result = calibration._training_comparisons(None, torch.device("cpu"), [4], 4, 2, None, 1, 2)
    assert calls == [False, True, True, False, False, True]
    assert result == ((4, 3.0, 2.0),)


def test_training_placement_requires_a_local_exact_row_win(tmp_path):
    data = asdict(profile())
    del data["schema"]
    measured = TrainingExpertProfile(**data, training_lora_rank=8, training_seconds=[
        [1, 0.4, 0.5], [2, 0.5, 0.5], [4, 0.7, 0.6],
    ])
    path = tmp_path / "training.json"
    path.write_text(json.dumps(asdict(measured)), encoding="utf-8")
    assert load_hetero_expert_profile(path) == measured
    counts = (1, 1, 2, 3, 4, 1)
    cached = (False, False, False, False, False, True)
    assert not plan_hetero_experts(counts, cached, measured).cpu
    placement = plan_hetero_experts(counts, cached, measured, host_ready=frozenset({0, 2, 3, 4, 5}))
    assert placement.cpu == (0,)
    assert placement.cached_gpu == (5,)
    assert set(placement.transferred_gpu) == {1, 2, 3, 4}
    for bad in ([], [[1, 0, 1]], [[1, 1, float("nan")]], [[2, 1, 1], [1, 1, 1]], [[1, 1]]):
        with pytest.raises(ValueError):
            replace(measured, training_seconds=bad)
    with pytest.raises(ValueError):
        replace(measured, training_lora_rank=True)
    with pytest.raises(ValueError):
        replace(measured, cpu_backend="avx512_fp8")


@pytest.mark.parametrize("rank", [0, 2])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_training_calibration_uses_same_weights_and_adapter_gradients(device, rank):
    from mirai.core.models.magi2_preview.quantized_experts import Magi2PackedExpertStore
    from scripts.agent.calibrate_hetero_experts import _training_pair

    generator = torch.Generator().manual_seed(7)
    with torch.inference_mode():
        store = Magi2PackedExpertStore(num_groups=1, quant_format="fp8")
        for key in ("W_gate", "W_up", "W_down"):
            store.quantize_dense(key, torch.randn((1, 128, 128), generator=generator).mul_(0.1))
        step = _training_pair(store, torch.device(device), 4, 128, rank, generator)
        cold, hot = step(True), step(False)
    assert len(cold) == (6 if rank else 4)
    for a, b in zip(cold, hot, strict=True):
        assert torch.isfinite(a).all() and a.count_nonzero()
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0.05)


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
