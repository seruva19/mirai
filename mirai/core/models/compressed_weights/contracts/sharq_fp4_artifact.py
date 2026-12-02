"""Contracts for SharQ shared-q32 expert artifact preparation and loading."""

from __future__ import annotations

import copy
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from mirai.core.models.compressed_weights import CompressedGroupedExperts
from mirai.core.models.compressed_weights.packed.packed_state import (
    export_compressed_weights_packed_state,
    load_compressed_weights_packed_state,
    load_compressed_weights_packed_tensors,
    read_compressed_weights_packed_state_manifest,
    save_compressed_weights_packed_tensors,
)
from mirai.core.models.compressed_weights.quantization.microscaling_quant import dequantize_microscaling
from mirai.core.models.compressed_weights.quantization.sharq_fp4 import sharq_weight_scale_views
from mirai.core.models.compressed_weights.quantization.sharq_fp4_artifact import (
    quantize_sharq_shared_weight,
    transform_packed_state_sharq,
    validate_sharq_shared_manifest,
)
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


_SOURCE = "sha256:" + "a" * 64


def _source():
    torch.manual_seed(38)
    root = nn.Module()
    root.experts = CompressedGroupedExperts.from_empty(
        num_experts=2, quant_format="nvfp4", expert_weight_access="active_dequant",
    )
    for key, shape in (("w1", (2, 64, 32)), ("w2", (2, 32, 64)), ("w3", (2, 64, 32))):
        root.experts.load_dense_weight(key, torch.randn(shape) / 8)
    return export_compressed_weights_packed_state(root)


def _convert(tensors, manifest, **overrides):
    options = dict(source_fingerprint=_SOURCE, max_artifact_bytes=1_000_000, max_projection_elements=4096)
    options.update(overrides)
    return transform_packed_state_sharq(tensors, manifest, **options)


def _load(tensors, manifest):
    root = nn.Module()
    root.experts = CompressedGroupedExperts.from_empty(
        num_experts=2, quant_format="nvfp4", expert_weight_access="active_dequant",
    )
    load_compressed_weights_packed_state(root, tensors, manifest)
    return root


def test_q32_rne_ties_zero_blocks_and_bounds():
    weight = torch.zeros(1, 64)
    weight[0, :5] = torch.tensor([112., 336., 560., 784., 2688.])
    codes, scales, global_scale, meta = quantize_sharq_shared_weight(weight, max_elements=64)
    assert float(global_scale) == 1.0
    assert scales.tolist() == [0x7e, 0x7e, 1, 1]
    assert codes[0, :2].tolist() == [0x20, 0x42]
    assert torch.count_nonzero(codes[2:]) == 0
    assert meta.shape == (1, 64) and meta.block_size == 16 and meta.padding == 0
    zero = quantize_sharq_shared_weight(torch.zeros(1, 32), max_elements=32)
    assert torch.count_nonzero(zero[0]) == 0 and zero[1].tolist() == [1, 1]
    tiny = quantize_sharq_shared_weight(torch.full((1, 32), 1e-38), max_elements=32)
    assert torch.isfinite(tiny[2]) and tiny[2] > 0 and torch.count_nonzero(tiny[0]) == 0
    with pytest.raises(MemoryError, match="element bound"):
        quantize_sharq_shared_weight(weight, max_elements=63)
    with pytest.raises(ValueError, match="divisible by 32"):
        quantize_sharq_shared_weight(torch.zeros(2, 33), max_elements=100)
    with pytest.raises(ValueError, match="finite"):
        quantize_sharq_shared_weight(torch.full((1, 32), float("nan")), max_elements=32)


def test_converted_payload_has_one_code_body_and_exact_scale_views():
    tensors, manifest = _source()
    original = {key: value.clone() for key, value in tensors.items()}
    converted, result_manifest, report = _convert(tensors, manifest)
    spec = result_manifest["modules"]["experts"]
    assert report["packed_bytes"] == sum(value.numel() * value.element_size() for value in tensors.values())
    assert set(converted) == set(tensors)
    assert all(torch.equal(value, original[key]) for key, value in tensors.items())
    owner = _load(converted, result_manifest).experts
    for key in ("w1", "w2", "w3"):
        payload = GroupedFP4Payload(
            getattr(owner, f"{key}_mx"), getattr(owner, f"{key}_mx_scale"),
            getattr(owner, f"{key}_mx_global"), owner._microscaling_meta[key],
        )
        views = sharq_weight_scale_views(payload)
        assert views.dense.untyped_storage().data_ptr() == payload.scales.untyped_storage().data_ptr()
        assert views.sparse.untyped_storage().data_ptr() == payload.scales.untyped_storage().data_ptr()
        assert views.sparse.stride(-1) == 2
        assert torch.equal(views.dense[..., 0::2], views.dense[..., 1::2])
        assert payload.codes.data_ptr() == converted[spec["tensors"][f"{key}_mx"]].data_ptr()
        for expert in range(2):
            decoded_source = dequantize_microscaling(
                original[spec["tensors"][f"{key}_mx"]][expert],
                original[spec["tensors"][f"{key}_mx_scale"]][expert],
                original[spec["tensors"][f"{key}_mx_global"]][expert], payload.meta,
                dtype=torch.float32, device=torch.device("cpu"),
            )
            expected = quantize_sharq_shared_weight(decoded_source, max_elements=4096)
            assert torch.equal(payload.codes[expert], expected[0])
            assert torch.equal(payload.scales[expert], expected[1])
            assert torch.equal(payload.global_scales[expert], expected[2])


def test_save_load_reexport_checks_lineage_and_payload(tmp_path):
    tensors, manifest = _source()
    converted, result_manifest, _ = _convert(tensors, manifest)
    path = save_compressed_weights_packed_tensors(tmp_path / "shared.safetensors", converted, result_manifest)
    loaded_manifest = read_compressed_weights_packed_state_manifest(path)
    validate_sharq_shared_manifest(loaded_manifest, expected_source_fingerprint=_SOURCE)
    loaded = load_compressed_weights_packed_tensors(path)
    root = _load(loaded, loaded_manifest)
    descriptor = copy.deepcopy(loaded_manifest["modules"]["experts"]["sharq_shared_nvfp4"])
    loaded_manifest["modules"]["experts"]["sharq_shared_nvfp4"]["projection_fingerprints"]["w1"] = "sha256:" + "f" * 64
    exported, exported_manifest = export_compressed_weights_packed_state(root)
    assert exported_manifest["modules"]["experts"]["sharq_shared_nvfp4"] == descriptor
    assert all(torch.equal(value, exported[key]) for key, value in converted.items())
    _load(exported, exported_manifest)
    with pytest.raises(ValueError, match="source fingerprint mismatch"):
        validate_sharq_shared_manifest(exported_manifest, expected_source_fingerprint="sha256:" + "b" * 64)
    wrong = copy.deepcopy(exported_manifest)
    wrong["modules"]["extra"] = copy.deepcopy(wrong["modules"]["experts"])
    del wrong["modules"]["extra"]["sharq_shared_nvfp4"]
    with pytest.raises(ValueError, match="cover every"):
        validate_sharq_shared_manifest(wrong)
    changed = dict(exported)
    name = exported_manifest["modules"]["experts"]["tensors"]["w1_mx"]
    changed[name] = changed[name].clone()
    changed[name][0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_compressed_weights_packed_state(root, changed, exported_manifest)
    assert root.experts._sharq_shared_nvfp4 == descriptor
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        save_compressed_weights_packed_tensors(tmp_path / "bad.safetensors", changed, exported_manifest)
    load_compressed_weights_packed_state(root, tensors, manifest)
    assert not hasattr(root.experts, "_sharq_shared_nvfp4")


def test_conversion_rejects_bad_lineage_sources_and_bounds():
    tensors, manifest = _source()
    with pytest.raises(MemoryError, match="packed-byte bound"):
        _convert(tensors, manifest, max_artifact_bytes=1)
    with pytest.raises(MemoryError, match="element bound"):
        _convert(tensors, manifest, max_projection_elements=1)
    with pytest.raises(ValueError, match="fingerprint"):
        _convert(tensors, manifest, source_fingerprint="bad")
    wrong = copy.deepcopy(manifest)
    wrong["modules"]["experts"]["nvfp4_scale_rule"] = "4over6_mse"
    with pytest.raises(ValueError, match="standard NVFP4"):
        _convert(tensors, wrong)
    alias = copy.deepcopy(manifest)
    alias["modules"]["experts"]["logical_to_physical"] = [0, 0]
    with pytest.raises(ValueError, match="standard NVFP4"):
        _convert(tensors, alias)
    packed, marked, _ = _convert(tensors, manifest)
    with pytest.raises(ValueError, match="standard NVFP4"):
        _convert(packed, marked)


def test_disabled_route_and_default_import():
    tensors, manifest = _source()
    converted, result_manifest, _ = _convert(tensors, manifest)
    host = _load(converted, result_manifest).experts
    rows = torch.randn(4, 32)
    scores = torch.ones(4, 1)
    routes = torch.tensor([[0], [1], [1], [0]])
    policy = MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref")
    disabled = MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref",
                                      sharq_activation_decomp=False, sharq_selector="pair48")
    with active_moe_optimization_policy(policy):
        baseline = host.run_direct_routed(rows, scores, routes)
    with active_moe_optimization_policy(disabled):
        actual = host.run_direct_routed(rows, scores, routes)
    torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
    code = ("import sys; import mirai.core.models.compressed_weights.packed.packed_state; "
            "assert 'mirai.core.models.compressed_weights.quantization.sharq_fp4_artifact' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
