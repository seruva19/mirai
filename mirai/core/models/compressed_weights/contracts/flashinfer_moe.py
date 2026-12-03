"""Contracts for the opt-in FlashInfer routed expert boundary."""

from __future__ import annotations

import copy
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.compressed_weights.execution.flashinfer_moe import (
    MXFP4Projection,
    NVFP4Projection,
    B12xGraphPlan,
    _B12xGraphEntry,
    _bgmv_api,
    _bgmv_width,
    _execute_bgmv_lora,
    _flashinfer_api,
    _source_version,
    _validate_bgmv_adapters,
    nvfp4_preparation_bytes,
    prepare_mxfp4_pack,
    prepare_nvfp4_pack,
)
from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    MicroscalingMeta, dequantize_microscaling, quantize_microscaling,
)
from mirai.core.moe.runtime.kernels import build_moe_kernel_backend
from mirai.core.moe.runtime.specs import ExpertMLPExecutionSpec
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy
from mirai.config.schema import TrainingConfig
from mirai.core.training.runtime.contract import validate_training_runtime_config


def _projection(experts: int, rows: int, columns: int) -> MXFP4Projection:
    return MXFP4Projection(
        torch.randint(0, 256, (experts, rows * columns // 32, 16), dtype=torch.uint8),
        torch.randint(0, 254, (experts, rows * columns // 32), dtype=torch.uint8),
        torch.ones(experts), (experts, rows, columns), 0,
    )


def test_mxfp4_producer_preserves_codes_and_reorders_projection_scales():
    gate = _projection(2, 32, 128)
    up = _projection(2, 32, 128)
    down = _projection(2, 128, 32)
    calls = []

    def convert(scales, *, m, k, num_groups, sf_vec_size):
        calls.append((scales.clone(), m, k, num_groups, sf_vec_size))
        return scales

    pack = prepare_mxfp4_pack(gate, up, down, device=torch.device("cpu"), convert_scales=convert)
    torch.testing.assert_close(pack.w1[:, :32], up.codes.view(2, 32, 64))
    torch.testing.assert_close(pack.w1[:, 32:], gate.codes.view(2, 32, 64))
    torch.testing.assert_close(pack.w2, down.codes.view(2, 128, 16))
    torch.testing.assert_close(calls[0][0][:, :32], up.scales.view(2, 32, 4))
    torch.testing.assert_close(calls[0][0][:, 32:], gate.scales.view(2, 32, 4))
    assert calls[0][1:] == (64, 128, 2, 32)
    assert calls[1][1:] == (128, 32, 2, 32)
    original = _source_version((gate, up, down))
    gate.codes.add_(1)
    assert original != _source_version((gate, up, down))


def test_mxfp4_producer_rejects_bad_global_scale_and_shape():
    gate, up, down = _projection(2, 32, 128), _projection(2, 32, 128), _projection(2, 128, 32)
    gate.global_scales[0] = 2
    with pytest.raises(ValueError, match="unit global"):
        prepare_mxfp4_pack(gate, up, down, device=torch.device("cpu"), convert_scales=lambda *a, **k: None)
    with pytest.raises(ValueError, match="projection shapes"):
        prepare_mxfp4_pack(up, down, down, device=torch.device("cpu"), convert_scales=lambda *a, **k: None)


def _experts(hidden=32, intermediate=32, *, adapter=True, fmt="mxfp4"):
    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 3
            self.w1 = nn.Parameter(torch.randn(3, intermediate, hidden) / 8, requires_grad=False)
            self.w3 = nn.Parameter(torch.randn(3, intermediate, hidden) / 8, requires_grad=False)
            self.w2 = nn.Parameter(torch.randn(3, hidden, intermediate) / 8, requires_grad=False)

    result = CompressedGroupedExperts(
        Base(), quant_format=fmt, expert_weight_access="chunked_dequant",
        expert_dequant_chunk_size=2,
    )
    if adapter:
        lora = ActiveExpertLoRA(
            adapter_name="test", num_experts=3, in_features=hidden,
            out_features=intermediate, rank=4, alpha=4,
        )
        with torch.no_grad():
            lora.lora_b.normal_()
        result.expert_lora["w1"] = lora
    return result


def _independent_reference(model, x, scores, indices):
    rows = []
    for token_index in range(x.shape[0]):
        contributions = []
        for slot in range(indices.shape[1]):
            expert_index = int(indices[token_index, slot])
            if expert_index < 0:
                continue
            weights = [model._dequantize_expert(key, expert_index, dtype=x.dtype, device=x.device)
                       for key in ("w1", "w3", "w2")]
            lora = model.expert_lora["w1"]
            gate = F.linear(x[token_index], weights[0]) + F.linear(
                F.linear(x[token_index], lora.lora_a[expert_index]), lora.lora_b[expert_index]
            )
            up = F.linear(x[token_index], weights[1])
            output = F.linear(F.silu(gate) * up, weights[2])
            contributions.append(output * scores[token_index, slot])
        rows.append(sum(contributions, torch.zeros_like(x[token_index])))
    return torch.stack(rows)


def test_training_reference_matches_output_loss_and_gradients_with_padded_slots():
    torch.manual_seed(34)
    candidate = _experts()
    reference = copy.deepcopy(candidate)
    indices = torch.tensor([[0, -1], [1, 0], [-1, -1]])
    x = torch.randn(3, 32, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    scores = torch.randn(3, 2, requires_grad=True)
    sr = scores.detach().clone().requires_grad_()
    target = torch.randn_like(x)
    with mock.patch(
        "mirai.core.models.compressed_weights.execution.flashinfer_moe.execute_mxfp4_experts",
        side_effect=AssertionError("training must not call FlashInfer"),
    ):
        actual = candidate.run_direct_routed_flashinfer(x, scores, indices)
    expected = _independent_reference(reference, xr, sr, indices)
    actual_loss, expected_loss = (actual - target).square().mean(), (expected - target).square().mean()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-4, atol=1e-6)
    grads = torch.autograd.grad(actual_loss, (x, scores, *candidate.expert_lora["w1"].parameters()))
    expected_grads = torch.autograd.grad(expected_loss, (xr, sr, *reference.expert_lora["w1"].parameters()))
    for actual_grad, expected_grad in zip(grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-6)
    assert torch.count_nonzero(grads[0][2]) == 0
    assert torch.count_nonzero(grads[1][indices == -1]) == 0
    for grad in grads[2:]:
        assert torch.count_nonzero(grad[2]) == 0


def test_all_padded_slots_return_zero_and_zero_gradients():
    model = _experts()
    x = torch.randn(2, 32, requires_grad=True)
    scores = torch.randn(2, 2, requires_grad=True)
    result = model.run_direct_routed_flashinfer(x, scores, torch.full((2, 2), -1))
    assert torch.count_nonzero(result) == 0
    grads = torch.autograd.grad(result.sum(), (x, scores, *model.expert_lora["w1"].parameters()))
    assert all(torch.count_nonzero(grad) == 0 for grad in grads)


def test_backend_shim_preserves_negative_slot_and_rejects_missing_provider():
    backend = build_moe_kernel_backend("flashinfer", direct_routed=True)
    ids = torch.tensor([[1, -1]])
    provider = mock.Mock()
    provider.run_direct_routed_flashinfer.return_value = "called"
    assert backend.execute_direct(provider, "x", "scores", ids) == "called"
    assert provider.run_direct_routed_flashinfer.call_args.args[2] is ids
    with pytest.raises(RuntimeError, match="provider"):
        backend.execute_direct(object(), "x", "scores", ids)


def test_unsupported_format_activation_and_invalid_slots_fail_closed():
    model = _experts(adapter=False)
    x, scores = torch.randn(1, 32), torch.ones(1, 1)
    with pytest.raises(ValueError, match="expert IDs"):
        model.run_direct_routed_flashinfer(x, scores, torch.tensor([[-2]]))
    model._quant_format = "nvfp4"
    with pytest.raises(RuntimeError, match="MXFP4"):
        model.run_direct_routed_flashinfer(x, scores, torch.tensor([[0]]))
    model._quant_format = "mxfp4"
    model.mirai_expert_mlp_spec = ExpertMLPExecutionSpec(
        projections=model.expert_mlp_spec.projections, activation="gelu"
    )
    with pytest.raises(RuntimeError, match="SwiGLU7"):
        model.run_direct_routed_flashinfer(x, scores, torch.tensor([[0]]))


def test_capability_probe_checks_architecture_and_version_before_backend_use():
    device = torch.device("cuda:0")
    with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
        "torch.cuda.get_device_capability", return_value=(8, 6)
    ):
        with pytest.raises(RuntimeError, match="SM120"):
            _flashinfer_api(device)
    with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
        "torch.cuda.get_device_capability", return_value=(12, 0)
    ), mock.patch(
        "mirai.core.models.compressed_weights.execution.flashinfer_moe.importlib.import_module",
        return_value=SimpleNamespace(__version__="0.7.5"),
    ):
        with pytest.raises(RuntimeError, match="0.7.6"):
            _flashinfer_api(device)


def _nvfp4_projection(experts, rows, columns, scales=None):
    return NVFP4Projection(
        torch.randint(0, 256, (experts, rows * columns // 16, 8), dtype=torch.uint8),
        torch.randint(8, 127, (experts, rows * columns // 16), dtype=torch.uint8),
        torch.tensor([0.125, 0.5][:experts]) if scales is None else scales,
        (experts, rows, columns), 0,
    )


@pytest.mark.parametrize("mode", ["nvfp4", "w4a16"])
def test_nvfp4_pack_preserves_bytes_and_per_expert_globals(mode):
    gate = _nvfp4_projection(2, 32, 128)
    up = _nvfp4_projection(2, 32, 128, gate.global_scales.clone())
    down = _nvfp4_projection(2, 128, 32, torch.tensor([0.25, 0.0625]))
    calls = []

    def convert(scales, *, m, k, num_groups, sf_vec_size):
        calls.append((scales.clone(), m, k, num_groups, sf_vec_size))
        return scales

    pack = prepare_nvfp4_pack(gate, up, down, device=torch.device("cpu"),
                               convert_scales=convert, mode=mode)
    assert torch.equal(pack.w1[:, :32], up.codes.view(2, 32, 64))
    assert torch.equal(pack.w1[:, 32:], gate.codes.view(2, 32, 64))
    assert torch.equal(pack.w2, down.codes.view(2, 128, 16))
    assert torch.equal(calls[0][0][:, :32], up.scales.view(2, 32, 8))
    assert torch.equal(calls[0][0][:, 32:], gate.scales.view(2, 32, 8))
    assert torch.equal(calls[1][0], down.scales.view(2, 128, 2))
    assert calls[0][1:] == (64, 128, 2, 16)
    assert calls[1][1:] == (128, 32, 2, 16)
    assert torch.equal(pack.w1_alpha, gate.global_scales)
    assert torch.equal(pack.w2_alpha, down.global_scales)
    assert torch.equal(pack.activation_scale, torch.ones(2))
    before = _source_version((gate, up, down))
    gate.global_scales[0] *= 2
    assert before != _source_version((gate, up, down))


def test_nvfp4_pack_rejects_bad_lineage_and_w4a16_subnormals():
    gate = _nvfp4_projection(2, 32, 128)
    up = _nvfp4_projection(2, 32, 128, gate.global_scales.clone())
    down = _nvfp4_projection(2, 128, 32)
    convert = lambda scales, **kwargs: scales
    up.global_scales[0] *= 2
    with pytest.raises(ValueError, match="identical gate/up"):
        prepare_nvfp4_pack(gate, up, down, device=torch.device("cpu"), convert_scales=convert, mode="nvfp4")
    up.global_scales.copy_(gate.global_scales)
    gate.scales[0, 0] = 0x7f
    with pytest.raises(ValueError, match="UE4M3"):
        prepare_nvfp4_pack(gate, up, down, device=torch.device("cpu"), convert_scales=convert, mode="nvfp4")
    gate.scales[0, 0] = 1
    prepare_nvfp4_pack(gate, up, down, device=torch.device("cpu"), convert_scales=convert, mode="nvfp4")
    with pytest.raises(ValueError, match="subnormal"):
        prepare_nvfp4_pack(gate, up, down, device=torch.device("cpu"), convert_scales=convert, mode="w4a16")
    bad_gate = _nvfp4_projection(2, 16, 128)
    bad_up = _nvfp4_projection(2, 16, 128, bad_gate.global_scales.clone())
    bad_down = _nvfp4_projection(2, 128, 16)
    with pytest.raises(ValueError, match="intermediate % 32"):
        prepare_nvfp4_pack(bad_gate, bad_up, bad_down, device=torch.device("cpu"),
                           convert_scales=convert, mode="w4a16")


def test_nvfp4_joint_dense_pack_splits_without_changing_decoded_values():
    torch.manual_seed(91)
    up, gate = torch.randn(32, 128) / 5, torch.randn(32, 128) / 7
    codes, scales, global_scale, joint_meta = quantize_microscaling("nvfp4", torch.cat((up, gate)))
    blocks = up.numel() // 16
    part_meta = MicroscalingMeta("nvfp4", 16, tuple(up.shape), 0)
    joint = dequantize_microscaling(codes, scales, global_scale, joint_meta,
                                    dtype=torch.float32, device=torch.device("cpu"))
    for offset, expected in ((0, joint[:32]), (blocks, joint[32:])):
        decoded = dequantize_microscaling(codes[offset:offset + blocks], scales[offset:offset + blocks],
                                         global_scale, part_meta, dtype=torch.float32, device=torch.device("cpu"))
        assert torch.equal(decoded, expected)


def test_nvfp4_disabled_backend_keeps_reference_without_flashinfer():
    model = _experts(adapter=False, fmt="nvfp4").eval()
    x, scores = torch.randn(2, 32), torch.ones(2, 1)
    indices = torch.tensor([[0], [1]])
    with mock.patch("mirai.core.models.compressed_weights.execution.flashinfer_moe._flashinfer_api",
                    side_effect=AssertionError("disabled backend must not import FlashInfer")):
        actual = build_moe_kernel_backend("auto", direct_routed=True).execute_direct(model, x, scores, indices)
        expected = model.run_direct_routed(x, scores, indices)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("backend,mode", [
    ("flashinfer_nvfp4", "nvfp4"), ("flashinfer_nvfp4_w4a16", "w4a16"),
    ("flashinfer_nvfp4_sm12x_pdl", "sm12x_pdl"),
])
def test_nvfp4_backend_config_and_training_reference(backend, mode):
    memory = {"frozen_weight_quantization": "nvfp4", "expert_weight_access": "active_dequant",
              "moe_kernel_backend": backend}
    validate_training_runtime_config(TrainingConfig.from_dict({"memory": memory}))
    with pytest.raises(ValueError, match=backend):
        validate_training_runtime_config(TrainingConfig.from_dict({"memory": {**memory, "frozen_weight_quantization": "mxfp4"}}))
    with pytest.raises(ValueError, match=backend):
        validate_training_runtime_config(TrainingConfig.from_dict({"memory": {**memory, "expert_precision_plan_path": "plan.json"}}))
    model = _experts(adapter=True, fmt="nvfp4")
    reference = copy.deepcopy(model)
    x = torch.randn(2, 32, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    scores = torch.randn(2, 2, requires_grad=True)
    sr = scores.detach().clone().requires_grad_()
    indices = torch.tensor([[0, -1], [1, 0]])
    with mock.patch("mirai.core.models.compressed_weights.execution.flashinfer_moe.execute_nvfp4_experts",
                    side_effect=AssertionError("training must not call FlashInfer")):
        actual = build_moe_kernel_backend(backend, direct_routed=True).execute_direct(model, x, scores, indices)
    expected = _independent_reference(reference, xr, sr, indices)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    actual_loss, reference_loss = actual.square().mean(), expected.square().mean()
    torch.testing.assert_close(actual_loss, reference_loss, rtol=1e-4, atol=1e-6)
    grads = torch.autograd.grad(actual_loss, (x, scores, *model.expert_lora["w1"].parameters()))
    expected_grads = torch.autograd.grad(reference_loss, (xr, sr, *reference.expert_lora["w1"].parameters()))
    for got, want in zip(grads, expected_grads):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-6)
    assert nvfp4_preparation_bytes((128, 4096, 4096), 4, 2) > 4 * 1024**3


@torch.no_grad()
def test_bgmv_route_slots_preserve_gated_algebra_and_expert_masks():
    torch.manual_seed(36)
    model = _experts(adapter=False).eval()
    for key in ("w1", "w3", "w2"):
        adapter = model.attach_expert_lora(tensor_name=key, adapter_name="test", rank=4, alpha=8)
        with torch.no_grad():
            adapter.lora_a.normal_(std=0.1)
            adapter.lora_b.normal_(std=0.1)
        adapter.set_lora_scale(0.75)
        adapter.set_rank_schedule_scale(0.5)
    model.expert_lora["w3"].set_active_experts([0, 2])
    x = torch.randn(4, 32)
    scores = torch.tensor([[0.2, 0.8], [-0.5, 1.2], [0.0, 0.7], [0.4, 0.6]])
    indices = torch.tensor([[0, 1], [1, 0], [2, -1], [-1, -1]])
    calls = []

    def fake_bgmv(value, a, b, route_ids, expert_ids, lora_ids, weights, num_experts):
        assert torch.equal(route_ids, torch.arange(value.shape[0]))
        assert torch.count_nonzero(lora_ids) == 0
        assert torch.equal(weights, torch.ones_like(weights))
        assert num_experts == 3
        calls.append(expert_ids.clone())
        aa, bb = a[0][0].index_select(0, expert_ids), b[0][0].index_select(0, expert_ids)
        low = torch.bmm(aa, value.unsqueeze(-1))
        return torch.bmm(bb, low).squeeze(-1)

    expected = torch.zeros_like(x)

    def project(key, value, expert):
        weight = model._dequantize_expert(key, expert, dtype=x.dtype, device=x.device)
        return F.linear(value, weight) + model.expert_lora[key](value, expert_idx=expert)

    for t in range(indices.shape[0]):
        for slot in range(indices.shape[1]):
            expert = int(indices[t, slot])
            if expert < 0:
                continue

            gate, up = project("w1", x[t], expert), project("w3", x[t], expert)
            expected[t] += scores[t, slot] * project("w2", F.silu(gate) * up, expert)
    with mock.patch(
        "mirai.core.models.compressed_weights.execution.flashinfer_moe._bgmv_width", side_effect=lambda n: n
    ):
        actual = _execute_bgmv_lora(model, x, scores, indices, fake_bgmv)
    assert len(calls) == 3
    assert all(torch.equal(ids, torch.tensor([0, 1, 1, 0, 2])) for ids in calls)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert torch.count_nonzero(actual[-1]) == 0


def test_bgmv_capabilities_and_unsupported_adapter_features_fail_closed():
    assert _bgmv_width(512) == 736
    assert _bgmv_width(768) == 768
    with pytest.raises(RuntimeError, match="compiled width"):
        _bgmv_width(640)
    with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
        "torch.cuda.get_device_capability", return_value=(12, 0)
    ):
        with pytest.raises(RuntimeError, match="SM90"):
            _bgmv_api(torch.device("cuda:0"))
    model = _experts(adapter=False).eval()
    adapter = model.attach_expert_lora(tensor_name="w1", adapter_name="test", rank=8, alpha=8)
    adapter.set_timestep_rank_masks(None, torch.ones(8))
    with pytest.raises(RuntimeError, match="masks"):
        _validate_bgmv_adapters(model)


def test_real_bgmv_lora_matches_per_expert_reference():
    if os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1":
        pytest.skip("configured remote CUDA validation required")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {(9, 0), (10, 0), (10, 3), (10, 7)}:
        pytest.skip("SM90, SM100, SM103, or SM107 required")
    pytest.importorskip("flashinfer")
    torch.manual_seed(37)
    model = _experts(hidden=384, intermediate=512, adapter=False)
    for key in ("w1", "w3", "w2"):
        adapter = model.attach_expert_lora(tensor_name=key, adapter_name="test", rank=8, alpha=16)
        with torch.no_grad():
            adapter.lora_a.normal_(std=0.02)
            adapter.lora_b.normal_(std=0.02)
    model.expert_lora["w3"].set_active_experts([0, 2])
    model = model.cuda().eval()
    x = torch.randn(4, 384, device="cuda", dtype=torch.bfloat16) / 8
    scores = torch.tensor([[0.2, 0.8], [0.7, 0.3], [0.6, 0.4], [0.5, 0.5]], device="cuda")
    indices = torch.tensor([[0, 1], [1, 0], [2, -1], [-1, -1]], device="cuda")
    with torch.no_grad():
        actual = model.run_direct_routed_flashinfer(x, scores, indices)
        expected = model.run_direct_routed(x, scores, indices, _force_reference=True)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.04, atol=0.003)
    assert torch.count_nonzero(actual[-1]) == 0


def test_real_b12x_mxfp4_output_and_workspace_lifetime():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {(12, 0), (12, 1)}:
        pytest.skip("SM120 or SM121 required")
    pytest.importorskip("flashinfer")
    torch.manual_seed(35)
    model = _experts(hidden=128, intermediate=128, adapter=False).cuda().eval()
    x = torch.randn(6, 128, device="cuda", dtype=torch.bfloat16) / 8
    scores = torch.rand(6, 2, device="cuda")
    indices = torch.tensor([[0, 1], [2, -1], [1, 0], [1, 2], [-1, -1], [0, 2]], device="cuda")
    with torch.no_grad():
        actual = model.run_direct_routed_flashinfer(x, scores, indices)
        saved = actual.clone()
        expected = model.run_direct_routed(x, scores, indices, _force_reference=True)
        model.run_direct_routed_flashinfer(x * 2, scores, indices)
    torch.testing.assert_close(actual, saved, rtol=0, atol=0)
    assert torch.count_nonzero(actual[4]) == 0
    assert F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0) > 0.97


def _nvfp4_unit_activation_reference(x):
    blocks = x.float().reshape(-1, 16)
    scale = (blocks.abs().amax(dim=-1) / 6).clamp(max=448).to(torch.float8_e4m3fn).float()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    normalized = blocks / safe.unsqueeze(-1)
    levels = torch.tensor([-6., -4., -3., -2., -1.5, -1., -0.5, 0.,
                           0.5, 1., 1.5, 2., 3., 4., 6.], device=x.device)
    nearest = (normalized.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    return (levels[nearest] * scale.unsqueeze(-1)).reshape_as(x)


@pytest.mark.parametrize("mode", ["nvfp4", "w4a16", "sm12x_pdl"])
def test_real_b12x_nvfp4_two_stage_reference(mode):
    if os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1":
        pytest.skip("configured remote CUDA validation required")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {(12, 0), (12, 1)}:
        pytest.skip("SM120 or SM121 required")
    if mode != "sm12x_pdl" or os.environ.get("MIRAI_REQUIRE_FLASHINFER_SM12X_PDL") != "1":
        pytest.importorskip("flashinfer")
    torch.manual_seed(92)
    model = _experts(hidden=128, intermediate=128, adapter=False, fmt="nvfp4")
    with torch.no_grad():
        model.w3_mx.copy_(torch.bitwise_xor(model.w1_mx, 0x88))
        model.w3_mx_scale.copy_(model.w1_mx_scale)
        model.w3_mx_global.copy_(model.w1_mx_global)
    model = model.cuda().eval()
    x = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16) / 2
    scores = torch.tensor([[0.7, -0.4], [1., 0.], [-0.5, 0.3], [0., 0.], [1., 1.]], device="cuda")
    indices = torch.tensor([[2, 0], [0, -1], [2, 1], [-1, -1], [0, 1]], device="cuda")
    expected = torch.zeros_like(x, dtype=torch.float32)
    with torch.no_grad():
        backend = build_moe_kernel_backend("flashinfer_nvfp4_sm12x_pdl", direct_routed=True) if mode == "sm12x_pdl" else None
        if backend is not None:
            actual = backend.execute_direct(model, x, scores, indices)
            runtime = model._flashinfer_sm12x_pdl_runtime
            assert runtime.layer.config.execution.enable_pdl is True
        else:
            actual = model.run_direct_routed_flashinfer_nvfp4(x, scores, indices, mode=mode)
        saved = actual.clone()
        for token in range(x.shape[0]):
            for slot in range(indices.shape[1]):
                expert = int(indices[token, slot].item())
                if expert < 0:
                    continue
                gate, up, down = [model._dequantize_expert(key, expert, dtype=torch.float32, device=x.device)
                                  for key in ("w1", "w3", "w2")]
                value = x[token:token + 1].float()
                if mode != "w4a16":
                    value = _nvfp4_unit_activation_reference(value)
                hidden = F.silu(F.linear(value, gate)) * F.linear(value, up)
                if mode != "w4a16":
                    hidden = _nvfp4_unit_activation_reference(hidden)
                else:
                    hidden = hidden.to(torch.bfloat16).float()
                result = F.linear(hidden, down)
                expected[token] += result[0] * scores[token, slot]
        model.run_direct_routed_flashinfer_nvfp4(x * 2, scores, indices, mode=mode)
    assert torch.equal(actual, saved)
    assert torch.count_nonzero(actual[3]) == 0
    relative_error = (actual.float() - expected).norm() / expected.norm().clamp(min=1e-8)
    assert relative_error < (0.15 if mode != "w4a16" else 0.08)


def test_b12x_graph_staging_replaces_routes_and_pads_shorter_inputs():
    entry = _B12xGraphEntry(None, None, torch.empty(4, 3), torch.empty(4, 2, dtype=torch.int32),
                            torch.empty(4, 2), None, None, None, ())
    entry.stage(torch.ones(4, 3), torch.ones(4, 2), torch.ones(4, 2, dtype=torch.int64))
    tokens = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    scores = torch.tensor([[0.5, 0.25], [0.75, 0.0]])
    indices = torch.tensor([[2, -1], [1, 0]])
    entry.stage(tokens, scores, indices)
    assert torch.equal(entry.tokens[:2], tokens)
    assert torch.equal(entry.indices[:2], indices.to(torch.int32))
    assert torch.equal(entry.scores[:2], scores)
    assert torch.count_nonzero(entry.tokens[2:]) == 0
    assert torch.all(entry.indices[2:] == -1)
    assert torch.count_nonzero(entry.scores[2:]) == 0


def test_b12x_graph_plan_admission_and_invalidation_with_stub():
    class Owner:
        pass

    class Entry:
        def __init__(self):
            self.closed = False
            self.calls = 0

        def run(self, tokens, scores, indices, current):
            self.calls += 1
            return tokens.clone()

        def close(self):
            self.closed = True

    owner, other = Owner(), Owner()
    gate, up, down = _projection(2, 32, 128), _projection(2, 32, 128), _projection(2, 128, 32)
    projections = (gate, up, down)
    tokens = torch.ones(4, 128)
    indices = torch.zeros(4, 2, dtype=torch.int64)
    scores = torch.ones(4, 2)
    current = SimpleNamespace(cuda_stream=7)
    entries = []

    def capture(*args):
        entry = Entry()
        entries.append(entry)
        return entry

    def run(target=owner, x=tokens, s=scores, ids=indices, sources=projections):
        return plan.try_run(target, x, s, ids, sources, mode="mxfp4", wrapper_type=None, convert=None)

    plan = B12xGraphPlan(8)
    with mock.patch.object(plan, "_capture", side_effect=capture), mock.patch(
        "torch.cuda.current_stream", return_value=current
    ):
        assert torch.equal(run(), tokens)
        assert torch.equal(run(x=tokens[:2], s=scores[:2], ids=indices[:2]), tokens[:2])
        assert len(entries) == 1 and entries[0].calls == 2
        assert run(target=other) is None
        assert len(entries) == 1 and not entries[0].closed
        gate.codes.add_(1)
        run()
        assert entries[0].closed and len(entries) == 2
        replaced = MXFP4Projection(gate.codes.clone(), gate.scales, gate.global_scales, gate.shape, gate.padding)
        run(sources=(replaced, up, down))
        assert entries[1].closed and len(entries) == 3
        current.cuda_stream = 8
        run(sources=(replaced, up, down))
        assert entries[2].closed and len(entries) == 4
        run(sources=(replaced, up, down), s=scores[:, :1], ids=indices[:, :1])
        assert entries[3].closed and len(entries) == 5
        assert run(x=torch.ones(9, 128), s=torch.ones(9, 2), ids=torch.zeros(9, 2, dtype=torch.int64)) is None
        assert entries[4].closed
        assert run(target=other) is None
        plan.invalidate_owner(owner)
        assert torch.equal(run(target=other), tokens)
        assert len(entries) == 6
        plan.close()
        assert entries[5].closed


def test_b12x_graph_configuration_is_explicit_and_bounded():
    assert MoEOptimizationPolicy().flashinfer_graph_max_tokens == 0
    memory = {"moe_kernel_backend": "flashinfer", "frozen_weight_quantization": "mxfp4",
              "expert_weight_access": "active_dequant", "flashinfer_graph_max_tokens": 8}
    config = TrainingConfig.from_dict({"memory": memory})
    validate_training_runtime_config(config)
    assert MoEOptimizationPolicy.from_memory_config(config.memory).flashinfer_graph_max_tokens == 8
    for bad in (-1, 8193, True, 1.5, "8"):
        with pytest.raises(ValueError, match="flashinfer_graph_max_tokens"):
            TrainingConfig.from_dict({"memory": {**memory, "flashinfer_graph_max_tokens": bad}})
        with pytest.raises(ValueError, match="flashinfer_graph_max_tokens"):
            MoEOptimizationPolicy(kernel_backend="flashinfer", flashinfer_graph_max_tokens=bad)
    with pytest.raises(ValueError, match="B12x"):
        MoEOptimizationPolicy.from_memory_config(TrainingConfig.from_dict({"memory": {**memory, "moe_kernel_backend": "auto"}}).memory)
    with pytest.raises(ValueError, match="compile"):
        validate_training_runtime_config(TrainingConfig.from_dict({"memory": memory, "training": {"compile": True}}))


def test_b12x_graph_rejects_excess_staging_and_preparation_estimates():
    plan = B12xGraphPlan(8192)
    projection = _projection(2, 32, 128)
    with pytest.raises(RuntimeError, match="64 MiB"):
        plan.try_run(SimpleNamespace(), torch.zeros(1, 3000), torch.zeros(1, 2),
                     torch.zeros(1, 2, dtype=torch.int64), (projection,),
                     mode="mxfp4", wrapper_type=None, convert=None)
    plan.close()
    tiny = torch.ones(1)
    large = MXFP4Projection(tiny, tiny, tiny, (128, 4096, 4096), 0)
    plan = B12xGraphPlan(8)
    with pytest.raises(RuntimeError, match="4 GiB"):
        plan.try_run(SimpleNamespace(), torch.zeros(1, 4096), torch.zeros(1, 2),
                     torch.zeros(1, 2, dtype=torch.int64), (large,),
                     mode="mxfp4", wrapper_type=None, convert=None)
    plan.close()


def test_b12x_graph_requires_versioned_sources_and_supported_family():
    with torch.inference_mode():
        projection = _projection(2, 32, 128)
    plan = B12xGraphPlan(4)
    assert plan.try_run(SimpleNamespace(), torch.zeros(2, 128), torch.zeros(2, 1),
                        torch.zeros(2, 1, dtype=torch.int64), (projection,),
                        mode="mxfp4", wrapper_type=None, convert=None) is None
    plan.close()
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    with pytest.raises(ValueError, match="flashinfer_graph_max_tokens"):
        Magi2PreviewPipeline.configure_moe_optimization_policy(None, SimpleNamespace(flashinfer_graph_max_tokens=4))


@pytest.mark.parametrize("mode", ["mxfp4", "nvfp4", "w4a16"])
def test_real_b12x_graph_replay_changes_routes_rows_and_sources(mode):
    if os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1":
        pytest.skip("configured remote CUDA validation required")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {(12, 0), (12, 1)}:
        pytest.skip("SM120 or SM121 required")
    pytest.importorskip("flashinfer")
    torch.manual_seed(93)
    model = _experts(hidden=128, intermediate=128, adapter=False,
                     fmt="mxfp4" if mode == "mxfp4" else "nvfp4")
    if mode != "mxfp4":
        with torch.no_grad():
            model.w3_mx.copy_(torch.bitwise_xor(model.w1_mx, 0x88))
            model.w3_mx_scale.copy_(model.w1_mx_scale)
            model.w3_mx_global.copy_(model.w1_mx_global)
    model = model.cuda().eval()
    other_model = copy.deepcopy(model)
    x = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16) / 4
    scores = torch.tensor([[0.7, 0.3]] * 8, device="cuda")
    routes = torch.tensor([[0, 1], [1, 2], [2, -1], [0, 2], [-1, -1], [1, 0], [2, 1], [0, 1]], device="cuda")
    plan = B12xGraphPlan(8)

    def execute(value, weights, ids, *, graph, target=model):
        if mode == "mxfp4":
            return target.run_direct_routed_flashinfer(value, weights, ids, graph_plan=plan if graph else None)
        return target.run_direct_routed_flashinfer_nvfp4(value, weights, ids, mode=mode,
                                                        graph_plan=plan if graph else None)

    try:
        with torch.no_grad():
            original = execute(x[:5], scores[:5], routes[:5], graph=True)
            retained = original.clone()
            first_entry = plan._entry
            other = execute(x[:5], scores[:5], routes[:5], graph=True, target=other_model)
            assert plan._entry is first_entry
            runtime_name = "_flashinfer_mxfp4_runtime" if mode == "mxfp4" else "_flashinfer_nvfp4_runtime"
            assert getattr(other_model, runtime_name) is not None
            torch.testing.assert_close(other, execute(x[:5], scores[:5], routes[:5],
                                                      graph=False, target=other_model))
            for value, weights, ids in (
                (x, scores, torch.full_like(routes, -1)),
                (x[:2] * 2, scores[:2].flip(1), routes[:2].flip(1)),
                (x, scores, routes),
            ):
                actual = execute(value, weights, ids, graph=True)
                expected = execute(value, weights, ids, graph=False)
                torch.testing.assert_close(actual.float(), expected.float(), rtol=0.1, atol=0.03)
                if bool((ids < 0).all().item()):
                    assert torch.count_nonzero(actual) == 0
                assert plan._entry is first_entry
            assert torch.equal(original, retained)
            model.w2_mx.bitwise_xor_(0x08)
            changed = execute(x, scores, routes, graph=True)
            assert plan._entry is not first_entry
            torch.testing.assert_close(changed.float(), execute(x, scores, routes, graph=False).float(), rtol=0.1, atol=0.03)
            previous = plan._entry
            model.w2_mx = model.w2_mx.clone()
            execute(x, scores, routes, graph=True)
            assert plan._entry is not previous
            previous = plan._entry
            expected = execute(x, scores, routes, graph=False)
            caller = torch.cuda.Stream(device=x.device)
            caller.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(caller):
                streamed = execute(x, scores, routes, graph=True)
            torch.cuda.current_stream(x.device).wait_stream(caller)
            torch.testing.assert_close(streamed.float(), expected.float(), rtol=0.1, atol=0.03)
            assert plan._entry is not previous
            model.cpu()
            assert plan._entry is None and plan._owner is None
    finally:
        plan.close()


def test_sm12x_pdl_rejects_graph_config_and_cpu_inference():
    backend = "flashinfer_nvfp4_sm12x_pdl"
    with pytest.raises(ValueError, match="graph replay"):
        build_moe_kernel_backend(backend, direct_routed=True, flashinfer_graph_max_tokens=8)
    model = _experts(adapter=False, fmt="nvfp4").eval()
    runtime = build_moe_kernel_backend(backend, direct_routed=True)
    with torch.no_grad(), pytest.raises(ValueError, match="CUDA BF16"):
        runtime.execute_direct(model, torch.zeros(1, 32, dtype=torch.bfloat16), torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.long))
