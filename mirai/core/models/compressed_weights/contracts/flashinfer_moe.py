"""Contracts for the opt-in FlashInfer routed expert boundary."""

from __future__ import annotations

import copy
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
    _flashinfer_api,
    _source_version,
    prepare_mxfp4_pack,
)
from mirai.core.moe.runtime.kernels import build_moe_kernel_backend
from mirai.core.moe.runtime.specs import ExpertMLPExecutionSpec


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


def _experts(hidden=32, intermediate=32, *, adapter=True):
    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 3
            self.w1 = nn.Parameter(torch.randn(3, intermediate, hidden) / 8, requires_grad=False)
            self.w3 = nn.Parameter(torch.randn(3, intermediate, hidden) / 8, requires_grad=False)
            self.w2 = nn.Parameter(torch.randn(3, hidden, intermediate) / 8, requires_grad=False)

    result = CompressedGroupedExperts(
        Base(), quant_format="mxfp4", expert_weight_access="chunked_dequant",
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
