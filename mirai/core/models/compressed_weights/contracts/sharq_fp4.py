"""Contracts for routed SharQ NVFP4 activation decomposition."""

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import TrainingConfig
from mirai.core.models.compressed_weights import CompressedGroupedExperts
from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    dequantize_microscaling,
    quantize_microscaling,
)
from mirai.core.models.compressed_weights.quantization.sharq_fp4 import (
    _load_native_provider,
    sharq_decompose,
    sharq_grouped_fp4,
    sharq_weight_scale_views,
)
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload
from mirai.core.moe.runtime import gemm
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


def _payload(k=32, n=8):
    torch.manual_seed(19)
    packed = [quantize_microscaling("nvfp4", torch.randn(n, k) * scale) for scale in (1, 2, 4)]
    return GroupedFP4Payload(torch.stack([x[0] for x in packed]), torch.stack([x[1] for x in packed]),
                             torch.stack([x[2] for x in packed]), packed[0][3])


def test_native_provider_rejects_official_extension_as_implicit_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "mirai_sharq_provider", None)
    official = types.SimpleNamespace(
        fused_sparse_residual_quantize_x=lambda *args: pytest.fail("unexpected fallback")
    )
    monkeypatch.setitem(sys.modules, "sharq_ops", official)
    with pytest.raises(RuntimeError, match="official sharq_ops fused preparation uses different activation quantization"):
        _load_native_provider()

    def provider(*args):
        return None

    monkeypatch.setitem(sys.modules, "mirai_sharq_provider", types.SimpleNamespace(grouped_nvfp4_v1=provider))
    assert _load_native_provider() is provider
    monkeypatch.setitem(sys.modules, "mirai_sharq_provider", types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="does not expose grouped_nvfp4_v1"):
        _load_native_provider()


def test_native_backend_probe_reports_official_numerical_incompatibility(monkeypatch):
    monkeypatch.setattr(gemm, "_cuda_capability", lambda device: (12, 0))
    monkeypatch.setattr(gemm.importlib.util, "find_spec", lambda name: None)
    device = types.SimpleNamespace(type="cuda")
    probe = gemm.probe_backend("sharq_nvfp4_sm120", device=device)
    assert not probe.available
    assert "mirai_sharq_provider.grouped_nvfp4_v1" in probe.reason
    assert "different activation quantization" in probe.reason
    assert "rounds to BF16 before the residual" in probe.reason
    monkeypatch.setattr(gemm.importlib.util, "find_spec", lambda name: object())
    assert gemm.probe_backend("sharq_nvfp4_sm120", device=device).available
    monkeypatch.setattr(gemm, "_cuda_capability", lambda device: (8, 0))
    assert not gemm.probe_backend("sharq_nvfp4_sm120", device=device).available


def test_pair48_small_group_decodes_to_zero():
    rows = torch.zeros((1, 128), dtype=torch.bfloat16)
    rows[0, 0], rows[0, 32] = 1.0, 2.0 ** -20
    result = sharq_decompose(rows, selector="pair48")
    assert result.sparse[0, 32].item() == 0.0
    assert result.residual[0, 32].item() == 0.0
    scale = rows.float().abs().amax() / (448.0 * 6.0)
    normalized = (rows.float() / scale).to(torch.bfloat16)
    assert normalized[0, 32].item() / (2.0 ** -9) == 1.3125


def test_element_and_pair_selectors_ties_and_partial_tuple():
    x = torch.tensor([[2., -2., 2., -2., 1., 5., 4., 3., 1.]])
    element = sharq_decompose(x, selector="element24")
    pair = sharq_decompose(x, selector="pair48")
    assert element.mask.tolist() == [[True, True, False, False, False, True, True, False, True]]
    assert pair.mask.tolist() == [[False, False, False, False, True, True, True, True, True]]
    equal_pairs = sharq_decompose(torch.ones(1, 8), selector="pair48").mask
    assert equal_pairs.tolist() == [[True, True, True, True, False, False, False, False]]
    assert torch.all(element.sparse[~element.mask] == 0)
    assert torch.all(pair.sparse[~pair.mask] == 0)


def test_residual_uses_decoded_sparse_and_outlier_fixture():
    x = torch.ones(1, 32)
    x[0, 0] = 100.0
    parts = sharq_decompose(x)
    assert torch.any((x * parts.mask) != parts.sparse)
    from_decoded = x - parts.sparse
    wrong = x - x * parts.mask
    assert not torch.equal(from_decoded, wrong)
    assert torch.any(parts.residual[parts.mask] != 0)
    dense = dequantize_microscaling(*quantize_microscaling("nvfp4", x), dtype=x.dtype, device=x.device)
    assert (x - (parts.sparse + parts.residual)).square().sum() < (x - dense).square().sum()


def test_sparse_scale_group_is_32_logical_channels():
    x = torch.ones(1, 32)
    x[0, 0] = 100.0
    parts = sharq_decompose(x)
    assert torch.count_nonzero(parts.sparse[0, 16:]) == 0
    assert torch.count_nonzero(parts.residual[0, 16:]) > 0


def test_weight_views_preserve_codes_and_per_expert_global_scales():
    payload = _payload()
    scales = payload.scales.reshape(3, 8, 2).clone()
    scales[..., 1] = scales[..., 0]
    compatible = GroupedFP4Payload(payload.codes, scales.reshape(3, -1), payload.global_scales, payload.meta)
    views = sharq_weight_scale_views(compatible)
    assert views.dense.shape == (3, 8, 2)
    assert views.sparse.shape == (3, 8, 1)
    assert views.global_scales.data_ptr() == payload.global_scales.data_ptr()
    assert compatible.codes.data_ptr() == payload.codes.data_ptr()
    assert torch.equal(views.sparse[..., 0], views.dense[..., 0])
    incompatible = scales.clone()
    incompatible[0, 0, 1] = 0 if incompatible[0, 0, 0] != 0 else 1
    with pytest.raises(ValueError, match="equal adjacent"):
        sharq_weight_scale_views(GroupedFP4Payload(payload.codes, incompatible.reshape(3, -1), payload.global_scales, payload.meta))


def test_empty_groups_ste_and_unsupported_geometry():
    payload = _payload(k=33)
    empty = torch.empty(0, 33, requires_grad=True)
    y = sharq_grouped_fp4(empty, payload, torch.tensor([0, 0, 0]))
    y.sum().backward()
    assert y.shape == (0, 8) and empty.grad.shape == empty.shape
    assert sharq_decompose(empty).mask.shape == (0, 33)
    with pytest.raises(ValueError, match="row-aligned"):
        sharq_weight_scale_views(payload)
    with pytest.raises(RuntimeError, match="SM120"):
        sharq_grouped_fp4(torch.randn(1, 33), payload, torch.tensor([1, 1, 1]), selector="pair48", native=True)
    with pytest.raises(ValueError, match="reduction dimension"):
        sharq_grouped_fp4(torch.randn(1, 32), payload, torch.tensor([1, 1, 1]))
    with pytest.raises(ValueError, match="finite"):
        sharq_decompose(torch.tensor([[float("nan")]]))


def test_frozen_dense_weight_is_not_saved_for_backward():
    payload = _payload(k=32)
    x = torch.randn(4, 32, dtype=torch.bfloat16, requires_grad=True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda tensor: saved.append(tensor) or tensor, lambda tensor: tensor):
        y = sharq_grouped_fp4(x, payload, torch.tensor([2, 2, 4]))
    assert not any(t.dtype == torch.bfloat16 and tuple(t.shape) == (8, 32) for t in saved)
    y.float().sum().backward()
    assert x.grad is not None


@pytest.mark.parametrize("selector", ["element24", "pair48"])
def test_full_routed_mlp_output_loss_and_gradients(selector):
    torch.manual_seed(51)
    host = CompressedGroupedExperts.from_empty(num_experts=3, quant_format="nvfp4", expert_weight_access="active_dequant")
    weights = {key: torch.randn(3, 32, 32) / 8 for key in ("w1", "w2", "w3")}
    for key, weight in weights.items():
        host.load_dense_weight(key, weight)
    adapter = host.attach_expert_lora(tensor_name="w1", adapter_name="default", rank=2, alpha=2)
    with torch.no_grad():
        adapter.lora_a.normal_(0, 0.1)
        adapter.lora_b.normal_(0, 0.1)
    x = torch.randn(5, 32, requires_grad=True)
    scores = torch.randn(5, 2, requires_grad=True)
    indices = torch.tensor([[0, 2], [2, 0], [0, 2], [2, 0], [2, 0]])
    xr, sr = x.detach().clone().requires_grad_(), scores.detach().clone().requires_grad_()
    ar, br = adapter.lora_a.detach().clone().requires_grad_(), adapter.lora_b.detach().clone().requires_grad_()
    policy = MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref",
                                   sharq_activation_decomp=True, sharq_selector=selector)
    with active_moe_optimization_policy(policy):
        actual = host.run_direct_routed(x, scores, indices)

    def project(rows, key, expert):
        parts = sharq_decompose(rows, selector=selector)
        reconstructed = parts.sparse + parts.residual
        ste = rows + (reconstructed - rows).detach()
        encoded = quantize_microscaling("nvfp4", weights[key][expert])
        decoded = dequantize_microscaling(*encoded, dtype=torch.float32, device=rows.device)
        result = ste @ decoded.t()
        if key == "w1":
            result = result + F.linear(F.linear(rows, ar[expert]), br[expert])
        return result

    expected = torch.zeros_like(xr)
    for expert in (0, 2):
        token_ids, slots = torch.where(indices == expert)
        rows = xr.index_select(0, token_ids)
        hidden = F.silu(project(rows, "w1", expert)) * project(rows, "w3", expert)
        projected = project(hidden, "w2", expert)
        expected = expected.index_add(0, token_ids, projected * sr[token_ids, slots].unsqueeze(-1))
    loss, loss_ref = actual.square().mean(), expected.square().mean()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(loss, loss_ref, rtol=2e-5, atol=2e-5)
    grads = torch.autograd.grad(loss, (x, scores, adapter.lora_a, adapter.lora_b))
    refs = torch.autograd.grad(loss_ref, (xr, sr, ar, br))
    for grad, ref in zip(grads, refs):
        torch.testing.assert_close(grad, ref, rtol=3e-5, atol=3e-5)
    assert torch.count_nonzero(grads[2][1]) == 0 and torch.count_nonzero(grads[3][1]) == 0


def test_default_config_and_disabled_route():
    assert TrainingConfig.from_dict({}).memory.sharq_activation_decomp is False
    torch.manual_seed(63)
    host = CompressedGroupedExperts.from_empty(num_experts=3, quant_format="nvfp4", expert_weight_access="active_dequant")
    for key in ("w1", "w2", "w3"):
        host.load_dense_weight(key, torch.randn(3, 32, 32) / 8)
    adapter = host.attach_expert_lora(tensor_name="w1", adapter_name="default", rank=2, alpha=2)
    with torch.no_grad():
        adapter.lora_b.normal_()
    x, scores = torch.randn(3, 32, requires_grad=True), torch.ones(3, 1, requires_grad=True)
    xr, sr = x.detach().clone().requires_grad_(), scores.detach().clone().requires_grad_()
    indices = torch.tensor([[0], [2], [0]])
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref")):
        baseline = host.run_direct_routed(x, scores, indices)
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref", sharq_activation_decomp=False, sharq_selector="pair48")):
        disabled = host.run_direct_routed(xr, sr, indices)
    torch.testing.assert_close(disabled, baseline, rtol=0, atol=0)
    grads = torch.autograd.grad(baseline.square().sum(), (x, scores, adapter.lora_a, adapter.lora_b))
    refs = torch.autograd.grad(disabled.square().sum(), (xr, sr, adapter.lora_a, adapter.lora_b))
    for grad, ref in zip(grads, refs):
        torch.testing.assert_close(grad, ref, rtol=0, atol=0)
    with pytest.raises(ValueError, match="boolean"):
        TrainingConfig.from_dict({"memory": {"sharq_activation_decomp": "true"}})


def test_config_wires_policy_and_rejects_incompatible_selections():
    memory = {
        "frozen_weight_quantization": "nvfp4",
        "frozen_weight_quantization_strategy": "compressed_weights",
        "expert_weight_access": "active_dequant",
        "moe_gemm_backend_forward": "grouped_fp8_fp4_ref",
        "sharq_activation_decomp": True,
        "sharq_selector": "pair48",
    }
    config = TrainingConfig.from_dict({"memory": memory})
    policy = MoEOptimizationPolicy.from_memory_config(config.memory)
    assert policy.sharq_activation_decomp and policy.sharq_selector == "pair48"
    with pytest.raises(ValueError, match="SharQ requires"):
        TrainingConfig.from_dict({"memory": {**memory, "frozen_weight_quantization": "int8"}})
    with pytest.raises(ValueError, match="pair48"):
        TrainingConfig.from_dict({"memory": {**memory, "moe_gemm_backend_forward": "sharq_nvfp4_sm120", "sharq_selector": "element24"}})
    with pytest.raises(ValueError, match="requires memory.sharq_activation_decomp"):
        TrainingConfig.from_dict({"memory": {**memory, "moe_gemm_backend_forward": "sharq_nvfp4_sm120", "sharq_activation_decomp": False}})
