"""Contracts for explicit PACT references and the resident expert route."""

import gc
import weakref

import pytest
import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.compressed_weights.execution import pact_nvfp4_lora as pact_execution
from mirai.core.models.compressed_weights.execution.pact_nvfp4_lora import (
    PactForwardCache, PactRecipe, PactResidentWeightCache, PactWeightLayouts,
    _compiled_pact_nonlinear_backward, _pact_nonlinear_tensor_backward,
    pact_cache_residency, pact_lora_linear, pact_nonlinear, pact_rmsnorm, pack_pact_tensor,
)
from mirai.core.models.compressed_weights.quantization.pact_gptq import (
    PactCalibrationArtifact, calibrate_pact_gptq, install_pact_gptq_experts, pact_calibration_fingerprint,
)
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


def _layouts():
    torch.manual_seed(2020)
    return PactWeightLayouts.from_forward(pack_pact_tensor(torch.randn(16, 16)))


def _decode(value):
    return value.decode(dtype=torch.float32, device=value.codes.device)


def _host():
    torch.manual_seed(20)
    host = CompressedGroupedExperts.from_empty(
        num_experts=2, quant_format="nvfp4", expert_weight_access="active_dequant",
    )
    for key in ("w1", "w3", "w2"):
        host.load_dense_weight(key, torch.randn(2, 16, 16) * 0.1)
        adapter = host.attach_expert_lora(tensor_name=key, adapter_name=key, rank=2, alpha=2)
        with torch.no_grad():
            adapter.lora_b.normal_(std=0.1)
    return host


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_tile16_exact_transpose_and_lossy_gradient_inputs(device):
    recipe = PactRecipe("tile16")
    torch.manual_seed(55)
    weight = torch.randn(32, 48, device=device)
    weight[:16, 16:32] *= 32
    layouts = PactWeightLayouts.from_forward(pack_pact_tensor(weight, recipe))
    expected = pack_pact_tensor(weight.t(), recipe)
    for actual, wanted in zip(layouts.backward.tensors(), expected.tensors(), strict=True):
        assert torch.equal(actual, wanted)
    assert torch.equal(_decode(layouts.backward), _decode(layouts.forward).t())
    x = torch.randn(19, 48, requires_grad=True, device=device)
    a = torch.randn(3, 48, requires_grad=True, device=device)
    b = torch.randn(32, 3, requires_grad=True, device=device)
    dy = torch.randn(19, 32, device=device)
    with PactForwardCache(65536) as cache:
        result = pact_lora_linear(x, a, b, layouts, cache, scale=0.5, recipe=recipe)
        dx, da, db = torch.autograd.grad(result, (x, a, b), dy)
    x_hat = _decode(pack_pact_tensor(x, recipe))
    dy_hat = _decode(pack_pact_tensor(dy, recipe))
    torch.testing.assert_close(result, x_hat @ _decode(layouts.forward).t() + (x_hat @ a.t()) @ b.t() * 0.5)
    torch.testing.assert_close(dx, dy_hat @ _decode(layouts.forward) + (dy @ b) @ a * 0.5)
    torch.testing.assert_close(da, (dy @ b).t() @ x_hat * 0.5)
    torch.testing.assert_close(db, dy.t() @ (x_hat @ a.t()) * 0.5)
    with PactForwardCache(65536) as cache:
        other = pact_lora_linear(x, a, b, layouts, cache, scale=0.5, recipe=recipe, gradient_recipe=PactRecipe())
        dx2, da2, db2 = torch.autograd.grad(other, (x, a, b), dy)
    assert torch.equal(result, other) and torch.equal(da, da2) and torch.equal(db, db2)
    assert not torch.equal(dx, dx2)
    torch.testing.assert_close(dx2, _decode(pack_pact_tensor(dy)) @ _decode(layouts.forward) + (dy @ b) @ a * 0.5)
    layouts.forward.scales[0] = 0
    with pytest.raises(ValueError, match="shared scale"):
        PactWeightLayouts.from_forward(layouts.forward)


def test_tile16_gptq_transpose_survives_reload():
    cfg = TrainingConfig.from_dict({"memory": {
        "frozen_weight_quantization": "nvfp4", "nvfp4_scale_rule": "tile16",
    }})
    recipe = PactRecipe(cfg.memory.nvfp4_scale_rule)
    source, samples = torch.randn(32, 48), torch.randn(61, 48)
    artifact = calibrate_pact_gptq(source, samples, recipe=recipe)
    restored = PactCalibrationArtifact.from_state(
        artifact.to_state(), expected_source_digest=pact_calibration_fingerprint(source),
        expected_calibration_digest=pact_calibration_fingerprint(samples),
    )
    layouts = PactWeightLayouts.from_forward(restored.payload)
    assert torch.equal(_decode(layouts.backward), _decode(layouts.forward).t())


def test_reference_linear_uses_reconstructed_inputs_and_backward_layout():
    layouts = _layouts()
    torch.manual_seed(21)
    x = torch.randn(3, 16, requires_grad=True)
    a = torch.randn(2, 16, requires_grad=True)
    b = torch.randn(16, 2, requires_grad=True)
    dy = torch.randn(3, 16)
    with PactForwardCache(4096) as cache:
        result = pact_lora_linear(x, a, b, layouts, cache, scale=0.25)
        x_hat = _decode(cache.quantize(x))
        expected = x_hat @ _decode(layouts.forward).t() + (x_hat @ a.t()) @ b.t() * 0.25
        dx, da, db = torch.autograd.grad(result, (x, a, b), dy)
    grad_hat = _decode(pack_pact_tensor(dy))
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(dx, grad_hat @ _decode(layouts.backward).t() + (dy @ b) @ a * 0.25)
    torch.testing.assert_close(da, (dy @ b).t() @ x_hat * 0.25)
    torch.testing.assert_close(db, dy.t() @ (x_hat @ a.t()) * 0.25)
    # The forward transpose is the exact adjoint; separately quantized backward
    # weights intentionally define a distinct input-gradient surrogate.
    assert not torch.equal(_decode(layouts.forward).t(), _decode(layouts.backward))


def test_quantized_linear_fixture_has_bounded_dense_discrepancy():
    torch.manual_seed(2021)
    weight = torch.randn(32, 32) * 0.1
    x = torch.randn(24, 32, requires_grad=True)
    a = (torch.randn(4, 32) * 0.1).requires_grad_()
    b = (torch.randn(32, 4) * 0.1).requires_grad_()
    dy = torch.randn(24, 32)
    with PactForwardCache(65536) as cache:
        result = pact_lora_linear(x, a, b, PactWeightLayouts.from_forward(pack_pact_tensor(weight)), cache)
        actual_grads = torch.autograd.grad(result, (x, a, b), dy)
    dense = x @ weight.t() + (x @ a.t()) @ b.t()
    expected_grads = torch.autograd.grad(dense, (x, a, b), dy)
    for actual, expected in zip((result, *actual_grads), (dense, *expected_grads)):
        assert (actual - expected).norm() / expected.norm().clamp_min(1e-12) < 0.65


def test_linear_saved_state_contains_no_bf16_base_and_detects_mutation():
    layouts = _layouts()
    x = torch.randn(2, 16, dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn(3, 16, dtype=x.dtype, requires_grad=True)
    b = torch.randn(16, 3, dtype=x.dtype, requires_grad=True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda v: saved.append(v) or v, lambda v: v):
        with PactForwardCache(4096) as cache:
            result = pact_lora_linear(x, a, b, layouts, cache)
    assert not any(t.dtype == torch.bfloat16 and t.shape == (16, 16) for t in saved)
    layouts.forward.codes.add_(1)
    with pytest.raises(RuntimeError, match="generation changed|modified by an inplace operation"):
        result.sum().backward()


def test_forward_cache_is_bounded_lineage_and_recipe_scoped():
    x = torch.randn(2, 16)
    ref = weakref.ref(x)
    cache = PactForwardCache(1024)
    first = cache.quantize(x)
    assert cache.quantize(x) is first
    assert cache.quantize(x, PactRecipe("4over6_mse")) is not first
    x.add_(1)
    assert cache.quantize(x) is not first
    assert cache.resident_bytes <= cache.capacity_bytes
    del x
    gc.collect()
    assert ref() is None
    cache.close()
    with pytest.raises(RuntimeError, match="closed"):
        cache.quantize(torch.zeros(1, 16))


def test_rmsnorm_shares_quantization_and_rejects_zero_gamma():
    x = torch.randn(2, 16, requires_grad=True)
    gamma = torch.linspace(0.5, 1.5, 16)
    dy = torch.randn_like(x)
    with PactForwardCache(4096) as cache:
        output = pact_rmsnorm(x, gamma, cache)
        packed = cache.quantize(output)
        assert cache.quantize(output) is packed
        y = _decode(packed)
        inv = torch.rsqrt(x.detach().square().mean(-1, keepdim=True) + 1e-6)
        expected_dx = inv * (gamma * dy - (y / gamma) * (y * dy).mean(-1, keepdim=True))
        (dx,) = torch.autograd.grad(output, x, dy)
    torch.testing.assert_close(dx, expected_dx)
    gamma[0] = 0
    with PactForwardCache(4096) as cache, pytest.raises(ValueError, match="nonzero"):
        pact_rmsnorm(x, gamma, cache)


@pytest.mark.parametrize("activation", ["silu", "swiglu7", "gelu7"])
def test_nonlinear_preserves_forward_and_clamp_branches(activation):
    gate = torch.tensor([6.99, 7.0, 7.01, -8.0] * 4, requires_grad=True)
    up = torch.tensor([-7.01, -7.0, 7.0, 7.01] * 4, requires_grad=True)
    output = pact_nonlinear(gate, None if activation == "gelu7" else up, activation)
    if activation == "silu":
        expected = torch.nn.functional.silu(gate) * up
    else:
        capped = gate.clamp(max=7.0)
        expected = capped * torch.sigmoid(1.702 * capped)
        if activation == "swiglu7":
            expected = expected * (up.clamp(-7.0, 7.0) + 1)
    torch.testing.assert_close(output, expected)
    if activation != "silu":
        inputs = (gate,) if activation == "gelu7" else (gate, up)
        grads = torch.autograd.grad(output.sum(), inputs)
        assert torch.all(grads[0][gate.detach() > 7] == 0)
        if activation == "swiglu7":
            assert torch.all(grads[1][up.detach().abs() > 7] == 0)
            assert torch.all(grads[1][up.detach().abs() == 7] != 0)


@pytest.mark.parametrize("activation", ["silu", "swiglu7", "gelu7"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 16), (3, 32)])
def test_nonlinear_packed_tensor_backward_matches_independent_gradient_oracle(activation, dtype, shape):
    gate_values = torch.tensor([6.99, 7.0, 7.01, 8.0, -8.0, -0.5, 0.0, 1.0,
                                3.0, -1.0, 7.0, 8.0, 6.0, -3.0, 2.0, 0.5])
    up_values = torch.tensor([-7.01, -7.0, -6.99, -8.0, 6.99, 7.0, 7.01, 8.0,
                              0.0, 2.0, -7.0, 7.0, -8.0, 8.0, -1.0, 3.0])
    count = shape[0] * shape[1]
    gate = gate_values.repeat((count + 15) // 16)[:count].reshape(shape).to(dtype).requires_grad_()
    up = up_values.repeat((count + 15) // 16)[:count].reshape(shape).to(dtype).requires_grad_()
    dy = torch.linspace(-1, 1, count).reshape(shape).to(dtype)
    gated = activation != "gelu7"
    output = pact_nonlinear(gate, up if gated else None, activation)
    saved = output.grad_fn.saved_tensors
    assert all(t.dtype != torch.bfloat16 for t in saved)
    assert saved[0].dtype == saved[1].dtype == torch.uint8
    assert saved[0].shape == (count // 16, 8)
    offset = 6 if gated else 3
    masks = ((saved[offset] if activation != "silu" else None),
             (saved[offset + 1] if activation == "swiglu7" else None),
             (saved[offset + 2] if activation == "swiglu7" else None))
    raw = _pact_nonlinear_tensor_backward(dy, *saved[:3],
                                          *(saved[3:6] if gated else (None, None, None)),
                                          *masks, activation)
    gate_hat = _decode(pack_pact_tensor(gate.detach()))
    up_hat = _decode(pack_pact_tensor(up.detach())) if gated else None
    grad = dy.float()
    if activation == "silu":
        sigmoid = gate_hat.sigmoid()
        expected = (grad * up_hat * (sigmoid + gate_hat * sigmoid * (1 - sigmoid)),
                    grad * gate_hat * sigmoid)
    else:
        active = gate.detach() <= 7.0
        gate_hat = torch.where(active, gate_hat.clamp(max=7.0), 7.0)
        sigmoid = (1.702 * gate_hat).sigmoid()
        deriv = (sigmoid + 1.702 * gate_hat * sigmoid * (1 - sigmoid)) * active
        if gated:
            below, above = up.detach() < -7.0, up.detach() > 7.0
            up_hat = torch.where(below, -7.0, torch.where(above, 7.0, up_hat.clamp(-7.0, 7.0)))
            expected = (grad * deriv * (up_hat + 1.0), grad * gate_hat * sigmoid * ~(below | above))
        else:
            expected = (grad * deriv, None)
    inputs = (gate, up) if gated else (gate,)
    actual = torch.autograd.grad(output, inputs, dy)
    for index, gradient in enumerate(actual):
        torch.testing.assert_close(raw[index], expected[index], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(gradient, expected[index].to(dtype), rtol=1e-5, atol=1e-5)
        assert gradient.dtype == dtype
    if not gated:
        assert raw[1] is None


def test_nonlinear_once_differentiable_and_compilation_gates(monkeypatch):
    gate = torch.ones(1, 16, requires_grad=True)
    up = torch.ones_like(gate, requires_grad=True)
    dy = torch.ones_like(gate, requires_grad=True)
    output = pact_nonlinear(gate, up, "swiglu7")
    (dg,) = torch.autograd.grad(output, gate, dy, create_graph=True)
    with pytest.raises(RuntimeError, match="differentiate twice"):
        dg.sum().backward()
    (plain_dg,) = torch.autograd.grad(pact_nonlinear(gate, up, "silu"), gate,
                                      torch.ones_like(gate), create_graph=True)
    assert not plain_dg.requires_grad
    with torch.no_grad():
        assert not pact_nonlinear(gate, up, "silu").requires_grad
    with pytest.raises(RuntimeError, match="SM120"):
        pact_nonlinear(gate, up, "silu", compiled_backward=True)
    config = TrainingConfig.from_dict({})
    assert not config.adapter.pact_nvfp4_compiled_backward
    with pytest.raises(ConfigError, match="requires adapter.pact_nvfp4_dataflow"):
        TrainingConfig.from_dict({"adapter": {"pact_nvfp4_compiled_backward": True}})
    with pytest.raises(ConfigError, match="must be a boolean"):
        TrainingConfig.from_dict({"adapter": {"pact_nvfp4_compiled_backward": "true"}})
    with pytest.raises(ValueError, match="requires the PACT dataflow"):
        MoEOptimizationPolicy(pact_nvfp4_compiled_backward=True)
    enabled = TrainingConfig.from_dict({"adapter": {"pact_nvfp4_dataflow": True,
                                                    "pact_nvfp4_compiled_backward": True}})
    assert enabled.adapter.pact_nvfp4_compiled_backward

    calls = []
    monkeypatch.setattr(torch, "compile", lambda graph, **kwargs: calls.append(kwargs) or graph)
    _compiled_pact_nonlinear_backward.cache_clear()
    try:
        compiled = _compiled_pact_nonlinear_backward("silu")
        with pytest.raises(RuntimeError, match="cannot fall back"):
            compiled(*([None] * 11))
        assert calls == [{"backend": "inductor", "fullgraph": True, "dynamic": True}]
    finally:
        _compiled_pact_nonlinear_backward.cache_clear()


def test_compiled_nonlinear_runtime_rejects_suppressed_errors(monkeypatch):
    from torch import _dynamo

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (12, 0))
    monkeypatch.setattr(pact_execution.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(_dynamo.config, "suppress_errors", True)
    with pytest.raises(RuntimeError, match="suppress_errors=False"):
        pact_execution._require_compiled_pact_runtime(torch.device("cuda"))


def test_direct_route_passes_opt_in_to_nonlinear_backward(monkeypatch):
    host = _host()
    x_base = torch.randn(4, 16)
    score_base = torch.rand(4, 1)
    indices = torch.tensor([[0], [1], [1], [0]])
    calls = []

    def tensor_graph(activation):
        calls.append(activation)
        def run(*args):
            dg, du = _pact_nonlinear_tensor_backward(*args[:-1], activation)
            return dg.to(args[-1]), None if du is None else du.to(args[-1])
        return run

    monkeypatch.setattr(pact_execution, "_require_compiled_pact_runtime", lambda _device: None)
    monkeypatch.setattr(pact_execution, "_compiled_pact_nonlinear_backward", tensor_graph)

    def run(compiled):
        x = x_base.clone().requires_grad_()
        scores = score_base.clone().requires_grad_()
        with active_moe_optimization_policy(MoEOptimizationPolicy(
                pact_nvfp4_dataflow=True, pact_nvfp4_compiled_backward=compiled)):
            output = host.run_direct_routed(x, scores, indices)
            grads = torch.autograd.grad(output.square().mean(), (x, scores, *host.parameters()))
        return output, grads

    eager, eager_grads = run(False)
    actual, actual_grads = run(True)
    assert len(calls) == 2
    torch.testing.assert_close(actual, eager, rtol=0, atol=0)
    for left, right in zip(actual_grads, eager_grads):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-5)


def test_resident_generations_invalidate_all_experts_and_move_clears():
    host = _host()
    cache = PactResidentWeightCache(host, capacity_bytes=4096)
    old = cache.get("w1", 0)
    cache.get("w1", 1)
    host._buffers["w1_mx"] = host.w1_mx.clone()
    cache.get("w1", 0)
    assert len(cache._entries) == 1 and cache.resident_bytes <= cache.capacity_bytes
    with pytest.raises(RuntimeError, match="generation changed"):
        old.validate()
    host._pact_weight_layout_cache = cache
    assert pact_cache_residency(host).resident_bytes == cache.resident_bytes
    host.to(dtype=torch.float32)
    assert pact_cache_residency(host).owners == 0


def test_direct_route_stable_order_matches_masked_assignments(monkeypatch):
    host = _host()
    indices = torch.tensor([[1, 0, 1], [0, 0, 1], [1, 1, 0]], dtype=torch.int32)
    x_base = torch.randn(3, 16)
    score_base = torch.rand(indices.shape)

    def run():
        x = x_base.clone().requires_grad_()
        scores = score_base.clone().requires_grad_()
        with active_moe_optimization_policy(MoEOptimizationPolicy(pact_nvfp4_dataflow=True)):
            output = host.run_direct_routed(x, scores, indices)
            loss = output.square().mean()
            grads = torch.autograd.grad(loss, (x, scores, *host.parameters()))
        return output, loss, grads

    actual = run()
    masked_order = torch.cat([
        torch.nonzero(indices.reshape(-1) == expert, as_tuple=True)[0]
        for expert in range(host.num_experts)
    ])
    original_argsort = torch.Tensor.argsort
    oracle_calls = []

    def masked_argsort(tensor, *args, **kwargs):
        if tensor.shape == (indices.numel(),) and tensor.data_ptr() == indices.data_ptr():
            oracle_calls.append(True)
            return masked_order
        return original_argsort(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "argsort", masked_argsort)
    torch.testing.assert_close(actual, run(), rtol=0, atol=0)
    assert oracle_calls == [True]


def test_direct_route_is_opt_in_and_empty_groups_are_supported():
    host = _host()
    x = torch.randn(4, 16, requires_grad=True)
    scores = torch.rand(4, 1, requires_grad=True)
    indices = torch.zeros(4, 1, dtype=torch.long)
    with active_moe_optimization_policy(MoEOptimizationPolicy(pact_nvfp4_dataflow=True)):
        output = host.run_direct_routed(x, scores, indices)
        grads = torch.autograd.grad(output.square().sum(), (x, scores, *host.parameters()))
    assert output.shape == x.shape and all(torch.isfinite(grad).all() for grad in grads)
    assert pact_cache_residency(host).resident_bytes > 0
    with active_moe_optimization_policy(MoEOptimizationPolicy()):
        host.run_direct_routed(x, scores, indices)
    assert pact_cache_residency(host).owners == 0
    assert TrainingConfig.from_dict({}).adapter.pact_nvfp4_dataflow is False


def test_gptq_artifact_lineage_integrity_and_rank_deficient_inputs():
    torch.manual_seed(22)
    weight = torch.randn(16, 16)
    x = torch.randn(32, 16)
    x[:, 1] = x[:, 0]
    x[:, 2] = 0
    artifact = calibrate_pact_gptq(weight, x)
    source, calibration = pact_calibration_fingerprint(weight), pact_calibration_fingerprint(x)
    restored = PactCalibrationArtifact.from_state(artifact.to_state(), expected_source_digest=source,
                                                    expected_calibration_digest=calibration)
    torch.testing.assert_close(_decode(restored.payload), _decode(artifact.payload))
    with pytest.raises(ValueError, match="lineage"):
        restored.validate(expected_source_digest="0" * 64, expected_calibration_digest=calibration)
    restored.payload.codes[0, 0] ^= 1
    with pytest.raises(ValueError, match="fingerprint"):
        restored.validate(expected_source_digest=source, expected_calibration_digest=calibration)
    with pytest.raises(ValueError, match="nonzero input energy"):
        calibrate_pact_gptq(weight, torch.zeros_like(x))
    with pytest.raises(ValueError, match="positive finite damping"):
        calibrate_pact_gptq(weight, x, damping_fraction=float("nan"))


def test_gptq_installs_validated_expert_payloads():
    host = _host()
    weight = torch.randn(16, 16)
    x = torch.randn(32, 16)
    artifact = calibrate_pact_gptq(weight, x)
    source, calibration = pact_calibration_fingerprint(weight), pact_calibration_fingerprint(x)
    install_pact_gptq_experts(host, "w1", (artifact, artifact), source_digests=(source, source),
                              calibration_digests=(calibration, calibration), device=torch.device("cpu"))
    torch.testing.assert_close(host._dequantize_expert("w1", 0, dtype=torch.float32, device=torch.device("cpu")),
                               _decode(artifact.payload))


def test_active_expert_adapter_rejects_dropout():
    adapter = ActiveExpertLoRA(adapter_name="w1", num_experts=1, in_features=16, out_features=16,
                               rank=2, alpha=2)
    adapter.set_rank_dropout(0.1)
    with PactForwardCache(4096) as cache, pytest.raises(RuntimeError, match="dropout"):
        adapter.pact_forward(torch.randn(2, 16), expert_idx=0, layouts=_layouts(), cache=cache)
