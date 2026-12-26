"""CPU contracts for routed gated experts and packed replay."""

from __future__ import annotations

import weakref

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.magi2_preview.grouped_moe import (
    _memory_bounded_swiglu7, _memory_bounded_swiglu7_backward, resolve_magi2_moe_execution,
)
from mirai.core.moe.runtime.fused_gated_moe import (
    DenseGatedSource, GatedKernelCapabilities, GatedKernelMode, GatedLoRA,
    gated_activation, gated_moe_recompute, gated_moe_reference, run_gated_kernel,
)
from mirai.core.moe.runtime.kernels import TorchChunkedKernelBackend
from mirai.core.moe.runtime.routed_gemm import RoutedGroupLayout
from mirai.core.moe.runtime.specs import (
    ExpertMLPExecutionSpec, ExpertProjectionRole, MoEOptimizationPolicy, active_moe_optimization_policy,
)


def _spec(activation):
    return ExpertMLPExecutionSpec(
        (ExpertProjectionRole("gate", "w1"), ExpertProjectionRole("up", "w3"),
         ExpertProjectionRole("down", "w2")), activation=activation,
    )


class _Packed:
    def __init__(self, weights):
        self.names = ("w1", "w3", "w2")
        self.weights = tuple(weights)
        self.live = []
        self.peak = 0

    def packed_tensors(self):
        return self.weights

    def validate(self):
        pass

    def projection_shape(self, name):
        return tuple(self.weights[self.names.index(name)].shape)

    def materialize(self, name, group, *, dtype, device):
        weight = (self.weights[self.names.index(name)][group].to(device=device, dtype=dtype) / 8)
        self.live = [ref for ref in self.live if ref() is not None]
        self.live.append(weakref.ref(weight))
        self.peak = max(self.peak, len(self.live))
        return weight


def _case(device="cpu", dtype=torch.float32):
    generator = torch.Generator(device="cpu").manual_seed(1967)
    shapes = ((3, 5, 4), (3, 5, 4), (3, 4, 5))
    packed = _Packed(tuple(torch.randint(-4, 5, shape, dtype=torch.int8, generator=generator).to(device)
                           for shape in shapes))
    dense = DenseGatedSource(packed.names, tuple(w.to(dtype=dtype) / 8 for w in packed.weights))
    layout = RoutedGroupLayout(
        torch.tensor([2, 2, 6], dtype=torch.int32, device=device),
        torch.tensor([4, 1, 0, 3, 2, 5], dtype=torch.int64, device=device), 3, 2, 3,
    )
    x = torch.randn((3, 4), generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)
    x[2] = float("nan")
    scores = torch.tensor([[0.7, -0.3], [0.2, 0.9], [float("nan"), float("nan")]], device=device)
    mask = torch.tensor([[True, True], [True, True], [False, False]], device=device)
    pairs = tuple((torch.randn((3, 2, shape[2]), generator=generator).to(device=device, dtype=dtype) * 0.1,
                   torch.randn((3, shape[1], 2), generator=generator).to(device=device, dtype=dtype) * 0.1)
                  for shape in shapes)
    return packed, dense, layout, x, scores, mask, pairs


def _run_case(device, dtype, activation, *, recompute, autocast=False):
    packed, dense, layout, x, scores, mask, pairs = _case(device, dtype)
    x, scores = x.requires_grad_(), scores.requires_grad_()
    pairs = tuple((a.requires_grad_(), b.requires_grad_()) for a, b in pairs)
    loras = tuple(GatedLoRA(a, b, 0.75) for a, b in pairs)
    function = gated_moe_recompute if recompute else gated_moe_reference
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=autocast):
        result = function(x, scores, layout, _spec(activation), packed if recompute else dense,
                          mask=mask, loras=loras, widths=(3, 5, 4))
    loss = result.square().sum()
    grads = torch.autograd.grad(loss, (x, scores, *(v for pair in pairs for v in pair)))
    return result, loss, grads, packed


@pytest.mark.parametrize("activation", ["silu", "gelu", "swiglu7"])
@pytest.mark.parametrize("autocast", [False, True])
def test_packed_replay_matches_dense_reference(activation, autocast):
    expected, expected_loss, expected_grads, _ = _run_case("cpu", torch.float32, activation, recompute=False, autocast=autocast)
    actual, actual_loss, actual_grads, packed = _run_case("cpu", torch.float32, activation, recompute=True, autocast=autocast)
    tol = 2e-2 if autocast else 1e-5
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=tol, atol=tol)
    for left, right in zip(actual_grads, expected_grads):
        torch.testing.assert_close(left, right, rtol=tol, atol=tol)
        assert torch.isfinite(left).all()
    assert torch.equal(actual[2], torch.zeros_like(actual[2]))
    assert torch.equal(actual_grads[0][2], torch.zeros_like(actual_grads[0][2]))
    assert torch.equal(actual_grads[1][2], torch.zeros_like(actual_grads[1][2]))
    assert packed.peak <= 3


def test_swiglu7_exact_clamp_boundaries_and_negative_gate():
    gate = torch.tensor([-9.0, -7.0, 7.0, 7.25], requires_grad=True)
    up = torch.tensor([-7.0, -7.25, 7.0, 7.25], requires_grad=True)
    got = gated_activation(gate, up, "swiglu7")
    g = gate.detach().clamp(max=7.0)
    u = up.detach().clamp(-7.0, 7.0)
    sigmoid = torch.sigmoid(1.702 * g)
    expected = g * sigmoid * (u + 1)
    gg, gu = torch.autograd.grad(got.sum(), (gate, up))
    expected_gg = (sigmoid + 1.702 * g * sigmoid * (1 - sigmoid)) * (u + 1) * (gate <= 7)
    expected_gu = g * sigmoid * ((up >= -7) & (up <= 7))
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(gg, expected_gg)
    torch.testing.assert_close(gu, expected_gu)
    torch.testing.assert_close(got, _memory_bounded_swiglu7(gate, up, output_dtype=gate.dtype))
    expected_gg, expected_gu = _memory_bounded_swiglu7_backward(gate, up, torch.ones_like(gate))
    torch.testing.assert_close(gg, expected_gg)
    torch.testing.assert_close(gu, expected_gu)


def test_empty_routes_keep_zero_derivatives_and_output_dtype():
    packed, _, _, _, _, _, pairs = _case()
    layout = RoutedGroupLayout(torch.zeros(3, dtype=torch.int32), torch.empty(0, dtype=torch.int64), 0, 1, 3)
    x = torch.empty(0, 4, dtype=torch.bfloat16, requires_grad=True)
    scores = torch.empty(0, 1, requires_grad=True)
    loras = tuple(GatedLoRA(a.requires_grad_(), b.requires_grad_()) for a, b in pairs)
    result = gated_moe_recompute(x, scores, layout, _spec("swiglu7"), packed, loras=loras)
    grads = torch.autograd.grad(result.sum(), (x, scores, *(v for lora in loras for v in (lora.a, lora.b))))
    assert result.dtype == x.dtype and result.shape == (0, 4)
    assert all(not grad.count_nonzero() for grad in grads)


def test_packed_generation_mutation_is_detected():
    packed, _, layout, x, scores, mask, _ = _case()
    result = gated_moe_recompute(x.requires_grad_(), scores, layout, _spec("silu"), packed, mask=mask)
    packed.weights[0].add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        result.sum().backward()


def test_forward_retains_only_packed_storage_not_materialized_bases():
    packed, _, layout, x, scores, mask, _ = _case(dtype=torch.bfloat16)
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        output = gated_moe_recompute(x.requires_grad_(), scores, layout, _spec("silu"), packed, mask=mask)
    assert output.dtype == torch.bfloat16
    assert all(ref() is None for ref in packed.live)
    assert not any(t.dtype == torch.bfloat16 and t.ndim == 2 and t.shape in {(5, 4), (4, 5)} for t in saved)


def test_replay_rejects_dense_bf16_persistent_base():
    packed, _, layout, x, scores, mask, _ = _case()
    packed.weights = (packed.weights[0].to(torch.bfloat16), *packed.weights[1:])
    with pytest.raises(ValueError, match="without dense BF16"):
        gated_moe_recompute(x, scores, layout, _spec("silu"), packed, mask=mask)


@pytest.mark.parametrize("quant_format", ["int8", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("activation", ["silu", "gelu", "swiglu7"])
def test_direct_compressed_opt_in_matches_existing_execution(quant_format, activation):
    torch.manual_seed(1959)
    host = CompressedGroupedExperts.from_empty(
        num_experts=3, group_sizes=4, quant_format=quant_format,
        expert_weight_access="active_dequant", execution_spec=_spec(activation),
    )
    for key, shape in (("w1", (3, 16, 8)), ("w3", (3, 16, 8)), ("w2", (3, 8, 16))):
        host.load_dense_weight(key, torch.randn(shape) * 0.1)
        adapter = host.attach_expert_lora(tensor_name=key, adapter_name=key, rank=2, alpha=2)
        with torch.no_grad():
            adapter.lora_b.normal_(std=0.1)
    indices = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 1]])
    source, score_source = torch.randn(4, 8), torch.randn(4, 2)
    params = tuple(host.parameters())

    def run(enabled):
        x = source.clone().requires_grad_()
        scores = score_source.clone().requires_grad_()
        with active_moe_optimization_policy(MoEOptimizationPolicy(moe_fused_gated_mlp=enabled)):
            output = TorchChunkedKernelBackend().execute_direct(host, x, scores, indices)
            loss = output.square().sum()
            grads = torch.autograd.grad(loss, (x, scores, *params))
        return output, loss, grads

    expected, expected_loss, expected_grads = run(False)
    actual, actual_loss, actual_grads = run(True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-6)
    for left, right in zip(actual_grads, expected_grads):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)


def test_config_default_and_unsupported_combinations():
    assert TrainingConfig.from_dict({}).memory.moe_fused_gated_mlp is False
    memory = {"moe_fused_gated_mlp": True, "frozen_weight_quantization": "int8",
              "expert_weight_access": "active_dequant"}
    config = TrainingConfig.from_dict({"memory": memory})
    assert config.memory.moe_fused_gated_mlp is True
    assert MoEOptimizationPolicy.from_memory_config(config.memory).moe_fused_gated_mlp is True
    with pytest.raises(ValueError, match="requires resident"):
        TrainingConfig.from_dict({"memory": {**memory, "moe_routed_gemm": "triton"}})
    with pytest.raises(ValueError, match="does not implement memory.moe_fused_gated_mlp"):
        resolve_magi2_moe_execution(MoEOptimizationPolicy(moe_fused_gated_mlp=True), quantized_experts=True)


@pytest.mark.parametrize("unsupported", ["mask", "dropout", "sorted"])
def test_opt_in_rejects_unrepresentable_adapter_or_route(unsupported):
    host = CompressedGroupedExperts.from_empty(
        num_experts=2, group_sizes=4, quant_format="int8", expert_weight_access="active_dequant",
    )
    for key, shape in (("w1", (2, 8, 4)), ("w3", (2, 8, 4)), ("w2", (2, 4, 8))):
        host.load_dense_weight(key, torch.randn(shape) * 0.1)
    adapter = host.attach_expert_lora(tensor_name="w1", adapter_name="w1", rank=2, alpha=2)
    if unsupported == "mask":
        adapter.set_active_experts([0])
    if unsupported == "dropout":
        adapter._rank_dropout = 0.5
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_fused_gated_mlp=True)):
        with pytest.raises((ValueError, RuntimeError)):
            if unsupported == "sorted":
                host.run_for_loop(torch.randn(1, 4), torch.tensor([1, 0]))
            else:
                host.run_direct_routed(torch.randn(1, 4), torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.long))


def test_pdl_requires_same_stream_trigger_and_consumer_wait(monkeypatch):
    class Kernel:
        capabilities = GatedKernelCapabilities(
            frozenset({GatedKernelMode.SPLIT}), frozenset({"silu"}), True, True, True,
            frozenset({(9, 0)}),
            pdl_same_stream=True, pdl_producer_trigger=True,
        )

        def run(self, **kwargs):
            return torch.tensor(1)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    kernel = Kernel()
    kwargs = dict(mode=GatedKernelMode.SPLIT, activation="silu", device=torch.device("cuda"),
                  training=True, masked=True, ragged=True, pdl=True)
    with pytest.raises(RuntimeError, match="dependency wait"):
        run_gated_kernel(kernel, **kwargs)
    kernel.capabilities = GatedKernelCapabilities(
        frozenset({GatedKernelMode.SPLIT}), frozenset({"silu"}), True, True, True,
        frozenset({(9, 0)}), True, True, True,
    )
    assert run_gated_kernel(kernel, **kwargs).item() == 1
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    with pytest.raises(RuntimeError, match="does not declare support"):
        run_gated_kernel(kernel, **kwargs)


def test_replay_visits_only_active_segments(monkeypatch):
    from unittest.mock import Mock

    reference = _run_case("cpu", torch.float32, "silu", recompute=False)
    packed, _, layout, x, scores, mask, pairs = _case()
    inputs = (x, scores, *(v for pair in pairs for v in pair))
    for value in inputs:
        value.requires_grad_()
    y = gated_moe_recompute(x, scores, layout, _spec("silu"), packed, mask=mask,
                            loras=tuple(GatedLoRA(a, b, .75) for a, b in pairs), widths=(3, 5, 4))
    original = torch.Tensor.tolist
    spy = Mock(side_effect=original)
    monkeypatch.setattr(torch.Tensor, "tolist", lambda v: spy(v))
    grads = torch.autograd.grad(y.square().sum(), inputs)
    spy.assert_not_called()
    for actual, expected in zip(grads, reference[2], strict=True):
        torch.testing.assert_close(actual, expected)


def test_internal_grouping_avoids_unique(monkeypatch):
    invalid = RoutedGroupLayout(torch.tensor([2]), torch.tensor([0, 0]), 2, 1, 1)
    with pytest.raises(ValueError, match="permutation"):
        invalid.validate()
    host = CompressedGroupedExperts.from_empty(
        num_experts=2, group_sizes=4, quant_format="int8", expert_weight_access="active_dequant",
    )
    for key, shape in (("w1", (2, 8, 4)), ("w3", (2, 8, 4)), ("w2", (2, 4, 8))):
        host.load_dense_weight(key, torch.ones(shape))
    monkeypatch.setattr(torch, "unique", lambda *a, **k: pytest.fail("redundant permutation check"))
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_fused_gated_mlp=True)):
        host.run_direct_routed(torch.ones(2, 4), torch.ones(2, 1), torch.tensor([[1], [0]]))


def test_silu_replay_rounds_before_multiply(monkeypatch):
    from unittest.mock import patch
    from mirai.core.moe.runtime import triton_gated_moe as rt

    gate = torch.linspace(-4, 4, 64, dtype=torch.bfloat16).requires_grad_()
    up = gate.detach().flip(0).requires_grad_()
    dy = torch.full_like(up, 1.375)
    expected = torch.nn.functional.silu(gate) * up
    ref = torch.autograd.grad(expected, (gate, up), dy)
    with patch.object(rt.F, "silu", wraps=rt.F.silu) as spy:
        y = rt._TritonGatedActivation.apply(gate, up, "silu", gate.dtype)
    assert spy.call_count == 1 and len(y.grad_fn.saved_tensors) == 2
    torch.testing.assert_close(y, expected)
    if not rt._has_pdl_api():
        pytest.skip("Triton derivative unavailable")
    from types import SimpleNamespace

    class Pointer:
        dtype = SimpleNamespace(element_ty=gate.dtype)

        def __init__(self, tensor):
            self.tensor = tensor

        def __add__(self, offsets):
            return self.tensor

    kernel = rt._gated_activation_derivative.fn
    tl = SimpleNamespace(program_id=lambda axis: 0, arange=torch.arange, float32=torch.float32,
                         exp=torch.exp, load=lambda x, **kw: x, store=lambda x, v, **kw: x.copy_(v))
    monkeypatch.setattr(rt, "_tl", tl)

    class Launch:
        def __getitem__(self, grid):
            def run(*args, ACTIVATION, **kwargs):
                kernel(*(Pointer(v) for v in args[:-1]), args[-1], ACTIVATION, args[-1])
            return run

    monkeypatch.setattr(rt, "_gated_activation_derivative", Launch())
    for actual, target in zip(torch.autograd.grad(y, (gate, up), dy), ref, strict=True):
        torch.testing.assert_close(actual, target, atol=0, rtol=0)
