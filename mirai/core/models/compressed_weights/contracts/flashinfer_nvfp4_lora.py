"""CPU binding contracts and opt-in SM100/SM103 NVFP4 LoRA probes."""

from __future__ import annotations

import copy
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mirai.config.schema import TrainingConfig
from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.compressed_weights.execution.flashinfer_nvfp4_lora import (
    FlashinferNVFP4LoRAApi,
    FlashinferNVFP4LoRASource,
    _execute_nvfp4_lora_routes,
    _nvfp4_lora_api,
    _project,
    _validate_adapters,
    prepare_nvfp4_lora_projection,
)
from mirai.core.moe.runtime.kernels import build_moe_kernel_backend
from mirai.core.training.runtime.contract import validate_training_runtime_config


def _model(width: int = 256, *, rank: int = 32, adapters: bool = True) -> CompressedGroupedExperts:
    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 2
            self.w1 = nn.Parameter(torch.randn(2, width, width) / 8, requires_grad=False)
            self.w3 = nn.Parameter(torch.randn(2, width, width) / 8, requires_grad=False)
            self.w2 = nn.Parameter(torch.randn(2, width, width) / 8, requires_grad=False)

    model = CompressedGroupedExperts(
        Base(), quant_format="nvfp4", expert_weight_access="active_dequant",
    )
    if adapters:
        for key in ("w1", "w3", "w2"):
            adapter = model.attach_expert_lora(tensor_name=key, adapter_name="test", rank=rank, alpha=rank * 2)
            with torch.no_grad():
                adapter.lora_a.normal_(std=0.04)
                adapter.lora_b.normal_(std=0.04)
            adapter.set_lora_scale(0.75)
            adapter.set_rank_schedule_scale(0.5)
    return model


def _source(scale: tuple[float, float] = (0.25, 0.5)) -> FlashinferNVFP4LoRASource:
    return FlashinferNVFP4LoRASource(
        torch.zeros(2, 256, 128, dtype=torch.uint8),
        torch.ones(2, 256, 16, dtype=torch.uint8),
        torch.tensor(scale, dtype=torch.float32), (2, 256, 256),
    )


def test_projection_passes_original_bf16_a_and_independent_scales():
    torch.manual_seed(101)
    adapter = ActiveExpertLoRA(adapter_name="test", num_experts=2, in_features=256,
                               out_features=256, rank=32, alpha=64)
    adapter.set_lora_scale(0.75)
    adapter.set_rank_schedule_scale(0.5)
    with torch.no_grad():
        adapter.lora_a.normal_(std=0.05)
        adapter.lora_b.normal_(std=0.05)
    x = torch.randn(3, 256, dtype=torch.bfloat16)
    observed = {}

    def quantize(value, multiplier, **kwargs):
        observed["x"] = value.clone()
        observed["multiplier"] = multiplier.clone()
        observed["kwargs"] = kwargs
        return torch.zeros(3, 128, dtype=torch.uint8), torch.zeros(128 * 16, dtype=torch.uint8)

    def mm(a, b, a_sf, b_sf, alpha, d, lora_b, scale):
        observed.update(alpha=alpha.clone(), d=d.clone(), b=lora_b.clone(), scale=scale.clone())
        return (3 + F.linear(d.float(), lora_b.float()) * scale).to(torch.bfloat16)

    api = FlashinferNVFP4LoRAApi(quantize, lambda scales: scales.reshape(-1).clone(), mm)
    with torch.no_grad():
        result = _project(x, _source(), 1, adapter, api)
    assert torch.equal(observed["x"], x)
    assert observed["kwargs"]["nvfp4_4over6"] is None
    assert observed["kwargs"]["is_global_scale_inversed"] is False
    torch.testing.assert_close(observed["alpha"], torch.tensor([0.5]) / observed["multiplier"])
    torch.testing.assert_close(observed["scale"], torch.tensor([0.75]))
    torch.testing.assert_close(observed["d"], F.linear(x, adapter.lora_a[1].to(torch.bfloat16)))
    assert torch.equal(observed["b"], adapter.lora_b[1].to(torch.bfloat16))
    expected = (3 + F.linear(observed["d"].float(), observed["b"].float()) * 0.75).to(torch.bfloat16)
    torch.testing.assert_close(result, expected)


def test_routed_projection_order_and_masked_slots_apply_weights_once():
    torch.manual_seed(102)
    model = _model().eval()
    sources = (_source((0.3, 0.4)), _source((0.5, 0.6)), _source((0.7, 0.8)))
    adapters = tuple(model.expert_lora[key] for key in ("w1", "w3", "w2"))
    x = torch.randn(3, 256, dtype=torch.bfloat16) / 4
    scores = torch.tensor([[0.25, -0.5], [1.5, 9.0], [8.0, 7.0]])
    indices = torch.tensor([[0, 1], [1, -1], [-1, -1]])
    calls = []

    def expected_projection(value, role, expert):
        adapter = adapters[role]
        low = F.linear(value, adapter.lora_a[expert].to(torch.bfloat16)).float()
        delta = F.linear(low, adapter.lora_b[expert].float()) * 0.75
        return (value.float() * sources[role].dequant_scales[expert] + delta).to(torch.bfloat16)

    def project(value, source, expert, adapter, api):
        role = next(i for i, candidate in enumerate(sources) if candidate is source)
        assert adapter is adapters[role]
        calls.append((role, expert, value.clone()))
        return expected_projection(value, role, expert)

    expected = torch.zeros_like(x, dtype=torch.float32)
    with torch.no_grad():
        for token in range(indices.shape[0]):
            for slot in range(indices.shape[1]):
                expert = int(indices[token, slot])
                if expert < 0:
                    continue
                route_x = x[token:token + 1]
                gate = expected_projection(route_x, 0, expert)
                up = expected_projection(route_x, 1, expert)
                hidden = F.silu(gate) * up
                expected[token] += expected_projection(hidden, 2, expert)[0].float() * scores[token, slot]
        with mock.patch(
            "mirai.core.models.compressed_weights.execution.flashinfer_nvfp4_lora._project", side_effect=project
        ):
            actual = _execute_nvfp4_lora_routes(model, x, scores, indices, sources, adapters,
                                                mock.Mock(), chunk_size=2)
    assert [role for role, _, _ in calls] == [0, 1, 2] * 3
    assert torch.equal(calls[0][2], x[0:1]) and torch.equal(calls[1][2], x[0:1])
    assert torch.count_nonzero(actual[2]) == 0
    torch.testing.assert_close(actual, expected.to(torch.bfloat16))


def test_binding_rejects_bad_capability_factors_masks_and_packed_alignment():
    with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
        "torch.cuda.get_device_capability", return_value=(12, 0)
    ), mock.patch("importlib.import_module", side_effect=AssertionError("unexpected import")):
        with pytest.raises(RuntimeError, match="SM100 or SM103"):
            _nvfp4_lora_api(torch.device("cuda:0"))
    with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
        "torch.cuda.get_device_capability", return_value=(10, 0)
    ), mock.patch("importlib.import_module", return_value=SimpleNamespace(__version__="0.7.5")):
        with pytest.raises(RuntimeError, match="0.7.6"):
            _nvfp4_lora_api(torch.device("cuda:0"))
    bad_rank = _model(width=32, rank=16)
    with pytest.raises(RuntimeError, match="rank 32, 64, or 128"):
        _validate_adapters(bad_rank, ("w1", "w3", "w2"))
    masked = _model(width=32)
    masked.expert_lora["w1"].set_active_experts([0])
    with pytest.raises(RuntimeError, match="masks"):
        _validate_adapters(masked, ("w1", "w3", "w2"))
    raw = torch.zeros(2 * 256 * 128 + 1, dtype=torch.uint8)
    source = _source()
    unaligned = FlashinferNVFP4LoRASource(raw[1:].view(2, 256, 128), source.scales,
                                          source.dequant_scales, source.shape)
    api = FlashinferNVFP4LoRAApi(mock.Mock(), lambda scales: scales.reshape(-1).clone(), mock.Mock())
    with pytest.raises(ValueError, match="16-byte aligned weight codes"):
        prepare_nvfp4_lora_projection(unaligned, 0, device=torch.device("cpu"), api=api)
    api = FlashinferNVFP4LoRAApi(mock.Mock(), lambda scales: torch.zeros(16, dtype=torch.uint8), mock.Mock())
    with pytest.raises(RuntimeError, match="weight scales"):
        prepare_nvfp4_lora_projection(source, 0, device=torch.device("cpu"), api=api)


@pytest.mark.parametrize("value", [1.0, float("nan"), float("inf")])
def test_cuda_eager_invalid_projection(value):
    api = mock.Mock(interleave=lambda scales: scales.flatten())
    x = torch.full((1, 256), value, dtype=torch.bfloat16)
    api.quantize.return_value = (x, x)
    api.mm.return_value = x
    scale = torch.finfo(torch.float32).tiny if value == 1 else 0.25
    with mock.patch.object(torch.Tensor, "is_cuda", True), mock.patch(
        "torch.cuda.is_current_stream_capturing", return_value=False
    ), mock.patch("torch._assert_async") as check:
        with pytest.raises(ValueError, match="positive normal FP32"):
            _project(x, _source((scale, 0.5)), 0, None, api)
    check.assert_not_called()
    api.quantize.assert_not_called()
    api.mm.assert_not_called()


def test_cuda_capture_projection_assertion():
    api = mock.Mock(interleave=lambda scales: scales.flatten())
    x = torch.ones(1, 256, dtype=torch.bfloat16)
    api.quantize.return_value = (x, x)
    api.mm.return_value = x
    with mock.patch.object(torch.Tensor, "is_cuda", True), mock.patch(
        "torch.cuda.is_current_stream_capturing", return_value=True
    ), mock.patch("torch._assert_async") as check:
        _project(x, _source(), 0, None, api)
    check.assert_called_once()
    assert bool(check.call_args.args[0])


def test_zero_activation_and_subnormal_base_scale_fail_closed():
    quantize, mm = mock.Mock(), mock.Mock()
    quantize.return_value = (torch.zeros(1, 128, dtype=torch.uint8),
                             torch.zeros(128 * 16, dtype=torch.uint8))
    mm.return_value = torch.zeros(1, 256, dtype=torch.bfloat16)
    api = FlashinferNVFP4LoRAApi(quantize, lambda scales: scales.reshape(-1).clone(), mm)
    zero = torch.zeros(1, 256, dtype=torch.bfloat16)
    _project(zero, _source(), 0, None, api)
    torch.testing.assert_close(quantize.call_args.args[1], torch.ones(1))
    args = mm.call_args.args
    torch.testing.assert_close(args[4], torch.tensor([0.25]))
    assert args[5:] == (None, None, None)
    tiny = torch.finfo(torch.float32).tiny
    quantize.reset_mock()
    mm.reset_mock()
    with pytest.raises(ValueError, match="positive normal FP32 base scale"):
        _project(torch.ones_like(zero), _source((tiny, 0.5)), 0, None, api)
    quantize.assert_not_called()
    mm.assert_not_called()


def test_backend_configuration_and_training_reference_preserve_gradients():
    memory = {"frozen_weight_quantization": "nvfp4", "expert_weight_access": "active_dequant",
              "moe_kernel_backend": "flashinfer_nvfp4_lora"}
    validate_training_runtime_config(TrainingConfig.from_dict({"memory": memory}))
    for key, value in (("frozen_weight_quantization", "mxfp4"), ("nvfp4_scale_rule", "4over6_mse"),
                       ("expert_precision_plan_path", "plan.json")):
        with pytest.raises(ValueError, match="flashinfer_nvfp4_lora"):
            validate_training_runtime_config(TrainingConfig.from_dict({"memory": {**memory, key: value}}))
    torch.manual_seed(103)
    model = _model(width=32, rank=4)
    reference = copy.deepcopy(model)
    x = torch.randn(2, 32, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    scores = torch.randn(2, 2, requires_grad=True)
    sr = scores.detach().clone().requires_grad_()
    ids = torch.tensor([[0, -1], [1, 0]])
    with mock.patch(
        "mirai.core.models.compressed_weights.execution.flashinfer_nvfp4_lora._nvfp4_lora_api",
        side_effect=AssertionError("training must not import FlashInfer"),
    ):
        actual = build_moe_kernel_backend("flashinfer_nvfp4_lora", direct_routed=True).execute_direct(
            model, x, scores, ids
        )
    expected = reference.run_direct_routed(xr, sr, ids, _force_reference=True)
    torch.testing.assert_close(actual, expected)
    left = (x, scores, *model.expert_lora.parameters())
    right = (xr, sr, *reference.expert_lora.parameters())
    grads = torch.autograd.grad(actual.square().mean(), left)
    refs = torch.autograd.grad(expected.square().mean(), right)
    for actual_grad, expected_grad in zip(grads, refs, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)
    assert torch.count_nonzero(grads[1][ids == -1]) == 0


def test_backend_shim_requires_provider_and_preserves_route_slots():
    backend = build_moe_kernel_backend("flashinfer_nvfp4_lora", direct_routed=True)
    provider = mock.Mock()
    ids = torch.tensor([[0, -1]])
    provider.run_direct_routed_flashinfer_nvfp4_lora.return_value = "called"
    assert backend.execute_direct(provider, "x", "scores", ids) == "called"
    assert provider.run_direct_routed_flashinfer_nvfp4_lora.call_args.args[2] is ids
    with pytest.raises(RuntimeError, match="expert provider"):
        backend.execute_direct(object(), "x", "scores", ids)
    with pytest.raises(ValueError, match="direct-routed"):
        build_moe_kernel_backend("flashinfer_nvfp4_lora", direct_routed=False)


def _activation_reference(value: torch.Tensor) -> torch.Tensor:
    maximum = value.float().abs().amax()
    global_scale = torch.where(maximum == 0, torch.ones_like(maximum),
                               (maximum / (448.0 * 6.0)).clamp(min=1e-30))
    blocks = value.float().reshape(-1, 16)
    scale = ((blocks.abs().amax(dim=1) / 6) / global_scale).clamp(max=448)
    scale = scale.to(torch.float8_e4m3fn).float()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    normalized = blocks / (safe * global_scale).unsqueeze(1)
    levels = torch.tensor([-6., -4., -3., -2., -1.5, -1., -0.5, 0.,
                           0.5, 1., 1.5, 2., 3., 4., 6.], device=value.device)
    nearest = (normalized.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    return (levels[nearest] * (scale * global_scale).unsqueeze(1)).reshape_as(value)


def test_real_sm100_nvfp4_lora_two_stage_reference():
    if os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1":
        pytest.skip("configured remote CUDA validation required")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {(10, 0), (10, 3)}:
        pytest.skip("SM100 or SM103 required")
    pytest.importorskip("flashinfer")
    torch.manual_seed(104)
    model = _model().cuda().eval()
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16) / 4
    scores = torch.tensor([[0.25, -0.5], [1.5, 0.3], [0.7, 3.0], [2.0, 2.0]], device="cuda")
    ids = torch.tensor([[0, 1], [1, 0], [1, -1], [-1, -1]], device="cuda")
    expected = torch.zeros_like(x, dtype=torch.float32)

    def project(value, key, expert):
        weight = model._dequantize_expert(key, expert, dtype=torch.float32, device=x.device)
        adapter = model.expert_lora[key]
        base = F.linear(_activation_reference(value), weight)
        d = F.linear(value, adapter.lora_a[expert].to(torch.bfloat16))
        delta = F.linear(d.float(), adapter.lora_b[expert].float()) * 0.75
        return (base + delta).to(torch.bfloat16)

    with torch.no_grad():
        actual = model.run_direct_routed_flashinfer_nvfp4_lora(x, scores, ids)
        for expert in range(model.num_experts):
            routes = torch.nonzero(ids == expert, as_tuple=False)
            if routes.numel() == 0:
                continue
            token_ids, slots = routes[:, 0], routes[:, 1]
            routed = x.index_select(0, token_ids)
            gate, up = project(routed, "w1", expert), project(routed, "w3", expert)
            hidden = F.silu(gate) * up
            result = project(hidden, "w2", expert)
            expected.index_add_(0, token_ids, result.float() * scores[token_ids, slots, None])
    assert torch.count_nonzero(actual[-1]) == 0
    relative_error = (actual.float() - expected).norm() / expected.norm().clamp(min=1e-8)
    assert relative_error < 0.08


def test_route_grouping_and_scale_cache(monkeypatch):
    from mirai.core.models.compressed_weights.execution.flashinfer_moe import NVFP4Projection
    from mirai.core.models.compressed_weights.execution.flashinfer_nvfp4_lora import _lora_sources

    projections = tuple(NVFP4Projection(s.codes.view(2, -1, 8), s.scales.view(2, -1),
                                         s.dequant_scales, s.shape, 0) for s in (_source(), _source(), _source()))
    model = SimpleNamespace(num_experts=2, _combine_expert_inputs=torch.mul)
    x = torch.arange(1, 5, dtype=torch.bfloat16)[:, None].expand(-1, 256)
    ids = torch.tensor([[1, 0], [1, -1], [1, 0], [0, 1]])
    interleave = mock.Mock(side_effect=lambda s: s.flatten().clone())
    api = FlashinferNVFP4LoRAApi(lambda v, *a, **k: (v, v), interleave, lambda v, *a: v.clone())
    item = mock.Mock(side_effect=torch.Tensor.item)
    monkeypatch.setattr(torch.Tensor, "item", lambda v: item(v))

    def run(stream=1):
        item.reset_mock()
        sources = _lora_sources(model, projections, x.device, stream)
        return _execute_nvfp4_lora_routes(model, x, torch.ones_like(ids), ids, sources,
                                          (None,) * 3, api, chunk_size=4)

    with mock.patch.object(torch, "nonzero", wraps=torch.nonzero) as nz, mock.patch.object(
        torch, "argsort", wraps=torch.argsort
    ) as sort:
        y = run()
    assert nz.call_count == 0 and sort.call_count == 2 and item.call_count <= 6
    assert all(call.kwargs["stable"] for call in sort.call_args_list)
    torch.testing.assert_close(y, x.square() * (ids >= 0).sum(1, keepdim=True))
    assert interleave.call_count == 6
    run()
    assert item.call_count == 0
    assert interleave.call_count == 6
    projections[0].scales.add_(1)
    run()
    assert interleave.call_count == 12
    run(stream=2)
    assert interleave.call_count == 18
    run(stream=1)
    assert interleave.call_count == 24
