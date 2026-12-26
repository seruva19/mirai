"""CPU layouts and opt-in SM120 probes for grouped FP8 expert inference."""

from __future__ import annotations

import copy
import os
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mirai.config.schema import TrainingConfig
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.compressed_weights.execution.flashinfer_grouped_moe import (
    _MAX_PREPARATION_BYTES,
    _grouped_api,
    _source_projection,
    preparation_bytes,
    prepare_grouped_weights,
    quantize_grouped_activations,
    route_grouped,
)
from mirai.core.moe.runtime.kernels import build_moe_kernel_backend
from mirai.core.training.runtime.contract import validate_training_runtime_config


def _experts(fmt: str, *, adapter: bool = False) -> CompressedGroupedExperts:
    class Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 4
            self.w1 = nn.Parameter(torch.randn(4, 128, 128) / 8, requires_grad=False)
            self.w3 = nn.Parameter(torch.randn(4, 128, 128) / 8, requires_grad=False)
            self.w2 = nn.Parameter(torch.randn(4, 128, 128) / 8, requires_grad=False)

    model = CompressedGroupedExperts(
        Base(), quant_format=fmt, expert_weight_access="chunked_dequant",
        expert_dequant_chunk_size=2,
    )
    if adapter:
        lora = model.attach_expert_lora(tensor_name="w1", adapter_name="test", rank=4, alpha=4)
        with torch.no_grad():
            lora.lora_b.normal_()
    return model


@pytest.mark.parametrize("fmt", ["fp8", "mxfp8_e4m3"])
def test_stored_weight_codes_and_scale_layout_are_preserved(fmt):
    model = _experts(fmt)
    gate, up, down = (_source_projection(model, role, torch.device("cpu"))
                      for role in ("gate", "up", "down"))
    weights = prepare_grouped_weights(gate, up, down)
    assert torch.equal(weights.first.view(torch.uint8)[:, :128], up.codes)
    assert torch.equal(weights.first.view(torch.uint8)[:, 128:], gate.codes)
    assert torch.equal(weights.down.view(torch.uint8), down.codes)
    if fmt == "fp8":
        assert torch.equal(weights.first_scale, torch.cat((up.scales, gate.scales), 1).transpose(1, 2))
        assert torch.equal(weights.down_scale, down.scales.transpose(1, 2))
        assert weights.first_scale.is_contiguous()
    else:
        assert weights.first_scale.stride(1) == 1
        assert weights.first_scale.stride(2) == 256
        recovered = weights.first_scale.transpose(1, 2).contiguous().view(torch.uint8)
        recovered = recovered.view(4, 1, 256, 4).permute(0, 2, 1, 3).reshape(4, 256, 4)
        assert torch.equal(recovered, torch.cat((up.scales, gate.scales), 1))


@pytest.mark.parametrize("fmt", ["fp8", "mxfp8_e4m3"])
def test_route_slots_and_scale_side_padding_preserve_expert_segments(fmt):
    x = torch.stack([torch.full((128,), n, dtype=torch.bfloat16) for n in (1, 2, 3, 4)])
    scores = torch.tensor([[-2.0, 99.0], [0.25, -0.5], [0.0, 9.0], [7.0, 8.0]])
    ids = torch.tensor([[2, -1], [0, 2], [0, -1], [-1, -1]])
    routes = route_grouped(x, scores, ids, 4)
    assert routes.indptr.tolist() == [0, 2, 2, 4, 4]
    assert routes.token_indices.tolist() == [1, 2, 0, 1]
    assert routes.scores.tolist() == [0.25, 0.0, -2.0, -0.5]
    codes, scales = quantize_grouped_activations(routes.tokens, routes, fmt)
    assert codes.shape == (4, 128)
    # Expert 0 starts at scale row 0 and expert 2 at scale row 8.
    if fmt == "fp8":
        assert scales.shape == (1, 16) and scales.is_contiguous()
        assert torch.count_nonzero(scales[0, [0, 1, 8, 9]]) == 4
        assert torch.count_nonzero(scales[0, [2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15]]) == 0
    else:
        assert scales.shape == (16, 1) and scales.stride(0) == 1
        assert torch.count_nonzero(scales[[0, 1, 8, 9], 0]) == 4
        assert torch.count_nonzero(scales[[2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15], 0]) == 0


@pytest.mark.parametrize("fmt", ["fp8", "mxfp8_e4m3"])
def test_training_reference_retains_loss_input_score_and_adapter_gradients(fmt):
    torch.manual_seed(7)
    model = _experts(fmt, adapter=True)
    reference = copy.deepcopy(model)
    indices = torch.tensor([[0, -1], [1, 0], [-1, -1]])
    x = torch.randn(3, 128, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    scores = torch.randn(3, 2, requires_grad=True)
    sr = scores.detach().clone().requires_grad_()
    with mock.patch(
        "mirai.core.models.compressed_weights.execution.flashinfer_grouped_moe._grouped_api",
        side_effect=AssertionError("training must not load FlashInfer"),
    ):
        actual = model.run_direct_routed_flashinfer_grouped(x, scores, indices)
    expected = reference.run_direct_routed(xr, sr, indices, _force_reference=True)
    loss, reference_loss = actual.square().mean(), expected.square().mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(loss, reference_loss)
    grads = torch.autograd.grad(loss, (x, scores, *model.expert_lora["w1"].parameters()))
    refs = torch.autograd.grad(reference_loss, (xr, sr, *reference.expert_lora["w1"].parameters()))
    for grad, ref in zip(grads, refs):
        torch.testing.assert_close(grad, ref)
    assert torch.count_nonzero(grads[1][indices == -1]) == 0


def test_backend_is_explicit_and_capability_check_precedes_import():
    provider = mock.Mock()
    ids = torch.tensor([[0, -1]])
    build_moe_kernel_backend("flashinfer_grouped", direct_routed=True).execute_direct(provider, "x", "s", ids)
    assert provider.run_direct_routed_flashinfer_grouped.call_args.args[2] is ids
    with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
        "torch.cuda.get_device_capability", return_value=(8, 6)
    ), mock.patch("importlib.import_module", side_effect=AssertionError("unexpected import")):
        with pytest.raises(RuntimeError, match="SM120"):
            _grouped_api(torch.device("cuda:0"), "fp8")


@pytest.mark.parametrize("fmt", ["fp8", "mxfp8_e4m3"])
def test_masked_training_routes_have_zero_outputs_and_gradients(fmt):
    model = _experts(fmt, adapter=True)
    x = torch.randn(2, 128, requires_grad=True)
    scores = torch.randn(2, 2, requires_grad=True)
    result = model.run_direct_routed_flashinfer_grouped(x, scores, torch.full((2, 2), -1))
    assert torch.count_nonzero(result) == 0
    grads = torch.autograd.grad(result.sum(), (x, scores, *model.expert_lora["w1"].parameters()))
    assert all(torch.count_nonzero(grad) == 0 for grad in grads)


@pytest.mark.parametrize("fmt", ["fp8", "mxfp8_e4m3"])
def test_grouped_policy_accepts_formats_and_rejects_competing_execution(fmt):
    memory = {"frozen_weight_quantization": fmt, "expert_weight_access": "active_dequant",
              "moe_kernel_backend": "flashinfer_grouped"}
    validate_training_runtime_config(TrainingConfig.from_dict({"memory": memory}))
    for key, value in (("moe_gemm_backend_forward", "bmm"),
                       ("moe_expert_autograd", "relay_per_expert"),
                       ("expert_precision_plan_path", "plan.json")):
        with pytest.raises(ValueError, match="flashinfer_grouped"):
            validate_training_runtime_config(TrainingConfig.from_dict({"memory": {**memory, key: value}}))


def test_preparation_budget_counts_expanded_routes_and_weight_reorder():
    assert preparation_bytes((2, 128, 128), 4, 8, "fp8") < _MAX_PREPARATION_BYTES
    assert preparation_bytes((128, 4096, 4096), 100, 800, "mxfp8_e4m3") > _MAX_PREPARATION_BYTES


def _quantized_reference(x: torch.Tensor, fmt: str) -> torch.Tensor:
    block = 128 if fmt == "fp8" else 32
    tiles = x.float().reshape(x.shape[0], -1, block)
    scale = tiles.abs().amax(dim=-1).clamp(min=1e-4) / 448.0
    if fmt == "mxfp8_e4m3":
        scale = torch.pow(2.0, torch.ceil(torch.log2(scale)))
    codes = (tiles / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (codes.float() * scale.unsqueeze(-1)).reshape_as(x)


@pytest.mark.parametrize("fmt", ["fp8", "mxfp8_e4m3"])
def test_real_grouped_fp8_matches_two_stage_reference(fmt):
    if os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1":
        pytest.skip("configured remote CUDA validation required")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    pytest.importorskip("flashinfer")
    torch.manual_seed(9)
    model = _experts(fmt).cuda().eval()
    x = torch.randn(5, 128, device="cuda", dtype=torch.bfloat16) / 4
    scores = torch.tensor([[0.7, -0.4], [1.0, 0.0], [-0.5, 0.3], [0.0, 0.0], [1.0, 1.0]], device="cuda")
    indices = torch.tensor([[2, 0], [0, -1], [2, 0], [-1, -1], [0, -1]], device="cuda")
    expected = torch.zeros_like(x, dtype=torch.float32)
    with torch.no_grad():
        actual = model.run_direct_routed_flashinfer_grouped(x, scores, indices)
        for token in range(x.shape[0]):
            for slot in range(indices.shape[1]):
                expert = int(indices[token, slot].item())
                if expert < 0:
                    continue
                gate, up, down = [model._dequantize_expert(key, expert, dtype=torch.float32, device=x.device)
                                  for key in ("w1", "w3", "w2")]
                a = _quantized_reference(x[token:token + 1], fmt)
                h = (F.silu(F.linear(a, gate)) * F.linear(a, up)).to(torch.bfloat16)
                result = F.linear(_quantized_reference(h, fmt), down).to(torch.bfloat16)
                expected[token] += result[0].float() * scores[token, slot]
    torch.testing.assert_close(actual.float(), expected, rtol=0.08, atol=0.01)
    assert torch.count_nonzero(actual[3]) == 0


@pytest.mark.parametrize("fmt", ["fp8", "mxfp8_e4m3"])
def test_grouped_pack_generation_and_stream(fmt):
    from mirai.core.models.compressed_weights.execution import flashinfer_grouped_moe as fi

    model = _experts(fmt)

    def pack(stream):
        sources = tuple(_source_projection(model, role, torch.device("cpu")) for role in ("gate", "up", "down"))
        return fi._cached_grouped_weights(model, sources, stream)

    with mock.patch.object(fi, "prepare_grouped_weights", wraps=prepare_grouped_weights) as spy:
        first = pack(1)
        assert pack(1) is first and spy.call_count == 1
        _source_projection(model, "gate", torch.device("cpu")).codes.zero_()
        second = pack(1)
        assert second is not first and spy.call_count == 2
        assert pack(2) is not second
        assert pack(1) is not second
        model.cpu()
        assert spy.call_count == 4
        pack(1)
        assert spy.call_count == 5


def test_pack_cache_discards_unversioned_and_released_buffers():
    import weakref
    from mirai.core.models.compressed_weights.execution.flashinfer_moe import _pack_cache, _tensor_versions

    model = _experts("fp8")
    source = torch.ones(1)
    entries = _pack_cache(model, _tensor_versions((source,)), 1, (source,))
    entries["derived"] = torch.ones(1)
    ref = weakref.ref(entries["derived"])
    del source
    assert ref() is None
    with torch.inference_mode():
        tensors = (torch.ones(1),)
        version = _tensor_versions(tensors)
        assert version is None
        _pack_cache(model, version, 1, tensors)["derived"] = torch.ones(1)
        assert not _pack_cache(model, version, 1, tensors)
        assert not hasattr(model, "_flashinfer_pack_cache")
