"""Reference and ownership contracts for single-device relay recomputation."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.magi2_preview.expert_lora import Magi2ExpertLoRA
from mirai.core.models.magi2_preview.grouped_moe import (
    Magi2GroupedMoEBackend,
    Magi2GroupedMoEPlan,
    Magi2QuantizedGroupedMoEBackend,
    resolve_magi2_moe_execution,
)
from mirai.core.models.magi2_preview.quantized_experts import Magi2PackedExpertStore
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


def _compressed(device="cpu", *, width=8, intermediate=16, experts=4, access="active_dequant"):
    module = CompressedGroupedExperts.from_empty(
        num_experts=experts, group_sizes=4, expert_weight_access=access,
        expert_dequant_chunk_size=experts if access == "chunked_dequant" else 0,
        quant_format="int8",
    )
    for key, shape in (("w1", (experts, intermediate, width)),
                       ("w3", (experts, intermediate, width)),
                       ("w2", (experts, width, intermediate))):
        module.load_dense_weight(key, torch.randn(shape) * 0.1)
        adapter = module.attach_expert_lora(tensor_name=key, adapter_name=key, rank=2, alpha=2)
        with torch.no_grad():
            adapter.lora_b.normal_(std=0.1)
    return module.to(device)


def _magi2():
    groups, width, intermediate = 8, 8, 16
    store = Magi2PackedExpertStore(num_groups=groups, quant_format="int4")
    module = nn.Module()
    module.num_experts = 4
    module.mirai_nf4_experts = store
    module._mirai_expert_lora = nn.ModuleDict()
    for key, shape in (("W_gate", (groups, width, intermediate)),
                       ("W_up", (groups, width, intermediate)),
                       ("W_down", (groups, intermediate, width))):
        store.quantize_dense(key, torch.randn(shape) * 0.1)
        adapter = Magi2ExpertLoRA(
            adapter_name=key, num_experts=groups, in_features=shape[1],
            out_features=shape[2], rank=2, alpha=2,
        )
        with torch.no_grad():
            adapter.lora_b.normal_(std=0.1)
        module._mirai_expert_lora[key] = adapter
    return module


def _gradients(output, x, scores, params):
    loss = output.square().mean()
    return (output.detach(), loss.detach(), *torch.autograd.grad(loss, (x, scores, *params)))


@pytest.mark.parametrize("autocast", [False, True])
def test_compressed_relay_matches_direct_reference_with_duplicate_slots(autocast):
    torch.manual_seed(741)
    module = _compressed()
    params = tuple(module.parameters())
    indices = torch.tensor([[0, 0, 1], [1, 2, 1], [2, 0, 0], [1, 1, 2], [0, 2, 2]])
    source = torch.randn(5, 8)
    score_source = torch.randn(3, 5).t()  # noncontiguous [tokens, top_k]

    def run(mode):
        x = source.detach().clone().requires_grad_()
        scores = score_source.detach().clone().requires_grad_()
        with active_moe_optimization_policy(MoEOptimizationPolicy(moe_expert_autograd=mode)):
            with torch.autocast("cpu", enabled=autocast, dtype=torch.bfloat16):
                output = module.run_direct_routed(x, scores, indices)
            return _gradients(output, x, scores, params)

    reference, relay = run("standard"), run("relay_per_expert")
    for expected, actual in zip(reference, relay):
        torch.testing.assert_close(actual, expected, rtol=2e-2 if autocast else 1e-5, atol=2e-3 if autocast else 1e-6)
    assert not relay[4][3].count_nonzero()  # inactive expert's factor row


@pytest.mark.parametrize("autocast", [False, True])
def test_magi2_relay_matches_packed_grouped_reference_with_trailing_chunk(autocast):
    torch.manual_seed(742)
    module = _magi2()
    params = tuple(module._mirai_expert_lora.parameters())
    source = torch.randn(5, 2, 8)
    score_source = torch.randn(2, 5, 2)
    indices = torch.tensor([[[0, 0], [1, 0], [1, 2], [2, 2], [0, 1]],
                            [[1, 1], [2, 0], [1, 0], [2, 1], [0, 2]]])

    def run(mode):
        x = source.clone().requires_grad_()
        scores = score_source.clone().requires_grad_()
        backend = Magi2QuantizedGroupedMoEBackend(
            Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"),
            token_chunk_size=3, expert_autograd=mode,
        )
        with torch.autocast("cpu", enabled=autocast, dtype=torch.bfloat16):
            output = backend.execute(module, x, scores, indices)
        return _gradients(output, x, scores, params)

    reference, relay = run("standard"), run("relay_per_expert")
    for expected, actual in zip(reference, relay):
        torch.testing.assert_close(actual, expected, rtol=3e-2 if autocast else 1e-5, atol=3e-3 if autocast else 1e-6)


def test_relay_retains_packed_generation_and_detects_in_place_mutation():
    torch.manual_seed(743)
    module = _compressed()
    indices = torch.tensor([[0, 1], [1, 0]])
    scores = torch.randn(2, 2)
    source = torch.randn(2, 8)
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_expert_autograd="relay_per_expert")):
        reference_x = source.clone().requires_grad_()
        reference = torch.autograd.grad(module.run_direct_routed(reference_x, scores, indices).sum(), reference_x)[0]
        x = source.clone().requires_grad_()
        output = module.run_direct_routed(x, scores, indices)
        original = module.w1_int8
        module._buffers["w1_int8"] = original.clone().zero_()
        actual = torch.autograd.grad(output.sum(), x)[0]
        torch.testing.assert_close(actual, reference)
        module._buffers["w1_int8"] = original
        output = module.run_direct_routed(x, scores, indices)
        original.add_(1)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            torch.autograd.grad(output.sum(), x)


def test_relay_saves_no_dense_dequantized_weight_and_rejects_dropout():
    module = _compressed().to(dtype=torch.bfloat16)
    x = torch.randn(5, 8, dtype=torch.bfloat16, requires_grad=True)
    scores = torch.randn(5, 2, requires_grad=True)
    indices = torch.tensor([[0, 0], [1, 0], [1, 2], [2, 2], [0, 1]])
    saved = []
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_expert_autograd="relay_per_expert")):
        with torch.autograd.graph.saved_tensors_hooks(lambda tensor: saved.append(tensor) or tensor, lambda tensor: tensor):
            output = module.run_direct_routed(x, scores, indices)
        assert not any(t.dtype == torch.bfloat16 and tuple(t.shape) in {(16, 8), (8, 16)} for t in saved)
        output.sum().backward()
        module.expert_lora["w1"].set_rank_dropout(0.1)
        with pytest.raises(ValueError, match="deterministic"):
            module.run_direct_routed(x, scores, indices)


def test_relay_config_is_default_off_and_dense_mode_is_explicit():
    assert MoEOptimizationPolicy().moe_expert_autograd == "standard"
    assert MoEOptimizationPolicy(moe_expert_autograd="relay_per_expert").moe_expert_autograd == "relay_per_expert"
    assert MoEOptimizationPolicy(moe_expert_autograd="relay_per_expert").requests_runtime_behavior()
    assert resolve_magi2_moe_execution(MoEOptimizationPolicy(moe_expert_autograd="relay_per_expert")) is not None
    with pytest.raises(ValueError, match="segmented_recompute"):
        resolve_magi2_moe_execution(MoEOptimizationPolicy(moe_expert_autograd="segmented_recompute"))


def test_dense_magi2_selected_expert_gradients_match_reference():
    torch.manual_seed(744)
    module = nn.Module()
    module.num_experts = 4
    module.W_gate = nn.Parameter(torch.randn(8, 8, 16) * 0.1)
    module.W_up = nn.Parameter(torch.randn(8, 8, 16) * 0.1)
    module.W_down = nn.Parameter(torch.randn(8, 16, 8) * 0.1)
    params = (module.W_gate, module.W_up, module.W_down)
    source = torch.randn(5, 2, 8)
    score_source = torch.randn(2, 5, 2)
    indices = torch.tensor([[[0, 0], [1, 0], [1, 2], [2, 2], [0, 1]],
                            [[1, 1], [2, 0], [1, 0], [2, 1], [0, 2]]])

    def reference(x, scores):
        result = torch.zeros_like(x)
        for head in range(2):
            head_output = torch.zeros_like(x[:, head])
            for expert in range(4):
                token, slot = torch.nonzero(indices[head] == expert, as_tuple=True)
                if token.numel() == 0:
                    continue
                group = head * 4 + expert
                rows = x[:, head].index_select(0, token)
                gate = (rows @ module.W_gate[group]).float().clamp(max=7)
                up = (rows @ module.W_up[group]).float().clamp(min=-7, max=7)
                hidden = (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(module.W_down.dtype)
                expert_output = hidden @ module.W_down[group]
                head_output = head_output.index_add(0, token, expert_output * scores[head, token, slot, None])
            result[:, head] = head_output
        return result

    values = []
    for mode in ("reference", "relay"):
        x, scores = source.clone().requires_grad_(), score_source.clone().requires_grad_()
        if mode == "reference":
            output = reference(x, scores)
        else:
            backend = Magi2GroupedMoEBackend(
                Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"),
                expert_autograd="relay_per_expert", token_chunk_size=3,
            )
            output = backend.execute(module, x, scores, indices)
        values.append(_gradients(output, x, scores, params))
    for expected, actual in zip(*values):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert values[1][4][3].count_nonzero() == 0
    module.W_up.requires_grad_(False)
    with pytest.raises(ValueError, match="all three"):
        backend.execute(module, source, score_source, indices)
