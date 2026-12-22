"""Tests for MoE & LoRA optimizations."""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mirai.core.models.adapters.lora import LoRALinear
from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic, packed_route
from mirai.core.models.magi2_preview import grouped_moe, router_triton
from mirai.core.models.magi2_preview.quantized_experts import _new_expert_store
from mirai.core.models.vidu_s3 import ops as vidu_ops
from mirai.core.moe.runtime.routed_gemm_triton import sorted_gather_backward


def _make_fp8_store(num_groups: int, d_head: int, d_expert: int, seed: int = 17):
    rng = torch.Generator().manual_seed(seed)
    store = _new_expert_store(num_groups=num_groups, blocksize=64, quant_format="fp8")
    store.quantize_dense("W_gate", torch.randn(num_groups, d_head, d_expert, generator=rng) * 0.2)
    store.quantize_dense("W_up", torch.randn(num_groups, d_head, d_expert, generator=rng) * 0.2)
    store.quantize_dense("W_down", torch.randn(num_groups, d_expert, d_head, generator=rng) * 0.2)
    return store


class TestWR01ActivationGatherReplay:
    @pytest.mark.parametrize("top_k", [1, 6])
    @pytest.mark.parametrize("use_checkpoint", [False, True])
    def test_segmented_mlp_gather_replay_bitwise_parity_and_savings(self, top_k: int, use_checkpoint: bool) -> None:
        torch.manual_seed(101 + top_k)
        num_tokens = 8
        d_head = 32
        d_expert = 48
        num_experts = 8
        store = _make_fp8_store(num_experts, d_head, d_expert, seed=42)
        store.set_expert_weight_access_policy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=3)

        # Build routed layout: [num_tokens, top_k] expert assignments.
        topk_ids = torch.randint(0, num_experts, (num_tokens, top_k))
        flat_experts = topk_ids.reshape(-1)
        order = flat_experts.argsort(stable=True)
        offsets = grouped_moe.Magi2GroupedMoEBackend._grouped_offsets(flat_experts, num_experts)
        sorted_rows = torch.div(order, top_k, rounding_mode="floor")

        x_ref = torch.randn(num_tokens, d_head, requires_grad=True)
        x_replay = x_ref.detach().clone().requires_grad_(True)
        grad_out = torch.randn(num_tokens * top_k, d_head)

        saves_ref = []
        with capture_packed_traffic(max_rows=256, saves=saves_ref), packed_route(None):
            def run_ref(inp):
                return grouped_moe._SegmentedQuantizedExpertMlp.apply(
                    inp.index_select(0, sorted_rows), offsets, store, "bmm", "bmm", "torch",
                )

            out_ref = checkpoint(run_ref, x_ref, use_reentrant=False) if use_checkpoint else run_ref(x_ref)

        saves_replay = []
        with capture_packed_traffic(max_rows=256, saves=saves_replay), packed_route(None):
            def run_replay(inp):
                return grouped_moe._SegmentedQuantizedExpertMlp.apply(
                    inp, offsets, store, "bmm", "bmm", "torch", None, order, top_k,
                )

            out_replay = checkpoint(run_replay, x_replay, use_reentrant=False) if use_checkpoint else run_replay(x_replay)

        torch.testing.assert_close(out_replay, out_ref, rtol=0, atol=0)
        dx_ref = torch.autograd.grad(out_ref, x_ref, grad_out)[0]
        dx_replay = torch.autograd.grad(out_replay, x_replay, grad_out)[0]
        torch.testing.assert_close(dx_replay, dx_ref, rtol=0, atol=0)

        if not use_checkpoint:
            ref_act = sum(s.logical_bytes for s in saves_ref if s.role == "activation")
            replay_act = sum(s.logical_bytes for s in saves_replay if s.role == "activation")
            assert ref_act == num_tokens * top_k * d_head * 4
            assert replay_act == num_tokens * d_head * 4
            if top_k == 6:
                savings = 1.0 - (replay_act / ref_act)
                assert abs(savings - (5.0 / 6.0)) < 1e-9


class TestWR03ZeroSyncRoutingAndBitwiseTopK:
    def test_no_unique_consecutive_in_hot_routing_functions(self) -> None:
        for fn in (
            grouped_moe.Magi2GroupedMoEBackend._grouped_branch_features,
            vidu_ops._route_assignments_offsets,
            vidu_ops._route_assignments,
        ):
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            calls = {
                node.func.attr
                for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            }
            assert "unique_consecutive" not in calls

    def test_vidu_route_assignments_offsets_has_no_host_syncs(self) -> None:
        tree = ast.parse(textwrap.dedent(inspect.getsource(vidu_ops._route_assignments_offsets)))
        forbidden = {"tolist", "item", "unique_consecutive", "nonzero", "synchronize", "bincount"}
        calls = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert not (calls & forbidden)

        topk_idx = torch.tensor([[3, 0], [1, 3], [0, 3]], dtype=torch.int64)
        rows, order, counts, boundaries = vidu_ops._route_assignments_offsets(topk_idx, 5)
        assert counts.tolist() == [2, 1, 0, 3, 0]
        assert boundaries.dtype == torch.int32
        assert boundaries.tolist() == [2, 3, 3, 6, 6]
        assert rows.tolist() == [0, 2, 1, 0, 1, 2]
        assert order.tolist() == [1, 4, 2, 0, 3, 5]

    def test_sorted_gather_backward_exact_and_accumulating(self) -> None:
        torch.manual_seed(77)
        grad_sorted = torch.randn(18, 24)
        gather_rows = torch.tensor([2, 0, 2, 5, 1, 2, 0, 4, 5, 1, 3, 2, 0, 5, 4, 1, 2, 0], dtype=torch.int64)
        ref = torch.zeros(7, 24)
        ref.index_add_(0, gather_rows, grad_sorted)
        actual = sorted_gather_backward(grad_sorted, gather_rows, 7)
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)

        # Accumulate into existing buffer in two halves.
        acc = torch.zeros(7, 24)
        sorted_gather_backward(grad_sorted[:9], gather_rows[:9], 7, out=acc)
        sorted_gather_backward(grad_sorted[9:], gather_rows[9:], 7, out=acc)
        torch.testing.assert_close(acc, ref, rtol=1e-6, atol=1e-6)

        # Empty input returns untouched out.
        empty_out = sorted_gather_backward(torch.empty(0, 24), torch.empty(0, dtype=torch.int64), 7)
        assert empty_out.shape == (7, 24) and float(empty_out.abs().max()) == 0.0

    @pytest.mark.parametrize("normalize", [False, True])
    def test_bitwise_tie_breaking_stress(self, normalize: bool) -> None:
        torch.manual_seed(91)
        experts = 32
        logits = torch.zeros(2, 6, experts, dtype=torch.float32)
        bias = torch.zeros(2, experts, dtype=torch.float32)
        # Row 0: all ties at exact 0.0 (and -0.0).
        logits[:, 0, 1::2] = -0.0
        # Row 1: tied negative values with tied winners at indices 2, 5, 12.
        logits[:, 1, :] = -10.0
        logits[:, 1, 5] = -1.0
        logits[:, 1, 12] = -1.0
        logits[:, 1, 2] = -1.0
        # Row 2: NaN tie-breaking (NaN -> +inf, lowest index wins).
        logits[:, 2, 19] = float("nan")
        logits[:, 2, 7] = float("nan")
        # Row 3: random finite values with injected ties.
        logits[:, 3, :] = torch.randn(2, experts)
        logits[:, 3, 10] = logits[:, 3, 3]
        # Row 4: -inf and +inf ties.
        logits[:, 4, :] = -float("inf")
        logits[:, 4, 11] = float("inf")
        logits[:, 4, 4] = float("inf")

        probs, ids = router_triton.bitwise_sigmoid_topk_reference(
            logits, bias, top_k=6, normalize=normalize
        )
        # Re-running produces bitwise-identical outputs.
        probs2, ids2 = router_triton.bitwise_sigmoid_topk_reference(
            logits, bias, top_k=6, normalize=normalize
        )
        assert torch.equal(ids, ids2)
        torch.testing.assert_close(probs, probs2, rtol=0, atol=0, equal_nan=True)

        # Row 0: exact ties pick lowest indices [0, 1, 2, 3, 4, 5].
        assert ids[0, 0].tolist() == [0, 1, 2, 3, 4, 5]
        # Row 1: tied winners at 2, 5, 12 appear in ascending index order first.
        assert ids[0, 1, :3].tolist() == [2, 5, 12]
        # Row 2: NaNs at 7, 19 win first in ascending index order.
        assert ids[0, 2, :2].tolist() == [7, 19]
        # Row 4: +inf at 4, 11 win first in ascending index order.
        assert ids[0, 4, :2].tolist() == [4, 11]

        # Match stable descending argsort on non-NaN rows.
        scores = torch.sigmoid(logits)
        selection = scores + bias[:, None, :]
        expected_ids = selection.argsort(dim=-1, descending=True, stable=True)[..., :6]
        assert torch.equal(ids[:, 0], expected_ids[:, 0])
        assert torch.equal(ids[:, 1], expected_ids[:, 1])
        assert torch.equal(ids[:, 3], expected_ids[:, 3])
        assert torch.equal(ids[:, 4], expected_ids[:, 4])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_zero_sync_vidu_and_sorted_gather_backward(self) -> None:
        device = torch.device("cuda")
        torch.manual_seed(303)
        fc1 = torch.randn(4, 32, 32, dtype=torch.bfloat16, device=device) * 0.2
        fc2 = torch.randn(4, 32, 32, dtype=torch.bfloat16, device=device) * 0.2
        mlp = vidu_ops.GroupedNVFP4MLP.from_float(fc1, fc2).to(device)
        x = torch.randn(2, 6, 32, dtype=torch.bfloat16, device=device, requires_grad=True)
        topk_idx = torch.randint(0, 4, (2, 6, 2), device=device)
        topk_w = torch.softmax(torch.randn(2, 6, 2, device=device), dim=-1)

        # Warm up any lazy CUDA state before strict sync debug check.
        _ = vidu_ops._route_assignments_offsets(topk_idx, 4)
        g_in = torch.randn(24, 32, dtype=torch.bfloat16, device=device)
        g_rows = torch.randint(0, 12, (24,), device=device)
        _ = sorted_gather_backward(g_in, g_rows, 12)

        prev = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            _ = vidu_ops._route_assignments_offsets(topk_idx, 4)
            out1 = sorted_gather_backward(g_in, g_rows, 12)
            out2 = sorted_gather_backward(g_in, g_rows, 12)
        finally:
            torch.cuda.set_sync_debug_mode(prev)
        assert torch.equal(out1, out2)
        ref = torch.zeros(12, 32, dtype=torch.float32, device=device)
        ref.index_add_(0, g_rows, g_in.float())
        torch.testing.assert_close(out1.float(), ref, rtol=1e-2, atol=1e-2)
        _ = mlp(x, topk_idx, topk_w, use_native=False)

        # uint8 topk_idx with num_experts=256 must NOT overflow uint8 < 256 comparison.
        fc1_256 = torch.randn(256, 32, 32, dtype=torch.bfloat16, device=device) * 0.1
        fc2_256 = torch.randn(256, 32, 32, dtype=torch.bfloat16, device=device) * 0.1
        mlp_256 = vidu_ops.GroupedNVFP4MLP.from_float(fc1_256, fc2_256).to(device)
        x_u8 = torch.randn(1, 1, 32, dtype=torch.bfloat16, device=device)
        idx_u8 = torch.tensor([[[0, 255]]], dtype=torch.uint8, device=device)
        w_u8 = torch.tensor([[[0.5, 0.5]]], dtype=torch.float32, device=device)
        y_u8 = mlp_256(x_u8, idx_u8, w_u8, use_native=False)
        torch.cuda.synchronize()
        assert y_u8.shape == (1, 1, 32) and torch.isfinite(y_u8).all()


class TestWR05AddmmLoRAResidual:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("shape", [(16,), (4, 16), (2, 5, 16), (0, 16)])
    def test_addmm_parity_and_autograd(self, dtype: torch.dtype, shape: tuple[int, ...]) -> None:
        torch.manual_seed(505)
        base = nn.Linear(16, 24, bias=True).to(dtype=dtype)
        lora = LoRALinear(base, rank=4, alpha=8.0)
        with torch.no_grad():
            lora.lora_a.copy_(torch.randn_like(lora.lora_a) * 0.25)
            lora.lora_b.copy_(torch.randn_like(lora.lora_b) * 0.25)
        lora = lora.to(dtype=dtype)

        x = torch.randn(*shape, dtype=dtype, requires_grad=True)
        out = lora(x)
        assert out.shape == (*shape[:-1], 24)
        assert out.dtype == dtype

        # Reference computation in FP32 (for BF16, fused addmm avoids 2 extra BF16 roundings).
        x_ref = x.detach().clone().requires_grad_(True)
        a_ref = lora.lora_a.detach().clone().requires_grad_(True)
        b_ref = lora.lora_b.detach().clone().requires_grad_(True)
        scale = 8.0 / 4.0
        if dtype == torch.bfloat16:
            out_ref_fp32 = F.linear(x_ref.float(), base.weight.float(), base.bias.float()) + (
                F.linear(F.linear(x_ref.float(), a_ref.float()), b_ref.float()) * scale
            )
            torch.testing.assert_close(out, out_ref_fp32.to(dtype), rtol=1.6e-2, atol=1.6e-2)
            # Compare autograd gradients against the BF16 matmul reference so `hidden` has identical BF16 rounding.
            out_ref = F.linear(x_ref, base.weight, base.bias) + (
                F.linear(F.linear(x_ref, a_ref), b_ref) * scale
            )
            tol = dict(rtol=1.6e-2, atol=1.6e-2)  # <= 2 BF16 ULP (1 ULP at 1.0 = 0.0078125)
        else:
            out_ref = F.linear(x_ref, base.weight, base.bias) + (
                F.linear(F.linear(x_ref, a_ref), b_ref) * scale
            )
            tol = dict(rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(out, out_ref, **tol)

        if out.numel() > 0:
            grad_out = torch.randn_like(out)
            out.backward(grad_out)
            out_ref.backward(grad_out)
            torch.testing.assert_close(x.grad, x_ref.grad, **tol)
            torch.testing.assert_close(lora.lora_a.grad, a_ref.grad, **tol)
            torch.testing.assert_close(lora.lora_b.grad, b_ref.grad, **tol)

    def test_addmm_is_used_and_zero_scale_short_circuits_in_eval(self, monkeypatch) -> None:
        torch.manual_seed(506)
        base = nn.Linear(16, 24, bias=True)
        lora = LoRALinear(base, rank=4, alpha=8.0)
        with torch.no_grad():
            lora.lora_b.normal_(std=0.2)

        addmm_calls = []
        orig_addmm = torch.addmm

        def spy_addmm(*args, **kwargs):
            addmm_calls.append(kwargs)
            return orig_addmm(*args, **kwargs)

        monkeypatch.setattr(torch, "addmm", spy_addmm)
        x = torch.randn(3, 5, 16)
        _ = lora(x)
        assert len(addmm_calls) == 1
        assert addmm_calls[0]["beta"] == 1.0
        assert addmm_calls[0]["alpha"] == 2.0

        # scale == 0.0 in inference short-circuits directly to base_out without addmm.
        lora.eval()
        lora.set_lora_scale(0.0)
        addmm_calls.clear()
        with torch.no_grad():
            y = lora(x)
            y_base = base(x)
        assert len(addmm_calls) == 0
        torch.testing.assert_close(y, y_base, rtol=0, atol=0)

    def test_addmm_autocast_bf16_no_fp32_mismatch(self) -> None:
        torch.manual_seed(507)
        base = nn.Linear(16, 24, bias=True)
        lora = LoRALinear(base, rank=4, alpha=8.0)
        with torch.no_grad():
            lora.lora_b.normal_(std=0.2)
        x = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            y = lora(x)
        assert y.dtype == torch.bfloat16
        y.float().sum().backward()
        assert x.grad is not None and lora.lora_a.grad is not None and lora.lora_b.grad is not None

    def test_fp32_base_out_with_fp16_adapter_does_not_overflow(self) -> None:
        class _Fp32LargeBase(nn.Module):
            in_features = 8
            out_features = 8

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.full((x.shape[0], 8), 65536.0, dtype=torch.float32, device=x.device)

        lora = LoRALinear(_Fp32LargeBase(), rank=2, alpha=2.0).to(dtype=torch.float16)
        x = torch.zeros(3, 8, dtype=torch.float16)
        out = lora(x)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
        assert torch.equal(out, torch.full((3, 8), 65536.0, dtype=torch.float32))
