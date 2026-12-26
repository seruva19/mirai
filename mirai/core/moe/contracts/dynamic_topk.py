from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from mirai.core.moe.routing.dynamic_topk import BudgetedDynamicTopK  # noqa: E402


def test_dynamic_topk_honors_bounds_budget_and_mass() -> None:
    scores = torch.tensor(
        [[0.90, 0.08, 0.02], [0.40, 0.35, 0.25], [0.70, 0.20, 0.10]]
    )
    indices = torch.tensor([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
    output = BudgetedDynamicTopK(min_k=1, average_k=2.0).regularize(
        "layer", indices, scores, training=True
    )

    active = (output != 0).sum(dim=-1)
    assert int(active.min()) >= 1
    assert int(active.max()) <= 3
    assert int(active.sum()) == 6
    torch.testing.assert_close(output.sum(dim=-1), scores.sum(dim=-1))
    assert int(active[1]) >= int(active[0])


def test_dynamic_topk_disabled_call_is_identity() -> None:
    scores = torch.randn(5, 2)
    output = BudgetedDynamicTopK(min_k=1, average_k=1.5).regularize(
        "layer", torch.zeros(5, 2, dtype=torch.long), scores, training=False
    )
    assert output is scores


def test_dynamic_topk_preserves_retained_score_gradients() -> None:
    scores = torch.tensor([[0.6, 0.3, 0.1]], requires_grad=True)
    output = BudgetedDynamicTopK(min_k=1, average_k=2.0).regularize(
        "layer", torch.tensor([[0, 1, 2]]), scores, training=True
    )
    output.square().sum().backward()
    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()


def test_dynamic_topk_rejects_router_budget_mismatch() -> None:
    with pytest.raises(ValueError, match="router max_k"):
        BudgetedDynamicTopK(min_k=2, average_k=3.0).regularize(
            "layer",
            torch.zeros(2, 2, dtype=torch.long),
            torch.ones(2, 2),
            training=True,
        )


def _dynamic_block(average):
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock

    torch.manual_seed(12)
    block = LingBotVideoSparseMoeBlock(
        hidden_size=3, intermediate_size=6, num_experts=8, top_k=6,
        moe_intermediate_size=4, score_func="softmax", norm_topk_prob=False,
        n_group=None, topk_group=None, routed_scaling_factor=1.0, n_shared_experts=0,
    )
    with torch.no_grad():
        for param in block.parameters():
            param.normal_()
    policy = BudgetedDynamicTopK(min_k=1, average_k=average)
    block.router.set_route_score_extension(policy.regularize, compact=policy.compact)
    return block


@pytest.mark.parametrize("valid", [4, 3, 0])
@pytest.mark.parametrize("average", [1.0, 1.5])
def test_dynamic_dispatch_row_count_and_gradients(monkeypatch, valid, average):
    block = _dynamic_block(average)
    x = torch.randn(1, 4, 3, requires_grad=True)
    mask = torch.arange(4) < valid
    rows = []
    run = block._run_experts_for_loop

    def counted(tokens, *args, **kwargs):
        rows.append(len(tokens))
        return run(tokens, *args, **kwargs)

    monkeypatch.setattr(block, "_run_experts_for_loop", counted)
    actual = block(x, padding_mask=mask)
    active = block.router.last_route_active_mask.clone()
    assert sum(rows) == int(active.sum())
    if valid == 4:
        assert sum(rows) == round(4 * average)
    assert torch.equal(actual[0, ~mask], torch.zeros_like(actual[0, ~mask]))
    params = (x, block.router.weight, block.experts.w1, block.experts.w2, block.experts.w3)
    grads = torch.autograd.grad(actual.square().sum(), params)
    monkeypatch.setattr(block, "_reorder_tokens", lambda *args, **kwargs:
                        type(block)._reorder_tokens(block, *args, drop_slots=False))
    expected = block(x, padding_mask=mask)
    assert rows[-1] == 24
    torch.testing.assert_close(actual, expected)
    for grad, ref in zip(grads, torch.autograd.grad(expected.square().sum(), params)):
        torch.testing.assert_close(grad, ref)


@pytest.mark.parametrize("access", ["active_dequant", "chunked_dequant"])
@pytest.mark.parametrize("average", [1, 2])
def test_dynamic_dispatch_direct_experts(monkeypatch, access, average):
    from mirai.core.models.lingbot_video.route_extensions import bind_lingbot_route_extensions
    from mirai.core.models.compressed_weights import CompressedGroupedExperts
    from mirai.core.moe.runtime.kernels import TorchChunkedKernelBackend
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock

    torch.manual_seed(37)
    block = LingBotVideoSparseMoeBlock(
        hidden_size=8, intermediate_size=8, num_experts=6, top_k=6,
        moe_intermediate_size=8, score_func="softmax", norm_topk_prob=False,
        n_group=None, topk_group=None, routed_scaling_factor=1.0, n_shared_experts=0,
    )
    with torch.no_grad():
        for param in block.parameters():
            param.normal_()
        block.router.weight.copy_(torch.eye(6, 8))
        block.router.weight[torch.arange(4).roll(-1), torch.arange(4)] = 0.5
    block.experts = CompressedGroupedExperts(
        block.experts, group_sizes=4, expert_weight_access=access, expert_dequant_chunk_size=3
    )
    block._mirai_moe_kernel_backend = TorchChunkedKernelBackend()
    bind_lingbot_route_extensions(
        block.router, layer_name="router", diversity=None, expert_dropout=None,
        dynamic_topk=BudgetedDynamicTopK(min_k=1, average_k=average),
        router_temperature=None, selective_sinkhorn=None, prototypical=None,
    )
    x = torch.eye(4, 8).unsqueeze(0).requires_grad_()
    rows = []
    name = "_expert_linear" if access == "active_dequant" else "_run_expert_chunk"
    run = getattr(block.experts, name)

    def counted(*args, **kwargs):
        if access == "chunked_dequant":
            rows.append(args[0].shape[0] * args[0].shape[1])
        elif args[0] == "w1":
            rows.append(len(args[1]))
        return run(*args, **kwargs)

    monkeypatch.setattr(block.experts, name, counted)
    out = block(x)
    assert sum(rows) == 4 * average
    indices, scores, *_ = block.router(x[0])
    reference = block.experts.run_direct_routed(x[0], scores, indices)
    torch.testing.assert_close(out[0], reference)
    params = (x, block.router.weight)
    actual = torch.autograd.grad(out.sum(), params)
    for got, expected in zip(actual, torch.autograd.grad(reference.sum(), params)):
        torch.testing.assert_close(got, expected)

    if average == 2:
        low = x[0].detach().bfloat16()
        compact = block._run_selected_experts(low, scores, indices, drop_slots=True)
        dense = block.experts.run_direct_routed(low, scores, indices)
        torch.testing.assert_close(compact, dense, atol=0, rtol=0)

    rows.clear()
    empty = block(x, padding_mask=torch.zeros(4, dtype=torch.bool))
    assert not rows and torch.equal(empty, torch.zeros_like(x))
    for grad in torch.autograd.grad(empty.sum(), params):
        assert not grad.count_nonzero()


@pytest.mark.parametrize("mode", ["observer", "folding", "fallback", "triton_pack", "plain_fallback", "plain_pack"])
def test_dynamic_original_routes(monkeypatch, mode):
    from unittest.mock import Mock

    from mirai.core.models.adapters.expert_tensor_lora import ExpertTensorLoRAExecutor
    from mirai.vendors.lingbot_video import transformer_lingbot_video as vendor

    block = _dynamic_block(2)
    tokens = torch.randn(4, 3)
    indices, scores, *_ = block.router(tokens)
    assert scores.shape == (4, 6) and scores.count_nonzero() == 8
    backend = Mock(direct_only=True, mode="auto")
    backend.execute_direct.return_value = None
    block._mirai_moe_kernel_backend = backend
    if mode == "observer":
        observer = Mock(is_enabled=True)
        block._mirai_expert_output_observer = observer
    elif mode == "folding":
        folding = Mock()
        folding.remap.side_effect = lambda name, x, s, i: (s, i)
        block._mirai_scalar_folding = folding, "layer"
    else:
        if mode in {"triton_pack", "plain_pack"}:
            monkeypatch.setattr(vendor, "_moe_expert_backend", lambda owner: "loop")
            block._mirai_moe_kernel_backend = None
            monkeypatch.setattr(vendor, "_moe_reorder_backend", lambda owner: "triton_pack")

            def pack(*args):
                with monkeypatch.context() as patch:
                    patch.setattr(vendor, "_moe_reorder_backend", lambda owner: "sort")
                    return block._reorder_tokens(*args)

            monkeypatch.setattr(vendor, "reorder_tokens_triton_pack", pack)
        if mode.startswith("plain"):
            run_loop = Mock(wraps=block._run_experts_for_loop)
            monkeypatch.setattr(block, "_run_experts_for_loop", run_loop)
            block._run_selected_experts(tokens, scores, indices, drop_slots=True, token_offset=7)
            rows, slots = scores.nonzero(as_tuple=True)
            order = indices[rows, slots].argsort(stable=True)
            assert torch.equal(run_loop.call_args.kwargs["route_token_indices"], rows[order] + 7)
            return
        extension = ExpertTensorLoRAExecutor()
        gate = Mock()
        extension.set_routed_adapter_gate(gate)
        block.experts.set_linear_extension(extension)

        def run(owner, x, counts, *, route_token_indices):
            extension.resolve_route_gate(route_token_indices, counts)
            return x

        monkeypatch.setattr(extension, "run_for_loop", run)
    block._run_selected_experts(tokens, scores, indices, drop_slots=True, token_offset=7)
    if mode == "observer":
        bound_indices, bound_scores = observer.bind_routes.call_args.args
        assert torch.equal(bound_indices, indices) and torch.equal(bound_scores, scores)
        assert observer.capture_sorted.call_args.kwargs == {"num_tokens": 4, "top_k": 6}
    elif mode == "folding":
        _, x, s, i = folding.remap.call_args.args
        assert torch.equal(x, tokens) and torch.equal(s, scores) and torch.equal(i, indices)
    else:
        rows, slots = scores.nonzero(as_tuple=True)
        order = indices[rows, slots].argsort(stable=True)
        assert torch.equal(gate.resolve_sorted.call_args.args[0], rows[order] + 7)


def test_dynamic_masked_native_lora(monkeypatch):
    from mirai.core.models.adapters.contracts.expert_tensor import _attach
    from mirai.core.models.adapters.expert_tensor_lora import ExpertTensorLoRAExecutor

    block = _dynamic_block(1).requires_grad_(False)
    for key in ("w1", "w2", "w3"):
        _attach(block.experts, key)
    block.experts.set_linear_extension(ExpertTensorLoRAExecutor())
    x = torch.randn(1, 4, 3, requires_grad=True)
    mask = torch.zeros(4, dtype=torch.bool)
    params = [x, *(p for p in block.parameters() if p.requires_grad)]
    assert len(params) == 7
    block(x, padding_mask=mask).sum().backward()
    actual = [p.grad for p in params]
    monkeypatch.setattr(block, "_reorder_tokens", lambda *args, **kwargs:
                        type(block)._reorder_tokens(block, *args, drop_slots=False))
    reference = torch.autograd.grad(block(x, padding_mask=mask).sum(), params)
    for grad, expected in zip(actual, reference):
        assert grad is not None and not grad.count_nonzero()
        assert torch.equal(grad, expected)
