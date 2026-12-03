"""CUDA contracts; execute separately on SM80, SM90 and SM120."""

import pytest
import torch
import torch.nn.functional as functional

from mirai.core.models.attention_backends import dispatch_attention
from mirai.core.models.lazy_sparse_backward_attention import (
    BlockSelection, LazySparseBackwardPolicy, select_backward_blocks, selected_block_vjp,
    selected_block_vjp_cuda,
)


@pytest.fixture(params=[(8, 0), (9, 0), (12, 0)], ids=["sm80", "sm90", "sm120"])
def exact_sm(request):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != request.param:
        pytest.skip(f"Exact SM{request.param[0]}{request.param[1]} required")
    return request.param


def _selection(device):
    weights = torch.tensor([[[1., 0., 2.], [0., 2., 0.],
                             [0., 0., 0.], [2., 0., 0.]]], device=device)
    return BlockSelection(torch.zeros_like(weights, dtype=torch.bool), weights)


def test_full_budget_preserves_dense_dispatch_and_rng(exact_sm):
    torch.manual_seed(991)
    values = [torch.randn(1, 128, 2, 64, device="cuda", dtype=torch.bfloat16,
                          requires_grad=True) for _ in range(3)]
    reference = [t.detach().clone().requires_grad_() for t in values]
    cpu_rng = torch.get_rng_state().clone()
    gpu_rng = torch.cuda.get_rng_state().clone()
    observed = dispatch_attention(*values, training=True,
        lazy_sparse_backward=LazySparseBackwardPolicy(energy_fraction=1))
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert torch.equal(gpu_rng, torch.cuda.get_rng_state())
    expected = dispatch_attention(*reference)
    upstream = torch.ones_like(observed)
    actual_grads = torch.autograd.grad(observed, values, upstream)
    expected_grads = torch.autograd.grad(expected, reference, upstream)
    assert torch.equal(observed, expected)
    for actual, baseline in zip(actual_grads, expected_grads):
        assert torch.equal(actual, baseline)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("backend,kv_heads,masked", [("auto", 4, True), ("flex", 2, False)])
@pytest.mark.parametrize("needs", [(True, True, True), (True, False, False),
                                  (False, True, False), (False, False, True)])
def test_compact_replay_matches_cpu_selected_vjp(
    exact_sm, monkeypatch, dtype, backend, kv_heads, masked, needs,
):
    torch.manual_seed(1729)
    lengths = (9, 13, 13)
    heads = (4, kv_heads, kv_heads)
    values = [torch.randn(1, length, count, 32, device="cuda", dtype=dtype,
                          requires_grad=need)
              for length, count, need in zip(lengths, heads, needs)]
    cpu = [t.detach().float().cpu().requires_grad_(need) for t, need in zip(values, needs)]
    policy = LazySparseBackwardPolicy(energy_fraction=.4, tail_probability=.5, block_size=3)
    selection = _selection("cuda")
    monkeypatch.setattr("mirai.core.models.lazy_sparse_backward_attention.select_backward_blocks",
                        lambda *_args, **_kwargs: selection)
    mask = None
    if masked:
        mask = torch.ones(1, 4, 9, 13, device="cuda", dtype=torch.bool)
        mask[..., 1::2] = False
        mask[0, 0, 1] = False
    actual = dispatch_attention(*values, backend=backend, attn_mask=mask, training=True,
                                lazy_sparse_backward=policy)
    baseline = dispatch_attention(*values, backend=backend, attn_mask=mask)
    assert torch.equal(actual, baseline)
    upstream = torch.randn_like(actual)

    calls = []
    original = functional.scaled_dot_product_attention

    def observe(q, k, v, **kwargs):
        calls.append((q.detach().clone(), kwargs.get("attn_mask")))
        assert not torch.backends.cuda.math_sdp_enabled()
        for replay, source in ((k, values[1]), (v, values[2])):
            shares_storage = replay.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
            assert shares_storage == (kv_heads == heads[0])
        return original(q, k, v, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(functional, "scaled_dot_product_attention", observe)
        required = tuple(t for t, need in zip(values, needs) if need)
        result = iter(torch.autograd.grad(actual, required, upstream))
        observed = tuple(next(result) if need else None for need in needs)
    assert len(calls) == 1
    compact_q, bias = calls[0]
    assert compact_q.shape == (4, 1, 6, 32)
    assert torch.count_nonzero(compact_q[2]) == 0  # no selected query in this head
    assert torch.count_nonzero(compact_q[1, :, 3:]) == 0
    if masked:
        assert bias is not None and bias.stride(-2) % 16 == 0
        assert torch.count_nonzero(compact_q[0, :, 1]) == 0  # fully masked row
    else:
        assert bias is None

    expected = selected_block_vjp(
        *cpu, upstream.float().cpu(), policy=policy, backend=backend, self_attention=False,
        attn_mask=None if mask is None else mask.cpu(), selection=_selection("cpu"))
    for actual_grad, expected_grad, need in zip(observed, expected, needs):
        if need:
            assert torch.isfinite(actual_grad).all()
            torch.testing.assert_close(actual_grad.float().cpu(), expected_grad, rtol=.1, atol=.035)
        else:
            assert actual_grad is None and expected_grad is None
    if needs[0]:
        assert torch.count_nonzero(observed[0][0, :, 2]) == 0
        assert torch.count_nonzero(observed[0][0, 3:6, 0]) == 0
        if masked:
            assert torch.count_nonzero(observed[0][0, 1, 0]) == 0


@pytest.mark.parametrize("kv_heads", [4, 2])
def test_compact_replay_preserves_batched_strided_kv(exact_sm, monkeypatch, kv_heads):
    torch.manual_seed(73)
    batch, heads, length, key_length, dim = 2, 4, 9, 13, 32
    query = torch.randn(batch, length, heads, dim, device="cuda", dtype=torch.float16, requires_grad=True)
    key, value = [torch.randn(batch, key_length * 2, kv_heads, dim, device="cuda",
                              dtype=torch.float16)[:, 1::2].requires_grad_() for _ in range(2)]
    values = (query, key, value)
    cpu = [t.detach().float().cpu().requires_grad_() for t in values]
    upstream = torch.randn(batch, length, heads, dim, device="cuda", dtype=query.dtype)
    weights = _selection("cuda").weights
    weights = torch.cat((weights, weights.flip(1)))
    selection = BlockSelection(weights.bool(), weights)
    policy = LazySparseBackwardPolicy(energy_fraction=.4, tail_probability=.5, block_size=3)
    original = functional.scaled_dot_product_attention
    calls = []

    def observe(q, k, v, **kwargs):
        for replay, source in ((k, key), (v, value)):
            expected = source.detach().permute(0, 2, 1, 3).repeat_interleave(heads // kv_heads, dim=1)
            torch.testing.assert_close(replay, expected.reshape(batch * heads, 1, key_length, dim))
        calls.append(True)
        return original(q, k, v, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(functional, "scaled_dot_product_attention", observe)
        actual = selected_block_vjp_cuda(
            *values, upstream, policy=policy, attn_mask=None, selection=selection, replay_dtype=query.dtype)
    assert len(calls) == 1
    expected = selected_block_vjp(
        *cpu, upstream.float().cpu(), policy=policy, backend="auto" if kv_heads == heads else "flex",
        self_attention=False, attn_mask=None,
        selection=BlockSelection(selection.heavy.cpu(), selection.weights.cpu()))
    for grad, expected_grad in zip(actual, expected):
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad.float().cpu(), expected_grad, rtol=.1, atol=.035)


def test_device_block_selection_and_empty_selection(exact_sm, monkeypatch):
    upstream = torch.arange(1, 1 + 8 * 2 * 4, dtype=torch.float32).reshape(1, 8, 2, 4)
    policy = LazySparseBackwardPolicy(energy_fraction=.6, tail_probability=.5, block_size=2, seed=4)
    cpu = select_backward_blocks(upstream, policy)
    gpu = select_backward_blocks(upstream.cuda(), policy)
    assert torch.equal(cpu.heavy, gpu.heavy.cpu())
    assert torch.equal(cpu.weights, gpu.weights.cpu())
    values = [torch.randn(1, 8, 2, 32, device="cuda", dtype=torch.float16, requires_grad=True)
              for _ in range(3)]
    weights = torch.zeros(1, 2, 4, device="cuda")
    monkeypatch.setattr("mirai.core.models.lazy_sparse_backward_attention.select_backward_blocks",
                        lambda *_args, **_kwargs: BlockSelection(weights.bool(), weights))
    output = dispatch_attention(*values, training=True, lazy_sparse_backward=policy)
    with monkeypatch.context() as scoped:
        def unexpected(*_args, **_kwargs):
            raise AssertionError("an empty selection must not replay attention")
        scoped.setattr(functional, "scaled_dot_product_attention", unexpected)
        gradients = torch.autograd.grad(output, values, torch.ones_like(output))
    assert all(torch.count_nonzero(grad) == 0 for grad in gradients)


def test_masked_chunks_and_scratch_preflight(exact_sm, monkeypatch):
    torch.manual_seed(29)
    values = [torch.randn(1, length, 2, 32, device="cuda", dtype=torch.float16, requires_grad=True)
              for length in (6, 13, 13)]
    reference = [t.detach().float().cpu().requires_grad_() for t in values]
    mask = torch.ones(1, 2, 6, 13, device="cuda", dtype=torch.bool)
    mask[..., 1::2] = False
    mask[0, 0, 1] = False
    policy = LazySparseBackwardPolicy(energy_fraction=.5, tail_probability=1, block_size=2)
    weights = torch.ones(1, 2, 3, device="cuda")
    monkeypatch.setattr("mirai.core.models.lazy_sparse_backward_attention.select_backward_blocks",
                        lambda *_args, **_kwargs: BlockSelection(weights.bool(), weights))
    # 2 heads * (16 padded half elements + 13 * (1 mask byte + 4 scratch bytes))
    # per compact row: 194 bytes. This budget forces two rows per chunk.
    monkeypatch.setattr("mirai.core.models.lazy_sparse_backward_attention._CUDA_MASK_SCRATCH_BYTES", 400)
    output = dispatch_attention(*values, attn_mask=mask, training=True, lazy_sparse_backward=policy)
    upstream = torch.randn_like(output)
    original = functional.scaled_dot_product_attention
    widths = []

    def observe(q, k, v, **kwargs):
        widths.append(q.shape[-2])
        return original(q, k, v, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(functional, "scaled_dot_product_attention", observe)
        actual = torch.autograd.grad(output, values, upstream)
    assert widths == [2, 2, 2]
    cpu_weights = torch.ones(1, 2, 3)
    expected = selected_block_vjp(
        *reference, upstream.float().cpu(), policy=policy, backend="auto", self_attention=False,
        attn_mask=mask.cpu(), selection=BlockSelection(cpu_weights.bool(), cpu_weights))
    for grad, expected_grad in zip(actual, expected):
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad.float().cpu(), expected_grad, rtol=.1, atol=.035)
    monkeypatch.setattr("mirai.core.models.lazy_sparse_backward_attention._CUDA_MASK_SCRATCH_BYTES", 1)
    output = dispatch_attention(*values, attn_mask=mask, training=True, lazy_sparse_backward=policy)
    with pytest.raises(ValueError, match="mask scratch"):
        torch.autograd.grad(output, values, upstream)


@pytest.mark.parametrize("forward_dtype", [torch.bfloat16, torch.float16])
def test_cuda_autocast_replay_uses_forward_dtype(exact_sm, forward_dtype):
    torch.manual_seed(53)
    values = [torch.randn(1, 16, 2, 32, device="cuda", requires_grad=True) for _ in range(3)]
    reference = [t.detach().clone().requires_grad_() for t in values]
    policy = LazySparseBackwardPolicy(energy_fraction=.5, tail_probability=1, block_size=4)
    with torch.autocast("cuda", dtype=forward_dtype):
        observed = dispatch_attention(*values, training=True, lazy_sparse_backward=policy)
        expected = dispatch_attention(*reference)
    assert observed.dtype == forward_dtype and torch.equal(observed, expected)
    upstream = torch.randn_like(observed)
    other_dtype = torch.float16 if forward_dtype == torch.bfloat16 else torch.bfloat16
    with torch.autocast("cuda", dtype=other_dtype):
        actual_grads = torch.autograd.grad(observed, values, upstream)
    expected_grads = torch.autograd.grad(expected, reference, upstream)
    for actual, baseline in zip(actual_grads, expected_grads):
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, baseline, rtol=.1, atol=.035)


def test_cuda_layout_and_capability_fail_closed(exact_sm, monkeypatch):
    values = [torch.randn(1, 8, 2, 32, device="cuda", dtype=torch.float16, requires_grad=True)
              for _ in range(3)]
    policy = LazySparseBackwardPolicy(energy_fraction=.5)
    with monkeypatch.context() as scoped:
        scoped.setattr(torch.cuda, "get_device_capability", lambda _device: (7, 5))
        with pytest.raises(ValueError, match="SM80"):
            dispatch_attention(*values, training=True, lazy_sparse_backward=policy)
    bad = [torch.randn(1, 8, 2, 64, device="cuda", dtype=torch.float16,
                       requires_grad=True)[..., ::2] for _ in range(3)]
    with pytest.raises(ValueError, match="contiguous head dimensions"):
        dispatch_attention(*bad, training=True, lazy_sparse_backward=policy)
