"""Run on each exact SM target to validate full-budget and sparse fail-closed paths."""

import pytest
import torch

from mirai.core.models.attention_backends import dispatch_attention
from mirai.core.models.lazy_sparse_backward_attention import LazySparseBackwardPolicy


@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (12, 0)], ids=["sm80", "sm90", "sm120"])
def test_exact_sm_full_budget_and_sparse_guard(capability):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != capability:
        pytest.skip(f"Exact SM{capability[0]}{capability[1]} required")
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
    with pytest.raises(RuntimeError, match="no sparse GPU backward executor"):
        dispatch_attention(*values, training=True,
            lazy_sparse_backward=LazySparseBackwardPolicy(energy_fraction=.5))
