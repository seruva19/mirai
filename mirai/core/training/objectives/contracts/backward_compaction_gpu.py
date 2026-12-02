"""CUDA parity contracts for native selected-expert backward compaction."""

import pytest
import torch

from mirai.core.training.objectives.contracts.backward_compaction import _native_block, _routed_pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the configured remote GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fraction", [0., .5, 1.])
def test_native_selected_expert_cuda_forward_and_gradient_parity(dtype, fraction):
    dense, _ = _native_block(enabled=False, dtype=dtype, device="cuda")
    compact, _ = _native_block(enabled=True, dtype=dtype, device="cuda")
    baseline = _routed_pass(dense, 1., dtype=dtype)
    actual = _routed_pass(compact, fraction, dtype=dtype)
    tolerance = 0.02 if dtype == torch.bfloat16 else 1e-5
    for left, right in zip(baseline[:4], actual[:4]):
        torch.testing.assert_close(left, right, rtol=tolerance, atol=tolerance)
    for full, candidate in zip(baseline[4], actual[4]):
        torch.testing.assert_close(full[[0, 2]], candidate[[0, 2]], rtol=tolerance, atol=tolerance)
        if fraction == 1:
            torch.testing.assert_close(full[1], candidate[1], rtol=0, atol=0)
        elif fraction == 0:
            assert torch.count_nonzero(candidate[1]) == 0
