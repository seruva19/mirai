"""Synthetic CUDA parity probes; production kernel providers require their own probes."""

from __future__ import annotations

import os

import pytest
import torch

from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.moe.contracts.fused_gated_moe import _run_case
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


@pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1",
    reason="configured remote CUDA validation required",
)
@pytest.mark.parametrize("activation", ["silu", "gelu", "swiglu7"])
@pytest.mark.parametrize("dtype,autocast", [(torch.bfloat16, False), (torch.float32, True)])
def test_cuda_reference_and_packed_replay(activation, dtype, autocast):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("BF16 CUDA probe requires SM80+")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        expected, expected_loss, expected_grads, _ = _run_case("cuda", dtype, activation, recompute=False, autocast=autocast)
        actual, actual_loss, actual_grads, packed = _run_case("cuda", dtype, activation, recompute=True, autocast=autocast)
    stream.synchronize()
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=3e-2, atol=3e-2)
    for left, right in zip(actual_grads, expected_grads):
        torch.testing.assert_close(left, right, rtol=3e-2, atol=3e-2)
        assert torch.isfinite(left).all()
    assert packed.peak <= 3


@pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1",
    reason="configured remote CUDA validation required",
)
def test_cuda_opt_in_fails_without_a_provider():
    host = CompressedGroupedExperts.from_empty(
        num_experts=1, group_sizes=4, quant_format="int8", expert_weight_access="active_dequant",
    )
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_fused_gated_mlp=True)):
        with pytest.raises(RuntimeError, match="CPU reference only"):
            host.run_direct_routed(torch.randn(1, 4, device="cuda"), torch.ones(1, 1, device="cuda"),
                                   torch.zeros(1, 1, dtype=torch.long, device="cuda"))
