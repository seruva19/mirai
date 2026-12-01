"""Explicit accelerator acceptance for a prefix-aware CUDA provider."""

from __future__ import annotations

import importlib.util

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.compressed_weights.execution.bitplane_gemm_triton import require_bitplane_cuda_provider
from mirai.core.models.compressed_weights.packed.bitplane_streaming import decode_prefix, pack_prefix_weights, read_prefix


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and a prefix-aware provider")
def test_cuda_provider_depths_match_reference():
    if importlib.util.find_spec("mirai_bitplane_cuda") is None:
        pytest.skip("requires the optional mirai_bitplane_cuda provider")
    torch.manual_seed(321)
    spec, tensors = pack_prefix_weights(torch.randn(1, 128, 128), group_size=128, prefix="gpu", iterations=2)
    x = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
    for depth in range(1, 9):
        payload = read_prefix(tensors, spec, 0, depth)
        native = require_bitplane_cuda_provider(device=x.device, geometry=payload.geometry, depth=depth)
        with torch.no_grad():
            actual = native.linear(x, payload)
            expected = F.linear(x, decode_prefix(payload, device=x.device, dtype=x.dtype))
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.05)
