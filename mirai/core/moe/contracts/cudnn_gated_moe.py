"""Configuration and availability contracts for cuDNN gated experts."""

from __future__ import annotations

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.moe.runtime.cudnn_gated_moe import (
    CudnnBf16GatedKernel,
    interleave_cudnn_fp4_gate_up,
    pack_cudnn_scale_factors,
)
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy


def test_backend_is_explicit_and_preserves_boolean_reference():
    default = TrainingConfig.from_dict({}).memory
    assert not default.moe_fused_gated_mlp
    assert default.moe_fused_gated_mlp_backend == "reference"
    memory = {"moe_fused_gated_mlp": True, "frozen_weight_quantization": "int8",
              "expert_weight_access": "active_dequant"}
    reference = TrainingConfig.from_dict({"memory": memory}).memory
    assert MoEOptimizationPolicy.from_memory_config(reference).moe_fused_gated_mlp_backend == "reference"
    cuda = TrainingConfig.from_dict({"memory": {**memory, "moe_fused_gated_mlp_backend": "cudnn"}}).memory
    assert MoEOptimizationPolicy.from_memory_config(cuda).moe_fused_gated_mlp_backend == "cudnn"
    packed = TrainingConfig.from_dict({"memory": {**memory, "moe_fused_gated_mlp_backend": "cudnn_packed"}}).memory
    assert MoEOptimizationPolicy.from_memory_config(packed).moe_fused_gated_mlp_backend == "cudnn_packed"
    with pytest.raises(ValueError, match="requires memory.moe_fused_gated_mlp"):
        TrainingConfig.from_dict({"memory": {"moe_fused_gated_mlp_backend": "cudnn"}})
    with pytest.raises(ValueError, match="reference, cudnn, or cudnn_packed"):
        MoEOptimizationPolicy(moe_fused_gated_mlp=True, moe_fused_gated_mlp_backend="unknown")
    with pytest.raises(ValueError, match="requires memory.moe_fused_gated_mlp"):
        MoEOptimizationPolicy(moe_fused_gated_mlp_backend="cudnn")


def test_provider_requires_exact_package_version(monkeypatch):
    monkeypatch.setattr("mirai.core.moe.runtime.cudnn_gated_moe.metadata.version", lambda _: "1.32.0")
    with pytest.raises(RuntimeError, match="1.33.0"):
        CudnnBf16GatedKernel("silu").check_available()


def test_provider_rejects_nonmatching_activation_and_cpu():
    with pytest.raises(ValueError, match="silu and swiglu7"):
        CudnnBf16GatedKernel("gelu")
    from mirai.core.moe.runtime.fused_gated_moe import GatedKernelMode

    kernel = CudnnBf16GatedKernel("silu")
    with torch.no_grad(), pytest.raises(ValueError, match="CUDA BF16"):
        kernel.run(mode=GatedKernelMode.FUSED, pdl=False, rows=torch.zeros(1, 8),
                   gate_weight=torch.zeros(32, 8), up_weight=torch.zeros(32, 8))


def test_cudnn_scale_layout_matches_128x4_physical_atoms():
    torch_dtype = torch.float8_e8m0fnu
    logical = (torch.arange(130 * 5, dtype=torch.int32).reshape(1, 130, 5) % 251).to(torch.uint8)
    packed = pack_cudnn_scale_factors(logical, torch_dtype)
    assert packed.shape == (1, 2, 2, 32, 4, 4)
    assert packed.is_contiguous()
    raw = packed.view(torch.uint8)
    rows = (0, 1, 31, 32, 33, 63, 64, 95, 96, 127, 128, 129)
    blocks = range(5)
    for row in rows:
        for block in blocks:
            assert int(raw[0, row // 128, block // 4, row % 32, (row // 32) % 4, block % 4]) == int(logical[0, row, block])
    assert int(raw[0, 1, 1, 0, 0, 3]) == 0
    assert int(raw[0, 0, 1, 0, 0, 4 - 1]) == int(logical[0, 0, 3])


def test_cudnn_fp4_gate_up_interleaving_is_32_row_blocks():
    gate_codes = torch.arange(4 * 8, dtype=torch.int32).reshape(64, 8).to(torch.uint8)
    up_codes = gate_codes + 100
    gate_scales = torch.arange(64 * 2, dtype=torch.int32).reshape(64, 2).to(torch.uint8)
    up_scales = gate_scales + 100
    codes, scales = interleave_cudnn_fp4_gate_up(gate_codes, up_codes, gate_scales, up_scales)
    assert torch.equal(codes[:32], gate_codes[:32])
    assert torch.equal(codes[32:64], up_codes[:32])
    assert torch.equal(codes[64:96], gate_codes[32:])
    assert torch.equal(codes[96:], up_codes[32:])
    assert torch.equal(scales[:32], gate_scales[:32])
    assert torch.equal(scales[32:64], up_scales[:32])
    assert torch.equal(scales[64:96], gate_scales[32:])
    assert torch.equal(scales[96:], up_scales[32:])
