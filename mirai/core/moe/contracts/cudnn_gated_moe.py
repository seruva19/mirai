"""Configuration and availability contracts for cuDNN gated experts."""

from __future__ import annotations

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.moe.runtime.cudnn_gated_moe import (
    CudnnBf16GatedKernel,
    _FP4_STAGING_LIMIT_BYTES,
    cudnn_fp4_alphas,
    cudnn_fp4_padded_ends,
    cudnn_fp4_staging_bytes,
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
    triton_pdl = TrainingConfig.from_dict(
        {"memory": {**memory, "moe_fused_gated_mlp_backend": "triton_pdl"}}
    ).memory
    assert MoEOptimizationPolicy.from_memory_config(triton_pdl).moe_fused_gated_mlp_backend == "triton_pdl"
    packed = TrainingConfig.from_dict({"memory": {**memory, "moe_fused_gated_mlp_backend": "cudnn_packed"}}).memory
    assert MoEOptimizationPolicy.from_memory_config(packed).moe_fused_gated_mlp_backend == "cudnn_packed"
    triton_packed_nvfp4 = TrainingConfig.from_dict(
        {
            "memory": {
                **memory,
                "frozen_weight_quantization": "nvfp4",
                "moe_fused_gated_mlp_backend": "triton_packed_nvfp4",
            }
        }
    ).memory
    assert (
        MoEOptimizationPolicy.from_memory_config(triton_packed_nvfp4).moe_fused_gated_mlp_backend
        == "triton_packed_nvfp4"
    )
    triton_packed_nvfp4_pdl = TrainingConfig.from_dict(
        {
            "memory": {
                **memory,
                "frozen_weight_quantization": "nvfp4",
                "moe_fused_gated_mlp_backend": "triton_packed_nvfp4_pdl",
            }
        }
    ).memory
    assert (
        MoEOptimizationPolicy.from_memory_config(triton_packed_nvfp4_pdl).moe_fused_gated_mlp_backend
        == "triton_packed_nvfp4_pdl"
    )
    with pytest.raises(ValueError, match="requires memory.moe_fused_gated_mlp"):
        TrainingConfig.from_dict({"memory": {"moe_fused_gated_mlp_backend": "cudnn"}})
    with pytest.raises(ValueError, match="requires memory.moe_fused_gated_mlp"):
        TrainingConfig.from_dict(
            {"memory": {"moe_fused_gated_mlp_backend": "triton_packed_nvfp4"}}
        )
    with pytest.raises(ValueError, match="requires memory.moe_fused_gated_mlp"):
        TrainingConfig.from_dict(
            {
                "memory": {
                    "moe_fused_gated_mlp_backend": "triton_packed_nvfp4_pdl",
                }
            }
        )
    for backend in ("triton_packed_nvfp4", "triton_packed_nvfp4_pdl"):
        with pytest.raises(ValueError, match="frozen_weight_quantization='nvfp4'"):
            TrainingConfig.from_dict(
                {"memory": {**memory, "moe_fused_gated_mlp_backend": backend}}
            )
    with pytest.raises(
        ValueError,
        match="reference, cudnn, cudnn_packed, triton_pdl, triton_packed_nvfp4, or triton_packed_nvfp4_pdl",
    ):
        MoEOptimizationPolicy(moe_fused_gated_mlp=True, moe_fused_gated_mlp_backend="unknown")
    with pytest.raises(ValueError, match="requires memory.moe_fused_gated_mlp"):
        MoEOptimizationPolicy(moe_fused_gated_mlp_backend="cudnn")
    with pytest.raises(ValueError, match="requires memory.moe_fused_gated_mlp"):
        MoEOptimizationPolicy(moe_fused_gated_mlp_backend="triton_pdl")
    with pytest.raises(ValueError, match="requires memory.moe_fused_gated_mlp"):
        MoEOptimizationPolicy(moe_fused_gated_mlp_backend="triton_packed_nvfp4")
    with pytest.raises(ValueError, match="requires memory.moe_fused_gated_mlp"):
        MoEOptimizationPolicy(moe_fused_gated_mlp_backend="triton_packed_nvfp4_pdl")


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


def test_grouped_fp4_padded_ends_and_total_m_scale_tiles():
    counts = (3, 257, 2)
    ends = cudnn_fp4_padded_ends(counts)
    assert ends == (256, 768, 1024)
    logical = torch.zeros((ends[-1], 5), dtype=torch.uint8)
    for start, count, value in zip((0, *ends[:-1]), counts, (11, 33, 55)):
        logical[start:start + count, :] = value
    packed = pack_cudnn_scale_factors(logical, torch.float8_e8m0fnu).view(torch.uint8)
    assert packed.shape == (1, 8, 2, 32, 4, 4)
    for row, expected in ((0, 11), (2, 11), (3, 0), (256, 33), (512, 33), (513, 0),
                          (768, 55), (769, 55), (770, 0)):
        assert int(packed[0, row // 128, 1, row % 32, (row // 32) % 4, 0]) == expected
    with pytest.raises(ValueError, match="positive row counts"):
        cudnn_fp4_padded_ends((1, 0))
    with pytest.raises(ValueError, match="fit in int32"):
        cudnn_fp4_padded_ends((2**31 - 1,))


def test_grouped_fp4_staging_bound_counts_padding_and_experts():
    one = cudnn_fp4_staging_bytes((1,), 128, 64, 16)
    two = cudnn_fp4_staging_bytes((1, 1), 128, 64, 16)
    assert 0 < one < two < _FP4_STAGING_LIMIT_BYTES
    assert cudnn_fp4_staging_bytes((1, 257), 128, 64, 16) > two
    assert cudnn_fp4_staging_bytes((16384,), 4096, 4096, 16) > _FP4_STAGING_LIMIT_BYTES
    with pytest.raises(ValueError, match="aligned positive dimensions"):
        cudnn_fp4_staging_bytes((1,), 48, 64, 16)


def test_grouped_nvfp4_alpha_uses_each_groups_own_scales():
    device = torch.device("cpu")
    activations = (torch.tensor(0.25), torch.tensor(0.5), torch.tensor(2.0))
    gates = (torch.tensor(2.0), torch.tensor(3.0), torch.tensor(4.0))
    alphas = cudnn_fp4_alphas("nvfp4", activations, gates, gates, device=device)
    torch.testing.assert_close(alphas, torch.tensor([0.5, 1.5, 8.0]), rtol=0, atol=0)
    torch.testing.assert_close(
        cudnn_fp4_alphas("mxfp4", activations, (None,) * 3, (None,) * 3, device=device),
        torch.ones(3), rtol=0, atol=0,
    )
    with pytest.raises(RuntimeError, match="identical gate/up global scales"):
        cudnn_fp4_alphas("nvfp4", activations, gates, (gates[0], gates[1], gates[1]), device=device)
    with pytest.raises(ValueError, match="finite and positive"):
        cudnn_fp4_alphas("nvfp4", (torch.tensor(0.0),), (gates[0],), (gates[0],), device=device)
