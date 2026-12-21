"""Contract tests for routed bitplane CUDA execution and reduced-precision LUTs."""

from __future__ import annotations

import inspect

import pytest
import torch

from mirai.config.schema import ConfigError, MemoryConfig, TrainingConfig
from mirai.core.models.compressed_weights.execution import (
    bitplane_cuda_triton,
    bitplane_gemm_triton,
)
from mirai.core.models.compressed_weights.packed import bitplane_streaming


def test_routed_prefix_cuda_contract_exported() -> None:
    assert hasattr(bitplane_gemm_triton, "routed_prefix_linear_cuda"), (
        "Expected routed_prefix_linear_cuda in bitplane_gemm_triton"
    )
    assert hasattr(bitplane_cuda_triton, "evaluate_lut_error"), (
        "Expected evaluate_lut_error diagnostic separating lut_quant_err and gemm_vs_fp32_err"
    )
    sig = inspect.signature(bitplane_cuda_triton.linear)
    assert "lut_dtype" in sig.parameters or hasattr(bitplane_streaming.PrefixSlice, "lut_dtype")


def test_bitplane_schema_defaults_and_lut_dtype_validation() -> None:
    mem = MemoryConfig()
    assert hasattr(mem, "bitplane_routed_cuda"), "Missing memory.bitplane_routed_cuda default-off flag"
    assert hasattr(mem, "bitplane_lut_dtype"), "Missing memory.bitplane_lut_dtype default-off flag"
    assert mem.bitplane_routed_cuda is False
    assert mem.bitplane_lut_dtype == "fp32"
    with pytest.raises(ConfigError):
        TrainingConfig.from_dict({"memory": {"bitplane_lut_dtype": "fp8_invalid"}})


def test_legacy_paged_bitplane_rejects_nonzero_prefetch_depth_control() -> None:
    with pytest.raises(ConfigError):
        TrainingConfig.from_dict({
            "model": {"params": {"expert_weight_compression": "paged_bitplane"}},
            "memory": {
                "packed_bitplane_streaming": True,
                "packed_state_preload": "off",
                "packed_stream_backend": "staged",
                "packed_stream_prefetch_depth": 1,
                "frozen_weight_packed_state_path": "experts.safetensors",
                "frozen_weight_quantization": "int8",
                "frozen_weight_quantization_strategy": "compressed_weights",
                "expert_weight_access": "active_dequant",
            },
        })


def test_legacy_cpu_routed_prefix_linear_control() -> None:
    torch.manual_seed(0)
    weights = torch.randn(2, 4, 8)
    spec, fields = bitplane_streaming.pack_prefix_weights(weights, group_size=8, prefix="p", iterations=2)
    x = torch.randn(2, 8)
    scores = torch.tensor([[0.7, 0.3], [0.6, 0.4]])
    experts = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    out = bitplane_gemm_triton.routed_prefix_linear(x, scores, experts, fields, spec, step=0, steps=1)
    assert out.shape == (2, 4)
    assert torch.isfinite(out).all()


def test_resolve_lut_dtype_and_error_decomposition() -> None:
    assert bitplane_cuda_triton.resolve_lut_dtype("fp32") is torch.float32
    assert bitplane_cuda_triton.resolve_lut_dtype("fp16") is torch.float16
    assert bitplane_cuda_triton.resolve_lut_dtype("bf16") is torch.bfloat16
    assert bitplane_cuda_triton.resolve_lut_dtype(torch.float16) is torch.float16
    with pytest.raises(ValueError):
        bitplane_cuda_triton.resolve_lut_dtype("int4")

    torch.manual_seed(3)
    geom = bitplane_streaming.PrefixGeometry(experts=1, rows=4, columns=8, group_size=8)
    payload = bitplane_streaming.PrefixSlice(
        geometry=geom,
        depth=1,
        planes=(torch.randint(0, 256, (geom.plane_bytes,), dtype=torch.uint8),),
        codebook=torch.randn((geom.groups, 2), dtype=torch.float32),
    )
    assert payload.lut_dtype == "fp32"
    x = torch.randn(2, 8)
    r32 = bitplane_cuda_triton.evaluate_lut_error(x, payload, lut_dtype="fp32")
    r16 = bitplane_cuda_triton.evaluate_lut_error(x, payload, lut_dtype="fp16")
    rb16 = bitplane_cuda_triton.evaluate_lut_error(x, payload, lut_dtype="bf16")
    assert r32["lut_quant_err"] == 0.0
    assert r32["gemm_vs_fp32_err"] == 0.0
    assert r16["lut_quant_err"] >= 0.0 and r16["gemm_vs_fp32_err"] >= 0.0
    assert rb16["lut_quant_err"] >= 0.0 and rb16["gemm_vs_fp32_err"] >= 0.0
