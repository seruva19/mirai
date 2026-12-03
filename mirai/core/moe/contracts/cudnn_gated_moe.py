"""Configuration and availability contracts for cuDNN gated experts."""

from __future__ import annotations

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.moe.runtime.cudnn_gated_moe import CudnnBf16GatedKernel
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
    with pytest.raises(ValueError, match="requires memory.moe_fused_gated_mlp"):
        TrainingConfig.from_dict({"memory": {"moe_fused_gated_mlp_backend": "cudnn"}})
    with pytest.raises(ValueError, match="reference or cudnn"):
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
