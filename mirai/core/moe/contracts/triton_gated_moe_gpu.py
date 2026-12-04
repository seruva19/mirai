"""Remote GPU contracts for the Triton GDC gated expert path."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.moe.contracts.fused_gated_moe import _spec
from mirai.core.moe.runtime.fused_gated_moe import GatedKernelMode, gated_activation, run_gated_kernel
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy
from mirai.core.moe.runtime.triton_gated_moe import TritonPDLGatedKernel
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1",
    reason="configured remote CUDA validation required",
)


@pytest.fixture(autouse=True)
def require_supported_pdl_device():
    capability = tuple(torch.cuda.get_device_capability())
    if capability not in TritonPDLGatedKernel.capabilities.supported_compute_capabilities:
        pytest.skip("Triton PDL provider declares SM90, SM100, and SM120")
    try:
        TritonPDLGatedKernel.check_available()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    with acquire_gpu_lease(
        lock_path=resolve_lease_lock_path(Path.cwd()), timeout_seconds=0.0
    ):
        yield


def _produce(activation, rows, gate, up):
    return run_gated_kernel(
        TritonPDLGatedKernel(activation), mode=GatedKernelMode.SPLIT, activation=activation,
        device=rows.device, training=False, masked=False, ragged=False, pdl=True,
        rows=rows, gate_weight=gate, up_weight=up,
    )


@pytest.mark.parametrize("activation", ["silu", "swiglu7"])
def test_split_producer_consumer_matches_reference(activation):
    values = torch.tensor(
        [-12, -8, -7, -1, 0, 1, 7, 8, 12, 0.5, -0.5], device="cuda", dtype=torch.bfloat16
    )
    up_values = torch.tensor(
        [12, 8, 7, 1, 0, -1, -7, -8, -12, -0.5, 0.5], device="cuda", dtype=torch.bfloat16
    )
    rows = torch.eye(values.numel(), device="cuda", dtype=torch.bfloat16)
    gate = torch.diag(values)
    up = torch.diag(up_values)
    with torch.no_grad():
        actual = _produce(activation, rows, gate, up)
        expected = gated_activation(
            F.linear(rows, gate), F.linear(rows, up), activation, output_dtype=torch.bfloat16
        )
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=4e-2)


@pytest.mark.parametrize("activation", ["silu", "swiglu7"])
def test_backend_is_reachable_through_compressed_routing(activation):
    torch.manual_seed(407)
    host = CompressedGroupedExperts.from_empty(
        num_experts=3, group_sizes=16, quant_format="int8",
        expert_weight_access="active_dequant", execution_spec=_spec(activation),
    )
    for key in ("w1", "w3", "w2"):
        host.load_dense_weight(key, torch.randn((3, 64, 64)) * 0.1)
    host = host.to("cuda")
    tokens = torch.randn((9, 64), device="cuda", dtype=torch.bfloat16)
    indices = torch.tensor(
        [[0, 1], [1, 0], [0, 2], [2, 1], [0, 1], [1, 2], [0, 2], [2, 1], [0, 1]],
        device="cuda",
    )
    scores = torch.randn((9, 2), device="cuda") * 0.4
    policy = MoEOptimizationPolicy(moe_fused_gated_mlp=True, moe_fused_gated_mlp_backend="triton_pdl")
    with torch.no_grad(), active_moe_optimization_policy(policy):
        actual = host.run_direct_routed(tokens, scores, indices)
        expected = torch.zeros_like(tokens, dtype=torch.float32)
        for expert in range(3):
            assignments = torch.nonzero(indices == expert, as_tuple=False)
            if not assignments.numel():
                continue
            row_ids, slots = assignments[:, 0], assignments[:, 1]
            rows = tokens.index_select(0, row_ids)
            gate, up, down = (
                host._dequantize_expert(key, expert, dtype=torch.bfloat16, device=tokens.device)
                for key in ("w1", "w3", "w2")
            )
            hidden = gated_activation(
                F.linear(rows, gate), F.linear(rows, up), activation, output_dtype=torch.bfloat16
            )
            values = F.linear(hidden, down).float() * scores[row_ids, slots].unsqueeze(1)
            expected.index_add_(0, row_ids, values)
    torch.testing.assert_close(actual.float(), expected.to(torch.bfloat16).float(), rtol=5e-2, atol=7e-2)
