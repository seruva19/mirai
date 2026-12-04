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
from mirai.core.moe.runtime.triton_gated_moe import (
    TritonPDLGatedKernel,
    gated_activation_with_triton_backward,
)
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


def _trainable_host(activation):
    host = CompressedGroupedExperts.from_empty(
        num_experts=3, group_sizes=16, quant_format="int8",
        expert_weight_access="active_dequant", execution_spec=_spec(activation),
    )
    for key in ("w1", "w3", "w2"):
        host.load_dense_weight(key, torch.randn((3, 64, 64)) * 0.1)
        adapter = host.attach_expert_lora(tensor_name=key, adapter_name=key, rank=4, alpha=4)
        with torch.no_grad():
            adapter.lora_b.normal_(std=0.05)
    return host


def _run_training_contract(host, tokens_source, scores_source, indices, backend):
    tokens = tokens_source.detach().clone().requires_grad_()
    scores = scores_source.detach().clone().requires_grad_()
    factors = tuple(
        parameter
        for key in ("w1", "w3", "w2")
        for parameter in host.expert_lora[key].parameters()
    )
    policy = MoEOptimizationPolicy(
        moe_fused_gated_mlp=backend == "triton_pdl",
        moe_fused_gated_mlp_backend=backend,
    )
    if backend == "triton_pdl":
        saved = []

        def pack(tensor):
            saved.append(tensor)
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            with active_moe_optimization_policy(policy):
                output = host.run_direct_routed(tokens, scores, indices)
        assert not any(
            tensor.dtype == torch.bfloat16 and tuple(tensor.shape) == (64, 64)
            for tensor in saved
        )
    else:
        with active_moe_optimization_policy(policy):
            output = host.run_direct_routed(tokens, scores, indices)
    loss = output.float().square().mean()
    gradients = torch.autograd.grad(loss, (tokens, scores, *factors))
    return output, loss, gradients


@pytest.mark.parametrize("activation", ["silu", "swiglu7"])
def test_native_backward_matches_output_loss_input_and_adapter_gradients(activation):
    torch.manual_seed(419)
    reference = _trainable_host(activation)
    candidate = _trainable_host(activation)
    candidate.load_state_dict(reference.state_dict())
    reference, candidate = reference.to("cuda"), candidate.to("cuda")
    tokens = torch.randn((8, 64), device="cuda", dtype=torch.bfloat16)
    scores = torch.randn((8, 2), device="cuda", dtype=torch.float32) * 0.4
    indices = torch.tensor(
        [[0, 1], [1, 0], [0, 2], [2, 1], [0, 1], [1, 2], [0, 2], [2, 1]],
        device="cuda",
    )
    expected = _run_training_contract(reference, tokens, scores, indices, "reference")
    actual = _run_training_contract(candidate, tokens, scores, indices, "triton_pdl")
    torch.testing.assert_close(actual[0].float(), expected[0].float(), rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(actual[1], expected[1], rtol=5e-2, atol=5e-3)
    for actual_grad, expected_grad in zip(actual[2], expected[2]):
        torch.testing.assert_close(actual_grad.float(), expected_grad.float(), rtol=5e-2, atol=5e-3)


def test_native_derivative_matches_inclusive_swiglu7_clamp_and_silu_rounding():
    gate = torch.tensor(
        [-8.0, -7.0, 7.0, 8.0, 0.5, 0.5, 0.5, 0.5],
        device="cuda", dtype=torch.bfloat16, requires_grad=True,
    )
    up = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, -7.0, 7.0, -8.0, 8.0],
        device="cuda", dtype=torch.bfloat16, requires_grad=True,
    )
    grad_output = torch.tensor(
        [0.5, 1.0, -0.75, 1.25, 0.5, -1.0, 1.5, -0.25],
        device="cuda", dtype=torch.bfloat16,
    )
    native = gated_activation_with_triton_backward(
        gate, up, "swiglu7", output_dtype=torch.bfloat16,
    )
    reference = gated_activation(gate, up, "swiglu7", output_dtype=torch.bfloat16)
    native_grads = torch.autograd.grad(native, (gate, up), grad_output)
    reference_grads = torch.autograd.grad(reference, (gate, up), grad_output)
    torch.testing.assert_close(native, reference, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(native_grads, reference_grads):
        torch.testing.assert_close(actual_grad.float(), expected_grad.float(), rtol=2e-2, atol=2e-3)
    assert native_grads[0][1] != 0 and native_grads[0][2] != 0
    assert native_grads[0][3] == 0
    assert native_grads[1][4] != 0 and native_grads[1][5] != 0
    assert native_grads[1][6] == 0 and native_grads[1][7] == 0


def test_native_silu_derivative_preserves_bf16_forward_rounding():
    gate = torch.tensor(
        [-8.0, -3.015625, -0.703125, 0.0, 0.30078125, 2.0, 7.25],
        device="cuda", dtype=torch.bfloat16, requires_grad=True,
    )
    up = torch.tensor(
        [1.0, -0.5, 2.0, 0.25, -3.0, 1.5, 0.125],
        device="cuda", dtype=torch.bfloat16, requires_grad=True,
    )
    grad_output = torch.tensor(
        [0.25, -0.5, 1.0, 0.75, -1.25, 0.5, 1.5],
        device="cuda", dtype=torch.bfloat16,
    )
    native = gated_activation_with_triton_backward(
        gate, up, "silu", output_dtype=torch.bfloat16,
    )
    reference = gated_activation(gate, up, "silu", output_dtype=torch.bfloat16)
    native_grads = torch.autograd.grad(native, (gate, up), grad_output)
    reference_grads = torch.autograd.grad(reference, (gate, up), grad_output)
    torch.testing.assert_close(native, reference, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(native_grads, reference_grads):
        torch.testing.assert_close(actual_grad.float(), expected_grad.float(), rtol=2e-2, atol=2e-3)
