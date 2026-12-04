"""Numeric, routed-row, and offline compiler contracts for packed NVFP4 gating."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    dequantize_microscaling,
    quantize_microscaling,
)
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.moe.contracts.fused_gated_moe import _spec
from mirai.core.moe.runtime.fused_gated_moe import gated_activation
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy
from mirai.core.moe.runtime.triton_packed_gated_moe import (
    NVFP4ProjectionPayload,
    TritonPackedNVFP4GatedKernel,
)


def _payload(weight: torch.Tensor) -> NVFP4ProjectionPayload:
    codes, scales, global_scale, meta = quantize_microscaling("nvfp4", weight)
    return NVFP4ProjectionPayload(codes, scales, global_scale, meta)


def _reference_activation(
    rows: torch.Tensor,
    gate: NVFP4ProjectionPayload,
    up: NVFP4ProjectionPayload,
    activation: str,
) -> torch.Tensor:
    x_payload = quantize_microscaling("nvfp4", rows)
    x = dequantize_microscaling(
        *x_payload, dtype=torch.float32, device=rows.device
    )
    gate_weight = dequantize_microscaling(
        gate.codes, gate.scales, gate.global_scale, gate.meta,
        dtype=torch.float32, device=rows.device,
    )
    up_weight = dequantize_microscaling(
        up.codes, up.scales, up.global_scale, up.meta,
        dtype=torch.float32, device=rows.device,
    )
    return gated_activation(
        F.linear(x, gate_weight), F.linear(x, up_weight), activation,
        output_dtype=torch.bfloat16,
    )


def _compile_sm120(shape: tuple[int, int, int], activation: str) -> str:
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from mirai.core.moe.runtime import triton_packed_gated_moe as owner

    kernel = getattr(owner, "_packed_nvfp4_gated_kernel", None)
    if kernel is None:
        pytest.skip("Triton dot_scaled and E4M3 support are unavailable")
    m, n, k = shape
    constants = {
        "M": m,
        "N": n,
        "K_PACKED": k // 2,
        "BLOCK_M": owner._BLOCK_M,
        "BLOCK_N": owner._BLOCK_N,
        "BLOCK_K_PACKED": owner._BLOCK_K_PACKED,
        "ACTIVATION": activation,
    }
    signature = {}
    for argument in kernel.arg_names:
        if argument in constants:
            continue
        if argument.endswith("global_ptr"):
            signature[argument] = "*fp32"
        elif argument == "output_ptr":
            signature[argument] = "*bf16"
        elif argument.endswith("_ptr"):
            signature[argument] = "*u8"
        else:
            signature[argument] = "i32"
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs=constants),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4, "enable_fp_fusion": False},
    )
    return compiled.asm["ptx"]


def _compile_sm120_pdl(shape: tuple[int, int, int], activation: str) -> tuple[str, str]:
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from mirai.core.moe.runtime import triton_packed_gated_moe as owner

    if not owner._has_pdl_api():
        pytest.skip("Triton GDC intrinsics and launch_pdl are unavailable")
    m, n, k = shape
    common = {
        "M": m,
        "N": n,
        "K_PACKED": k // 2,
        "BLOCK_M": owner._BLOCK_M,
        "BLOCK_N": owner._BLOCK_N,
    }
    producer_constants = {**common, "BLOCK_K_PACKED": owner._BLOCK_K_PACKED}
    producer = owner._packed_nvfp4_gated_pdl_producer
    producer_signature = {}
    for argument in producer.arg_names:
        if argument in producer_constants:
            continue
        if argument in {
            "x_global_ptr",
            "gate_global_ptr",
            "up_global_ptr",
            "gate_output_ptr",
            "up_output_ptr",
        }:
            producer_signature[argument] = "*fp32"
        elif argument.endswith("_ptr"):
            producer_signature[argument] = "*u8"
        else:
            producer_signature[argument] = "i32"
    producer_ptx = triton.compile(
        ASTSource(producer, producer_signature, constexprs=producer_constants),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4, "enable_fp_fusion": False, "launch_pdl": True},
    ).asm["ptx"]

    consumer = owner._packed_nvfp4_gated_pdl_consumer
    consumer_constants = {
        "M": m,
        "N": n,
        "BLOCK_M": owner._BLOCK_M,
        "BLOCK_N": owner._BLOCK_N,
        "ACTIVATION": activation,
    }
    consumer_signature = {
        argument: (
            "*bf16" if argument == "output_ptr" else "*fp32"
            if argument in {"gate_ptr", "up_ptr"} else "i32"
        )
        for argument in consumer.arg_names
        if argument not in consumer_constants
        and argument not in {"BLOCK_M", "BLOCK_N"}
    }
    consumer_ptx = triton.compile(
        ASTSource(consumer, consumer_signature, constexprs=consumer_constants),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4, "enable_fp_fusion": False, "launch_pdl": True},
    ).asm["ptx"]
    return producer_ptx, consumer_ptx


def test_offline_sm120_compile_covers_partial_tiles_and_production_shape():
    shapes = (
        (3, 67, 32),
        (17, 97, 96),
        (256, 4096, 4096),
    )
    for shape in shapes:
        for activation in ("silu", "swiglu7"):
            ptx = _compile_sm120(shape, activation)
            native = [
                line for line in ptx.splitlines()
                if "mxf4nvf4" in line and "ue4m3" in line
            ]
            assert len(native) >= 2, (shape, activation)


def test_offline_sm120_pdl_compile_keeps_native_mma_and_dependency_order():
    for shape in ((17, 97, 96), (256, 4096, 4096)):
        producer_ptx, consumer_ptx = _compile_sm120_pdl(shape, "swiglu7")
        native = [
            line for line in producer_ptx.splitlines()
            if "mxf4nvf4" in line and "ue4m3" in line
        ]
        assert len(native) >= 2, shape

        producer_trigger = producer_ptx.find("griddepcontrol.launch_dependents")
        producer_store = producer_ptx.find("st.global")
        assert 0 <= producer_trigger < producer_store, shape

        consumer_wait = consumer_ptx.find("griddepcontrol.wait")
        consumer_load = consumer_ptx.find("ld.global")
        assert 0 <= consumer_wait < consumer_load, shape


@pytest.fixture
def require_sm120_gpu():
    if not torch.cuda.is_available() or os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1":
        pytest.skip("configured remote SM120 CUDA validation required")
    if tuple(torch.cuda.get_device_capability()) != (12, 0):
        pytest.skip("packed NVFP4 gated execution declares SM120 only")
    try:
        TritonPackedNVFP4GatedKernel.check_available()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    with acquire_gpu_lease(lock_path=resolve_lease_lock_path(Path.cwd()), timeout_seconds=0.0):
        yield


@pytest.mark.parametrize(
    ("rows_count", "output_width", "input_width"),
    ((3, 67, 32), (17, 97, 96)),
)
@pytest.mark.parametrize("activation", ("silu", "swiglu7"))
def test_packed_gate_up_matches_canonical_nvfp4_reference(
    require_sm120_gpu, rows_count, output_width, input_width, activation
):
    torch.manual_seed(319)
    rows = torch.randn((rows_count, input_width), device="cuda", dtype=torch.bfloat16)
    gate = _payload(torch.randn((output_width, input_width), device="cuda") * 0.7)
    up = _payload(torch.randn((output_width, input_width), device="cuda") * 1.3)
    with torch.no_grad():
        actual = TritonPackedNVFP4GatedKernel(activation).run(rows, gate, up)
        expected = _reference_activation(rows, gate, up, activation)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=4e-2, atol=5e-2)


@pytest.mark.parametrize("activation", ("silu", "swiglu7"))
def test_packed_pdl_matches_fused_on_nondefault_stream(require_sm120_gpu, activation):
    torch.manual_seed(319)
    stream = torch.cuda.Stream(device="cuda")
    with torch.cuda.stream(stream), torch.no_grad():
        rows = torch.randn((17, 96), device="cuda", dtype=torch.bfloat16)
        gate = _payload(torch.randn((97, 96), device="cuda") * 0.7)
        up = _payload(torch.randn((97, 96), device="cuda") * 1.3)
        fused = TritonPackedNVFP4GatedKernel(activation, strategy="fused").run(rows, gate, up)
        pdl = TritonPackedNVFP4GatedKernel(activation, strategy="pdl").run(rows, gate, up)
        expected = _reference_activation(rows, gate, up, activation)
    stream.synchronize()
    torch.testing.assert_close(pdl.float(), fused.float(), rtol=0.0, atol=0.0)
    torch.testing.assert_close(pdl.float(), expected.float(), rtol=4e-2, atol=5e-2)


@pytest.mark.parametrize("activation", ("silu", "swiglu7"))
def test_expert_routing_keeps_gate_up_scales_and_row_order_separate(
    require_sm120_gpu, activation
):
    torch.manual_seed(821)
    expert_count, token_count, top_k = 3, 6, 2
    input_width, hidden_width, output_width = 32, 64, 32
    tokens = torch.randn((token_count, input_width), device="cuda", dtype=torch.bfloat16)
    indices = torch.tensor(
        [[0, 1], [1, 0], [0, 2], [2, 1], [1, 2], [0, 1]], device="cuda"
    )
    scores = torch.tensor(
        [[0.7, 0.3], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7], [0.55, 0.45], [0.1, 0.9]],
        device="cuda",
    )
    gate_payloads = []
    up_payloads = []
    down_weights = []
    gate_global_scales = []
    up_global_scales = []
    for expert, (gate_factor, up_factor) in enumerate(((0.1, 3.0), (1.0, 0.2), (4.0, 0.7))):
        gate = _payload(
            torch.randn((hidden_width, input_width), device="cuda") * gate_factor
        )
        up = _payload(
            torch.randn((hidden_width, input_width), device="cuda") * up_factor
        )
        gate_payloads.append(gate)
        up_payloads.append(up)
        gate_global_scales.append(gate.global_scale)
        up_global_scales.append(up.global_scale)
        down_weights.append(
            torch.randn((output_width, hidden_width), device="cuda", dtype=torch.bfloat16)
        )
    assert torch.unique(torch.stack(gate_global_scales)).numel() == expert_count
    assert torch.unique(torch.stack(up_global_scales)).numel() == expert_count

    actual = torch.zeros((token_count, output_width), device="cuda", dtype=torch.float32)
    expected = torch.zeros_like(actual)
    with torch.no_grad():
        kernel = TritonPackedNVFP4GatedKernel(activation)
        for expert in range(expert_count):
            assignments = torch.nonzero(indices == expert, as_tuple=False)
            token_ids, slots = assignments[:, 0], assignments[:, 1]
            rows = tokens.index_select(0, token_ids).contiguous()
            hidden = kernel.run(rows, gate_payloads[expert], up_payloads[expert])
            reference_hidden = _reference_activation(
                rows, gate_payloads[expert], up_payloads[expert], activation
            )
            down = down_weights[expert]
            actual.index_add_(
                0,
                token_ids,
                F.linear(hidden, down).float() * scores[token_ids, slots, None],
            )
            expected.index_add_(
                0,
                token_ids,
                F.linear(reference_hidden, down).float() * scores[token_ids, slots, None],
            )
    torch.testing.assert_close(
        actual.to(torch.bfloat16).float(), expected.to(torch.bfloat16).float(),
        rtol=5e-2, atol=6e-2,
    )


@pytest.mark.parametrize("activation", ("silu", "swiglu7"))
@pytest.mark.parametrize("backend", ("triton_packed_nvfp4", "triton_packed_nvfp4_pdl"))
def test_backend_is_reachable_through_compressed_expert_routing(
    require_sm120_gpu, activation, backend
):
    torch.manual_seed(407)
    host = CompressedGroupedExperts.from_empty(
        num_experts=3,
        group_sizes=16,
        quant_format="nvfp4",
        expert_weight_access="active_dequant",
        execution_spec=_spec(activation),
    )
    gate_factors = torch.tensor([0.01, 1.0, 100.0])[:, None, None]
    up_factors = torch.tensor([0.03, 3.0, 300.0])[:, None, None]
    host.load_dense_weight("w1", torch.randn((3, 64, 64)) * gate_factors)
    host.load_dense_weight("w3", torch.randn((3, 64, 64)) * up_factors)
    host.load_dense_weight("w2", torch.randn((3, 64, 64)) * 0.1)
    host = host.to("cuda")

    gate_name = host.projection_for_role("gate")
    up_name = host.projection_for_role("up")
    gate_globals = getattr(host, f"{gate_name}_mx_global")
    up_globals = getattr(host, f"{up_name}_mx_global")
    assert torch.unique(gate_globals).numel() == 3
    assert torch.unique(up_globals).numel() == 3
    assert torch.unique(torch.cat((gate_globals, up_globals))).numel() == 6

    tokens = torch.randn((9, 64), device="cuda", dtype=torch.bfloat16)
    indices = torch.tensor(
        [[0, 1], [1, 0], [0, 2], [2, 1], [0, 1], [1, 2], [0, 2], [2, 1], [0, 1]],
        device="cuda",
    )
    scores = torch.randn((9, 2), device="cuda") * 0.4
    policy = MoEOptimizationPolicy(
        moe_fused_gated_mlp=True,
        moe_fused_gated_mlp_backend=backend,
    )
    with torch.no_grad(), active_moe_optimization_policy(policy):
        actual = host.run_direct_routed(tokens, scores, indices)
        expected = torch.zeros_like(tokens, dtype=torch.float32)
        kernel = TritonPackedNVFP4GatedKernel(activation)
        for expert in range(host.num_experts):
            assignments = torch.nonzero(indices == expert, as_tuple=False)
            if not assignments.numel():
                continue
            token_ids, slots = assignments[:, 0], assignments[:, 1]
            rows = tokens.index_select(0, token_ids).contiguous()
            payloads = []
            for name in (gate_name, up_name):
                payloads.append(
                    NVFP4ProjectionPayload(
                        codes=getattr(host, f"{name}_mx")[expert],
                        scales=getattr(host, f"{name}_mx_scale")[expert],
                        global_scale=getattr(host, f"{name}_mx_global")[expert],
                        meta=host._microscaling_meta[name],
                    )
                )
            hidden = _reference_activation(rows, payloads[0], payloads[1], activation)
            down = host._dequantize_expert(
                host.projection_for_role("down"),
                expert,
                dtype=torch.bfloat16,
                device=tokens.device,
            )
            values = F.linear(hidden, down).float() * scores[token_ids, slots].unsqueeze(1)
            expected.index_add_(0, token_ids, values)
    torch.testing.assert_close(
        actual.float(), expected.to(torch.bfloat16).float(), rtol=5e-2, atol=7e-2
    )
