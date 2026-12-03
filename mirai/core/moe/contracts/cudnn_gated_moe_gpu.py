"""SM100/103 probes for the cuDNN BF16 gated producer and compressed route."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.moe.contracts.fused_gated_moe import _spec
from mirai.core.moe.runtime.cudnn_gated_moe import CudnnBf16GatedKernel, CudnnPackedFP4GatedKernel
from mirai.core.moe.runtime.fused_gated_moe import GatedKernelMode, gated_activation, run_gated_kernel
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1",
    reason="configured remote CUDA validation required",
)


@pytest.fixture(autouse=True)
def require_sm100_or_sm103():
    if tuple(torch.cuda.get_device_capability()) not in {(10, 0), (10, 3)}:
        pytest.skip("cuDNN BF16 grouped GEMM GLU requires SM100 or SM103")


def _produce(activation, rows, gate, up):
    return run_gated_kernel(
        CudnnBf16GatedKernel(activation), mode=GatedKernelMode.FUSED, activation=activation,
        device=rows.device, training=False, masked=False, ragged=False,
        rows=rows, gate_weight=gate, up_weight=up,
    )


@pytest.mark.parametrize("activation", ["silu", "swiglu7"])
def test_interleaved_channels_and_clamp_on_current_stream(activation):
    # Different halves distinguish [G0,U0,G1,U1] from concatenated [G0,G1,U0,U1].
    gate_values = torch.tensor([-12, -8, -7, -1, 0, 7, 8, 12], device="cuda", dtype=torch.bfloat16)
    up_values = torch.tensor([12, 8, 7, 0, -1, -7, -8, -12], device="cuda", dtype=torch.bfloat16)
    gate = torch.zeros((64, 64), device="cuda", dtype=torch.bfloat16)
    up = torch.zeros_like(gate)
    gate[:, 0] = gate_values.repeat(8) + torch.arange(64, device="cuda").div(32, rounding_mode="floor")
    up[:, 0] = up_values.repeat(8) - torch.arange(64, device="cuda").div(32, rounding_mode="floor")
    rows = torch.zeros((3, 64), device="cuda", dtype=torch.bfloat16)
    rows[:, 0] = torch.tensor([1, -1, 0.5], device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(stream):
        got = _produce(activation, rows, gate, up)
        gate_acc = rows.float() @ gate.float().T
        up_acc = rows.float() @ up.float().T
        expected = gated_activation(gate_acc, up_acc, activation, output_dtype=torch.bfloat16)
    stream.synchronize()
    torch.testing.assert_close(got.float(), expected.float(), rtol=2e-2, atol=4e-2)


@pytest.mark.parametrize("quant_format", ["int8", "mxfp4", "nvfp4"])
@pytest.mark.parametrize("activation", ["silu", "swiglu7"])
def test_routed_compressed_matches_fp32_accumulator_reference(quant_format, activation):
    torch.manual_seed(319)
    host = CompressedGroupedExperts.from_empty(
        num_experts=3, group_sizes=16, quant_format=quant_format,
        expert_weight_access="active_dequant", execution_spec=_spec(activation),
    )
    for key, shape in (("w1", (3, 64, 64)), ("w3", (3, 64, 64)), ("w2", (3, 64, 64))):
        host.load_dense_weight(key, torch.randn(shape) * 0.1)
    host = host.to("cuda")
    tokens = torch.randn((131, 64), device="cuda", dtype=torch.bfloat16)
    indices = torch.zeros((131, 2), device="cuda", dtype=torch.long)
    indices[-1] = 1  # 260 rows for expert 0, two for expert 1, expert 2 empty.
    scores = torch.randn((131, 2), device="cuda") * 0.4
    policy = MoEOptimizationPolicy(moe_fused_gated_mlp=True, moe_fused_gated_mlp_backend="cudnn")
    with torch.no_grad(), active_moe_optimization_policy(policy):
        actual = host.run_direct_routed(tokens, scores, indices)
        expected = torch.zeros_like(tokens, dtype=torch.float32)
        for expert in range(2):
            selected = torch.nonzero(indices == expert, as_tuple=False)
            row_ids, slots = selected[:, 0], selected[:, 1]
            rows = tokens.index_select(0, row_ids)
            gate, up, down = (host._dequantize_expert(key, expert, dtype=torch.bfloat16, device=tokens.device)
                              for key in ("w1", "w3", "w2"))
            # FP64 multiplication represents the BF16 products exactly for this K.
            gate_acc = (rows.double() @ gate.double().T).float()
            up_acc = (rows.double() @ up.double().T).float()
            hidden = gated_activation(gate_acc, up_acc, activation, output_dtype=torch.bfloat16)
            values = F.linear(hidden, down).float() * scores[row_ids, slots].unsqueeze(1)
            expected.index_add_(0, row_ids, values)
    torch.testing.assert_close(actual.float(), expected.to(torch.bfloat16).float(), rtol=4e-2, atol=5e-2)
    with torch.no_grad(), active_moe_optimization_policy(MoEOptimizationPolicy()):
        baseline = host.run_direct_routed(tokens, scores, indices)
    torch.testing.assert_close(actual.float(), baseline.float(), rtol=4e-2, atol=5e-2)


def test_invalid_grad_dtype_activation_and_adapter_gates():
    policy = MoEOptimizationPolicy(moe_fused_gated_mlp=True, moe_fused_gated_mlp_backend="cudnn")
    host = CompressedGroupedExperts.from_empty(
        num_experts=1, group_sizes=16, quant_format="int8", expert_weight_access="active_dequant",
    )
    for key in ("w1", "w3", "w2"):
        host.load_dense_weight(key, torch.randn(1, 64, 64) * 0.1)
    host = host.to("cuda")
    rows = torch.ones((1, 64), device="cuda", dtype=torch.bfloat16)
    indices = torch.zeros((1, 1), device="cuda", dtype=torch.long)
    scores = torch.ones((1, 1), device="cuda")
    with active_moe_optimization_policy(policy):
        with pytest.raises(RuntimeError, match="no_grad"):
            host.run_direct_routed(rows, scores, indices)
        with torch.no_grad(), pytest.raises(ValueError, match="CUDA BF16"):
            host.run_direct_routed(rows.float(), scores, indices)
        with torch.no_grad(), pytest.raises(ValueError, match="out of range"):
            host.run_direct_routed(rows, scores, indices + 1)
        host.attach_expert_lora(tensor_name="w1", adapter_name="w1", rank=2, alpha=2)
        with torch.no_grad(), pytest.raises(RuntimeError, match="without LoRA"):
            host.run_direct_routed(rows, scores, indices)
    with pytest.raises(ValueError, match="silu and swiglu7"):
        CudnnBf16GatedKernel("gelu")
    kernel = CudnnBf16GatedKernel("silu")
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="does not support"):
            run_gated_kernel(kernel, mode=GatedKernelMode.FUSED, activation="silu", device=rows.device,
                             training=True, masked=False, ragged=False)
        with pytest.raises(RuntimeError, match="PDL"):
            run_gated_kernel(kernel, mode=GatedKernelMode.FUSED, activation="silu", device=rows.device,
                             training=False, masked=False, ragged=False, pdl=True)
        with pytest.raises(ValueError, match="width divisible by 32"):
            _produce("silu", rows, torch.zeros((33, 64), device="cuda", dtype=torch.bfloat16),
                     torch.zeros((33, 64), device="cuda", dtype=torch.bfloat16))


def _packed_activation_reference(rows, quant_format):
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import MicroscalingMeta, dequantize_microscaling
    from mirai.core.moe.runtime.cudnn_gated_moe import quantize_cudnn_fp4_activation

    quantized = quantize_cudnn_fp4_activation(rows, quant_format)
    meta = MicroscalingMeta(quant_format, 32 if quant_format == "mxfp4" else 16, tuple(rows.shape), 0)
    packed = quantized.codes.reshape(rows.shape[0], rows.shape[1] // meta.block_size, meta.block_size // 2).reshape(-1, meta.block_size // 2)
    scales = quantized.scales.reshape(-1)
    return dequantize_microscaling(packed, scales, quantized.global_scale, meta, dtype=torch.float32, device=rows.device)


@pytest.mark.parametrize("quant_format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("activation", ["silu", "swiglu7"])
def test_packed_fp4_routed_matches_quantized_activation_reference(quant_format, activation, monkeypatch):
    torch.manual_seed(337)
    host = CompressedGroupedExperts.from_empty(
        num_experts=5, group_sizes=16, quant_format=quant_format,
        expert_weight_access="active_dequant", execution_spec=_spec(activation),
    )
    gate = torch.randn((5, 64, 64)) * torch.arange(1, 6).view(-1, 1, 1) * 0.1
    host.load_dense_weight("w1", gate)
    host.load_dense_weight("w3", gate.flip(-1))
    host.load_dense_weight("w2", torch.randn((5, 64, 64)) * 0.1)
    host = host.to("cuda")
    tokens = torch.randn((131, 64), device="cuda", dtype=torch.bfloat16)
    tokens[-2] *= 3
    tokens[-1] *= 9
    indices = torch.zeros((131, 2), device="cuda", dtype=torch.long)
    indices[-2] = 2
    indices[-1] = 4
    scores = torch.randn((131, 2), device="cuda") * 0.4
    calls = []
    original = CudnnPackedFP4GatedKernel.run_grouped

    def record_launch(kernel, *, groups):
        kernel.check_available()
        wrapper, cuda = kernel._provider

        def capture(**kwargs):
            calls.append((kwargs["padded_offsets"].cpu().tolist(), kwargs["alpha_tensor"].cpu(),
                          tuple(kwargs["sfa_tensor"].shape), tuple(kwargs["b_tensor"].shape)))
            return wrapper(**kwargs)

        kernel._provider = (capture, cuda)
        try:
            return original(kernel, groups=groups)
        finally:
            kernel._provider = (wrapper, cuda)

    monkeypatch.setattr(CudnnPackedFP4GatedKernel, "run_grouped", record_launch)
    policy = MoEOptimizationPolicy(moe_fused_gated_mlp=True, moe_fused_gated_mlp_backend="cudnn_packed")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), active_moe_optimization_policy(policy), torch.cuda.stream(stream):
        actual = host.run_direct_routed(tokens, scores, indices)
        expected = torch.zeros_like(tokens, dtype=torch.float32)
        expected_alpha = []
        for expert in (0, 2, 4):
            selected = torch.nonzero(indices == expert, as_tuple=False)
            row_ids, slots = selected[:, 0], selected[:, 1]
            rows = tokens.index_select(0, row_ids)
            quantized_rows = _packed_activation_reference(rows, quant_format)
            if quant_format == "nvfp4":
                from mirai.core.moe.runtime.cudnn_gated_moe import quantize_cudnn_fp4_activation

                expected_alpha.append((quantize_cudnn_fp4_activation(rows, quant_format).global_scale
                                       * host.w1_mx_global[expert]).cpu())
            gate, up, down = (host._dequantize_expert(key, expert, dtype=torch.bfloat16, device=tokens.device)
                              for key in ("w1", "w3", "w2"))
            gate_acc = (quantized_rows.double() @ gate.double().T).float()
            up_acc = (quantized_rows.double() @ up.double().T).float()
            hidden = gated_activation(gate_acc, up_acc, activation, output_dtype=torch.bfloat16)
            values = F.linear(hidden, down).float() * scores[row_ids, slots].unsqueeze(1)
            expected.index_add_(0, row_ids, values)
    stream.synchronize()
    assert len(calls) == 1
    offsets, alpha, sfa_shape, b_shape = calls[0]
    assert offsets == [512, 768, 1024]
    assert sfa_shape[:2] == (1, 8)
    assert b_shape == (3, 128, 32)
    torch.testing.assert_close(alpha, torch.stack(expected_alpha) if expected_alpha else torch.ones(3), rtol=0, atol=0)
    if expected_alpha:
        assert torch.unique(alpha).numel() == 3
    torch.testing.assert_close(actual.float(), expected.to(torch.bfloat16).float(), rtol=5e-2, atol=8e-2)


def test_packed_nvfp4_rejects_mismatched_gate_up_global_scales():
    torch.manual_seed(338)
    host = CompressedGroupedExperts.from_empty(
        num_experts=1, group_sizes=16, quant_format="nvfp4",
        expert_weight_access="active_dequant", execution_spec=_spec("silu"),
    )
    for key in ("w1", "w3", "w2"):
        host.load_dense_weight(key, torch.randn(1, 64, 64) * 0.1)
    host = host.to("cuda")
    host.w3_mx_global[0] = host.w3_mx_global[0] * 2
    rows = torch.ones((1, 64), device="cuda", dtype=torch.bfloat16)
    indices = torch.zeros((1, 1), device="cuda", dtype=torch.long)
    scores = torch.ones((1, 1), device="cuda")
    policy = MoEOptimizationPolicy(moe_fused_gated_mlp=True, moe_fused_gated_mlp_backend="cudnn_packed")
    with torch.no_grad(), active_moe_optimization_policy(policy):
        with pytest.raises(RuntimeError, match="identical gate/up global scales"):
            host.run_direct_routed(rows, scores, indices)


def test_packed_fp4_staging_limit_splits_groups_and_rejects_oversized_expert(monkeypatch):
    from mirai.core.models.compressed_weights.execution import cudnn_gated
    from mirai.core.moe.runtime.cudnn_gated_moe import cudnn_fp4_staging_bytes

    torch.manual_seed(339)
    host = CompressedGroupedExperts.from_empty(
        num_experts=3, group_sizes=16, quant_format="mxfp4",
        expert_weight_access="active_dequant", execution_spec=_spec("silu"),
    )
    for key in ("w1", "w3", "w2"):
        host.load_dense_weight(key, torch.randn((3, 64, 64)) * 0.1)
    host = host.to("cuda")
    rows = torch.randn((3, 64), device="cuda", dtype=torch.bfloat16)
    indices = torch.tensor([[2], [0], [1]], device="cuda")
    scores = torch.tensor([[0.5], [-1.0], [0.75]], device="cuda")
    sizes = []
    original = CudnnPackedFP4GatedKernel.run_grouped

    def record_groups(kernel, *, groups):
        sizes.append(len(groups))
        return original(kernel, groups=groups)

    monkeypatch.setattr(CudnnPackedFP4GatedKernel, "run_grouped", record_groups)
    policy = MoEOptimizationPolicy(moe_fused_gated_mlp=True, moe_fused_gated_mlp_backend="cudnn_packed")
    with torch.no_grad(), active_moe_optimization_policy(policy):
        grouped = host.run_direct_routed(rows, scores, indices)
        assert sizes == [3]
        sizes.clear()
        one = cudnn_fp4_staging_bytes((1,), 64, 64, 32)
        two = cudnn_fp4_staging_bytes((1, 1), 64, 64, 32)
        monkeypatch.setattr(cudnn_gated, "_FP4_STAGING_LIMIT_BYTES", two - 1)
        split = host.run_direct_routed(rows, scores, indices)
        assert sizes == [1, 1, 1]
        torch.testing.assert_close(split, grouped, rtol=2e-2, atol=2e-2)
        monkeypatch.setattr(cudnn_gated, "_FP4_STAGING_LIMIT_BYTES", one - 1)
        with pytest.raises(ValueError, match="256 MiB for one expert"):
            host.run_direct_routed(rows, scores, indices)
