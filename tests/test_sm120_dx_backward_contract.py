"""Contracts for SM120 NVFP4 W4A16 and FP8 dX backward backends."""

from __future__ import annotations

import pytest
import torch


def test_w4a16_triton_dx_backend_contract_and_fail_closed() -> None:
    from mirai.config.schema import TrainingConfig
    from mirai.core.models.compressed_weights.execution.linear import CompressedLinear
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling,
        quantize_microscaling,
    )
    from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import (
        GroupedFP4Payload,
        grouped_fp4_w4a16_dx_reference,
        sm120_grouped_forward_w4a16_backward,
    )
    from mirai.core.moe.runtime.gemm import (
        get_dx_kernel_call_counts,
        normalize_moe_gemm_backend,
        probe_backend,
        record_dx_kernel_call,
        reset_dx_kernel_call_counts,
        resolve_moe_gemm_backend,
    )
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy
    from mirai.core.training.runtime.contract import validate_training_runtime_config

    assert normalize_moe_gemm_backend("w4a16_triton") == "w4a16_triton"
    assert not probe_backend("w4a16_triton", device=torch.device("cpu")).available

    # Role guard: dX-only backend is rejected for main, forward, and dw roles.
    for kwarg in ("moe_gemm_backend", "moe_gemm_backend_forward", "moe_gemm_backend_dw"):
        with pytest.raises(ValueError, match="dX-only"):
            MoEOptimizationPolicy(**{kwarg: "w4a16_triton"})

    policy = MoEOptimizationPolicy(moe_gemm_backend_dx="w4a16_triton")
    with active_moe_optimization_policy(policy):
        assert resolve_moe_gemm_backend("dx") == "w4a16_triton"
        with pytest.raises(RuntimeError, match="w4a16_triton"):
            resolve_moe_gemm_backend("dx", device=torch.device("cpu"))

    # Contract validation: requires NVFP4 + standard autograd + disabled routed GEMM.
    bad_fp8 = TrainingConfig.from_dict(
        {
            "memory": {
                "frozen_weight_quantization": "fp8",
                "moe_gemm_backend_dx": "w4a16_triton",
            }
        }
    )
    with pytest.raises(ValueError, match="nvfp4"):
        validate_training_runtime_config(bad_fp8)

    valid_cfg = TrainingConfig.from_dict(
        {
            "memory": {
                "frozen_weight_quantization": "nvfp4",
                "moe_gemm_backend_dx": "w4a16_triton",
            }
        }
    )
    validate_training_runtime_config(valid_cfg)

    # Pure-PyTorch W4A16 dX reference matches dense dequantized grad_output @ W.
    rng = torch.Generator().manual_seed(7)
    w0 = torch.randn(32, 64, generator=rng) * 0.2
    w1 = torch.randn(32, 64, generator=rng) * 0.2
    c0, s0, g0, meta = quantize_microscaling("nvfp4", w0)
    c1, s1, g1, _ = quantize_microscaling("nvfp4", w1)
    payload = GroupedFP4Payload(
        codes=torch.stack([c0, c1], dim=0),
        scales=torch.stack([s0, s1], dim=0),
        global_scales=torch.stack([g0, g1], dim=0),
        meta=meta,
    )
    ends = torch.tensor([3, 7], dtype=torch.int32)
    grad_out = torch.randn(7, 32, generator=rng, dtype=torch.bfloat16)
    dx_ref = grouped_fp4_w4a16_dx_reference(grad_out, payload, ends)
    dw0 = dequantize_microscaling(c0, s0, g0, meta, dtype=torch.float32, device=grad_out.device)
    dw1 = dequantize_microscaling(c1, s1, g1, meta, dtype=torch.float32, device=grad_out.device)
    expected = torch.cat([grad_out[:3].float() @ dw0, grad_out[3:].float() @ dw1], dim=0).to(grad_out.dtype)
    torch.testing.assert_close(dx_ref, expected, rtol=1e-5, atol=1e-5)

    # CompressedLinear fails closed on CPU when w4a16_triton is requested.
    linear = CompressedLinear(torch.nn.Linear(64, 32, bias=False), quant_format="nvfp4")
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_gemm_backend_dx="w4a16_triton")):
        with pytest.raises(RuntimeError, match="w4a16_triton"):
            linear(torch.randn(4, 64, dtype=torch.bfloat16))

    # Dispatch counters track verified kernel calls cleanly.
    reset_dx_kernel_call_counts()
    assert get_dx_kernel_call_counts() == {}
    record_dx_kernel_call("w4a16_triton", 2)
    assert get_dx_kernel_call_counts() == {"w4a16_triton": 2}
    reset_dx_kernel_call_counts()

    # Optional CUDA + Triton parity check (runs on SM80+ CUDA hosts).
    if torch.cuda.is_available() and probe_backend("w4a16_triton", device=torch.device("cuda")).available:
        device = torch.device("cuda")
        cuda_payload = GroupedFP4Payload(
            codes=payload.codes.to(device),
            scales=payload.scales.to(device),
            global_scales=payload.global_scales.to(device),
            meta=meta,
        )
        cuda_ends = ends.to(device)
        x_in = torch.randn(7, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        g_cuda = grad_out.to(device)
        reset_dx_kernel_call_counts()
        y = sm120_grouped_forward_w4a16_backward(
            x_in,
            cuda_payload,
            cuda_ends,
            activation_quant="nvfp4",
            allow_training_forward=True,
            forward_fn=lambda inp: inp.new_zeros((inp.shape[0], 32)),
        )
        y.backward(g_cuda)
        assert get_dx_kernel_call_counts().get("w4a16_triton", 0) == 1
        ref_cuda = grouped_fp4_w4a16_dx_reference(g_cuda, cuda_payload, cuda_ends)
        torch.testing.assert_close(x_in.grad.float(), ref_cuda.float(), rtol=2e-2, atol=2e-2)


def test_sm120_fp8_dx_reference_parity_contracts_and_fail_closed() -> None:
    from mirai.config.schema import TrainingConfig
    from mirai.core.models.compressed_weights.execution.linear import CompressedLinear
    from mirai.core.models.compressed_weights.quantization.blockwise_fp8 import (
        blockwise_fp8_linear_with_residual,
        dequantize_blockwise_fp8_weight,
        quantize_blockwise_fp8_weight,
    )
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling,
        quantize_microscaling,
    )
    from mirai.core.models.compressed_weights.quantization.sm120_fp8_dx import (
        FP8_DX_SPEC,
        sm120_fp8_dx_blockwise,
        sm120_fp8_dx_nvfp4,
        sm120_grouped_fp8_dx_from_dense_weights,
        sm120_grouped_fp8_dx_nvfp4,
    )
    from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import (
        GroupedFP4Payload,
    )
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEBackend,
        Magi2GroupedMoEPlan,
        Magi2GroupedMoEPolicyError,
    )
    from mirai.core.moe.runtime.gemm import (
        get_dx_kernel_call_counts,
        normalize_moe_gemm_backend,
        probe_backend,
        reset_dx_kernel_call_counts,
        resolve_moe_gemm_backend,
    )
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy
    from mirai.core.training.runtime.contract import validate_training_runtime_config

    assert FP8_DX_SPEC.block_size == 128
    assert FP8_DX_SPEC.accum_dtype == "float32"
    assert normalize_moe_gemm_backend("sm120_fp8_dx") == "sm120_fp8_dx"
    assert not probe_backend("sm120_fp8_dx", device=torch.device("cpu")).available

    # Role guard: dX-only backend is rejected for main, forward, and dw roles.
    for kwarg in ("moe_gemm_backend", "moe_gemm_backend_forward", "moe_gemm_backend_dw"):
        with pytest.raises(ValueError, match="dX-only"):
            MoEOptimizationPolicy(**{kwarg: "sm120_fp8_dx"})

    # Contract validation: accepts fp8 and nvfp4, rejects nf4/int8.
    for valid_quant in ("fp8", "nvfp4"):
        validate_training_runtime_config(
            TrainingConfig.from_dict(
                {
                    "memory": {
                        "frozen_weight_quantization": valid_quant,
                        "moe_gemm_backend_dx": "sm120_fp8_dx",
                    }
                }
            )
        )
    with pytest.raises(ValueError, match="fp8"):
        validate_training_runtime_config(
            TrainingConfig.from_dict(
                {
                    "memory": {
                        "frozen_weight_quantization": "nf4",
                        "moe_gemm_backend_dx": "sm120_fp8_dx",
                    }
                }
            )
        )

    # MAGI-2 plan accepts both dX-only backends; dense MAGI-2 backend fails closed.
    for dx_name in ("w4a16_triton", "sm120_fp8_dx"):
        plan = Magi2GroupedMoEPlan(dx_backend=dx_name)
        assert plan.dx_backend == dx_name
        with pytest.raises(Magi2GroupedMoEPolicyError, match="packed quantized experts"):
            Magi2GroupedMoEBackend(plan)

    def _assert_parity(actual: torch.Tensor, expected: torch.Tensor) -> None:
        assert torch.isfinite(actual).all()
        a = actual.float().reshape(-1)
        e = expected.float().reshape(-1)
        cos = torch.nn.functional.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item()
        rel_l2 = (a - e).norm().item() / max(e.norm().item(), 1e-8)
        norm_ratio = a.norm().item() / max(e.norm().item(), 1e-8)
        assert cos >= 0.995, f"cosine too low: {cos}"
        assert rel_l2 <= 0.08, f"rel_l2 too high: {rel_l2}"
        assert 0.94 <= norm_ratio <= 1.06, f"norm_ratio drift: {norm_ratio}"

    # 1. Blockwise FP8 numerical reference on rectangular non-128-multiple matrix.
    rng = torch.Generator().manual_seed(17)
    w_fp8_src = torch.randn(192, 160, generator=rng) * 0.15
    fp8_codes, fp8_scales, fp8_meta = quantize_blockwise_fp8_weight(w_fp8_src)
    w_fp8_dense = dequantize_blockwise_fp8_weight(
        fp8_codes, fp8_scales, fp8_meta, dtype=torch.float32, device=torch.device("cpu")
    )
    dy_fp8 = torch.randn(7, 192, generator=rng, dtype=torch.bfloat16)
    dx_fp8_ref = sm120_fp8_dx_blockwise(dy_fp8, fp8_codes, fp8_scales, fp8_meta, native=False)
    _assert_parity(dx_fp8_ref, dy_fp8.float() @ w_fp8_dense)

    # 2. NVFP4 decode + N-axis 128x1 requant reference on rectangular, ragged, and empty groups.
    w_nv0 = torch.randn(160, 128, generator=rng) * 0.2
    w_nv1 = torch.randn(160, 128, generator=rng) * 0.2
    w_nv2 = torch.randn(160, 128, generator=rng) * 0.2
    c0, s0, g0, nv_meta = quantize_microscaling("nvfp4", w_nv0)
    c1, s1, g1, _ = quantize_microscaling("nvfp4", w_nv1)
    c2, s2, g2, _ = quantize_microscaling("nvfp4", w_nv2)
    w_nv0_dense = dequantize_microscaling(c0, s0, g0, nv_meta, dtype=torch.float32, device=torch.device("cpu"))
    w_nv1_dense = dequantize_microscaling(c1, s1, g1, nv_meta, dtype=torch.float32, device=torch.device("cpu"))
    w_nv2_dense = dequantize_microscaling(c2, s2, g2, nv_meta, dtype=torch.float32, device=torch.device("cpu"))

    dy_single = torch.randn(5, 160, generator=rng, dtype=torch.bfloat16)
    dx_nv_single = sm120_fp8_dx_nvfp4(dy_single, c0, s0, g0, nv_meta, native=False)
    _assert_parity(dx_nv_single, dy_single.float() @ w_nv0_dense)

    nv_payload = GroupedFP4Payload(
        codes=torch.stack([c0, c1, c2], dim=0),
        scales=torch.stack([s0, s1, s2], dim=0),
        global_scales=torch.stack([g0, g1, g2], dim=0),
        meta=nv_meta,
    )
    # Expert 0 has 3 rows, expert 1 is EMPTY (0 rows), expert 2 has 4 rows.
    ragged_ends = torch.tensor([3, 3, 7], dtype=torch.int32)
    dy_ragged = torch.randn(7, 160, generator=rng, dtype=torch.bfloat16)
    dx_nv_grouped = sm120_grouped_fp8_dx_nvfp4(dy_ragged, nv_payload, ragged_ends, native=False)
    expected_ragged = torch.cat(
        [dy_ragged[:3].float() @ w_nv0_dense, dy_ragged[3:].float() @ w_nv2_dense], dim=0
    )
    _assert_parity(dx_nv_grouped, expected_ragged)

    # Dense-weight grouped helper (used by MAGI-2 quantized backward) matches exactly.
    dx_dense_grouped = sm120_grouped_fp8_dx_from_dense_weights(
        dy_ragged,
        torch.stack([w_nv0_dense, w_nv1_dense, w_nv2_dense], dim=0),
        ragged_ends,
        native=False,
    )
    torch.testing.assert_close(dx_dense_grouped, dx_nv_grouped, rtol=1e-5, atol=1e-5)

    # 3. Fail-closed on CPU for residual backward and CompressedLinear (no silent fallback).
    x_cpu = torch.randn(4, 160, dtype=torch.bfloat16, requires_grad=True)
    res_cpu = torch.randn(4, 192, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="SM120|CUDA"):
        blockwise_fp8_linear_with_residual(
            x_cpu, fp8_codes, fp8_scales, fp8_meta, res_cpu, dx_backend="sm120_fp8_dx"
        )
    fp8_linear = CompressedLinear(torch.nn.Linear(160, 192, bias=False), quant_format="fp8")
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_gemm_backend_dx="sm120_fp8_dx")):
        assert resolve_moe_gemm_backend("dx") == "sm120_fp8_dx"
        with pytest.raises(RuntimeError, match="sm120_fp8_dx"):
            fp8_linear(torch.randn(4, 160, dtype=torch.bfloat16))

    # 4. Optional native SM120 CUDA parity + counter check.
    if torch.cuda.is_available() and probe_backend("sm120_fp8_dx", device=torch.device("cuda")).available:
        device = torch.device("cuda")
        reset_dx_kernel_call_counts()
        dx_fp8_cuda = sm120_fp8_dx_blockwise(
            dy_fp8.to(device), fp8_codes.to(device), fp8_scales.to(device), fp8_meta, native=True
        )
        assert get_dx_kernel_call_counts().get("sm120_fp8_dx", 0) >= 1
        _assert_parity(dx_fp8_cuda.cpu(), dy_fp8.float() @ w_fp8_dense)

        reset_dx_kernel_call_counts()
        dx_nv_cuda = sm120_fp8_dx_nvfp4(
            dy_single.to(device), c0.to(device), s0.to(device), g0.to(device), nv_meta, native=True
        )
        assert get_dx_kernel_call_counts().get("sm120_fp8_dx", 0) >= 1
        _assert_parity(dx_nv_cuda.cpu(), dy_single.float() @ w_nv0_dense)


def test_sm120_fp8_dx_workspace_chunking_boundary_and_packed_policy_guards(monkeypatch) -> None:
    from mirai.config.schema import TrainingConfig
    from mirai.core.models.compressed_weights.quantization import sm120_fp8_dx as fp8_dx_mod
    from mirai.core.models.compressed_weights.quantization.blockwise_fp8 import (
        dequantize_blockwise_fp8_weight,
        quantize_blockwise_fp8_weight,
    )
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEPlan,
        Magi2GroupedMoEPolicyError,
        Magi2QuantizedGroupedMoEBackend,
    )
    from mirai.core.training.runtime.contract import validate_training_runtime_config

    # Boundary where M * row_bytes <= budget < M * row_bytes + fixed_bytes must terminate cleanly.
    rng = torch.Generator().manual_seed(29)
    n_dim, k_dim, m_dim = 128, 64, 48
    w_src = torch.randn(n_dim, k_dim, generator=rng) * 0.2
    codes, scales, meta = quantize_blockwise_fp8_weight(w_src)
    w_dense = dequantize_blockwise_fp8_weight(
        codes, scales, meta, dtype=torch.float32, device=torch.device("cpu")
    )
    dy = torch.randn(m_dim, n_dim, generator=rng, dtype=torch.bfloat16)

    fixed_bytes, row_bytes = fp8_dx_mod._workspace_bytes(k_dim)
    tight_budget = max(m_dim * row_bytes, fixed_bytes + 16 * row_bytes)
    assert tight_budget < m_dim * row_bytes + fixed_bytes
    assert tight_budget - fixed_bytes >= fp8_dx_mod.FP8_DX_MM_ALIGN * row_bytes

    monkeypatch.setattr(fp8_dx_mod, "MAX_FP8_DX_TILE_WORKSPACE_BYTES", tight_budget)
    dx_chunked = fp8_dx_mod.sm120_fp8_dx_blockwise(dy, codes, scales, meta, native=False)
    dx_ref = dy.float() @ w_dense
    cos = torch.nn.functional.cosine_similarity(
        dx_chunked.float().reshape(1, -1), dx_ref.float().reshape(1, -1)
    ).item()
    assert cos >= 0.995

    # Impossibly small budget fails closed instead of recursing forever.
    monkeypatch.setattr(fp8_dx_mod, "MAX_FP8_DX_TILE_WORKSPACE_BYTES", fixed_bytes + row_bytes)
    with pytest.raises(ValueError, match="workspace budget"):
        fp8_dx_mod.sm120_fp8_dx_blockwise(dy, codes, scales, meta, native=False)

    # Explicit dX backend cannot be silently bypassed by packed fused backward or activation quant.
    for dx_name in ("w4a16_triton", "sm120_fp8_dx"):
        with pytest.raises(ValueError, match="packed fused backward"):
            validate_training_runtime_config(
                TrainingConfig.from_dict(
                    {
                        "memory": {
                            "frozen_weight_quantization": "nvfp4",
                            "moe_gemm_backend_dx": dx_name,
                            "moe_packed_backward": "triton_w4a16_fused",
                        }
                    }
                )
            )
        with pytest.raises(ValueError, match="activation quantization"):
            validate_training_runtime_config(
                TrainingConfig.from_dict(
                    {
                        "memory": {
                            "frozen_weight_quantization": "nvfp4",
                            "moe_gemm_backend_dx": dx_name,
                            "moe_activation_quant": "nvfp4",
                        }
                    }
                )
            )
        with pytest.raises(Magi2GroupedMoEPolicyError, match="dx_backend"):
            Magi2QuantizedGroupedMoEBackend(
                Magi2GroupedMoEPlan(
                    dx_backend=dx_name,
                    moe_packed_backward="triton_w4a16_fused",
                )
            )
        with pytest.raises(Magi2GroupedMoEPolicyError, match="dx_backend"):
            Magi2QuantizedGroupedMoEBackend(
                Magi2GroupedMoEPlan(
                    dx_backend=dx_name,
                    moe_activation_quant="nvfp4",
                )
            )


def test_long_sequence_workspace(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sm120_fp8_dx as dx

    m, n, k = 8192, 16384, 4096
    fixed, row = dx._workspace_bytes(k)
    budget = 256 << 20
    rows = (budget - fixed) // row // 16 * 16
    assert 0 < rows < m and fixed + rows * row <= budget
    assert row >= 4 * (2 * k + 128)
    assert m * n * 4 > budget

    class FirstTile(Exception):
        pass

    def inspect_tile(tile):
        assert tile.shape == (rows, 128)
        assert tile.dtype == torch.float32
        raise FirstTile

    with monkeypatch.context() as patch:
        patch.setattr(dx, "_quantize_dy_tile_e4m3", inspect_tile)
        with pytest.raises(FirstTile):
            dx.sm120_fp8_dx_from_dense_weight(
                torch.empty(m, n, device="meta", dtype=torch.bfloat16),
                torch.empty(n, k, device="meta", dtype=torch.bfloat16),
            )

    fixed, row = dx._workspace_bytes(64)
    monkeypatch.setattr(dx, "MAX_FP8_DX_TILE_WORKSPACE_BYTES", fixed + 16 * row)
    seen = []
    quantize = dx._quantize_dy_tile_e4m3

    def record(tile):
        seen.append(tuple(tile.shape))
        return quantize(tile)

    monkeypatch.setattr(dx, "_quantize_dy_tile_e4m3", record)
    dy = torch.ones(35, 257, dtype=torch.bfloat16)
    weight = torch.ones(257, 64)
    result = dx.sm120_fp8_dx_from_dense_weight(dy, weight)
    torch.testing.assert_close(result, (dy.float() @ weight).bfloat16())
    assert seen == [(16, 128)] * 6 + [(3, 128)] * 3


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("local,value", [
    (True, 0x7F), (True, 0xFF), (False, 0.0), (False, -1.0),
    (False, float("nan")), (False, float("inf")), (False, -float("inf")),
])
def test_nvfp4_dx_invalid_scales(monkeypatch, grouped, local, value):
    from mirai.core.models.compressed_weights.quantization import sm120_fp8_dx as dx
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import quantize_microscaling
    from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload

    codes, scales, multiplier, meta = quantize_microscaling("nvfp4", torch.ones(8, 32))
    dy = torch.ones(2, 8)
    ends = torch.tensor([1, 2], dtype=torch.int32)
    if grouped:
        codes, scales, multiplier = (torch.stack([t, t]) for t in (codes, scales, multiplier))
    if local:
        scales.flatten()[-1] = value
        reason = "NVFP4 block scales cannot contain E4M3 NaN codes"
    else:
        multiplier.flatten()[-1] = value
        reason = "NVFP4 global scales must be finite and positive"

    transfers = []
    cpu = torch.Tensor.cpu

    def track(tensor):
        transfers.append(tensor.numel())
        return cpu(tensor)

    with monkeypatch.context() as guard, pytest.raises(ValueError, match=reason):
        guard.setattr(torch.Tensor, "cpu", track)
        if grouped:
            payload = GroupedFP4Payload(codes, scales, multiplier, meta)
            dx.sm120_grouped_fp8_dx_nvfp4(dy, payload, ends)
        else:
            dx.sm120_fp8_dx_nvfp4(dy, codes, scales, multiplier, meta)
    assert transfers == [2 + ends.numel() if grouped else 2]


def test_nvfp4_tiled_grouped_decode(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sm120_fp8_dx as dx
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling, quantize_microscaling,
    )
    from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload

    parts = [quantize_microscaling("nvfp4", torch.randn(259, 19)) for _ in range(3)]
    payload = GroupedFP4Payload(*(torch.stack(t) for t in zip(*(p[:3] for p in parts))), parts[0][-1])
    dense = torch.stack([dequantize_microscaling(*p, dtype=torch.float32, device="cpu") for p in parts])
    dy = torch.randn(7, 259)
    ends = torch.tensor([3, 3, 7])
    expected = dx.sm120_grouped_fp8_dx_from_dense_weights(dy, dense, ends)
    sizes = []
    decode = dx._decode_e2m1

    def track(codes):
        sizes.append(codes.numel())
        return decode(codes)

    monkeypatch.setattr(dx, "_decode_e2m1", track)
    actual = dx.sm120_grouped_fp8_dx_nvfp4(dy, payload, ends)
    assert len(sizes) == 3 and max(sizes) <= 3 * 128 * 19
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    fixed, row = dx._workspace_bytes(19)
    monkeypatch.setattr(dx, "MAX_FP8_DX_TILE_WORKSPACE_BYTES", fixed + 16 * row)
    chunked = dx.sm120_grouped_fp8_dx_nvfp4(dy, payload, ends)
    torch.testing.assert_close(chunked, expected, rtol=0, atol=0)
    monkeypatch.setattr(dx, "MAX_FP8_DX_TILE_WORKSPACE_BYTES", 1)
    with pytest.raises(ValueError, match="workspace budget"):
        dx.sm120_fp8_dx_nvfp4(dy, *parts[0])


@pytest.mark.parametrize(("activation", "weight", "reason"), [
    (float("inf"), 1., "activation scales cause nonfinite or underflowed values"),
    (1., float("nan"), "local x global weight scales are nonfinite or underflowed"),
    (1., 1e38, "decoded weight values can overflow or underflow"),
    (2.**100, 2.**30, "activation x weight scales are nonfinite or underflowed"),
    (2.**90, 2.**25, "scale range exceeds the finite accumulator bound"),
])
def test_nvfp4_scale_guard_messages(activation, weight, reason):
    from mirai.core.models.compressed_weights.quantization import sm120_grouped_fp4 as sm

    def check(a, w):
        sm._check_nvfp4_scales(
            torch.ones(2, 32, dtype=torch.uint8), torch.full((2, 1), a),
            torch.ones(3, 1, 16, dtype=torch.uint8), torch.ones(3, 1, 2),
            torch.full((3, 1, 2), w), (1, 1, 2),
        )

    check(1., 1.)
    with pytest.raises(RuntimeError) as exc:
        check(activation, weight)
    assert str(exc.value) == "native mixed Q16 FP8/NVFP4 " + reason


def test_nvfp4_mixed_forward_scale_transfer_and_parity(monkeypatch):
    from mirai.core.models.compressed_weights.quantization import sm120_grouped_fp4 as sm
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        _decode_e2m1, _decode_e4m3, _unpack_nibbles,
    )

    parts = [sm.quantize_microscaling("nvfp4", torch.randn(8, 32)) for _ in range(3)]
    payload = sm.GroupedFP4Payload(*(torch.stack(t) for t in zip(*(p[:3] for p in parts))), parts[0][-1])
    inputs = torch.randn(5, 32, dtype=torch.bfloat16)
    expected = sm.grouped_fp8_fp4_reference(inputs, payload, torch.tensor([2, 2, 5]))
    transfers = []
    cpu = torch.Tensor.cpu

    def track(t):
        transfers.append(t.shape)
        return cpu(t)

    def kernel(x, codes, scales, weights, factors, work, output):
        activations = _decode_e4m3(codes) * scales
        decoded = (_decode_e2m1(_unpack_nibbles(weights.view(3, 8, 2, 8))) * factors[..., None]).flatten(2)
        assert torch.equal(work, torch.tensor([[0, 0, 2], [2, 2, 5]]))
        output[:2] = activations[:2] @ decoded[0].T
        output[2:] = activations[2:] @ decoded[2].T

    monkeypatch.setattr(torch.Tensor, "cpu", track)
    actual = sm._run_nvfp4_mixed(
        inputs, payload.codes, payload.scales, payload.global_scales, payload.meta, (2, 2, 5), kernel,
    )
    assert transfers == [(5,)]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
