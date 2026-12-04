"""SM12x numerical contracts for packed MXFP4 native attention GEMMs."""

import os

import pytest
import torch

from mirai.core.models.attention_backends import attention_backend_status, dispatch_attention
from mirai.core.models.lowbit_dit_attention import (
    LowBitAttentionPolicy,
    LowBitMode,
    _execute_native_mxfp4_matmul,
    lowbit_attention_reference,
    mxfp4_native_qk_attention,
    mxfp4_sequence_v_native_attention,
    mxfp4_sequence_v_triton_pnq_attention,
    mxfp4_uos_pack,
    mxfp4_uos_unpack,
    native_mxfp4_attention_status,
)


@pytest.fixture
def sm12x():
    if os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1":
        pytest.skip("requires a remote GPU test lease")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires an exclusive SM12x CUDA device")
    device = torch.device("cuda")
    available, reason = native_mxfp4_attention_status(device)
    assert available, reason
    return device


@pytest.fixture
def strict_fp32_matmul():
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def test_sm12x_lowering_uses_native_fp4_mma_not_bf16_emulation(sm12x) -> None:
    from mirai.core.models.compressed_weights.quantization.native_mxfp4_triton import _mxfp4_mm

    a = torch.empty(16, dtype=torch.uint8, device=sm12x)
    b = torch.empty(16, dtype=torch.uint8, device=sm12x)
    scales = torch.empty(1, dtype=torch.uint8, device=sm12x)
    out = torch.empty(32, 32, dtype=torch.float32, device=sm12x)
    compiled = _mxfp4_mm.warmup(a, b, scales, scales, out, 32, 32, 32,
                                num_warps=4, grid=(1, 1))
    assert compiled is not None
    ptx = compiled.asm.get("ptx", "")
    assert "mma.sync.aligned" in ptx
    assert ".e2m1.e2m1.f32" in ptx
    assert ".bf16.bf16.f32" not in ptx


def test_native_mxfp4_payload_gemm_matches_decoded_product(sm12x, strict_fp32_matmul) -> None:
    torch.manual_seed(907)
    a_values = torch.randn(7, 96, device=sm12x) * torch.linspace(.25, 3.0, 96, device=sm12x)
    b_values = torch.randn(11, 96, device=sm12x) * torch.linspace(3.0, .25, 96, device=sm12x)
    a_payload = mxfp4_uos_pack(a_values)
    b_payload = mxfp4_uos_pack(b_values)

    with torch.no_grad():
        actual = _execute_native_mxfp4_matmul(a_payload, b_payload)
        expected = mxfp4_uos_unpack(a_payload) @ mxfp4_uos_unpack(b_payload).T
    assert actual.shape == (7, 11)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


def test_native_pnq_packer_matches_uos_midpoints_and_ragged_tail(sm12x) -> None:
    from mirai.core.models.mxfp4_pnq_triton import pack_mxfp4_pnq

    thresholds = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=sm12x, dtype=torch.float32,
    )
    below = torch.nextafter(thresholds, torch.zeros_like(thresholds))
    above = torch.nextafter(thresholds, torch.full_like(thresholds, float("inf")))
    around_midpoints = torch.stack((below, thresholds, above), dim=1).reshape(-1)
    small_block = torch.cat((
        around_midpoints * (2.0 ** -6),
        torch.tensor([0.1], device=sm12x),
        torch.zeros(10, device=sm12x),
    ))
    ragged_midpoints = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5], device=sm12x, dtype=torch.float32,
    )
    ragged_below = torch.nextafter(ragged_midpoints, torch.zeros_like(ragged_midpoints))
    ragged_above = torch.nextafter(ragged_midpoints, torch.full_like(ragged_midpoints, float("inf")))
    ragged_values = torch.stack((ragged_below, ragged_midpoints, ragged_above), dim=1).reshape(-1)
    full_block = torch.cat((
        ragged_values * 0.25,
        torch.tensor([1.0], device=sm12x),
        torch.zeros(13, device=sm12x),
    ))
    ragged_33 = torch.cat((full_block, torch.tensor([0.1], device=sm12x))).reshape(1, 33)
    threshold_65 = torch.zeros((1, 65), device=sm12x)
    threshold_65[0, 0] = 1.0
    threshold_65[0, 32:64] = small_block
    threshold_65[0, 64] = 0.1
    cases = (full_block.reshape(1, 32), ragged_33, threshold_65)

    for probabilities in cases:
        rows, columns = probabilities.shape
        groups = (columns + 31) // 32
        padded = torch.nn.functional.pad(probabilities, (0, groups * 32 - columns))
        blocks = padded.reshape(rows, groups, 32)
        maximum = blocks.abs().amax(dim=-1)
        safe_maximum = torch.where(maximum > 0, maximum, torch.ones_like(maximum))
        exponent = torch.ceil(torch.log2(safe_maximum / 7.25))
        scales = torch.where(maximum > 0, torch.exp2(exponent), torch.ones_like(maximum))

        reference = mxfp4_uos_pack(probabilities)
        expected_scales = torch.exp2(reference.scales.to(torch.float32) - 127).reshape(rows, groups)
        torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)
        actual_codes, actual_decoded = pack_mxfp4_pnq(probabilities, scales)
        expected_decoded = mxfp4_uos_unpack(reference)
        torch.testing.assert_close(actual_codes, reference.codes, rtol=0, atol=0)
        torch.testing.assert_close(actual_decoded, expected_decoded, rtol=0, atol=0)


def _masked_inputs(device: torch.device):
    torch.manual_seed(911)
    q = torch.randn(2, 17, 4, 128, device=device)
    k = torch.randn(2, 31, 2, 128, device=device)
    v = torch.randn(2, 31, 2, 64, device=device)
    q[0, 3] *= 4.0
    k[1, 5] *= -3.0
    v[:, 0] *= 5.0
    mask = torch.ones(2, 4, 17, 31, dtype=torch.bool, device=device)
    mask[0, 1, :3, ::2] = False
    mask[1, 2, 7, :] = False
    sink = torch.tensor([[.35, -.4, .1, -.2], [-torch.inf, .2, -.3, .4]], device=device)
    return q, k, v, mask, sink


def test_native_qk_matches_channel_axis_reference_with_masks_sinks_and_gqa(sm12x, strict_fp32_matmul) -> None:
    q, k, v, mask, sink = _masked_inputs(sm12x)
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4, max_score_elements=3 * 64)
    with torch.no_grad():
        actual = mxfp4_native_qk_attention(
            q, k, v, policy=policy, attn_mask=mask, sink=sink,
            softcap=1.7, causal=True, window=(5, 1),
        )
        expected = lowbit_attention_reference(
            q, k, v, policy=LowBitAttentionPolicy(LowBitMode.MX_FP4), attn_mask=mask, sink=sink,
            softcap=1.7, causal=True, window=(5, 1),
        )
    assert actual.shape == (*q.shape[:-1], v.shape[-1])
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


def test_sequence_v_native_matches_sequence_axis_reference_across_sink_boundary(sm12x, strict_fp32_matmul) -> None:
    q, k, v, mask, sink = _masked_inputs(sm12x)
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V, max_score_elements=3 * 64)
    with torch.no_grad():
        actual = mxfp4_sequence_v_native_attention(
            q, k, v, policy=policy, attn_mask=mask, sink=sink,
            softcap=1.7, causal=True, window=(5, 1),
        )
        staged_pnq = mxfp4_sequence_v_triton_pnq_attention(
            q, k, v, policy=policy, attn_mask=mask, sink=sink,
            softcap=1.7, causal=True, window=(5, 1),
        )
        expected = lowbit_attention_reference(
            q, k, v, policy=LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V),
            attn_mask=mask, sink=sink, softcap=1.7, causal=True, window=(5, 1),
        )
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(staged_pnq, actual, rtol=2e-4, atol=2e-4)

    dispatched = dispatch_attention(
        q, k, v, backend="mx_fp4_sequence_v_native", attn_mask=mask,
    )
    no_sink = mxfp4_sequence_v_native_attention(q, k, v, policy=policy, attn_mask=mask)
    torch.testing.assert_close(dispatched, no_sink, rtol=0, atol=0)


@pytest.mark.parametrize(
    "backend,mode",
    [("mx_fp4_native_qk", LowBitMode.MX_FP4),
     ("mx_fp4_sequence_v_native", LowBitMode.MX_FP4_SEQUENCE_V)],
)
def test_native_masked_out_rows_remain_finite_zero_and_backend_is_available(sm12x, backend, mode) -> None:
    torch.manual_seed(919)
    q = torch.randn(1, 5, 2, 128, device=sm12x)
    k = torch.randn(1, 9, 1, 128, device=sm12x)
    v = torch.randn(1, 9, 1, 32, device=sm12x)
    mask = torch.zeros(1, 2, 5, 9, dtype=torch.bool, device=sm12x)
    sink = torch.full((1, 2), -torch.inf, device=sm12x)
    policy = LowBitAttentionPolicy(mode)
    status = attention_backend_status(backend, device=sm12x)
    assert status.available, status.reason

    with torch.no_grad():
        actual = dispatch_attention(q, k, v, backend=backend, attn_mask=mask)
        direct_policy = LowBitAttentionPolicy(mode)
        expected = lowbit_attention_reference(
            q, k, v, policy=direct_policy, attn_mask=mask, sink=sink,
        )
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, torch.zeros_like(actual))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert policy.mode == mode
