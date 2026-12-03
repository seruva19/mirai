"""CPU contracts for packed MXFP4 attention payloads and backend separation."""

import math
from types import SimpleNamespace

import pytest
import torch

from mirai.core.models.attention_backends import attention_backend_status, dispatch_attention
from mirai.core.models.lowbit_dit_attention import (
    LowBitAttentionPolicy,
    LowBitMode,
    lowbit_attention_reference,
    mxfp4_native_qk_attention,
    mxfp4_sequence_v_native_attention,
    mxfp4_uos_pack,
    mxfp4_uos_quantize,
    mxfp4_uos_quantize_sequence,
    mxfp4_uos_unpack,
    pnq_unnormalized,
)
from mirai.core.models.magi2_preview.flex_attention import Magi2LowBitAttentionBackend, resolve_magi2_flex_attention


def test_mxfp4_uos_payload_roundtrip_and_scale_boundary() -> None:
    values = torch.zeros(2, 40)
    values[0, :8] = torch.tensor([7.25, .25, .75, 1.25, 1.75, 2.5, 3.5, 5.0])
    values[0, 8] = -.75
    values[1, 0] = 7.26

    payload = mxfp4_uos_pack(values)
    assert payload.rows == 2
    assert payload.logical_columns == 40
    assert payload.columns == 64
    assert payload.codes.shape == (4, 16)
    assert payload.scales.shape == (4,)
    assert payload.codes.dtype == torch.uint8
    assert payload.scales.dtype == torch.uint8

    scales = payload.scales.reshape(2, 2)
    assert scales[0, 0].item() == 127
    assert scales[1, 0].item() == 128
    decoded = mxfp4_uos_unpack(payload)[:, :40]
    torch.testing.assert_close(decoded, mxfp4_uos_quantize(values), rtol=0, atol=0)
    torch.testing.assert_close(decoded[0, :8], torch.tensor([6., 0., 1., 1., 2., 2., 4., 4.]))
    assert decoded[0, 8].item() == -1.0
    assert decoded[1, 0].item() == 8.0


def test_mxfp4_uos_pack_rejects_empty_bad_block_and_out_of_range_inputs() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        mxfp4_uos_pack(torch.empty(1, 0))
    with pytest.raises(ValueError, match="32-element blocks"):
        mxfp4_uos_pack(torch.ones(1, 32), block_size=16)
    with pytest.raises(ValueError, match="at least one row"):
        mxfp4_uos_pack(torch.ones(0, 32))
    with pytest.raises(ValueError, match="outside the E8M0 range"):
        mxfp4_uos_pack(torch.full((1, 32), 1e-40))

    single = torch.tensor([[2.75]])
    payload = mxfp4_uos_pack(single)
    assert payload.logical_columns == 1
    assert payload.columns == 32
    torch.testing.assert_close(
        mxfp4_uos_unpack(payload)[0, :1], mxfp4_uos_quantize(single)[0], rtol=0, atol=0,
    )


def test_pnq_payload_matches_reference_when_sink_crosses_block_boundary() -> None:
    torch.manual_seed(733)
    probabilities = torch.rand(1, 1, 2, 32).clamp_min(1e-4)
    probabilities[..., -1] = 1.0
    shifted = probabilities.log()

    payload = mxfp4_uos_pack(probabilities)
    decoded = mxfp4_uos_unpack(payload).reshape(1, 1, 2, payload.columns)[..., :32]
    reference_weights, reference_denominator = pnq_unnormalized(shifted)

    torch.testing.assert_close(decoded, reference_weights, rtol=0, atol=0)
    torch.testing.assert_close(decoded.sum(-1, keepdim=True), reference_denominator, rtol=0, atol=0)


def test_sequence_axis_v_reference_is_explicit_and_distinct() -> None:
    value_heads = torch.zeros(1, 1, 33, 2)
    value_heads[0, 0, 0, 0] = 100.0
    value_heads[0, 0, 1, 0] = 1.0
    value = value_heads.transpose(1, 2)

    channel_axis = mxfp4_uos_quantize(value_heads)
    sequence_axis = mxfp4_uos_quantize_sequence(value_heads)
    manual = mxfp4_uos_quantize(value_heads.transpose(-1, -2)).transpose(-1, -2)

    torch.testing.assert_close(sequence_axis, manual, rtol=0, atol=0)
    assert sequence_axis[0, 0, 1, 0].item() != channel_axis[0, 0, 1, 0].item()

    q = torch.ones(1, 2, 1, 8)
    k = torch.ones(1, 33, 1, 8) * .01
    policy = LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V)
    direct = lowbit_attention_reference(q, k, value, policy=policy)
    dispatched = dispatch_attention(q, k, value, backend="mx_fp4_sequence_v")
    torch.testing.assert_close(dispatched, direct, rtol=0, atol=0)


def test_native_mxfp4_backend_names_are_explicit_on_cpu() -> None:
    assert attention_backend_status("mx_fp4_sequence_v", device=torch.device("cpu")).available
    for backend in ("mx_fp4_native_qk", "mx_fp4_sequence_v_native"):
        status = attention_backend_status(backend, device=torch.device("cpu"))
        assert not status.available
        assert status.reason == "native MXFP4 attention requires a CUDA device"
        q = torch.ones(1, 2, 1, 8)
        with pytest.raises(RuntimeError, match="native MXFP4 attention unavailable"):
            dispatch_attention(q, q, q, backend=backend)

    qk_adapter = resolve_magi2_flex_attention(SimpleNamespace(attention_backend="mx_fp4_native_qk"))
    pv_adapter = resolve_magi2_flex_attention(SimpleNamespace(attention_backend="mx_fp4_sequence_v_native"))
    assert isinstance(qk_adapter, Magi2LowBitAttentionBackend)
    assert isinstance(pv_adapter, Magi2LowBitAttentionBackend)
    assert qk_adapter.name == "mx_fp4_native_qk"
    assert pv_adapter.name == "mx_fp4_sequence_v_native"


@pytest.mark.parametrize(
    "function,mode",
    [
        (mxfp4_native_qk_attention, LowBitMode.MX_FP4),
        (mxfp4_sequence_v_native_attention, LowBitMode.MX_FP4_SEQUENCE_V),
    ],
)
def test_native_mxfp4_rejects_invalid_inputs_before_execution(function, mode) -> None:
    q = torch.ones(1, 2, 1, 8)
    policy = LowBitAttentionPolicy(mode)
    with pytest.raises(ValueError, match="softcap"):
        function(q, q, q, policy=policy, softcap=math.nan)
    with pytest.raises(ValueError, match="sink"):
        function(q, q, q, policy=policy, sink=torch.tensor(0.0))
    with pytest.raises(ValueError, match="inference-only"):
        function(q.requires_grad_(), q, q, policy=policy)
    with pytest.raises(ValueError, match="score budget"):
        function(q, q, q, policy=LowBitAttentionPolicy(mode, max_score_elements=1))
    with pytest.raises(ValueError, match="incompatible Q/K/V"):
        function(torch.empty(0, 2, 1, 8), q, q, policy=policy)


def test_native_mxfp4_mode_pairs_are_not_interchangeable() -> None:
    q = torch.ones(1, 2, 1, 8)
    with pytest.raises(ValueError, match="requires mx_fp4$"):
        mxfp4_native_qk_attention(q, q, q, policy=LowBitAttentionPolicy(LowBitMode.MX_FP4_SEQUENCE_V))
    with pytest.raises(ValueError, match="requires mx_fp4_sequence_v$"):
        mxfp4_sequence_v_native_attention(q, q, q, policy=LowBitAttentionPolicy(LowBitMode.MX_FP4))
