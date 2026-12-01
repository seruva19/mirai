"""Numerical and integration contracts for low-bit attention references."""

import math
from types import SimpleNamespace

import pytest
import torch

from mirai.core.models.attention_backends import (
    attention_backend_status,
    dispatch_attention,
    dispatch_varlen_attention,
    varlen_attention_backward_status,
)
from mirai.core.models.lowbit_dit_attention import (
    LowBitAttentionPolicy,
    LowBitKernelCapabilities,
    LowBitMode,
    expcast_fp8,
    lowbit_attention_reference,
    mxfp4_uos_quantize,
    pnq_unnormalized,
)
from mirai.core.models.magi2_preview.flex_attention import resolve_magi2_flex_attention


def test_dense_reference_keeps_gqa_masks_permutation_and_sinks_aligned() -> None:
    torch.manual_seed(21)
    q = torch.randn(2, 4, 4, 3)
    k = torch.randn(2, 5, 2, 3)
    v = torch.randn(2, 5, 2, 2)
    permutation = torch.tensor([[[4, 1, 3, 0, 2], [1, 4, 0, 2, 3]],
                                [[2, 3, 0, 4, 1], [3, 0, 4, 1, 2]]])
    mask = torch.ones(2, 4, 4, 5, dtype=torch.bool)
    mask[0, 1, 0] = False
    mask[1, 2, 2, 1] = False
    sink = torch.tensor([[0.3, -torch.inf, 0.8, -torch.inf],
                         [-0.2, -torch.inf, -0.1, -torch.inf]])
    policy = LowBitAttentionPolicy(LowBitMode.VC_FP8, value_block_size=2)
    result = lowbit_attention_reference(q, k, v, policy=policy, attn_mask=mask,
                                        sink=sink, causal=True, window=(1, 1),
                                        permutation=permutation, quantized=False)
    qh = q.transpose(1, 2)
    kh = k.transpose(1, 2).repeat_interleave(2, dim=1)
    vh = v.transpose(1, 2).repeat_interleave(2, dim=1)
    scores = qh @ kh.transpose(-1, -2) / math.sqrt(3)
    qi = torch.arange(4).view(1, 1, 4, 1)
    ki = torch.arange(5).view(1, 1, 1, 5)
    legal = mask & (ki <= qi) & (ki >= qi - 1) & (ki <= qi + 1)
    scores = scores.masked_fill(~legal, -torch.inf)
    sinks = sink.T[None, :, None, :].expand(2, -1, 4, -1)
    probabilities = torch.softmax(torch.cat((scores, sinks), dim=-1), dim=-1).nan_to_num()
    expected = probabilities[..., :5] @ vh
    torch.testing.assert_close(result, expected.transpose(1, 2), rtol=1e-6, atol=1e-6)
    assert torch.equal(result[0, 0, 1], torch.zeros(2))


def test_expcast_fp8_normal_subnormal_and_underflow_codes() -> None:
    scores = torch.tensor([-torch.inf, -15.0, -14.5, -14.0, -13.0, -1.6, 0.0]) * math.log(2)
    actual = expcast_fp8(scores)
    expected = torch.tensor([0.0, 0.0, 2.0 ** -15, 2.0 ** -14,
                             2.0 ** -13, 88.0 / 256.0, 1.0])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_uos_boundary_and_e2m1_round_to_even() -> None:
    values = torch.zeros(2, 32)
    values[0, :8] = torch.tensor([7.25, .25, .75, 1.25, 1.75, 2.5, 3.5, 5.0])
    values[1, 0] = 7.26
    result = mxfp4_uos_quantize(values)
    torch.testing.assert_close(result[0, :8], torch.tensor([6., 0., 1., 1., 2., 2., 4., 4.]))
    assert result[1, 0] == 8.0


def test_pnq_uses_quantized_numerator_and_denominator() -> None:
    logits = torch.tensor([[1.0, 0.7, 0.1]]).log()
    weights, denominator = pnq_unnormalized(logits)
    torch.testing.assert_close(weights, torch.tensor([[1., .75, .125]]))
    torch.testing.assert_close(denominator, torch.tensor([[1.875]]))
    assert (weights[0, 1] / denominator[0, 0]).item() == pytest.approx(.4)
    assert (weights[0, 1] / logits.exp().sum()).item() != pytest.approx(.4)


def test_vc_restores_block_mean_with_unquantized_mass_and_sinks() -> None:
    q = torch.ones(1, 1, 1, 1)
    k = torch.tensor([-1., 0., 1.]).view(1, 3, 1, 1)
    v = torch.full((1, 3, 1, 1), 5.)
    sink = torch.tensor([[.5]])
    policy = LowBitAttentionPolicy(LowBitMode.VC_FP8, value_block_size=2)
    actual = lowbit_attention_reference(q, k, v, policy=policy, sink=sink,
                                        permutation=torch.tensor([[[2, 0, 1]]]))
    logits = torch.tensor([-1., 0., 1., .5])
    expected = 5 * torch.softmax(logits, dim=0)[:3].sum()
    torch.testing.assert_close(actual.squeeze(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("backend", ["vc_fp8", "mx_fp4"])
def test_dispatch_references_are_opt_in_masked_and_inference_only(backend: str) -> None:
    assert attention_backend_status(backend, device=torch.device("cpu")).available
    assert not varlen_attention_backward_status(backend, device=torch.device("cpu")).available
    q = torch.tensor([1., 2.]).reshape(1, 2, 1, 1)
    mask = torch.tensor([[[[True, False], [False, False]]]])
    actual = dispatch_attention(q, q, q, backend=backend, attn_mask=mask)
    assert torch.isfinite(actual).all()
    assert actual[0, 1, 0, 0] == 0
    with pytest.raises(ValueError, match="inference-only"):
        dispatch_attention(q.requires_grad_(), q, q, backend=backend)
    with pytest.raises(ValueError, match="inference-only"):
        dispatch_attention(q.detach(), q.detach(), q.detach(), backend=backend, training=True)


@pytest.mark.parametrize("backend", ["vc_fp8", "mx_fp4"])
def test_packed_dispatch_and_magi_sink_adapter(backend: str) -> None:
    q = torch.tensor([1., 2., -1., 0.]).view(4, 1, 1)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int32)
    packed = dispatch_varlen_attention(q, q, q, cu_seqlens_q=offsets, cu_seqlens_k=offsets,
                                       max_seqlen_q=2, max_seqlen_k=2, backend=backend)
    chunks = [dispatch_attention(x[None], x[None], x[None], backend=backend)[0]
              for x in (q[:2], q[2:])]
    torch.testing.assert_close(packed, torch.cat(chunks))
    adapter = resolve_magi2_flex_attention(SimpleNamespace(attention_backend=backend))
    sink = torch.tensor([[.5]])
    result = adapter.execute(q[None], q[None], q[None], cu_seqlens_q=offsets,
                             cu_seqlens_k=offsets, softcap=0.0, sink=sink)
    policy = LowBitAttentionPolicy(LowBitMode(backend))
    expected = torch.cat([lowbit_attention_reference(x[None], x[None], x[None],
                                                      policy=policy, sink=sink)[0]
                          for x in (q[:2], q[2:])])
    torch.testing.assert_close(result, expected)


def test_reference_rejects_invalid_permutation_and_budgets() -> None:
    q = torch.ones(1, 2, 1, 2)
    with pytest.raises(ValueError, match="permutation"):
        lowbit_attention_reference(q, q, q, policy=LowBitAttentionPolicy(LowBitMode.MX_FP4),
                                   permutation=torch.tensor([[[1, 0]]]))
    with pytest.raises(ValueError, match="sink"):
        lowbit_attention_reference(q, q, q, policy=LowBitAttentionPolicy(LowBitMode.VC_FP8),
                                   sink=torch.tensor(0.0))
    with pytest.raises(ValueError, match="score budget"):
        lowbit_attention_reference(q, q, q, policy=LowBitAttentionPolicy(
            LowBitMode.VC_FP8, max_score_elements=3))


def test_native_provider_requires_the_advertised_mode_and_device(monkeypatch) -> None:
    import mirai.core.models.lowbit_dit_attention as lowbit

    class Provider:
        def availability(self, device):
            return LowBitKernelCapabilities(
                frozenset({LowBitMode.VC_FP8}), frozenset({(12, 0)})
            ), "test provider"

    monkeypatch.setattr(lowbit, "_KERNEL", Provider())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    assert attention_backend_status("vc_fp8_cuda", device=torch.device("cuda")).available
    assert not attention_backend_status("mx_fp4_cuda", device=torch.device("cuda")).available
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    assert not attention_backend_status("vc_fp8_cuda", device=torch.device("cuda")).available
