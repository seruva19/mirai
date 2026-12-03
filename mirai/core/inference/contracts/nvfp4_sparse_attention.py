"""Behavioral contracts for bounded NVFP4 video-attention references."""

import math
from types import SimpleNamespace

import pytest
import torch

from mirai.core.models.attention_backends import attention_backend_status, dispatch_attention, dispatch_varlen_attention
from mirai.core.models.lowbit_dit_attention import (
    LowBitAttentionPolicy, LowBitKernelCapabilities, LowBitMode, VSQAKernelNumerics,
    _quant_e4m3, lowbit_attention_reference,
)
from mirai.core.models.magi2_preview.flex_attention import resolve_magi2_flex_attention
from mirai.core.models.nvfp4_sparse_attention import (
    EFQParameters, OnlineAttentionState, VSQALayout, VSQARequest, _nvfp4, _zen_inputs,
    efq_unnormalized, online_attention_update, vsqa_mask_and_coarse,
)


def _state(rows: int, width: int) -> OnlineAttentionState:
    return OnlineAttentionState(torch.full((1, 1, rows, 1), -torch.inf),
                                torch.zeros(1, 1, rows, 1), torch.zeros(1, 1, rows, width))


def _run_blocks(scores, values, chunks, *, probability):
    state = _state(scores.shape[-2], values.shape[-1])
    for start, stop in chunks:
        state = online_attention_update(state, scores[..., start:stop], values[..., start:stop, :],
                                        probability=probability)
    return state


def test_online_exact_partitions_and_empty_masked_blocks():
    scores = torch.tensor([[-torch.inf, 0., 2., -1.], [-torch.inf] * 4]).reshape(1, 1, 2, 4)
    values = torch.tensor([[[[2., 1.], [1., 3.], [4., 2.], [-1., 5.]]]])
    pieces = _run_blocks(scores, values, [(0, 0), (0, 1), (1, 2), (2, 4)], probability="exact")
    reverse = _run_blocks(scores, values, [(2, 4), (0, 2)], probability="exact")
    expected = torch.softmax(scores[0, 0, 0], dim=-1) @ values[0, 0]
    for state in (pieces, reverse):
        torch.testing.assert_close(state.numerator[0, 0, 0] / state.denominator[0, 0, 0], expected)
        assert state.denominator[0, 0, 1, 0] == 0
        assert torch.equal(state.numerator[0, 0, 1], torch.zeros(2))
        assert torch.isneginf(state.row_max[0, 0, 1, 0])


def test_efq_affine_operand_online_rescaling_and_row_shift_invariance():
    shifted = torch.tensor([[[[0., -.7, -2.3, -torch.inf]]]])
    params = EFQParameters(tau=-3.06, h=2.3, microscale=4)
    scale_exp = math.floor(math.log(2 / 9) / math.log(2))
    levels = (0., .5, 1., 1.5, 2., 3., 4., 6.)
    expected = []
    for x in (0., -.7, -2.3):
        z = x - scale_exp * math.log(2) - math.log(6)
        code = min(7, max(0, math.floor((z - params.tau) * params.h) + 1))
        expected.append((2 ** scale_exp) * levels[code])
    weights = efq_unnormalized(shifted, params)
    torch.testing.assert_close(weights, torch.tensor([[[[expected[0], expected[1], expected[2], 0.]]]]))
    v = torch.tensor([[[[1.], [3.], [7.], [11.]]]])
    s = _state(1, 1)
    s = online_attention_update(s, shifted, v, probability="efq", efq=params)
    torch.testing.assert_close(s.denominator, weights.sum(-1, keepdim=True))
    torch.testing.assert_close(s.numerator, weights @ v)

    scores = torch.tensor([[[[-torch.inf, -.5, .2, 2.]]]])
    chunks = [(0, 1), (1, 3), (3, 4)]
    a = _run_blocks(scores, v, chunks, probability="efq")
    b = _run_blocks(scores + 12., v, chunks, probability="efq")
    torch.testing.assert_close(a.denominator, b.denominator)
    torch.testing.assert_close(a.numerator, b.numerator)
    assert b.row_max.item() == pytest.approx(a.row_max.item() + 12.)
    assert torch.equal(efq_unnormalized(torch.full((1, 1, 2, 4), -torch.inf)),
                       torch.zeros(1, 1, 2, 4))


def test_efq_denominator_differs_from_unrounded_softmax():
    scores = torch.tensor([[[[0., -.7, -2.3, -torch.inf]]]])
    values = torch.ones(1, 1, 4, 1)
    params = EFQParameters(tau=-3.06, h=2.3, microscale=4)
    state = online_attention_update(_state(1, 1), scores, values, probability="efq", efq=params)
    torch.testing.assert_close(state.denominator, torch.full((1, 1, 1, 1), 1.6875))
    torch.testing.assert_close(state.numerator, state.denominator)
    efq_result = state.numerator / state.denominator
    unrounded_result = state.numerator / torch.exp(scores).sum(-1, keepdim=True)
    torch.testing.assert_close(efq_result, torch.ones_like(efq_result))
    # Hold the numerator fixed to isolate the denominator used by sparse SageAttention3:
    # https://github.com/hao-ai-lab/FastVideo/blob/da7e57344e8f2edc9f112c7c74ea7c89a3f674ec/fastvideo-kernel/attn_qat_infer/blackwell/softmax_fused.h#L95-L98
    assert (unrounded_result - efq_result).item() > .05


def test_zen_bidirectional_correction_recovers_exactly_representable_residuals():
    q = torch.tensor([[[[1.], [3.]]]])
    k = torch.tensor([[[[2.], [4.]]]])
    qhat, khat, correction = _zen_inputs(q, k)
    torch.testing.assert_close(qhat @ khat.transpose(-1, -2) + correction,
                               q @ k.transpose(-1, -2), rtol=1e-6, atol=1e-6)


def test_dense_limit_preserves_gqa_additive_masks_sinks_and_output_cast():
    q = torch.tensor([1., 2., -1., 0.], dtype=torch.bfloat16).reshape(1, 2, 2, 1)
    k = torch.tensor([1., -1., 3.], dtype=torch.bfloat16).reshape(1, 3, 1, 1)
    v = torch.tensor([2., 4., -1.], dtype=torch.bfloat16).reshape(1, 3, 1, 1)
    mask = torch.tensor([[[[0., -torch.inf, 0.], [-torch.inf, -torch.inf, -torch.inf]],
                          [[0., -1., -torch.inf], [0., 0., 0.]]]])
    sink = torch.tensor([[.3, -torch.inf]])
    policy = LowBitAttentionPolicy(LowBitMode.QK4V8_MPFA, value_block_size=1)
    actual = lowbit_attention_reference(q, k, v, policy=policy, attn_mask=mask, sink=sink,
                                        softcap=.8, quantized=False)
    raw = q.float().transpose(1, 2) @ k.float().transpose(1, 2).repeat_interleave(2, 1).transpose(-1, -2)
    scores = .8 * torch.tanh(raw / .8) + mask
    scores = torch.cat((scores, sink.T.view(1, 2, 1, 1).expand(1, 2, 2, 1)), -1)
    weights = torch.softmax(scores, -1).nan_to_num()
    expected = (weights[..., :3] @ v.float().transpose(1, 2).repeat_interleave(2, 1)).transpose(1, 2)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected.to(actual.dtype))


def test_mpfa_quantizes_both_qk_and_pv_and_keeps_sink_row_constant():
    q = torch.tensor([[[[1., 2.]], [[3., -1.]]]])
    k = torch.tensor([[[[2., .1]], [[-1., 3.]], [[.2, 2.]]]])
    v = torch.tensor([[[[2., 1.]], [[-3., 2.]], [[4., 3.]]]])
    sink = torch.tensor([[.5]])
    policy = LowBitAttentionPolicy(LowBitMode.QK4V8_MPFA, value_block_size=8)
    got = lowbit_attention_reference(q, k, v, policy=policy, sink=sink, softcap=.7)
    qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))
    qm, km = qh.mean(-2, keepdim=True), kh.mean(-2, keepdim=True)
    qc, kc = qh - qm, kh - km
    raw = (_nvfp4(qc) @ _nvfp4(kc).transpose(-1, -2)
           + qm @ kc.transpose(-1, -2) + qh @ km.transpose(-1, -2)) / math.sqrt(2)
    raw = .7 * torch.tanh(raw / .7)
    scores = torch.cat((raw, sink.T.view(1, 1, 1, 1).expand(1, 1, 2, 1)), -1)
    exact = torch.exp(scores - scores.amax(-1, keepdim=True))
    p8 = _quant_e4m3(exact, exact.new_tensor(1 / 448))
    v8 = _quant_e4m3(vh, vh.abs().amax(dim=(-2, -1), keepdim=True) / 448)
    expected = ((p8[..., :3] @ v8) / exact.sum(-1, keepdim=True)).transpose(1, 2)
    torch.testing.assert_close(got, expected)


def test_mpfa_gqa_shares_kv_heads_in_quantized_path():
    q1 = torch.tensor([[[[1., 2.]], [[3., -1.]]]])
    q = q1.repeat(1, 1, 2, 1)
    k = torch.tensor([[[[2., .1]], [[-1., 3.]], [[.2, 2.]]]])
    v = torch.tensor([[[[2., 1.]], [[-3., 2.]], [[4., 3.]]]])
    sink = torch.tensor([[.5, .5]])
    policy = LowBitAttentionPolicy(LowBitMode.QK4V8_MPFA)
    output = lowbit_attention_reference(q, k, v, policy=policy, sink=sink)
    single = lowbit_attention_reference(q1, k, v, policy=policy, sink=sink[:, :1])
    torch.testing.assert_close(output, single.repeat(1, 1, 2, 1))


def test_vsqa_owns_cube_mask_coarse_gate_and_full_budget_limit():
    q = torch.tensor([1., 1., -1., -1.]).view(1, 4, 1, 1)
    k = q.clone()
    v = torch.tensor([2., 4., 8., 10.]).view(1, 4, 1, 1)
    layout = VSQALayout((1, 1, 4), (1, 1, 2), "model-revision:grid", 2)
    request = VSQARequest(layout, .5, torch.full_like(v, .25), "model-revision:grid")
    mask, coarse = vsqa_mask_and_coarse(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), request)
    expected_mask = torch.tensor([[[[1, 1, 0, 0], [1, 1, 0, 0],
                                    [0, 0, 1, 1], [0, 0, 1, 1]]]], dtype=torch.bool)
    assert torch.equal(mask, expected_mask)
    pooled_scores = torch.tensor([[1., -1.], [-1., 1.]])
    expected_coarse = (torch.softmax(pooled_scores, -1) @ torch.tensor([[3.], [9.]])).repeat_interleave(2, 0) * .25
    torch.testing.assert_close(coarse[0, 0], expected_coarse)
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, vsqa=request)
    actual = lowbit_attention_reference(q, k, v, policy=policy, quantized=False)
    torch.testing.assert_close(actual.flatten(), torch.tensor([3., 3., 9., 9.]) + expected_coarse.flatten())
    full = VSQARequest(layout, 0., request.gate, request.gate_lineage)
    full_policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, vsqa=full)
    result = lowbit_attention_reference(q, k, v, policy=full_policy, quantized=False)
    expected = torch.softmax(q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2), -1) @ v.transpose(1, 2)
    torch.testing.assert_close(result, expected.transpose(1, 2))


def test_vsqa_ties_select_lower_logical_cube():
    q = torch.ones(1, 1, 4, 1)
    layout = VSQALayout((1, 1, 4), (1, 1, 2), "a", 2)
    request = VSQARequest(layout, .5, torch.zeros(1, 4, 1, 1), "a")
    mask, _ = vsqa_mask_and_coarse(q, q, q, request)
    assert torch.equal(mask[0, 0], torch.tensor([[True, True, False, False]]).expand(4, -1))


def test_vsqa_requires_model_layout_gate_lineage_and_compatible_semantics():
    q = torch.ones(1, 4, 1, 1)
    layout = VSQALayout((1, 1, 4), (1, 1, 2), "a", 2)
    with pytest.raises(ValueError, match="cube count"):
        VSQALayout((1, 1, 4), (1, 1, 2), "a", 3)
    with pytest.raises(ValueError, match="lineage"):
        VSQARequest(layout, .5, q, "b")
    with pytest.raises(ValueError, match="explicit layout"):
        dispatch_attention(q, q, q, backend="nvfp4_vsqa")
    req = VSQARequest(layout, .5, q, "a")
    with pytest.raises(ValueError, match="coarse attention"):
        dispatch_attention(q, q, q, backend="nvfp4_vsqa", vsqa=req, attn_mask=torch.ones(4, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="token sequence"):
        dispatch_attention(q[:, :2], q[:, :2], q[:, :2], backend="nvfp4_vsqa", vsqa=req)
    with pytest.raises(ValueError, match="gate"):
        dispatch_attention(q, q, q, backend="nvfp4_vsqa", vsqa=VSQARequest(layout, .5, q[:, :2], "a"))
    with pytest.raises(ValueError, match="inference-only"):
        dispatch_attention(q, q, q, backend="nvfp4_vsqa", vsqa=req, training=True)


def test_mpfa_dispatch_packed_magi_sink_and_actual_device_gate(monkeypatch):
    import mirai.core.models.lowbit_dit_attention as lowbit

    q = torch.tensor([1., 2., -1., 0.]).view(4, 1, 1)
    offsets = torch.tensor([0, 2, 4], dtype=torch.int32)
    kwargs = dict(cu_seqlens_q=offsets, cu_seqlens_k=offsets, max_seqlen_q=2, max_seqlen_k=2)
    packed = dispatch_varlen_attention(q, q, q, backend="qk4v8_mpfa", **kwargs)
    expected = torch.cat([dispatch_attention(part[None], part[None], part[None], backend="qk4v8_mpfa")[0]
                          for part in (q[:2], q[2:])])
    torch.testing.assert_close(packed, expected)
    adapter = resolve_magi2_flex_attention(SimpleNamespace(attention_backend="qk4v8_mpfa"))
    sink = torch.tensor([[.5]])
    got = adapter.execute(q[None], q[None], q[None], softcap=0., sink=sink,
                          cu_seqlens_q=offsets, cu_seqlens_k=offsets)
    policy = LowBitAttentionPolicy(LowBitMode.QK4V8_MPFA)
    expected = torch.cat([lowbit_attention_reference(part[None], part[None], part[None],
                                                       policy=policy, sink=sink)[0]
                          for part in (q[:2], q[2:])])
    torch.testing.assert_close(got, expected)

    class Provider:
        def availability(self, device):
            return LowBitKernelCapabilities(frozenset({LowBitMode.QK4V8_MPFA}), frozenset({(10, 0)})), "SM100"

    monkeypatch.setattr(lowbit, "_KERNEL", Provider())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    assert not attention_backend_status("qk4v8_mpfa_cuda", device=torch.device("cuda")).available
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    assert attention_backend_status("qk4v8_mpfa_cuda", device=torch.device("cuda")).available


def test_vsqa_kernel_requires_typed_numerical_contract(monkeypatch):
    import mirai.core.models.lowbit_dit_attention as lowbit

    class Provider:
        def __init__(self, numerics):
            self.numerics = numerics

        def availability(self, device):
            return LowBitKernelCapabilities(
                frozenset({LowBitMode.NVFP4_VSQA}), frozenset({(12, 0)}),
                vsqa=True, vsqa_numerics=self.numerics,
            ), "test provider"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    for numerics in (None, "zen_nvfp4_efq", "sageattention3_fp4"):
        monkeypatch.setattr(lowbit, "_KERNEL", Provider(numerics))
        status = attention_backend_status("nvfp4_vsqa_cuda", device=torch.device("cuda"))
        assert not status.available
        assert "ZEN_NVFP4_EFQ" in status.reason

    monkeypatch.setattr(lowbit, "_KERNEL", Provider(VSQAKernelNumerics.ZEN_NVFP4_EFQ))
    assert attention_backend_status("nvfp4_vsqa_cuda", device=torch.device("cuda")).available


def test_vsqa_kernel_rejects_incompatible_numerics_before_execution(monkeypatch):
    import mirai.core.models.lowbit_dit_attention as lowbit

    class Provider:
        def availability(self, device):
            return LowBitKernelCapabilities(
                frozenset({LowBitMode.NVFP4_VSQA}), frozenset({(12, 0)}),
                vsqa=True, vsqa_numerics="sageattention3_fp4",
            ), "test provider"

        def execute(self, *args, **kwargs):
            raise AssertionError("incompatible provider was invoked")

    monkeypatch.setattr(lowbit, "_KERNEL", Provider())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    check = lowbit._lowbit_kernel_capabilities
    monkeypatch.setattr(lowbit, "_lowbit_kernel_capabilities",
                        lambda mode, device: check(mode, torch.device("cuda")))
    q = torch.ones(1, 1, 1, 1)
    layout = VSQALayout((1, 1, 1), (1, 1, 1), "a", 1)
    request = VSQARequest(layout, .5, q, "a")
    with pytest.raises(RuntimeError, match="ZEN_NVFP4_EFQ"):
        lowbit.execute_lowbit_kernel(q, q, q, policy=LowBitAttentionPolicy(
            LowBitMode.NVFP4_VSQA, vsqa=request))
