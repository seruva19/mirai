"""Behavioral contracts for bounded NVFP4 video-attention references."""

import math
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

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


def _dense_sparse_vsqa_oracle(query, key, value, request, *, tile, quantized):
    """The dense token-mask and full-score formulation of sparse VSQA."""
    q = query.float().transpose(1, 2)
    repeats = query.shape[2] // key.shape[2]
    k = key.float().transpose(1, 2).repeat_interleave(repeats, 1)
    v = value.float().transpose(1, 2).repeat_interleave(repeats, 1)
    mask, coarse = vsqa_mask_and_coarse(q, k, v, request)
    if quantized:
        qscore, kscore, bias = _zen_inputs(q, k)
        v = _nvfp4(v)
    else:
        qscore, kscore, bias = q, k, None
    scores = qscore @ kscore.transpose(-1, -2) / math.sqrt(query.shape[-1])
    if bias is not None:
        scores = scores + bias
    scores = scores.masked_fill(~mask, -torch.inf)
    shape = (*scores.shape[:-1], 1)
    state = OnlineAttentionState(scores.new_full(shape, -torch.inf), scores.new_zeros(shape),
                                 scores.new_zeros((*shape[:-1], value.shape[-1])))
    for start in range(0, scores.shape[-1], tile):
        stop = min(start + tile, scores.shape[-1])
        state = online_attention_update(state, scores[..., start:stop], v[..., start:stop, :],
                                        probability="efq" if quantized else "exact")
    denominator = torch.where(state.denominator > 0, state.denominator,
                              torch.ones_like(state.denominator))
    return (state.numerator / denominator + coarse).transpose(1, 2).to(query.dtype)


def _sparse_vsqa_inputs(device, grid, cube, *, heads=2, kvheads=1, dtype=torch.float32):
    torch.manual_seed(121)
    tokens = math.prod(grid)
    q = torch.randn(1, tokens, heads, 3, device=device, dtype=dtype)
    k = torch.randn(1, tokens, kvheads, 3, device=device, dtype=dtype)
    v = torch.randn(1, tokens, kvheads, 4, device=device, dtype=dtype)
    gate = torch.randn(1, tokens, heads, 4, device=device, dtype=dtype)
    count = math.prod((g + c - 1) // c for g, c in zip(grid, cube))
    request = VSQARequest(VSQALayout(grid, cube, "parity", count), .5, gate, "parity")
    return q, k, v, request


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


def test_compiled_efq_block_update_fake_compiler_parity_and_no_fallback(monkeypatch):
    from mirai.core.models import nvfp4_sparse_attention as owner

    owner._compiled_efq_block_update.cache_clear()
    compile_options = []
    graph_calls = []
    graph_functions = []

    def fake_compile(graph, *, backend, fullgraph, dynamic):
        compile_options.append((backend, fullgraph, dynamic))
        graph_functions.append(graph)

        def execute(row_max, denominator, numerator, scores, values):
            graph_calls.append(scores.shape[-1])
            with monkeypatch.context() as context:
                context.setattr(torch.compiler, "is_compiling", lambda: True)
                return graph(row_max, denominator, numerator, scores, values)

        return execute

    monkeypatch.setattr(torch, "compile", fake_compile)
    params = EFQParameters(tau=-3.06, h=2.3, microscale=4)
    scores = torch.tensor([[[[.4, -.5, -torch.inf, -torch.inf, -torch.inf, -torch.inf, 1.5]]]])
    values = torch.tensor([[[[1., -2.], [3., 4.], [5., 6.], [7., 8.],
                             [9., 10.], [11., 12.], [13., 14.]]]])
    chunks = ((0, 3), (3, 6), (6, 7))
    reference = _state(1, values.shape[-1])
    compiled = _state(1, values.shape[-1])

    for start, stop in chunks:
        block_scores = scores[..., start:stop]
        block_values = values[..., start:stop, :]
        new_max = torch.maximum(reference.row_max, block_scores.amax(dim=-1, keepdim=True))
        safe_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
        factor = torch.exp(reference.row_max - safe_max)
        operand = efq_unnormalized(block_scores - safe_max, params)
        expected = OnlineAttentionState(
            new_max,
            factor * reference.denominator + operand.sum(-1, keepdim=True),
            factor * reference.numerator + torch.matmul(operand, block_values),
        )
        reference = online_attention_update(
            reference, block_scores, block_values, probability="efq", efq=params,
        )
        compiled = owner._compiled_efq_online_attention_update(
            compiled, block_scores, block_values, efq=params,
        )
        for observed, eager, oracle in zip(
            (compiled.row_max, compiled.denominator, compiled.numerator),
            (reference.row_max, reference.denominator, reference.numerator),
            (expected.row_max, expected.denominator, expected.numerator),
        ):
            assert torch.equal(observed, eager)
            assert torch.equal(observed, oracle)

    empty = owner._compiled_efq_online_attention_update(
        compiled, scores[..., :0], values[..., :0, :], efq=params,
    )
    assert empty is compiled
    assert compile_options == [("inductor", True, True)]
    assert graph_calls == [3, 3, 1]
    with pytest.raises(RuntimeError, match="cannot fall back to eager"):
        graph_functions[0](compiled.row_max, compiled.denominator, compiled.numerator,
                           scores[..., :3], values[..., :3, :])
    owner._compiled_efq_block_update.cache_clear()


def test_compiled_efq_status_is_deferred_and_strict_sm120(monkeypatch):
    from torch import _dynamo
    from mirai.core.models import nvfp4_sparse_attention as owner
    from mirai.core.moe.runtime import gemm

    probe_calls = []
    compile_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (10, 0))
    monkeypatch.setattr(
        gemm, "probe_backend",
        lambda name, device: probe_calls.append((name, device))
        or SimpleNamespace(available=True, reason="mock backend"),
    )
    monkeypatch.setattr(torch, "compile", lambda *a, **k: compile_calls.append((a, k)))
    monkeypatch.setattr(torch, "float8_e4m3fn", object, raising=False)

    available, reason = owner.native_vsqa_compiled_efq_status(torch.device("cuda"))
    assert not available
    assert reason == "native VSQA QK requires SM120 (compute capability 12.0)"
    assert probe_calls == []

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (12, 0))
    monkeypatch.setattr(owner.importlib.util, "find_spec", lambda name: None if name == "triton" else object())
    available, reason = owner.native_vsqa_compiled_efq_status(torch.device("cuda"))
    assert not available
    assert reason == "compiled EFQ requires torch.compile with CUDA Triton support"

    monkeypatch.setattr(owner.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(_dynamo.config, "suppress_errors", True)
    available, reason = owner.native_vsqa_compiled_efq_status(torch.device("cuda"))
    assert not available
    assert reason == "compiled EFQ requires torch._dynamo.config.suppress_errors=False"

    monkeypatch.setattr(_dynamo.config, "suppress_errors", False)
    available, reason = owner.native_vsqa_compiled_efq_status(torch.device("cuda"))
    assert available
    assert reason == "PyTorch SM120 block-scaled NVFP4 QK with compiled EFQ recurrence"
    assert [name for name, _device in probe_calls] == ["scaled_mm_fp4"] * 3
    assert compile_calls == []


def test_compiled_efq_backend_is_explicit_and_rejects_packed_dispatch():
    from mirai.core.models.attention_backends import VSQA_BACKENDS

    assert "nvfp4_vsqa_compiled_efq" in VSQA_BACKENDS
    status = attention_backend_status("nvfp4_vsqa_compiled_efq", device=torch.device("cpu"))
    assert not status.available
    assert status.reason == "CUDA device required"

    packed = torch.ones(4, 1, 2)
    offsets = torch.tensor([0, 4], dtype=torch.int32)
    with pytest.raises(ValueError, match="fixed-length video layout and learned gate"):
        dispatch_varlen_attention(
            packed, packed, packed, cu_seqlens_q=offsets, cu_seqlens_k=offsets,
            max_seqlen_q=4, max_seqlen_k=4, backend="nvfp4_vsqa_compiled_efq",
        )


def test_triton_efq_backend_is_explicit_and_rejects_packed_dispatch():
    from mirai.core.models import nvfp4_sparse_attention as owner
    from mirai.core.models.attention_backends import VSQA_BACKENDS

    backend = "nvfp4_vsqa_triton_efq"
    assert backend in VSQA_BACKENDS
    assert owner.native_vsqa_triton_efq_status(torch.device("cpu")) == (False, "CUDA device required")
    status = attention_backend_status(backend, device=torch.device("cpu"))
    assert not status.available
    assert status.reason == "CUDA device required"

    query = torch.ones(1, 4, 1, 4)
    request = VSQARequest(
        VSQALayout((1, 1, 4), (1, 1, 2), "triton-cpu", 2),
        .5, torch.zeros_like(query), "triton-cpu",
    )
    with pytest.raises(RuntimeError, match="Triton EFQ unavailable: CUDA device required"):
        dispatch_attention(query, query, query, backend=backend, vsqa=request)

    packed = torch.ones(4, 1, 2)
    offsets = torch.tensor([0, 4], dtype=torch.int32)
    with pytest.raises(ValueError, match="fixed-length video layout and learned gate"):
        dispatch_varlen_attention(
            packed, packed, packed, cu_seqlens_q=offsets, cu_seqlens_k=offsets,
            max_seqlen_q=4, max_seqlen_k=4, backend=backend,
        )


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


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("tile", [7, 33])
def test_sparse_vsqa_matches_dense_oracle_with_ragged_cubes_and_gqa(quantized, tile):
    q, k, v, request = _sparse_vsqa_inputs("cpu", (2, 3, 5), (1, 2, 2), dtype=torch.bfloat16)
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=tile, vsqa=request)
    actual = lowbit_attention_reference(q, k, v, policy=policy, quantized=quantized)
    expected = _dense_sparse_vsqa_oracle(q, k, v, request, tile=tile, quantized=quantized)
    assert actual.dtype == q.dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("grid,cube,tile", [((2, 3, 5), (1, 2, 2), 7), ((1, 1, 132), (1, 1, 40), 33)])
def test_joint_vsqa_keeps_global_keys_and_dense_global_queries(quantized, grid, cube, tile):
    q, k, v, video_request = _sparse_vsqa_inputs("cpu", grid, cube, heads=2, kvheads=1)
    globals_count = 5
    generator = torch.Generator().manual_seed(272)
    q = torch.cat((q, torch.randn(1, globals_count, 2, 3, generator=generator)), dim=1)
    k = torch.cat((k, torch.randn(1, globals_count, 1, 3, generator=generator)), dim=1)
    v = torch.cat((v, torch.randn(1, globals_count, 1, 4, generator=generator)), dim=1)
    request = VSQARequest(video_request.layout, video_request.sparsity,
                          video_request.gate, video_request.gate_lineage, globals_count)
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=tile, vsqa=request)
    actual = lowbit_attention_reference(q, k, v, policy=policy, quantized=quantized)
    expected = _dense_sparse_vsqa_oracle(q, k, v, request, tile=tile, quantized=quantized)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    mask, coarse = vsqa_mask_and_coarse(q.transpose(1, 2), k.transpose(1, 2).repeat_interleave(2, 1),
                                        v.transpose(1, 2).repeat_interleave(2, 1), request)
    assert mask[..., -globals_count:, :].all() and mask[..., :, -globals_count:].all()
    assert torch.count_nonzero(coarse[..., -globals_count:, :]) == 0


def test_joint_vsqa_provider_must_advertise_global_token_contract(monkeypatch):
    from dataclasses import replace
    from mirai.core.models import lowbit_dit_attention as owner

    q = torch.randn(1, 6, 1, 3)
    layout = VSQALayout((1, 1, 4), (1, 1, 2), "global", 2)
    request = VSQARequest(layout, .5, torch.zeros(1, 4, 1, 3), "global", 2)
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, vsqa=request)
    caps = LowBitKernelCapabilities(frozenset({LowBitMode.NVFP4_VSQA}), frozenset({(12, 0)}),
                                    vsqa=True, vsqa_numerics=VSQAKernelNumerics.ZEN_NVFP4_EFQ)
    calls = []

    class Provider:
        def execute(self, query, key, value, **kwargs):
            calls.append(kwargs["policy"].vsqa)
            return torch.zeros_like(query)

    provider = Provider()
    monkeypatch.setattr(owner, "_lowbit_kernel_capabilities", lambda *_: (provider, caps, "mock"))
    with pytest.raises(ValueError, match="VSQA global tokens"):
        owner.execute_lowbit_kernel(q, q, q, policy=policy)
    assert not calls
    caps = replace(caps, vsqa_global_tokens=True)
    owner.execute_lowbit_kernel(q, q, q, policy=policy)
    assert calls == [request]


def test_sparse_vsqa_preserves_zen_query_groups_and_key_tile_boundaries():
    q, k, v, request = _sparse_vsqa_inputs("cpu", (1, 1, 132), (1, 1, 40), heads=1)
    tile = 33
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=tile, vsqa=request)
    actual = lowbit_attention_reference(q, k, v, policy=policy)
    expected = _dense_sparse_vsqa_oracle(q, k, v, request, tile=tile, quantized=True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("quantized", [False, True])
def test_sparse_vsqa_stable_ties_and_per_token_gates(quantized):
    q = torch.zeros(1, 6, 1, 1)
    k = torch.arange(6.).view_as(q)
    v = torch.arange(6.).view_as(q)
    gate = torch.tensor([0., .2, -.3, 1., 0., .5]).view_as(q)
    request = VSQARequest(VSQALayout((1, 1, 6), (1, 1, 2), "ties", 3),
                          .67, gate, "ties")
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=4, vsqa=request)
    actual = lowbit_attention_reference(q, k, v, policy=policy, quantized=quantized)
    expected = _dense_sparse_vsqa_oracle(q, k, v, request, tile=4, quantized=quantized)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    if not quantized:
        torch.testing.assert_close(actual.flatten(), .5 + 2.5 * gate.flatten())


def test_sparse_vsqa_budget_bounds_chunks_before_allocating_scores(monkeypatch):
    from mirai.core.models import nvfp4_sparse_attention as owner

    q, k, v, request = _sparse_vsqa_inputs("cpu", (1, 1, 48), (1, 1, 12), heads=1)
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=8,
                                   max_score_elements=2000, vsqa=request)
    assert q.shape[1] ** 2 > policy.max_score_elements
    expected = _dense_sparse_vsqa_oracle(q, k, v, request, tile=8, quantized=False)
    real_update = owner.online_attention_update
    seen = []

    def update(state, scores, values, **kwargs):
        seen.append(scores.shape[-2:])
        return real_update(state, scores, values, **kwargs)

    monkeypatch.setattr(owner, "online_attention_update", update)
    monkeypatch.setattr(owner, "vsqa_mask_and_coarse", lambda *a, **k: pytest.fail("expanded token mask"))
    monkeypatch.setattr(owner, "_zen_inputs", lambda *a, **k: pytest.fail("expanded Zen scores"))
    actual = lowbit_attention_reference(q, k, v, policy=policy, quantized=False)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert seen and all(rows == 1 and keys == 8 for rows, keys in seen)

    monkeypatch.setattr(owner, "_cube_ids", lambda *a, **k: pytest.fail("allocated before budget check"))
    with pytest.raises(ValueError, match="score budget"):
        lowbit_attention_reference(q, k, v, policy=LowBitAttentionPolicy(
            LowBitMode.NVFP4_VSQA, value_block_size=8, max_score_elements=500, vsqa=request))


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_VSQA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an explicitly leased CUDA device")
@pytest.mark.parametrize("quantized", [False, True])
def test_sparse_vsqa_cuda_matches_dense_reference(quantized):
    q, k, v, request = _sparse_vsqa_inputs("cuda", (2, 3, 5), (1, 2, 2))
    tile = 33
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=tile, vsqa=request)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        actual = lowbit_attention_reference(q, k, v, policy=policy, quantized=quantized)
        expected = _dense_sparse_vsqa_oracle(q, k, v, request, tile=tile, quantized=quantized)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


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


def test_native_vsqa_qk_preserves_quantization_scopes_and_sparse_math(monkeypatch):
    from mirai.core.models import nvfp4_sparse_attention as owner
    from mirai.core.models.compressed_weights.quantization import native_fp4
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        MicroscalingMeta, dequantize_microscaling,
    )

    def fake_payload(codes, scales, rows, columns, *, block_size, scale_dtype,
                     padded_rows, padded_columns):
        assert block_size == 16 and padded_rows % 32 == 0 and padded_columns % 128 == 0
        meta = MicroscalingMeta("nvfp4", 16, (rows, columns), 0)
        decoded = dequantize_microscaling(codes, scales, torch.ones(()), meta,
                                         dtype=torch.float32, device=codes.device)
        return F.pad(decoded, (0, padded_columns - columns, 0, padded_rows - rows)), None

    calls = []

    def fake_mm(a, b, sa, sb, *, out_dtype, use_fast_accum):
        assert out_dtype == torch.float32 and not use_fast_accum
        calls.append((a.shape, b.shape))
        return a @ b

    scopes = []
    quantize_rows = owner._nvfp4_rows

    def capture_scope(value):
        scopes.append(value.clone())
        return quantize_rows(value)

    monkeypatch.setattr(owner, "native_vsqa_qk_status", lambda device: (True, "mock"))
    monkeypatch.setattr(owner, "_nvfp4_rows", capture_scope)
    monkeypatch.setattr(native_fp4, "_native_payload", fake_payload)
    monkeypatch.setattr(torch, "_scaled_mm", fake_mm, raising=False)
    if not hasattr(torch, "float8_e4m3fn"):
        monkeypatch.setattr(torch, "float8_e4m3fn", torch.float32, raising=False)

    torch.manual_seed(614)
    q = torch.randn(2, 132, 2, 17)
    k = torch.randn(2, 132, 1, 17)
    v = torch.randn(2, 132, 1, 4)
    gate = torch.randn(2, 132, 2, 4)
    layout = VSQALayout((1, 1, 132), (1, 1, 40), "scope", 4)
    request = VSQARequest(layout, .5, gate, "scope")
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=33, vsqa=request)
    expected = lowbit_attention_reference(q, k, v, policy=policy)
    actual = owner.native_vsqa_qk_attention(q, k, v, policy=policy)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    assert calls

    q_heads = q.transpose(1, 2)
    k_heads = k.transpose(1, 2).repeat_interleave(2, 1)
    torch.testing.assert_close(scopes[0], k_heads - k_heads.mean(-2, keepdim=True), rtol=0, atol=0)
    assert len(scopes) == 3
    for scope, start in zip(scopes[1:], (0, 128)):
        block = q_heads[..., start:start + 128, :]
        torch.testing.assert_close(scope, block - block.mean(-2, keepdim=True), rtol=0, atol=0)

    zeros = torch.zeros(1, 4, 1, 4)
    tiny_layout = VSQALayout((1, 1, 4), (1, 1, 2), "zero", 2)
    tiny_request = VSQARequest(tiny_layout, .5, zeros, "zero")
    tiny_policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, vsqa=tiny_request)
    torch.testing.assert_close(owner.native_vsqa_qk_attention(zeros, zeros, zeros, policy=tiny_policy),
                               lowbit_attention_reference(zeros, zeros, zeros, policy=tiny_policy), rtol=0, atol=0)


def test_native_vsqa_qk_rejects_unsupported_dispatch_and_gradients(monkeypatch):
    from mirai.core.models import nvfp4_sparse_attention as owner
    from mirai.core.models.magi2_preview.flex_attention import Magi2FlexAttentionUnsupported

    q = torch.ones(1, 4, 1, 4)
    layout = VSQALayout((1, 1, 4), (1, 1, 2), "a", 2)
    request = VSQARequest(layout, .5, torch.zeros_like(q), "a")
    backend = "nvfp4_vsqa_native_qk"
    assert not attention_backend_status(backend, device=torch.device("cpu")).available
    with pytest.raises(RuntimeError, match="CUDA device required"):
        dispatch_attention(q, q, q, backend=backend, vsqa=request)
    with pytest.raises(ValueError, match="explicit layout"):
        dispatch_attention(q, q, q, backend=backend)
    with pytest.raises(ValueError, match="coarse attention"):
        dispatch_attention(q, q, q, backend=backend, vsqa=request, attn_mask=torch.ones(4, 4))
    with pytest.raises(ValueError, match="nonzero sparsity"):
        dispatch_attention(q, q, q, backend=backend,
                           vsqa=VSQARequest(layout, 0., request.gate, "a"))
    with pytest.raises(ValueError, match="inference-only"):
        dispatch_attention(q.requires_grad_(), q, q, backend=backend, vsqa=request)
    q = q.detach()
    gate = request.gate.clone().requires_grad_()
    with pytest.raises(ValueError, match="inference-only"):
        dispatch_attention(q, q, q, backend=backend, vsqa=VSQARequest(layout, .5, gate, "a"))
    with pytest.raises(ValueError, match="inference-only"):
        dispatch_attention(q, q, q, backend=backend, vsqa=request, training=True)
    offsets = torch.tensor([0, 4], dtype=torch.int32)
    with pytest.raises(ValueError, match="fixed-length"):
        dispatch_varlen_attention(q[0], q[0], q[0], backend=backend,
                                  cu_seqlens_q=offsets, cu_seqlens_k=offsets,
                                  max_seqlen_q=4, max_seqlen_k=4)
    with pytest.raises(Magi2FlexAttentionUnsupported, match="layout and gate"):
        resolve_magi2_flex_attention(SimpleNamespace(attention_backend=backend))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for capability in ((10, 0), (12, 1)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device, capability=capability: capability)
        assert not owner.native_vsqa_qk_status(torch.device("cuda"))[0]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    monkeypatch.setattr(torch, "_scaled_mm", None, raising=False)
    available, reason = owner.native_vsqa_qk_status(torch.device("cuda"))
    assert not available and "packed E2M1" in reason


def test_native_mpfa_fake_scaled_matmuls_preserve_reference_and_dispatch(monkeypatch):
    from mirai.core.models import nvfp4_sparse_attention as owner
    from mirai.core.models.compressed_weights.quantization import native_fp4
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        MicroscalingMeta, dequantize_microscaling,
    )

    def fake_payload(codes, scales, rows, columns, *, block_size, scale_dtype,
                     padded_rows, padded_columns):
        assert block_size == 16 and padded_rows % 32 == 0 and padded_columns % 128 == 0
        meta = MicroscalingMeta("nvfp4", 16, (rows, columns), 0)
        decoded = dequantize_microscaling(codes, scales, torch.ones(()), meta,
                                         dtype=torch.float32, device=codes.device)
        return F.pad(decoded, (0, padded_columns - columns, 0, padded_rows - rows)), None

    calls = []

    def fake_mm(a, b, *scales, out_dtype, use_fast_accum, **kwargs):
        assert out_dtype == torch.float32 and not use_fast_accum
        if scales:
            assert scales == (None, None)
            calls.append("qk")
        else:
            assert a.dtype == b.dtype == torch.float8_e4m3fn
            assert all(dim % 16 == 0 for dim in (*a.shape, *b.shape))
            assert a.is_contiguous() and b.t().is_contiguous()
            assert torch.equal(kwargs["scale_a"], torch.ones(1))
            assert torch.equal(kwargs["scale_b"], torch.ones(1))
            calls.append("pv")
        return a.float() @ b.float()

    scopes = []
    quantize_rows = owner._nvfp4_rows

    def capture_scope(value):
        scopes.append(value.clone())
        return quantize_rows(value)

    monkeypatch.setattr(owner, "native_mpfa_status", lambda device: (True, "mock"))
    monkeypatch.setattr(owner, "_nvfp4_rows", capture_scope)
    monkeypatch.setattr(native_fp4, "_native_payload", fake_payload)
    monkeypatch.setattr(torch, "_scaled_mm", fake_mm, raising=False)
    torch.manual_seed(919)
    q = torch.randn(1, 7, 4, 17, dtype=torch.bfloat16)
    k = torch.randn(1, 19, 2, 17, dtype=torch.bfloat16)
    v = torch.randn(1, 19, 2, 13, dtype=torch.bfloat16)
    v[:, :2] *= 32
    mask = torch.ones(1, 4, 7, 19, dtype=torch.bool)
    mask[:, 1, 3:5, 1::3] = False
    mask[:, 0, -1] = False
    sink = torch.tensor([[-torch.inf, .5, -.2, .7], [-torch.inf, -.7, .4, -.1]])
    policy = LowBitAttentionPolicy(LowBitMode.QK4V8_MPFA, value_block_size=7)
    options = dict(policy=policy, attn_mask=mask, sink=sink, softcap=.7, causal=True, window=(4, 2))
    expected = lowbit_attention_reference(q, k, v, **options)
    actual = owner.native_mpfa_attention(q, k, v, **options)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == q.dtype and torch.count_nonzero(actual[0, -1, 0]) == 0
    assert "qk" in calls and "pv" in calls
    qh = q.float().transpose(1, 2)
    kh = k.float().transpose(1, 2)
    torch.testing.assert_close(scopes[0], qh - qh.mean(-2, keepdim=True), rtol=0, atol=0)
    torch.testing.assert_close(scopes[1], kh - kh.mean(-2, keepdim=True), rtol=0, atol=0)
    assert scopes[1].shape[1] == k.shape[2]

    torch.testing.assert_close(dispatch_attention(q, k, v, backend="qk4v8_mpfa_native", attn_mask=mask),
                               dispatch_attention(q, k, v, backend="qk4v8_mpfa", attn_mask=mask),
                               rtol=2e-3, atol=2e-3)
    q_offsets, k_offsets = torch.tensor([0, 3, 7]), torch.tensor([0, 9, 19])
    kwargs = dict(cu_seqlens_q=q_offsets, cu_seqlens_k=k_offsets, max_seqlen_q=4, max_seqlen_k=10)
    packed = dispatch_varlen_attention(q[0], k[0], v[0], backend="qk4v8_mpfa_native", **kwargs)
    reference = dispatch_varlen_attention(q[0], k[0], v[0], backend="qk4v8_mpfa", **kwargs)
    torch.testing.assert_close(packed, reference, rtol=2e-3, atol=2e-3)
    adapter = resolve_magi2_flex_attention(SimpleNamespace(attention_backend="qk4v8_mpfa_native"))
    reference_adapter = resolve_magi2_flex_attention(SimpleNamespace(attention_backend="qk4v8_mpfa"))
    kwargs = dict(cu_seqlens_q=q_offsets, cu_seqlens_k=k_offsets, softcap=.7, sink=sink)
    torch.testing.assert_close(adapter.execute(q, k, v, **kwargs), reference_adapter.execute(q, k, v, **kwargs),
                               rtol=2e-3, atol=2e-3)


def test_native_mpfa_pv_staging_estimate_counts_per_block_padding():
    from mirai.core.models import nvfp4_sparse_attention as owner

    one_key_blocks = owner._native_mpfa_pv_staging_bytes(33, 5, 1)
    sixteen_key_blocks = owner._native_mpfa_pv_staging_bytes(33, 5, 16)
    assert one_key_blocks == 33 * 16 * 16
    assert sixteen_key_blocks == 3 * 16 * 16
    assert one_key_blocks > sixteen_key_blocks


@pytest.mark.parametrize("mask_kind", ["boolean", "additive"])
@pytest.mark.parametrize("staging_budget", [1024, 1023])
def test_native_mpfa_query_tiles_match_reference_without_full_score_gemm(
    monkeypatch, mask_kind, staging_budget,
):
    from mirai.core.models import lowbit_dit_attention as lowbit_owner
    from mirai.core.models import nvfp4_sparse_attention as owner
    from mirai.core.models.compressed_weights.quantization import native_fp4
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        MicroscalingMeta, dequantize_microscaling,
    )

    def fake_payload(codes, scales, rows, columns, *, block_size, scale_dtype,
                     padded_rows, padded_columns):
        assert block_size == 16 and padded_rows % 32 == 0 and padded_columns % 128 == 0
        meta = MicroscalingMeta("nvfp4", 16, (rows, columns), 0)
        decoded = dequantize_microscaling(codes, scales, torch.ones(()), meta,
                                         dtype=torch.float32, device=codes.device)
        return F.pad(decoded, (0, padded_columns - columns, 0, padded_rows - rows)), None

    qk_mm_shapes = []
    pv_mm_shapes = []

    def fake_mm(a, b, *scales, out_dtype, use_fast_accum, **kwargs):
        assert out_dtype == torch.float32 and not use_fast_accum
        if scales:
            assert scales == (None, None)
            qk_mm_shapes.append((a.shape[0], b.shape[-1]))
        else:
            pv_mm_shapes.append((a.shape, b.shape))
        return a.float() @ b.float()

    torch.manual_seed(1171)
    query_tokens, key_tokens, heads, kvheads, value_dim = 37, 23, 4, 2, 13
    q = torch.randn(1, query_tokens, heads, 17, dtype=torch.bfloat16)
    k = torch.randn(1, key_tokens, kvheads, 17, dtype=torch.bfloat16)
    v = torch.randn(1, key_tokens, kvheads, value_dim, dtype=torch.bfloat16)
    v[:, :2] *= 32
    if mask_kind == "boolean":
        mask = torch.ones(1, heads, query_tokens, key_tokens, dtype=torch.bool)
        mask[0, 1, 3:8, 1::3] = False
        mask[0, 3, 10:14, 2::4] = False
        mask[0, 0, -1] = False
    else:
        mask = torch.randn(1, heads, query_tokens, key_tokens) * .05
        mask[0, 1, 3:8, 1::3] = -torch.inf
        mask[0, 3, 10:14, 2::4] = -torch.inf
        mask[0, 0, -1] = -torch.inf
    sink = torch.tensor([[-torch.inf, .5, -.2, .7], [-torch.inf, -.7, .4, -.1]])
    options = dict(attn_mask=mask, sink=sink, softcap=.7, causal=True, window=(4, 1))
    reference_policy = LowBitAttentionPolicy(LowBitMode.QK4V8_MPFA, value_block_size=7)
    expected = lowbit_attention_reference(q, k, v, policy=reference_policy, **options)
    tiled_policy = LowBitAttentionPolicy(
        LowBitMode.QK4V8_MPFA, value_block_size=7, max_score_elements=50,
    )
    assert q.shape[0] * heads * query_tokens * (key_tokens + sink.shape[0]) > tiled_policy.max_score_elements
    with pytest.raises(ValueError, match="score budget"):
        lowbit_attention_reference(q, k, v, policy=tiled_policy, **options)

    qk_tiles = []
    qk = owner._native_vsqa_qk

    def record_qk(q_payload, k_payload, *, batch, query_head, key_head, rows, positions,
                  key_operand):
        qk_tiles.append((batch, query_head, key_head, rows[0].item(), rows.numel(), positions.numel()))
        return qk(q_payload, k_payload, batch=batch, query_head=query_head,
                  key_head=key_head, rows=rows, positions=positions, key_operand=key_operand)

    key_operand_packs = []
    pack_key_operand = owner._native_fp4_qk_right_operand

    def record_key_operand(k_payload, *, batch, key_head, positions):
        key_operand_packs.append((batch, key_head, positions.numel()))
        return pack_key_operand(k_payload, batch=batch, key_head=key_head, positions=positions)

    centered = []
    quantize_rows = owner._nvfp4_rows

    def record_centered_rows(tensor):
        centered.append(tensor.clone())
        return quantize_rows(tensor)

    logits_tiles = []
    logits = lowbit_owner._logits

    def record_logits(q_tile, k_full, **kwargs):
        bias = kwargs["score_bias"]
        scores = kwargs["precomputed_scores"]
        logits_tiles.append((q_tile.shape[-2], kwargs["query_offset"], bias.shape[-2],
                             scores.shape[-2], scores.shape[-1]))
        return logits(q_tile, k_full, **kwargs)

    pv_blocks = []
    pv_scales = []
    pv_operand_packs = []
    pv_operand_created_ids = []
    pv_operand_selections = []
    pack_pv_operand = owner._native_mpfa_pv_right_operand

    def record_pv_operand(value_codes):
        operand = pack_pv_operand(value_codes)
        pv_operand_packs.append(tuple(value_codes.shape))
        pv_operand_created_ids.append(id(operand))
        return operand

    online_update = owner.online_attention_update

    def record_update(state, scores, values, **kwargs):
        pv_blocks.append(scores.shape[-1])
        pv_scales.append(kwargs["native_value_scale"].clone())
        operand = kwargs["native_value_operand"]
        pv_operand_selections.append(
            None if operand is None else (id(operand), operand.key_count)
        )
        if scores.shape[-1] == 4:
            assert torch.count_nonzero(values[..., -2:, :]) == 0
        return online_update(state, scores, values, **kwargs)

    monkeypatch.setattr(owner, "_NATIVE_MPFA_PV_STAGING_BUDGET_BYTES", staging_budget)
    monkeypatch.setattr(owner, "native_mpfa_status", lambda device: (True, "mock"))
    monkeypatch.setattr(owner, "_native_vsqa_qk", record_qk)
    monkeypatch.setattr(owner, "_native_fp4_qk_right_operand", record_key_operand)
    monkeypatch.setattr(owner, "_native_mpfa_pv_right_operand", record_pv_operand)
    monkeypatch.setattr(owner, "_nvfp4_rows", record_centered_rows)
    monkeypatch.setattr(owner, "online_attention_update", record_update)
    monkeypatch.setattr(lowbit_owner, "_logits", record_logits)
    monkeypatch.setattr(native_fp4, "_native_payload", fake_payload)
    monkeypatch.setattr(torch, "_scaled_mm", fake_mm, raising=False)

    actual = owner.native_mpfa_attention(q, k, v, policy=tiled_policy, **options)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == q.dtype
    assert torch.equal(actual[0, -1, 0], torch.zeros_like(actual[0, -1, 0]))

    query_tile = tiled_policy.max_score_elements // (key_tokens + sink.shape[0])
    query_starts = range(0, query_tokens, query_tile)
    expected_qk_tiles = [
        (0, head, head // (heads // kvheads), start,
         min(query_tile, query_tokens - start), key_tokens)
        for head in range(heads) for start in query_starts
    ]
    assert qk_tiles == expected_qk_tiles
    assert qk_mm_shapes == [(32, 32)] * len(expected_qk_tiles)
    assert key_operand_packs == [(0, kv_head, key_tokens) for kv_head in range(kvheads)]
    assert all(rows * (key_tokens + sink.shape[0]) <= tiled_policy.max_score_elements
               for _, _, _, _, rows, _ in qk_tiles)
    expected_logits_tiles = [
        (min(query_tile, query_tokens - start), start, min(query_tile, query_tokens - start),
         min(query_tile, query_tokens - start), key_tokens)
        for _head in range(heads) for start in query_starts
    ]
    assert logits_tiles == expected_logits_tiles
    assert len(centered) == 2
    assert owner._native_mpfa_pv_staging_bytes(
        key_tokens + sink.shape[0], value_dim, tiled_policy.value_block_size,
    ) == 1024
    q_heads = q.float().transpose(1, 2)
    k_heads = k.float().transpose(1, 2)
    torch.testing.assert_close(centered[0], q_heads - q_heads.mean(-2, keepdim=True), rtol=0, atol=0)
    torch.testing.assert_close(centered[1], k_heads - k_heads.mean(-2, keepdim=True), rtol=0, atol=0)
    assert centered[1].shape[1] == kvheads

    block_widths = [7, 7, 7, 4]
    assert pv_blocks == block_widths * len(expected_qk_tiles)
    expected_pack_groups = kvheads if staging_budget == 1024 else len(expected_qk_tiles)
    assert pv_operand_packs == [(width, value_dim) for width in block_widths] * expected_pack_groups
    if staging_budget == 1024:
        assert [selection[1] for selection in pv_operand_selections] == (
            block_widths * len(expected_qk_tiles)
        )
        assert all(selection[0] in pv_operand_created_ids for selection in pv_operand_selections)
    else:
        assert pv_operand_selections == [None] * len(pv_blocks)
    expected_scale = v.float().transpose(1, 2)
    expected_scale = expected_scale.abs().amax(dim=(-2, -1), keepdim=True) / 448
    tile_updates = len(query_starts) * len(block_widths)
    for head in range(heads):
        observed = pv_scales[head * tile_updates:(head + 1) * tile_updates]
        kv_head = head // (heads // kvheads)
        assert all(torch.equal(scale, expected_scale[:, kv_head:kv_head + 1]) for scale in observed)
    assert pv_mm_shapes


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf")])
def test_native_mpfa_query_tiles_fail_closed_before_qk(monkeypatch, invalid_value):
    from mirai.core.models import nvfp4_sparse_attention as owner

    q = torch.ones(1, 3, 1, 4)
    k = torch.ones(1, 9, 1, 4)
    v = torch.ones(1, 9, 1, 2)
    sink = torch.zeros(2, 1)
    qk_calls = []
    status_calls = []
    monkeypatch.setattr(owner, "_native_vsqa_qk", lambda *args, **kwargs: qk_calls.append(args))
    monkeypatch.setattr(owner, "native_mpfa_status",
                        lambda device: status_calls.append(device) or (True, "mock"))

    with pytest.raises(ValueError, match="one complete query row"):
        owner.native_mpfa_attention(
            q, k, v, policy=LowBitAttentionPolicy(
                LowBitMode.QK4V8_MPFA, max_score_elements=10,
            ), sink=sink,
        )
    assert not status_calls and not qk_calls

    bad_mask = torch.zeros(1, 1, 3, 9)
    bad_mask[0, 0, 2, 8] = torch.nan
    with pytest.raises(ValueError, match="attention mask cannot contain NaN or positive infinity"):
        owner.native_mpfa_attention(
            q, k, v, policy=LowBitAttentionPolicy(
                LowBitMode.QK4V8_MPFA, max_score_elements=22,
            ), attn_mask=bad_mask, sink=sink,
        )
    assert not qk_calls

    monkeypatch.setattr(owner, "native_mpfa_status", lambda device: (False, "no FP8"))
    with pytest.raises(RuntimeError, match="native MpFA unavailable: no FP8"):
        owner.native_mpfa_attention(
            q, k, v, policy=LowBitAttentionPolicy(
                LowBitMode.QK4V8_MPFA, max_score_elements=22,
            ), sink=sink,
        )
    assert not qk_calls


def test_native_mpfa_pv_padding_and_exact_online_denominator(monkeypatch):
    from mirai.core.models import nvfp4_sparse_attention as owner
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import _encode_e4m3

    def fake_mm(a, b, *, scale_a, scale_b, out_dtype, use_fast_accum):
        assert a.shape == b.shape == (16, 16)
        assert torch.count_nonzero(a.view(torch.uint8)[3:, :]) == 0
        assert torch.count_nonzero(a.view(torch.uint8)[:, 7:]) == 0
        right = b.t().contiguous().view(torch.uint8)
        assert torch.count_nonzero(right[5:, :]) == 0
        assert torch.count_nonzero(right[:, 7:]) == 0
        return a.float() @ b.float()

    monkeypatch.setattr(torch, "_scaled_mm", fake_mm, raising=False)
    scores = torch.tensor([[[[0., -.2, -1., -2., -3., -4., -torch.inf]]]]).expand(1, 1, 3, 7)
    values = torch.arange(-17, 18, dtype=torch.float32).reshape(1, 1, 7, 5) / 7
    scale = values.abs().amax(dim=(-2, -1), keepdim=True) / 448
    codes = _encode_e4m3(values / scale)
    initial = _state(3, 5)
    native = online_attention_update(initial, scores, codes, probability="fp8", native_value_scale=scale)
    reference = online_attention_update(initial, scores, _quant_e4m3(values, scale), probability="fp8")
    torch.testing.assert_close(native.denominator, torch.exp(scores).sum(-1, keepdim=True), rtol=0, atol=0)
    torch.testing.assert_close(native.numerator, reference.numerator, rtol=2e-5, atol=2e-5)

    monkeypatch.setattr(torch, "_scaled_mm", lambda *args, **kwargs: torch.zeros(1))
    with pytest.raises(RuntimeError, match="invalid shape, dtype, or device"):
        owner._native_mpfa_pv(torch.exp(scores), codes, scale)


def test_native_mpfa_fails_closed_for_unsupported_backend_and_inputs(monkeypatch):
    from mirai.core.models import nvfp4_sparse_attention as owner
    from mirai.core.moe.runtime import gemm

    q = torch.ones(1, 2, 1, 3)
    policy = LowBitAttentionPolicy(LowBitMode.QK4V8_MPFA)
    assert not attention_backend_status("qk4v8_mpfa_native", device=torch.device("cpu")).available
    with pytest.raises(RuntimeError, match="CUDA device required"):
        dispatch_attention(q, q, q, backend="qk4v8_mpfa_native")
    with pytest.raises(RuntimeError, match="CUDA device required"):
        dispatch_varlen_attention(q[0, :0], q[0], q[0], backend="qk4v8_mpfa_native",
                                  cu_seqlens_q=torch.tensor([0, 0]), cu_seqlens_k=torch.tensor([0, 2]),
                                  max_seqlen_q=0, max_seqlen_k=2)
    monkeypatch.setattr(owner, "native_vsqa_qk_status", lambda device: (True, "mock"))
    monkeypatch.setattr(gemm, "probe_backend", lambda name, device: SimpleNamespace(available=False, reason="no FP8"))
    assert owner.native_mpfa_status(torch.device("cuda")) == (False, "no FP8")
    monkeypatch.setattr(owner, "native_mpfa_status", lambda device: (True, "mock"))
    layout = VSQALayout((1, 1, 2), (1, 1, 1), "wrong-mode", 2)
    request = VSQARequest(layout, .5, torch.zeros_like(q), "wrong-mode")
    with pytest.raises(ValueError, match="requires quantized qk4v8_mpfa mode"):
        owner.native_mpfa_attention(q, q, q, policy=LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, vsqa=request))
    with pytest.raises(ValueError, match="nonempty value dimension"):
        owner.native_mpfa_attention(q, q, torch.empty(1, 2, 1, 0), policy=policy)
    with pytest.raises(ValueError, match="representable in FP32"):
        owner.native_mpfa_attention(q.double(), q.double(), torch.full_like(q.double(), 1e100), policy=policy)
    with pytest.raises(ValueError, match="inference-only"):
        owner.native_mpfa_attention(q.requires_grad_(), q, q, policy=policy)
    with pytest.raises(ValueError, match="inference-only"):
        dispatch_attention(q.detach(), q.detach(), q.detach(), backend="qk4v8_mpfa_native", training=True)
