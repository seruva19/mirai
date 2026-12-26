from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import mirai.core.models.attention_backends as attention
from mirai.core.models.attention_backends import AttentionBackendStatus


def test_attention_backend_registry_and_cpu_probe_are_explicit() -> None:
    assert tuple(attention.ATTENTION_BACKEND_SPECS) == (
        "auto",
        "cudnn",
        "flash",
        "flash3",
        "flash4",
        "sage",
        "sage2",
        "flashinfer_nvfp4_sm120",
        "open_vc",
        "vc_fp8",
        "mx_fp4",
        "mx_fp4_native_qk",
        "mx_fp4_sequence_v",
        "mx_fp4_sequence_v_native",
        "mx_fp4_sequence_v_triton_pnq",
        "mx_fp4_sequence_v_triton_fused",
        "mx_fp4_sequence_v_cuda",
        "vc_fp8_cuda",
        "mx_fp4_cuda",
        "nvfp4_vsqa",
        "nvfp4_vsqa_native_qk",
        "nvfp4_vsqa_compiled_efq",
        "nvfp4_vsqa_triton_efq",
        "qk4v8_mpfa",
        "qk4v8_mpfa_native",
        "nvfp4_vsqa_cuda",
        "qk4v8_mpfa_cuda",
        "flex",
    )
    statuses = {
        status.name: status
        for status in attention.probe_attention_backends(device=torch.device("cpu"))
    }
    assert statuses["auto"].available
    assert all(statuses[name].available for name in ("vc_fp8", "mx_fp4", "mx_fp4_sequence_v", "nvfp4_vsqa", "qk4v8_mpfa"))
    for name in ("cudnn", "flash", "flash3", "flash4", "sage", "sage2", "flashinfer_nvfp4_sm120", "open_vc", "vc_fp8_cuda", "mx_fp4_cuda", "mx_fp4_sequence_v_cuda", "nvfp4_vsqa_native_qk", "nvfp4_vsqa_compiled_efq", "nvfp4_vsqa_triton_efq", "qk4v8_mpfa_native", "nvfp4_vsqa_cuda", "qk4v8_mpfa_cuda"):
        assert not statuses[name].available
        assert statuses[name].reason == "CUDA device required"
    for name in (
        "mx_fp4_native_qk", "mx_fp4_sequence_v_native",
        "mx_fp4_sequence_v_triton_pnq", "mx_fp4_sequence_v_triton_fused",
    ):
        assert not statuses[name].available
        assert statuses[name].reason == "native MXFP4 attention requires a CUDA device"
    # FlexAttention carries an eager lowering, so it is device-portable.
    assert statuses["flex"].available
    assert statuses["flex"].reason == "PyTorch FlexAttention"


@pytest.mark.parametrize("capability, architecture", [((8, 9), "SM89"), ((9, 0), "SM90"), ((12, 0), "SM89")])
def test_sage2_probe_rejects_missing_cuda_extension(monkeypatch, capability, architecture) -> None:
    def dispatcher():
        pytest.fail("A backend status probe must not execute attention.")

    monkeypatch.setitem(dispatcher.__globals__, f"{architecture}_ENABLED", False)
    monkeypatch.setattr(attention, "_cuda_capability", lambda _device: capability)
    monkeypatch.setattr(attention, "_load_external_function", lambda _name, *, varlen: dispatcher)
    status = attention.attention_backend_status("sage2", device=torch.device("cuda"), varlen=True)
    assert not status.available
    assert architecture in status.reason


@pytest.mark.parametrize("backend", ["sage", "sage2"])
def test_sage_packed_dispatch_preserves_document_boundaries(monkeypatch, backend) -> None:
    monkeypatch.setattr(attention, "_cuda_capability", lambda _device: (8, 9))
    calls = []

    def dense(q, k, v, *, tensor_layout, is_causal):
        assert tensor_layout == "NHD" and not is_causal
        calls.append((q.shape[1], k.shape[1]))
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), enable_gqa=True
        ).transpose(1, 2)

    def packed(q, k, v, cq, ck, mq, mk, *, is_causal):
        assert (mq, mk, is_causal) == (3, 4, False)
        return torch.cat([
            dense(q[qs:qe][None], k[ks:ke][None], v[ks:ke][None],
                  tensor_layout="NHD", is_causal=False)[0]
            for qs, qe, ks, ke in zip(cq.tolist(), cq.tolist()[1:], ck.tolist(), ck.tolist()[1:])
        ])

    monkeypatch.setattr(attention, "_load_external_function", lambda _name, *, varlen: packed if varlen else dense)
    torch.manual_seed(47)
    q = torch.randn(5, 2, 16, dtype=torch.float16)
    k, v = [torch.randn(7, 1, 16, dtype=torch.float16) for _ in range(2)]
    cq, ck = torch.tensor([0, 2, 5]), torch.tensor([0, 4, 7])
    kwargs = dict(cu_seqlens_q=cq, cu_seqlens_k=ck, max_seqlen_q=3, max_seqlen_k=4, backend=backend)
    observed = attention.dispatch_varlen_attention(q, k, v, **kwargs)
    assert calls == [(2, 4), (3, 3)]
    expected = torch.cat([
        dense(q[:2][None], k[:4][None], v[:4][None], tensor_layout="NHD", is_causal=False)[0],
        dense(q[2:][None], k[4:][None], v[4:][None], tensor_layout="NHD", is_causal=False)[0],
    ])
    torch.testing.assert_close(observed, expected)
    assert not attention.varlen_attention_backward_status(backend, device=q.device).available
    with pytest.raises(ValueError, match="inference-only"):
        attention.dispatch_varlen_attention(q.requires_grad_(), k, v, **kwargs)
    with pytest.raises(ValueError, match="nonempty"):
        attention.dispatch_varlen_attention(q.detach(), k, v, **{**kwargs, "max_seqlen_q": 2})


@pytest.mark.parametrize("backend", ["sage", "sage2"])
def test_sage_cuda_matches_sdpa_on_synthetic_packed_inputs(backend) -> None:
    device = torch.device("cuda")
    status = attention.attention_backend_status(backend, device=device, varlen=True)
    if not status.available:
        pytest.skip(status.reason)
    torch.manual_seed(61)
    q, k, v = [torch.randn(48, 2, 64, device=device, dtype=torch.bfloat16) for _ in range(3)]
    offsets = torch.tensor([0, 19, 48], device=device, dtype=torch.int32)
    observed = attention.dispatch_varlen_attention(
        q, k, v, cu_seqlens_q=offsets, cu_seqlens_k=offsets,
        max_seqlen_q=29, max_seqlen_k=29, backend=backend,
    )
    expected = torch.cat([
        F.scaled_dot_product_attention(
            q[start:stop].transpose(0, 1)[None],
            k[start:stop].transpose(0, 1)[None],
            v[start:stop].transpose(0, 1)[None],
        )[0].transpose(0, 1)
        for start, stop in ((0, 19), (19, 48))
    ])
    assert torch.isfinite(observed).all()
    assert F.cosine_similarity(observed.float().flatten(), expected.float().flatten(), dim=0) > 0.99


def test_flex_dispatch_matches_sdpa_outputs_and_gradients() -> None:
    torch.manual_seed(311)
    values = [
        torch.randn(1, 6, 3, 8, dtype=torch.float32, requires_grad=True)
        for _ in range(3)
    ]
    references = [value.detach().clone().requires_grad_(True) for value in values]

    observed = attention.dispatch_attention(*values, backend="flex")
    expected = attention.dispatch_attention(*references, backend="auto")
    observed.square().mean().backward()
    expected.square().mean().backward()

    torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-5)
    for value, reference in zip(values, references):
        torch.testing.assert_close(value.grad, reference.grad, rtol=1e-5, atol=1e-5)


def test_flex_varlen_dispatch_isolates_packed_samples_with_gradients() -> None:
    torch.manual_seed(313)
    values = [
        torch.randn(7, 3, 8, dtype=torch.float32, requires_grad=True) for _ in range(3)
    ]
    references = [value.detach().clone().requires_grad_(True) for value in values]
    cu = torch.tensor([0, 2, 7], dtype=torch.int32)

    observed = attention.dispatch_varlen_attention(
        *values,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=5,
        max_seqlen_k=5,
        backend="flex",
    )
    expected = torch.cat(
        [
            attention.dispatch_attention(
                references[0][start:end].unsqueeze(0),
                references[1][start:end].unsqueeze(0),
                references[2][start:end].unsqueeze(0),
                backend="auto",
            ).squeeze(0)
            for start, end in ((0, 2), (2, 7))
        ],
        dim=0,
    )
    observed.square().mean().backward()
    expected.square().mean().backward()

    torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-5)
    for value, reference in zip(values, references):
        torch.testing.assert_close(value.grad, reference.grad, rtol=1e-5, atol=1e-5)


def test_auto_attention_matches_sdpa_outputs_and_gradients() -> None:
    torch.manual_seed(211)
    values = [
        torch.randn(2, 7, 3, 8, dtype=torch.float64, requires_grad=True)
        for _ in range(3)
    ]
    references = [value.detach().clone().requires_grad_(True) for value in values]

    observed = attention.dispatch_attention(*values, backend="auto")
    expected = F.scaled_dot_product_attention(
        references[0].transpose(1, 2),
        references[1].transpose(1, 2),
        references[2].transpose(1, 2),
        dropout_p=0.0,
    ).transpose(1, 2)
    observed.square().mean().backward()
    expected.square().mean().backward()

    torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)
    for value, reference in zip(values, references):
        torch.testing.assert_close(value.grad, reference.grad, rtol=0.0, atol=0.0)


def test_explicit_backend_never_silently_ignores_a_mask() -> None:
    value = torch.randn(1, 4, 2, 8)
    with pytest.raises(ValueError, match="maskless"):
        attention.dispatch_attention(
            value,
            value,
            value,
            attn_mask=torch.ones(4, 4, dtype=torch.bool),
            backend="flash4",
        )


def test_external_fixed_and_varlen_dispatch_use_registered_interfaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = torch.randn(1, 4, 2, 8)
    fixed_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def fixed(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **_: object) -> torch.Tensor:
        fixed_calls.append((q, k, v))
        return q + k + v

    monkeypatch.setattr(attention, "_require_backend", lambda *args, **kwargs: "flash4")
    monkeypatch.setattr(
        attention,
        "_load_external_function",
        lambda name, *, varlen: fixed,
    )
    assert torch.equal(
        attention.dispatch_attention(value, value, value, backend="flash4"),
        value * 3,
    )
    assert len(fixed_calls) == 1

    packed = torch.randn(6, 2, 8)
    cu = torch.tensor([0, 2, 6], dtype=torch.int32)

    def available(name: str, **_: object) -> AttentionBackendStatus:
        return AttentionBackendStatus(name, True, "test", (9, 0))

    monkeypatch.setattr(attention, "attention_backend_status", available)
    assert torch.equal(
        attention.dispatch_varlen_attention(
            packed,
            packed,
            packed,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=4,
            max_seqlen_k=4,
            backend="auto",
        ),
        packed * 3,
    )


def test_auto_varlen_falls_back_to_sdpa_with_output_and_gradient_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(227)
    values = [
        torch.randn(7, 3, 8, dtype=torch.float64, requires_grad=True)
        for _ in range(3)
    ]
    references = [value.detach().clone().requires_grad_(True) for value in values]
    cu = torch.tensor([0, 2, 7], dtype=torch.int32)

    original_status = attention.attention_backend_status

    def no_external(name: str, **kwargs: object) -> AttentionBackendStatus:
        if name in {"flash3", "flash4"}:
            return AttentionBackendStatus(name, False, "missing test kernel", None)
        return original_status(name, **kwargs)

    monkeypatch.setattr(attention, "attention_backend_status", no_external)
    observed = attention.dispatch_varlen_attention(
        *values,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=5,
        max_seqlen_k=5,
        backend="auto",
    )
    expected = torch.cat(
        [
            attention.dispatch_attention(
                references[0][start:end].unsqueeze(0),
                references[1][start:end].unsqueeze(0),
                references[2][start:end].unsqueeze(0),
                backend="auto",
            ).squeeze(0)
            for start, end in ((0, 2), (2, 7))
        ],
        dim=0,
    )
    observed.square().mean().backward()
    expected.square().mean().backward()

    torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)
    for value, reference in zip(values, references):
        torch.testing.assert_close(value.grad, reference.grad, rtol=0.0, atol=0.0)


def test_unavailable_explicit_backend_fails_with_probe_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = torch.randn(1, 4, 2, 8)
    monkeypatch.setattr(
        attention,
        "attention_backend_status",
        lambda name, **kwargs: AttentionBackendStatus(
            name,
            False,
            "missing test kernel",
            (9, 0),
        ),
    )
    with pytest.raises(RuntimeError, match="missing test kernel"):
        attention.dispatch_attention(value, value, value, backend="flash3")


@pytest.mark.parametrize("backend", ("cudnn", "flash"))
def test_available_pytorch_cuda_backend_matches_auto_gradients(backend: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for fused attention parity.")
    device = torch.device("cuda:0")
    status = attention.attention_backend_status(backend, device=device)
    if not status.available:
        pytest.skip(status.reason)
    torch.manual_seed(223)
    values = [
        torch.randn(
            2,
            64,
            4,
            32,
            device=device,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        for _ in range(3)
    ]
    references = [value.detach().clone().requires_grad_(True) for value in values]

    observed = attention.dispatch_attention(*values, backend=backend)
    expected = attention.dispatch_attention(*references, backend="auto")
    observed.float().square().mean().backward()
    expected.float().square().mean().backward()

    torch.testing.assert_close(observed, expected, rtol=2e-2, atol=2e-2)
    for value, reference in zip(values, references):
        torch.testing.assert_close(
            value.grad,
            reference.grad,
            rtol=3e-2,
            atol=3e-3,
        )


def test_masked_sdpa_distinguishes_bias_and_visibility():
    q = torch.zeros(1, 1, 1, 1)
    k = torch.zeros(1, 2, 1, 1)
    v = torch.tensor([2., 9.]).reshape_as(k)
    for mask in (torch.tensor([[0., -torch.inf]], dtype=torch.float64),
                 torch.tensor([[True, False]]), torch.tensor([[1, 0]])):
        result = attention.dispatch_attention(q, k, v, attn_mask=mask)
        assert result.item() == 2.
    with pytest.raises(ValueError, match="only 0 and 1"):
        attention.dispatch_attention(q, k, v, attn_mask=torch.tensor([[0, -1]]))


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_sage2_varlen_with_lse_returns_packed_values_and_lse(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake_sageattn(
        q_hnd: torch.Tensor,
        k_hnd: torch.Tensor,
        v_hnd: torch.Tensor,
        *,
        tensor_layout: str,
        is_causal: bool,
        return_lse: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert tensor_layout == "HND" and not is_causal and return_lse is True
        calls.append((tuple(q_hnd.shape), tuple(k_hnd.shape)))
        group = q_hnd.shape[1] // k_hnd.shape[1]
        k_exp = k_hnd.repeat_interleave(group, dim=1).float()
        v_exp = v_hnd.repeat_interleave(group, dim=1).float()
        logits = (q_hnd.float() @ k_exp.mT) * (q_hnd.shape[-1] ** -0.5)
        return (logits.softmax(dim=-1) @ v_exp).to(q_hnd.dtype), logits.logsumexp(dim=-1)

    monkeypatch.setattr(attention, "_require_backend", lambda *args, **kwargs: "sage2")
    monkeypatch.setattr(attention, "_load_external_function", lambda *args, **kwargs: fake_sageattn)

    torch.manual_seed(131)
    q = torch.randn(9, 4, 16, dtype=dtype)
    k = torch.randn(7, 2, 16, dtype=dtype)
    v = torch.randn(7, 2, 16, dtype=dtype)
    cq = torch.tensor([0, 4, 9], dtype=torch.int32)
    ck = torch.tensor([0, 0, 7], dtype=torch.int32)

    out, lse = attention.sage2_varlen_with_lse(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck)
    assert calls == [((1, 4, 5, 16), (1, 2, 7, 16))]
    assert out.shape == (9, 4, 16) and out.dtype == dtype
    assert lse.shape == (9, 4) and lse.dtype == torch.float32
    assert not out[:4].count_nonzero()
    assert torch.isneginf(lse[:4]).all()

    k_exp = k.repeat_interleave(2, dim=1).transpose(0, 1).float()
    v_exp = v.repeat_interleave(2, dim=1).transpose(0, 1).float()
    logits = (q[4:].transpose(0, 1).float() @ k_exp.mT) * (16 ** -0.5)
    expected_out = (logits.softmax(dim=-1) @ v_exp).transpose(0, 1).to(dtype)
    expected_lse = logits.logsumexp(dim=-1).transpose(0, 1)
    torch.testing.assert_close(out[4:], expected_out)
    torch.testing.assert_close(lse[4:], expected_lse)

    monkeypatch.setattr(
        attention,
        "_load_external_function",
        lambda *args, **kwargs: (lambda q_hnd, *_a, **_kw: (q_hnd, torch.zeros(1, q_hnd.shape[2]))),
    )
    with pytest.raises(RuntimeError, match="natural-log LSE"):
        attention.sage2_varlen_with_lse(q, k, v, cu_seqlens_q=cq, cu_seqlens_k=ck)


def test_sage2_varlen_with_lse_handles_empty_packed_tensors_and_docs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []

    def fake_sageattn(q_hnd, k_hnd, v_hnd, *, tensor_layout, is_causal, return_lse):
        calls.append((int(q_hnd.shape[2]), int(k_hnd.shape[2])))
        logits = (q_hnd.float() @ k_hnd.float().mT) * (q_hnd.shape[-1] ** -0.5)
        return (logits.softmax(dim=-1) @ v_hnd.float()).to(q_hnd.dtype), logits.logsumexp(dim=-1)

    monkeypatch.setattr(attention, "_require_backend", lambda *args, **kwargs: "sage2")
    monkeypatch.setattr(attention, "_load_external_function", lambda *args, **kwargs: fake_sageattn)

    # Fully empty query tensor with non-empty KV.
    q_zero = torch.empty((0, 2, 16), dtype=torch.bfloat16)
    k_non = torch.randn((5, 2, 16), dtype=torch.bfloat16)
    v_non = torch.randn((5, 2, 16), dtype=torch.bfloat16)
    out_q0, lse_q0 = attention.sage2_varlen_with_lse(
        q_zero,
        k_non,
        v_non,
        cu_seqlens_q=torch.tensor([0, 0], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 5], dtype=torch.int32),
    )
    assert out_q0.shape == (0, 2, 16) and lse_q0.shape == (0, 2)
    assert calls == []

    # Fully empty KV tensors with non-empty query.
    q_non = torch.randn((5, 2, 16), dtype=torch.bfloat16)
    k_zero = torch.empty((0, 2, 16), dtype=torch.bfloat16)
    v_zero = torch.empty((0, 2, 16), dtype=torch.bfloat16)
    out_k0, lse_k0 = attention.sage2_varlen_with_lse(
        q_non,
        k_zero,
        v_zero,
        cu_seqlens_q=torch.tensor([0, 5], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 0], dtype=torch.int32),
    )
    assert out_k0.shape == (5, 2, 16) and not out_k0.count_nonzero()
    assert lse_k0.shape == (5, 2) and torch.isneginf(lse_k0).all()
    assert calls == []

    # Mixed empty Q-doc, empty K-doc, both-empty doc, and active doc.
    out_mix, lse_mix = attention.sage2_varlen_with_lse(
        q_non,
        k_non,
        v_non,
        cu_seqlens_q=torch.tensor([0, 0, 2, 2, 5], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 2, 2, 2, 5], dtype=torch.int32),
    )
    assert calls == [(3, 3)]
    assert not out_mix[:2].count_nonzero() and torch.isneginf(lse_mix[:2]).all()
    assert torch.isfinite(out_mix[2:]).all() and torch.isfinite(lse_mix[2:]).all()


def test_flex_dispatch_compile(monkeypatch):
    from unittest.mock import Mock

    eager = Mock(side_effect=lambda q, *args, **kwargs: q)
    compiled = Mock(side_effect=eager.side_effect)
    compiler = Mock(return_value=compiled)
    monkeypatch.setattr(attention, "_flex_attention_api", lambda: (eager, None))
    monkeypatch.setattr(torch, "compile", compiler)
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    q = torch.ones(1, 2, 1, 4)
    attention.dispatch_attention(q, q, q, backend="flex")
    compiler.assert_not_called()
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: torch.device("cuda:0")))
    attention.dispatch_attention(q, q, q, backend="flex")
    monkeypatch.setattr(attention, "flex_document_block_mask", lambda *args, **kwargs: object())
    offsets = torch.tensor([0, 2])
    attention.dispatch_varlen_attention(
        q[0], q[0], q[0], backend="flex", cu_seqlens_q=offsets, cu_seqlens_k=offsets,
        max_seqlen_q=2, max_seqlen_k=2,
    )
    compiler.assert_called_once_with(eager)
    assert compiled.call_count == 2
    # Warmed compiled FlexAttention must stay active during CUDA graph capture
    # because eager math_attention performs a non-pinned CPU->CUDA -inf copy.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    attention.dispatch_attention(q, q, q, backend="flex")
    assert compiled.call_count == 3
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
    attention.dispatch_attention(q, q, q, backend="flex")
    monkeypatch.delenv("TORCH_COMPILE_DISABLE")
    monkeypatch.setattr(torch, "compile", None)
    attention.dispatch_attention(q, q, q, backend="flex")
    assert eager.call_count == 3


@pytest.mark.parametrize("inference", [False, True])
def test_document_mask_cache(monkeypatch, inference):
    from unittest.mock import Mock

    build = Mock(side_effect=lambda *args, **kwargs: object())
    ids = Mock(wraps=attention.flex_document_ids)
    monkeypatch.setattr(attention, "_flex_attention_api", lambda: (None, build))
    monkeypatch.setattr(attention, "flex_document_ids", ids)
    with torch.inference_mode(inference):
        q, k = torch.tensor([0, 2, 5]), torch.tensor([0, 1, 4])

        def mask(total=5):
            return attention.flex_document_block_mask(
                q, k, query_tokens=total, key_tokens=4, device=q.device, compile_mask=False
            )

        first = mask()
        assert mask() is first
        assert build.call_count == 1 and ids.call_count == 2
        k[1] = 2
        second = mask()
        assert second is not first
        q[-1] = 6
        assert mask(6) is not second
        for _ in range(20):
            k = k.clone()
            mask(6)
        assert attention._cached_document_mask.cache_info().currsize <= 16


def test_document_mask_numpy_mutation(monkeypatch):
    def build(*args, **kwargs):
        return object()

    monkeypatch.setattr(attention, "_flex_attention_api", lambda: (None, build))
    q = torch.tensor([0, 2, 4])
    k = q.clone()

    def mask():
        return attention.flex_document_block_mask(
            q, k, query_tokens=4, key_tokens=4, device=q.device, compile_mask=False
        )

    first = mask()
    assert mask() is first
    q.numpy()[1] = 1
    assert mask() is not first


def test_sdpa_native_gqa(monkeypatch):
    from unittest.mock import Mock

    torch.manual_seed(42)
    q, k, v = (torch.randn(1, 5, h, 8) for h in (6, 2, 2))
    expected = attention.dispatch_attention(q, k.repeat_interleave(3, 2), v.repeat_interleave(3, 2))
    sdpa = F.scaled_dot_product_attention
    spy = Mock(wraps=sdpa)
    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    with monkeypatch.context() as ctx:
        ctx.setattr(torch.Tensor, "repeat_interleave", lambda *a, **kw: pytest.fail("expanded KV"))
        torch.testing.assert_close(attention.dispatch_attention(q, k, v), expected)
    assert spy.call_args.kwargs["enable_gqa"]
    assert spy.call_args.args[1].shape[1] == 2

    def legacy(q, k, v, *, attn_mask, dropout_p):
        return sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)

    monkeypatch.setattr(F, "scaled_dot_product_attention", legacy)
    torch.testing.assert_close(attention.dispatch_attention(q, k, v), expected)


def test_sdpa_native_gqa_agnes_cuda(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from mirai.vendors.agnes_video.dit import Attention

    stub = SimpleNamespace(prepare_backend=lambda **kw: "auto", released_inference_attention=False)
    q, k, v = (torch.ones(5, h, 8) for h in (6, 2, 2))
    spy = Mock(return_value=q.transpose(0, 1).unsqueeze(0))
    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: torch.device("cuda:0")))
    monkeypatch.setattr(torch.Tensor, "repeat_interleave", lambda *a, **kw: pytest.fail("expanded KV"))
    Attention._packed_attention(stub, q, k, v, torch.tensor([0, 5]))
    assert spy.call_args.kwargs["enable_gqa"]
    assert spy.call_args.args[1].shape[1] == 2
