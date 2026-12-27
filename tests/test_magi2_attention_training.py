"""Behavioral contract for the trainable MAGI-2 FlexAttention path.

The vendored reference ``_torch_varlen_attention_with_sink`` defines the
semantics; every probe here compares the flex path against it, or against a
closed-form softmax written from those semantics.
"""

from __future__ import annotations

import math

import pytest
import torch

from mirai.core.models.attention_backends import (
    attention_backend_status,
    flex_document_ids,
    normalize_attention_backend,
)
from mirai.core.models.magi2_preview import flex_attention as flex_module
from mirai.core.models.magi2_preview.flex_attention import (
    Magi2FlexAttentionBackend,
    Magi2FlexAttentionUnsupported,
    attach_flex_attention_backend,
    flex_varlen_attention_with_sink,
    prepare_magi2_flex_attention,
    resolve_magi2_flex_attention,
    validate_flex_attention_support,
)
from mirai.vendors.magi2_preview.model.magi2_preview import (
    VarlenHandler,
    _torch_varlen_attention_with_sink,
    flash_attn_with_sink,
)


CU_SEQLENS = torch.tensor([0, 5, 12], dtype=torch.int32)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("softcap", [0.0, 1.75])
@pytest.mark.parametrize("sinks", [0, 3])
@pytest.mark.parametrize("kv_heads", [2, 4])
def test_tiled_packed_attention_forward_and_backward(device, softcap, sinks, kv_heads):
    from mirai.core.models.magi2_preview.tiled_attention import Magi2TiledAttentionBackend

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(23)
    q, k, v = [
        torch.randn(1, n, h, 8, device=device, requires_grad=True)
        for n, h in ((12, 4), (13, kv_heads), (13, kv_heads))
    ]
    sink = torch.randn(sinks, 4, device=device, requires_grad=True) if sinks else None
    options = dict(
        cu_seqlens_q=torch.tensor([0, 5, 5, 12], device=device),
        cu_seqlens_k=torch.tensor([0, 7, 8, 13], device=device),
        softcap=softcap, sink=sink,
    )
    inputs = (q, k, v, sink) if sinks else (q, k, v)
    reference = _torch_varlen_attention_with_sink(
        q, k.repeat_interleave(4 // kv_heads, dim=2), v.repeat_interleave(4 // kv_heads, dim=2), **options,
    )
    upstream = torch.randn_like(reference)
    expected = torch.autograd.grad(reference, inputs, upstream)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.shape) or t, lambda t: t):
        actual = Magi2TiledAttentionBackend(3).execute(q, k, v, **options)
    assert all(len(shape) < 3 or shape[-1] == 8 for shape in saved)
    torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)
    for result, target in zip(torch.autograd.grad(actual, inputs, upstream), expected, strict=True):
        torch.testing.assert_close(result, target, rtol=3e-5, atol=3e-6)


@pytest.fixture(scope="module")
def flex_grad_device() -> torch.device:
    cpu = torch.device("cpu")
    sample = torch.ones(1, 1, 2, 16, device=cpu, requires_grad=True)
    try:
        flex_module.flex_attention_function(compiled=False)(sample, sample, sample).sum().backward()
    except NotImplementedError as exc:
        if "does not support backward on CPU" not in str(exc):
            raise
        if torch.cuda.is_available():
            return torch.device("cuda")
        pytest.skip(str(exc))
    return cpu


def _packed_inputs(
    *,
    heads_q: int = 4,
    heads_kv: int | None = None,
    head_dim: int = 16,
    tokens: int = 12,
    sink_tokens: int = 1,
    dtype: torch.dtype = torch.float32,
    seed: int = 17,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    heads_kv = heads_q if heads_kv is None else heads_kv
    query = torch.randn(1, tokens, heads_q, head_dim, device=device, dtype=dtype, requires_grad=True)
    key = torch.randn(1, tokens, heads_kv, head_dim, device=device, dtype=dtype, requires_grad=True)
    value = torch.randn(1, tokens, heads_kv, head_dim, device=device, dtype=dtype, requires_grad=True)
    sink = torch.randn(sink_tokens, heads_q, device=device, dtype=torch.float32, requires_grad=True)
    return query, key, value, sink


def _cloned(tensors: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    return [tensor.detach().clone().requires_grad_(True) for tensor in tensors]


def _different_layout_inputs(
    *, device: torch.device, query_dtype: torch.dtype = torch.float32,
    value_dtype: torch.dtype = torch.float32, requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(142)
    return (
        torch.randn(1, 7, 4, 16, device=device, dtype=query_dtype, requires_grad=requires_grad),
        torch.randn(1, 6, 2, 16, device=device, requires_grad=requires_grad),
        torch.randn(1, 6, 2, 16, device=device, dtype=value_dtype, requires_grad=requires_grad),
        torch.randn(2, 4, device=device, requires_grad=requires_grad),
    )


def _different_layout_reference(q, k, v, *, sink, softcap):
    # Expand grouped keys in the reference's softcap branch as well as SDPA.
    return _torch_varlen_attention_with_sink(
        q, k.repeat_interleave(2, dim=2), v.repeat_interleave(2, dim=2),
        cu_seqlens_q=torch.tensor([0, 2, 7]), cu_seqlens_k=torch.tensor([0, 4, 6]),
        softcap=softcap, sink=sink,
    )


@pytest.mark.parametrize("softcap", (-1.0, 8.0))
@pytest.mark.parametrize("query_dtype,value_dtype", (
    (torch.float32, torch.float32), (torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.float32),
))
@pytest.mark.parametrize("with_sink", (False, True))
def test_prepared_flex_matches_reference_with_different_query_and_key_layouts(
    monkeypatch, softcap, query_dtype, value_dtype, with_sink,
) -> None:
    q, k, v, sink = _different_layout_inputs(
        device=torch.device("cpu"), query_dtype=query_dtype, value_dtype=value_dtype,
    )
    sink = sink if with_sink else None
    prepared = prepare_magi2_flex_attention(
        q, k, v, query_offsets=(0, 2, 7), key_offsets=(0, 4, 6), softcap=softcap, sink=sink,
    )
    expected = _different_layout_reference(q, k, v, sink=sink, softcap=softcap)

    def forbidden(*_args, **_kwargs):
        pytest.fail("Prepared execution must not rebuild the mask or resolve a kernel.")

    monkeypatch.setattr(flex_module, "_document_block_mask", forbidden)
    monkeypatch.setattr(flex_module, "flex_attention_function", forbidden)
    observed = prepared(q, k, v, sink=sink)
    tolerance = 3e-2 if torch.bfloat16 in (query_dtype, value_dtype) else 1e-5
    assert observed.dtype == q.dtype
    torch.testing.assert_close(observed, expected, rtol=tolerance, atol=tolerance)

    changed_q, changed_k, changed_v = (tensor * 0.7 for tensor in (q, k, v))
    changed_sink = sink * 0.7 if sink is not None else None
    expected = _different_layout_reference(
        changed_q, changed_k, changed_v, sink=changed_sink, softcap=softcap,
    )
    observed = prepared(changed_q, changed_k, changed_v, sink=changed_sink)
    torch.testing.assert_close(observed, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("softcap", (-1.0, 8.0))
def test_prepared_flex_preserves_different_layout_gradients(softcap, flex_grad_device) -> None:
    inputs = _different_layout_inputs(device=flex_grad_device, requires_grad=True)
    references = _cloned(inputs)
    prepared = prepare_magi2_flex_attention(
        *inputs[:3], query_offsets=(0, 2, 7), key_offsets=(0, 4, 6), softcap=softcap, sink=inputs[3],
    )
    observed = prepared(*inputs[:3], sink=inputs[3])
    expected = _different_layout_reference(*references[:3], sink=references[3], softcap=softcap)
    torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-5)
    observed.square().mean().backward()
    expected.square().mean().backward()
    for actual, reference in zip(inputs, references):
        assert actual.grad is not None
        torch.testing.assert_close(actual.grad, reference.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "query_offsets,key_offsets,error",
    [
        (torch.tensor([0, 2, 7]), (0, 4, 6), "host integer offset tuples"),
        ((0, 2, 7), (0, 6), "same number of documents"),
        ((0, 2, 6), (0, 4, 6), "end at the token count"),
        ((0, 6, 5, 7), (0, 2, 4, 6), "nondecreasing"),
    ],
)
def test_prepared_flex_rejects_invalid_host_layouts(query_offsets, key_offsets, error) -> None:
    q, k, v, sink = _different_layout_inputs(device=torch.device("cpu"))
    with pytest.raises(ValueError, match=error):
        prepare_magi2_flex_attention(
            q, k, v, query_offsets=query_offsets, key_offsets=key_offsets, softcap=-1.0, sink=sink,
        )


def test_prepared_flex_rejects_changed_tensor_metadata_and_execution_context() -> None:
    q, k, v, sink = _different_layout_inputs(device=torch.device("cpu"))
    prepared = prepare_magi2_flex_attention(
        q, k, v, query_offsets=(0, 2, 7), key_offsets=(0, 4, 6), softcap=-1.0, sink=sink,
    )
    with pytest.raises(Magi2FlexAttentionUnsupported, match="metadata changed"):
        prepared(q[:, :-1], k, v, sink=sink)
    with torch.no_grad(), pytest.raises(Magi2FlexAttentionUnsupported, match="execution context changed"):
        prepared(q, k, v, sink=sink)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for graph capture")
def test_prepared_flex_cuda_graph_replays_changed_values(monkeypatch) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    q, k, v, sink = _different_layout_inputs(device=device, value_dtype=torch.bfloat16)
    updated = tuple(tensor * 0.7 for tensor in (q, k, v, sink))
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.inference_mode(), torch.cuda.stream(stream):
        prepared = prepare_magi2_flex_attention(
            q, k, v, query_offsets=(0, 2, 7), key_offsets=(0, 4, 6), softcap=8.0, sink=sink,
        )
        eager = prepared(q, k, v, sink=sink)
        eager_updated = prepared(*updated[:3], sink=updated[3])
        expected = _different_layout_reference(q, k, v, sink=sink, softcap=8.0)
        expected_updated = _different_layout_reference(*updated[:3], sink=updated[3], softcap=8.0)
    stream.synchronize()
    with torch.inference_mode(), pytest.raises(Magi2FlexAttentionUnsupported, match="preparation stream"):
        prepared(q, k, v, sink=sink)

    def forbidden(*_args, **_kwargs):
        pytest.fail("Capture must not rebuild the mask or resolve a kernel.")

    monkeypatch.setattr(flex_module, "_document_block_mask", forbidden)
    monkeypatch.setattr(flex_module, "flex_attention_function", forbidden)
    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph, stream=stream):
        observed = prepared(q, k, v, sink=sink)
    with torch.inference_mode(), torch.cuda.stream(stream):
        graph.replay()
        first = observed.clone()
        for static, source in zip((q, k, v, sink), updated):
            static.copy_(source)
        graph.replay()
        second = observed.clone()
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.testing.assert_close(first, eager, rtol=0, atol=0)
    torch.testing.assert_close(second, eager_updated, rtol=0, atol=0)
    torch.testing.assert_close(first, expected, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(second, expected_updated, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("softcap", [-1.0, 8.0])
def test_preview_flash4_preserves_packed_sink_denominators(monkeypatch, softcap):
    from types import SimpleNamespace

    from mirai.core.models import attention_backends

    def packed(*, q, k, v, cu_seqlens_q, cu_seqlens_k, causal, softcap, return_lse):
        assert return_lse and not causal
        outputs, lses = [], []
        for start, stop in zip(cu_seqlens_q[:-1], cu_seqlens_q[1:], strict=True):
            query, key, value = (tensor[start:stop].transpose(0, 1) for tensor in (q, k, v))
            logits = (query @ key.mT) * q.shape[-1] ** -0.5
            if softcap:
                logits = softcap * torch.tanh(logits / softcap)
            outputs.append((logits.softmax(-1) @ value).transpose(0, 1))
            lses.append(logits.logsumexp(-1))
        torch.testing.assert_close(cu_seqlens_k, cu_seqlens_q)
        return torch.cat(outputs), torch.cat(lses, dim=1)

    monkeypatch.setattr(attention_backends, "_require_backend", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention_backends, "_load_external_function", lambda *args, **kwargs: packed)
    backend = resolve_magi2_flex_attention(SimpleNamespace(attention_backend="flash4"))
    q, k, v, sink = _packed_inputs(heads_kv=1, sink_tokens=2)
    options = dict(cu_seqlens_q=CU_SEQLENS, cu_seqlens_k=CU_SEQLENS, softcap=softcap, sink=sink)
    with pytest.raises(Magi2FlexAttentionUnsupported, match="inference-only"):
        backend.execute(q, k, v, **options)
    with torch.inference_mode():
        actual = backend.execute(q, k, v, **options)
        expected = _torch_varlen_attention_with_sink(q, k, v, **options)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_sink", [False, True])
def test_preview_sage2_preserves_packed_sink_denominators_and_fails_closed(
    monkeypatch, dtype: torch.dtype, with_sink: bool
) -> None:
    from types import SimpleNamespace

    from mirai.core.models import attention_backends
    from mirai.core.models.magi2_preview.flex_attention import Magi2Sage2AttentionBackend
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake_sageattn(q_hnd, k_hnd, v_hnd, *, tensor_layout, is_causal, return_lse):
        assert tensor_layout == "HND" and not is_causal and return_lse is True
        calls.append((tuple(q_hnd.shape), tuple(k_hnd.shape)))
        group = q_hnd.shape[1] // k_hnd.shape[1]
        k_exp = k_hnd.repeat_interleave(group, dim=1).float()
        v_exp = v_hnd.repeat_interleave(group, dim=1).float()
        logits = (q_hnd.float() @ k_exp.mT) * (q_hnd.shape[-1] ** -0.5)
        lse = logits.logsumexp(dim=-1)
        out = (logits.softmax(dim=-1) @ v_exp).to(q_hnd.dtype)
        return out, lse

    monkeypatch.setattr(attention_backends, "_require_backend", lambda *args, **kwargs: "sage2")
    monkeypatch.setattr(attention_backends, "_load_external_function", lambda *args, **kwargs: fake_sageattn)

    backend = resolve_magi2_flex_attention(SimpleNamespace(attention_backend="sage2"))
    assert isinstance(backend, Magi2Sage2AttentionBackend)

    q, k, v, sink = _packed_inputs(heads_q=4, heads_kv=2, head_dim=16, tokens=12, sink_tokens=2, dtype=dtype, seed=43)
    sink_arg = sink if with_sink else None
    options = dict(cu_seqlens_q=CU_SEQLENS, cu_seqlens_k=CU_SEQLENS, softcap=-1.0, sink=sink_arg)

    with pytest.raises(Magi2FlexAttentionUnsupported, match="inference-only"):
        backend.execute(q, k, v, **options)

    with torch.inference_mode():
        with pytest.raises(Magi2FlexAttentionUnsupported, match="softcap"):
            backend.execute(q.detach(), k.detach(), v.detach(), **{**options, "softcap": 4.0})

        actual = backend.execute(q.detach(), k.detach(), v.detach(), **options)
        expected = _torch_varlen_attention_with_sink(
            q.detach(),
            k.detach().repeat_interleave(2, dim=2),
            v.detach().repeat_interleave(2, dim=2),
            **options,
        )
    assert calls == [((1, 4, 5, 16), (1, 2, 5, 16)), ((1, 4, 7, 16), (1, 2, 7, 16))]
    tol = 2e-2 if dtype is torch.bfloat16 else 3e-3
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

    # Empty key span in a packed batch must yield zeros without NaN.
    with torch.inference_mode():
        k_empty = k.detach()[:, :7]
        v_empty = v.detach()[:, :7]
        empty_opts = dict(
            cu_seqlens_q=torch.tensor([0, 5, 12], dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, 0, 7], dtype=torch.int32),
            softcap=-1.0,
            sink=sink_arg,
        )
        actual_empty = backend.execute(q.detach(), k_empty, v_empty, **empty_opts)
        expected_empty = _torch_varlen_attention_with_sink(
            q.detach(),
            k_empty.repeat_interleave(2, dim=2),
            v_empty.repeat_interleave(2, dim=2),
            **empty_opts,
        )
    assert torch.isfinite(actual_empty).all()
    assert not actual_empty[:5].count_nonzero()
    torch.testing.assert_close(actual_empty, expected_empty, rtol=tol, atol=tol)

    # Malformed LSE return from upstream sageattn fails closed.
    monkeypatch.setattr(
        attention_backends,
        "_load_external_function",
        lambda *args, **kwargs: (lambda q_hnd, *_a, **_kw: (q_hnd, torch.zeros(1, q_hnd.shape[2]))),
    )
    with torch.inference_mode(), pytest.raises(RuntimeError, match="natural-log LSE"):
        backend.execute(q.detach(), k.detach(), v.detach(), **options)

    # Pipeline wiring attaches Magi2Sage2AttentionBackend for sage2 and still rejects sage.
    pipe = object.__new__(Magi2PreviewPipeline)
    pipe.model_config = SimpleNamespace(attention_backend="sage2")
    module = _attention_stub()
    pipe._configure_attention_backend(module)
    assert isinstance(module._mirai_attention_backend, Magi2Sage2AttentionBackend)
    pipe.model_config = SimpleNamespace(attention_backend="sage")
    with pytest.raises(ValueError, match="sink logits"):
        pipe._configure_attention_backend(module)


def test_preview_sage2_fails_closed_when_sageattention_unavailable() -> None:
    from types import SimpleNamespace

    backend = resolve_magi2_flex_attention(SimpleNamespace(attention_backend="sage2"))
    q, k, v, sink = _packed_inputs(heads_q=4, heads_kv=2, head_dim=16, tokens=12, sink_tokens=1, dtype=torch.bfloat16)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="unavailable"):
        backend.execute(
            q.detach(), k.detach(), v.detach(),
            cu_seqlens_q=CU_SEQLENS, cu_seqlens_k=CU_SEQLENS, softcap=-1.0, sink=sink.detach(),
        )


@pytest.mark.parametrize("capability, expected", [((8, 6), "reference"), ((9, 0), "fa3"), ((10, 0), "reference"), ((12, 0), "reference")])
@torch.inference_mode()
def test_preview_automatic_fa3_dispatch_is_hopper_only(monkeypatch, capability, expected):
    from types import SimpleNamespace

    from mirai.vendors.magi2_preview.model import magi2_preview as model

    query = SimpleNamespace(device=torch.device("cuda:0"))
    offsets = torch.tensor([0, 2], dtype=torch.int32)
    handler = VarlenHandler(offsets, offsets, 2, 2)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(model, "_HAS_MAGI2_FAST_ATTENTION", True)
    monkeypatch.setattr(model, "_torch_varlen_attention_with_sink", lambda *args, **kwargs: "reference")
    monkeypatch.setattr(model, "magi2_fa3_with_sink_cp", lambda *args, **kwargs: "fa3")
    assert flash_attn_with_sink(query, query, query, handler, offsets, -1.0, torch.zeros(1)) == expected


def test_magi2_paired_cfg_matches_batched_and_visits_each_layer_once(monkeypatch) -> None:
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.vendors.magi2_preview.common.magi2_config import (
        DataProxyConfig, MHCConfig, ModelConfig, MoEConfig,
    )
    from mirai.vendors.magi2_preview.model.magi2_preview import (
        MultiModalityRMSNorm, Transformer, TransformerBlock,
    )
    from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy
    from mirai.vendors.magi2_preview.pipeline.sampler import Magi2PreviewSampler

    monkeypatch.setenv("MAGI2_MHC_BACKEND", "torch")
    torch.manual_seed(42)
    model = Transformer.__new__(Transformer)
    torch.nn.Module.__init__(model)
    model.block = TransformerBlock(ModelConfig(
        num_layers=2, hidden_size=32, head_dim=16, num_heads_q=2,
        num_heads_kv=1, num_query_groups=1, mm_layers=[],
        mhc_config=MHCConfig(num_stream=2), moe_config=MoEConfig(moe_layers=[]),
    ))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.06)
    for layer in model.block.layers:
        monkeypatch.setattr(layer.mlp, "activation_func", layer.mlp.activation_func.__wrapped__)
    for norm in model.modules():
        if isinstance(norm, MultiModalityRMSNorm):
            original = type(norm)._forward_single_expert_torch_impl.__wrapped__
            monkeypatch.setattr(norm, "_forward_single_expert_torch_impl", original.__get__(norm))

    def prepare(x, coords, *_indices):
        rope = torch.cat((torch.zeros_like(coords[:, :1]).expand(-1, 8),
                          torch.ones_like(coords[:, :1]).expand(-1, 8)), dim=-1)
        return x[:, :32].repeat(1, 2), rope

    model.pre_adapter = prepare
    model.post_adapter = lambda x, *_indices: x[:, :32]
    model.eval()
    proxy_config = DataProxyConfig(time_channel_dim=0)
    proxy = Magi2DataProxy(proxy_config)
    sampler = Magi2PreviewSampler(model, proxy, "cpu", torch.bfloat16)
    inputs = sampler.prepare_model_input(
        latent=torch.randn(1, 32, 1, 2, 2),
        audio_latent=torch.randn(1, 2, 32),
        txt_feat=torch.randn(1, 3, 32),
        null_txt_feat=torch.randn(1, 1, 32),
        ref_audio_feat=torch.zeros(1, 0, 32),
    )
    pipeline = SimpleNamespace(transformer=model)
    with torch.inference_mode():
        reference = proxy.process_output(model(*proxy.process_input(inputs)))
        visits = []
        for index, layer in enumerate(model.block.layers):
            layer.register_forward_pre_hook(lambda _layer, _args, i=index: visits.append(("in", i)))
            layer.register_forward_hook(
                lambda _layer, _args, _output, i=index: visits.append(("out", i))
            )
        observed = Magi2PreviewPipeline._paired_preview_forward(
            pipeline, inputs, Magi2DataProxy(proxy_config), Magi2DataProxy(proxy_config)
        )
    assert visits == [("in", 0), ("out", 0), ("in", 1), ("out", 1)]
    for actual, expected in zip(observed, reference):
        torch.testing.assert_close(actual, expected)
    guidance = torch.tensor(3.0)
    for actual, expected in zip(
        sampler.cfg_velocity(observed, guidance, guidance),
        sampler.cfg_velocity(reference, guidance, guidance),
    ):
        torch.testing.assert_close(actual, expected)


def test_magi2_regional_mhc_matches_eager_with_attention_views(monkeypatch) -> None:
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.training.runtime.compilation import (
        CompilationPolicy,
        prepare_training_compilation,
    )
    from mirai.vendors.magi2_preview.common.magi2_config import MHCConfig, ModelConfig, MoEConfig
    from mirai.vendors.magi2_preview.model.magi2_preview import (
        ModalityDispatcher,
        MultiModalityRMSNorm,
        TransformerLayer,
    )

    monkeypatch.setenv("MAGI2_MHC_BACKEND", "torch")
    torch.manual_seed(97)
    config = ModelConfig(
        num_layers=1, hidden_size=32, head_dim=16, num_heads_q=2,
        num_heads_kv=1, num_query_groups=1, mm_layers=[],
        mhc_config=MHCConfig(num_stream=2),
        moe_config=MoEConfig(moe_layers=[]),
    )
    layer = TransformerLayer(config, 0)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.normal_(std=0.04)
    # Exercise Dynamo without requiring an Inductor build toolchain.
    for norm in layer.modules():
        if isinstance(norm, MultiModalityRMSNorm):
            original = type(norm)._forward_single_expert_torch_impl.__wrapped__
            monkeypatch.setattr(norm, "_forward_single_expert_torch_impl", original.__get__(norm))
    monkeypatch.setattr(layer.mlp, "activation_func", layer.mlp.activation_func.__wrapped__)

    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = SimpleNamespace(block=SimpleNamespace(layers=[layer]))
    compile_fn = torch.compile
    graphs = []

    def capture(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    monkeypatch.setattr(torch, "compile", lambda target, **kw: compile_fn(target, backend=capture, **kw))
    clones = [
        norm.register_forward_pre_hook(lambda _module, args: (args[0].clone(),))
        for norm in (layer.attention.q_norm, layer.attention.k_norm)
    ]
    cases = [torch.randn(tokens, 64, dtype=torch.bfloat16) for tokens in (5, 7)]

    def run(value):
        tokens = value.shape[0]
        x = value.detach().requires_grad_()
        offsets = torch.tensor([0, tokens], dtype=torch.int32)
        output = layer(
            x,
            torch.cat((torch.zeros(1, tokens, 8), torch.ones(1, tokens, 8)), dim=-1),
            VarlenHandler(offsets, offsets, tokens, tokens),
            ModalityDispatcher(torch.zeros(tokens, dtype=torch.int64), num_modalities=1),
            torch.tensor([tokens]),
        )
        loss = output.float().square().mean()
        gradients = torch.autograd.grad(loss, (x, layer.attention.sinks))
        return output.detach(), loss.detach(), *gradients

    expected = [run(value) for value in cases]
    for handle in clones:
        handle.remove()
    forward = layer.forward
    session = prepare_training_compilation(
        pipeline=pipeline, policy=CompilationPolicy(enabled=True, dynamic=True)
    )
    assert session.enabled, session.warning
    assert len(session.regions) == 3
    assert layer.forward == forward
    try:
        for value, reference in zip(cases, expected):
            for actual, wanted in zip(run(value), reference):
                torch.testing.assert_close(actual, wanted)
        assert len(graphs) >= 3
    finally:
        session.disable(warning="test complete")


@pytest.mark.parametrize("sink_tokens", (1, 2))
@pytest.mark.parametrize("softcap", (-1.0, 8.0))
@pytest.mark.parametrize("offsets", (CU_SEQLENS, torch.tensor([0, 12])))
def test_flex_matches_reference_outputs_and_every_gradient(
    softcap: float, sink_tokens: int, offsets: torch.Tensor, flex_grad_device: torch.device
) -> None:
    inputs = _packed_inputs(sink_tokens=sink_tokens, device=flex_grad_device)
    references = _cloned(inputs)

    observed = flex_varlen_attention_with_sink(
        *inputs[:3],
        cu_seqlens_q=offsets,
        cu_seqlens_k=offsets,
        softcap=softcap,
        sink=inputs[3],
    )
    expected = _torch_varlen_attention_with_sink(
        *references[:3],
        cu_seqlens_q=offsets,
        cu_seqlens_k=offsets,
        softcap=softcap,
        sink=references[3],
    )
    torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-5)

    observed.square().mean().backward()
    expected.square().mean().backward()
    for name, value, reference in zip("qkvs", inputs, references):
        assert value.grad is not None, f"{name} received no gradient"
        torch.testing.assert_close(value.grad, reference.grad, rtol=1e-5, atol=1e-5)


def test_document_mask_cache_tracks_offsets_and_accepts_grad_after_inference(flex_grad_device) -> None:
    cache = flex_module._document_block_mask
    cache.cache_clear()
    inputs = _packed_inputs(device=flex_grad_device)
    offsets = CU_SEQLENS.clone()

    def run(cu: torch.Tensor) -> torch.Tensor:
        return flex_varlen_attention_with_sink(
            *inputs[:3], cu_seqlens_q=cu, cu_seqlens_k=cu, softcap=8.0, sink=inputs[3]
        )

    with torch.inference_mode():
        expected = run(offsets)
    observed = run(offsets.clone())
    assert cache.cache_info().hits == 1
    torch.testing.assert_close(observed, expected)
    observed.sum().backward()
    offsets[1] = 7
    assert not torch.allclose(run(offsets), expected)
    assert cache.cache_info().misses == 2
    offsets = torch.tensor([0, 11])
    with pytest.raises(ValueError, match="end at the token count"):
        run(offsets)


def test_flex_matches_reference_in_bfloat16(flex_grad_device) -> None:
    inputs = _packed_inputs(dtype=torch.bfloat16, seed=41, device=flex_grad_device)
    references = _cloned(inputs)

    observed = flex_varlen_attention_with_sink(
        *inputs[:3],
        cu_seqlens_q=CU_SEQLENS,
        cu_seqlens_k=CU_SEQLENS,
        softcap=-1.0,
        sink=inputs[3],
    )
    expected = _torch_varlen_attention_with_sink(
        *references[:3],
        cu_seqlens_q=CU_SEQLENS,
        cu_seqlens_k=CU_SEQLENS,
        softcap=-1.0,
        sink=references[3],
    )
    assert observed.dtype is torch.bfloat16
    torch.testing.assert_close(observed, expected, rtol=3e-2, atol=3e-2)

    observed.float().square().mean().backward()
    expected.float().square().mean().backward()
    for name, value, reference in zip("qkvs", inputs, references):
        assert value.grad is not None, f"{name} received no gradient"
        torch.testing.assert_close(value.grad, reference.grad, rtol=5e-2, atol=5e-2)


def test_flex_matches_reference_for_grouped_query_attention(flex_grad_device) -> None:
    inputs = _packed_inputs(heads_q=4, heads_kv=2, seed=53, device=flex_grad_device)
    references = _cloned(inputs)

    observed = flex_varlen_attention_with_sink(
        *inputs[:3],
        cu_seqlens_q=CU_SEQLENS,
        cu_seqlens_k=CU_SEQLENS,
        softcap=-1.0,
        sink=inputs[3],
    )
    expected = _torch_varlen_attention_with_sink(
        *references[:3],
        cu_seqlens_q=CU_SEQLENS,
        cu_seqlens_k=CU_SEQLENS,
        softcap=-1.0,
        sink=references[3],
    )
    torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-5)

    observed.square().mean().backward()
    expected.square().mean().backward()
    for value, reference in zip(inputs, references):
        torch.testing.assert_close(value.grad, reference.grad, rtol=1e-5, atol=1e-5)


def test_sink_enters_the_denominator_unscaled_with_zero_value_contribution() -> None:
    """One query against two keys, checked against a hand-written softmax."""
    head_dim = 4
    scale = head_dim**-0.5
    query = torch.zeros(1, 3, 1, head_dim, dtype=torch.float64)
    key = torch.zeros(1, 3, 1, head_dim, dtype=torch.float64)
    value = torch.zeros(1, 3, 1, head_dim, dtype=torch.float64)
    # A single sample of three tokens; only the first query is inspected.
    query[0, 0, 0, 0] = 1.0
    key[0, 0, 0, 0] = 2.0
    key[0, 1, 0, 0] = -1.0
    key[0, 2, 0, 0] = 0.5
    value[0, 0, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    value[0, 1, 0] = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    value[0, 2, 0] = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    sink = torch.tensor([[0.75]], dtype=torch.float32)
    cu = torch.tensor([0, 3], dtype=torch.int32)

    observed = flex_varlen_attention_with_sink(
        query,
        key,
        value,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        softcap=-1.0,
        sink=sink,
    )

    logits = [2.0 * scale, -1.0 * scale, 0.5 * scale]
    weights = [math.exp(logit) for logit in logits]
    # The sink logit is not multiplied by the head-dim scale and carries no value.
    denominator = sum(weights) + math.exp(0.75)
    expected = torch.tensor(
        [weights[0], weights[1], weights[2], 0.0], dtype=torch.float64
    ) / denominator
    # FlexAttention accumulates in float32 even for a float64 request, so the
    # agreement bound is float32 rather than the input dtype.
    torch.testing.assert_close(observed[0, 0], expected, rtol=1e-6, atol=1e-6)


def test_absent_sink_reduces_to_plain_varlen_attention() -> None:
    inputs = tuple(tensor.detach() for tensor in _packed_inputs(seed=61)[:3])
    empty = torch.zeros(0, 4, dtype=torch.float32)

    observed = flex_varlen_attention_with_sink(
        *inputs,
        cu_seqlens_q=CU_SEQLENS,
        cu_seqlens_k=CU_SEQLENS,
        softcap=-1.0,
        sink=empty,
    )
    expected = _torch_varlen_attention_with_sink(
        *inputs,
        cu_seqlens_q=CU_SEQLENS,
        cu_seqlens_k=CU_SEQLENS,
        softcap=-1.0,
        sink=None,
    )
    torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-5)


def test_packed_samples_never_share_attention_mass() -> None:
    """A token of sample A must not read values that only sample B carries."""
    head_dim = 8
    tokens = 12
    cu = CU_SEQLENS
    query = torch.zeros(1, tokens, 1, head_dim, dtype=torch.float64)
    key = torch.zeros(1, tokens, 1, head_dim, dtype=torch.float64)
    value = torch.zeros(1, tokens, 1, head_dim, dtype=torch.float64)
    # Every key in the second sample is a far better match than any key in the
    # first, so leaked attention would dominate the first sample's output.
    key[0, :5, 0, 0] = 1.0
    key[0, 5:, 0, 0] = 40.0
    query[0, :, 0, 0] = 1.0
    value[0, :5, 0, 0] = 1.0
    value[0, 5:, 0, 1] = 1.0
    sink = torch.zeros(1, 1, dtype=torch.float32)

    observed = flex_varlen_attention_with_sink(
        query,
        key,
        value,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        softcap=-1.0,
        sink=sink,
    )
    assert observed[:5, 0, 1].abs().max().item() == 0.0
    assert observed[:5, 0, 0].min().item() > 0.0
    assert observed[5:, 0, 0].abs().max().item() == 0.0
    assert observed[5:, 0, 1].min().item() > 0.0


def test_document_ids_reject_inconsistent_cumulative_lengths() -> None:
    assert flex_document_ids(CU_SEQLENS, total=12).tolist() == [0] * 5 + [1] * 7
    with pytest.raises(ValueError, match="must start at 0"):
        flex_document_ids(torch.tensor([0, 5, 12], dtype=torch.int32), total=13)


def test_attached_backend_is_used_in_grad_mode_and_absence_is_the_reference(flex_grad_device) -> None:
    inputs = _packed_inputs(seed=73, device=flex_grad_device)
    references = _cloned(inputs)
    handler = VarlenHandler(
        cu_seqlens_q=CU_SEQLENS,
        cu_seqlens_k=CU_SEQLENS,
        max_seqlen_q=7,
        max_seqlen_k=7,
    )
    split_sizes = torch.tensor([12], dtype=torch.int32)

    assert torch.is_grad_enabled()
    routed = flash_attn_with_sink(
        *inputs[:3],
        handler,
        split_sizes,
        -1.0,
        inputs[3],
        Magi2FlexAttentionBackend(),
    )
    unrouted = flash_attn_with_sink(
        *references[:3],
        handler,
        split_sizes,
        -1.0,
        references[3],
    )
    torch.testing.assert_close(routed, unrouted, rtol=1e-5, atol=1e-5)

    routed.square().mean().backward()
    unrouted.square().mean().backward()
    for value, reference in zip(inputs, references):
        torch.testing.assert_close(value.grad, reference.grad, rtol=1e-5, atol=1e-5)


def test_tiled_packed_traffic_counts_nonempty_document_tiles():
    from mirai.core.models.magi2_preview.tiled_attention import Magi2TiledAttentionBackend

    q = torch.empty(1, 7, 4, 8)
    k = torch.empty(1, 10, 2, 8, dtype=torch.bfloat16)
    backend = Magi2TiledAttentionBackend(3)
    cost = backend.estimate_traffic(
        q, k, k, cu_seqlens_q=torch.tensor([0, 5, 5, 7]), cu_seqlens_k=torch.tensor([0, 4, 9, 10]),
    )
    assert cost == dict(
        tiles_per_pass=5, kv_read_bytes_per_pass=9 * 64, kv_reread_bytes_per_pass=4 * 64,
        largest_score_tile_bytes=4 * 4 * 3 * 3, saved_output_and_lse_bytes=4 * 7 * 4 * 9,
    )
    for bad in ([1, 7], [0, 5, 3, 7], [0, 6], [0, 1, 7]):
        with pytest.raises(ValueError):
            backend.execute(q, k, k, cu_seqlens_q=torch.tensor(bad), cu_seqlens_k=torch.tensor([0, 10]),
                            softcap=0, sink=None)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("window", [(1, 1, 2), (1, 1, 1, 0.25, 0.00001), (1, 1, 1, 1., 0.9)])
def test_training_window_matches_masked_loss_and_gradients(device, window):
    from mirai.core.models.basa_attention import BasaLayout, BasaPolicy, BasaSample, basa_reference_mask
    from mirai.core.models.magi2_preview.tiled_attention import Magi2TiledAttentionBackend

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(38)
    ids = torch.arange(20, device=device)
    layout = BasaLayout(tuple(BasaSample(ids[i:i+8], ids[i+8:i+10], ids[i+8:i+10], (2, 1, 4))
                              for i in (0, 10)), 20)
    q, k, v = [torch.randn(1, 20, h, 8, device=device).mul_(0.25).requires_grad_() for h in (4, 2, 2)]
    sink = torch.randn(2, 4, device=device, requires_grad=True)
    actual = Magi2TiledAttentionBackend(3).execute_windows(
        q, k, v, layout=layout, window=window, layer=1, softcap=1.3, sink=sink)
    shape = (2, 1, 4) if len(window) == 5 and window[3] == 1 else window[:3]
    mask = basa_reference_mask(layout, BasaPolicy(mode="basa", window=shape), 1, device=device)
    scores = torch.einsum("qhd,khd->hqk", q[0], k[0].repeat_interleave(2, 1)) / (8 ** 0.5)
    scores = (1.3 * torch.tanh(scores / 1.3)).masked_fill(~mask, -torch.inf)
    prob = torch.cat((scores, sink.T[:, None].expand(-1, 20, -1)), -1).softmax(-1)
    expected = torch.einsum("hqk,khd->qhd", prob[:, :, :20], v[0].repeat_interleave(2, 1))
    torch.testing.assert_close(actual, expected)
    target = torch.randn_like(expected)
    losses = [(out - target).square().sum() for out in (actual, expected)]
    torch.testing.assert_close(*losses)
    gradients = [torch.autograd.grad(loss, (q, k, v, sink)) for loss in losses]
    for candidate, reference in zip(*gradients):
        torch.testing.assert_close(candidate, reference, atol=2e-6, rtol=2e-5)


def test_training_window_saves_only_one_copy_of_each_visual_index():
    from torch.utils.checkpoint import checkpoint
    from mirai.core.models.basa_attention import BasaLayout, BasaSample
    from mirai.core.models.magi2_preview.tiled_attention import Magi2TiledAttentionBackend

    ids = torch.arange(72)
    sample = BasaSample(ids[:64], ids[64:], ids[64:], (4, 4, 4))
    layout = BasaLayout((sample,), 72)
    q, k, v = [torch.randn(1, 72, h, 4, requires_grad=True) for h in (4, 2, 2)]

    def run(x, y, z):
        return Magi2TiledAttentionBackend(16).execute_windows(
            x, y, z, layout=layout, window=(1, 2, 2, 0.75, 0.99), layer=0, softcap=0, sink=None)

    saved = []

    def pack(tensor):
        if tensor.dtype == torch.long:
            saved.append(tensor.numel())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        output = run(q, k, v)
    assert sum(saved) == 64 + 2 * 8
    grads = torch.autograd.grad(output.square().sum(), (q, k, v))
    replay = checkpoint(run, q, k, v, use_reentrant=False)
    torch.testing.assert_close(output, replay)
    torch.testing.assert_close(grads, torch.autograd.grad(replay.square().sum(), (q, k, v)))


def test_tiled_packed_pipeline_selection():
    from types import SimpleNamespace
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.models.magi2_preview.tiled_attention import Magi2TiledAttentionBackend

    pipe = object.__new__(Magi2PreviewPipeline)
    pipe.model_config = SimpleNamespace(attention_backend="auto")
    module = _attention_stub()
    pipe._attention_tile_size = 64
    pipe._configure_attention_backend(module)
    assert module._mirai_attention_backend == Magi2TiledAttentionBackend(64)
    with pytest.raises(ValueError, match="attention_tile_size"):
        pipe.configure_sparse_attention(SimpleNamespace(mode="basa"))
    pipe.model_config.attention_backend = "flex"
    with pytest.raises(ValueError, match="attention_tile_size"):
        pipe._configure_attention_backend(module)
    pipe.model_config.attention_backend = "auto"
    pipe._sampler_graph_mode = "required"
    with pytest.raises(ValueError, match="attention_tile_size"):
        pipe._configure_attention_backend(module)
    pipe._attention_tile_size = 0
    pipe._configure_attention_backend(module)
    assert module._mirai_attention_backend is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tiled_packed_autocast_empty_keys_and_large_sink(device):
    from mirai.core.models.magi2_preview.tiled_attention import Magi2TiledAttentionBackend

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(101)
    q, k, v = [
        torch.randn(1, n, 2, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
        for n in (10, 7, 7)
    ]
    sink = torch.tensor([[1000., -3.], [999., 2.]], device=device, requires_grad=True)
    options = dict(cu_seqlens_q=torch.tensor([0, 3, 10]), cu_seqlens_k=torch.tensor([0, 0, 7]),
                   softcap=1.5, sink=sink)
    reference = _torch_varlen_attention_with_sink(q, k, v, **options)
    with torch.autocast(device, dtype=torch.bfloat16):
        actual = Magi2TiledAttentionBackend(4).execute(q, k, v, **options)
    assert actual.dtype == reference.dtype and not actual[:3].count_nonzero()
    torch.testing.assert_close(actual, reference)
    grads = [torch.autograd.grad(out.float().square().mean(), (q, k, v, sink)) for out in (actual, reference)]
    for result, target in zip(*grads, strict=True):
        torch.testing.assert_close(result, target, atol=1e-6, rtol=0.01)


def test_attachment_covers_every_attention_module_and_clears_back_to_default() -> None:
    module = _attention_stub()
    transformer = torch.nn.Module()
    transformer.block = module

    backend = Magi2FlexAttentionBackend()
    assert attach_flex_attention_backend(transformer, backend) == 1
    assert module._mirai_attention_backend is backend
    assert attach_flex_attention_backend(transformer, None) == 1
    assert module._mirai_attention_backend is None


def test_attachment_without_any_attention_layer_fails_explicitly() -> None:
    with pytest.raises(Magi2FlexAttentionUnsupported, match="matched no MAGI-2"):
        attach_flex_attention_backend(torch.nn.Module(), Magi2FlexAttentionBackend())


def test_config_surface_selects_flex_only_when_requested() -> None:
    assert normalize_attention_backend("flex") == "flex"

    class _ModelConfig:
        def __init__(self, backend: str) -> None:
            self.attention_backend = backend

    assert resolve_magi2_flex_attention(_ModelConfig("auto")) is None
    assert resolve_magi2_flex_attention(_ModelConfig("flash3")) is None
    assert isinstance(
        resolve_magi2_flex_attention(_ModelConfig("Flex")), Magi2FlexAttentionBackend
    )


def test_unavailable_flex_backend_is_reported_rather_than_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mirai.core.models.magi2_preview.flex_attention as flex_module
    from mirai.core.models.attention_backends import AttentionBackendStatus

    monkeypatch.setattr(
        flex_module,
        "attention_backend_status",
        lambda name, **kwargs: AttentionBackendStatus(
            name, False, "missing test flex lowering", None
        ),
    )
    with pytest.raises(Magi2FlexAttentionUnsupported, match="missing test flex lowering"):
        validate_flex_attention_support()


def test_flex_is_registered_and_available_on_the_local_device() -> None:
    status = attention_backend_status("flex", device=torch.device("cpu"), varlen=True)
    assert status.available
    assert status.reason == "PyTorch FlexAttention"


def test_mismatched_sink_head_count_fails_explicitly() -> None:
    query, key, value, _ = _packed_inputs(seed=83)
    with pytest.raises(Magi2FlexAttentionUnsupported, match="heads"):
        flex_varlen_attention_with_sink(
            query,
            key,
            value,
            cu_seqlens_q=CU_SEQLENS,
            cu_seqlens_k=CU_SEQLENS,
            softcap=-1.0,
            sink=torch.randn(1, 3),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required.")
def test_cuda_flex_matches_reference_outputs_and_gradients() -> None:
    device = torch.device("cuda:0")
    inputs = [
        tensor.detach().to(device).requires_grad_(True)
        for tensor in _packed_inputs(head_dim=64, dtype=torch.bfloat16, seed=97)[:3]
    ]
    sink = torch.randn(1, 4, device=device, dtype=torch.float32, requires_grad=True)
    inputs.append(sink)
    references = _cloned(tuple(inputs))
    cu = CU_SEQLENS.to(device)

    observed = flex_varlen_attention_with_sink(
        *inputs[:3],
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        softcap=-1.0,
        sink=inputs[3],
        compile_kernel=False,
        compile_block_mask=False,
    )
    expected = _torch_varlen_attention_with_sink(
        *references[:3],
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        softcap=-1.0,
        sink=references[3],
    )
    torch.testing.assert_close(observed, expected, rtol=3e-2, atol=3e-2)

    observed.float().square().mean().backward()
    expected.float().square().mean().backward()
    for value, reference in zip(inputs, references):
        torch.testing.assert_close(value.grad, reference.grad, rtol=5e-2, atol=5e-2)


def _attention_stub() -> torch.nn.Module:
    """Build a vendored ``Attention`` module without its heavy weight tensors."""
    from mirai.vendors.magi2_preview.model.magi2_preview import Attention

    module = Attention.__new__(Attention)
    torch.nn.Module.__init__(module)
    module._mirai_attention_backend = None
    return module


@pytest.mark.parametrize("with_lse", [False, True])
def test_sage_host_offsets_and_packed_views(monkeypatch, with_lse):
    from mirai.core.models import attention_backends as attention

    monkeypatch.setattr(attention, "_require_backend", lambda *a, **kw: None)
    x = torch.randn(5, 2, 128, dtype=torch.float16)[..., ::2]
    offsets = torch.tensor([0, 2, 5])
    seen = []

    def kernel(q, k, v, **kwargs):
        seen.append(tuple(t.untyped_storage().data_ptr() for t in (q, k, v)))
        if with_lse:
            return q + k + v, q.float().sum(-1)
        return q + k + v

    monkeypatch.setattr(attention, "_load_external_function", lambda *a, **kw: kernel)
    with pytest.raises(ValueError):
        attention._sage_offsets(torch.tensor([0, 4, 3, 5]), x, 5)
    monkeypatch.setattr(torch.Tensor, "tolist", lambda t: pytest.fail("unexpected offsets read"))
    kwargs = dict(cu_seqlens_q=offsets, cu_seqlens_k=offsets, host_offsets_q=(0, 2, 5), host_offsets_k=(0, 2, 5))
    if with_lse:
        actual, lse = attention.sage2_varlen_with_lse(x, x, x, **kwargs)
        torch.testing.assert_close(lse, x.float().sum(-1))
    else:
        actual = attention.dispatch_varlen_attention(
            x, x, x, max_seqlen_q=3, max_seqlen_k=3, backend="sage2", **kwargs,
        )
    assert seen[0] == seen[1]
    torch.testing.assert_close(actual, x + x + x)
