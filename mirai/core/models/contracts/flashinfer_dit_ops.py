"""Reference and opt-in device contracts for FlashInfer DiT operators."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import ConfigError, InferenceConfig, ModelConfig, TrainingConfig
from mirai.core.models import attention_backends as attention
from mirai.core.models import flashinfer_dit_ops as dit


def test_residual_reference_preserves_modulation_and_gradients():
    torch.manual_seed(1)
    x = torch.randn(1, 2, 8, requires_grad=True)
    residual = torch.randn_like(x, requires_grad=True)
    gate, scale, shift = (torch.randn_like(x) for _ in range(3))
    p = dit.ResidualAdaLN(x, residual, gate, scale, shift)
    actual_residual, actual_norm = dit.residual_adaln_reference(p)
    expected_residual = residual + x * gate
    expected_norm = F.layer_norm(expected_residual, (8,), eps=p.eps) * (1 + scale) + shift
    torch.testing.assert_close(actual_residual, expected_residual)
    torch.testing.assert_close(actual_norm, expected_norm)
    loss = actual_norm.square().sum()
    expected_loss = expected_norm.square().sum()
    for actual, expected in zip(torch.autograd.grad(loss, (x, residual), retain_graph=True),
                                torch.autograd.grad(expected_loss, (x, residual))):
        torch.testing.assert_close(actual, expected)


def test_qk_rope_reference_uses_across_head_norm_and_grid_positions():
    layout = dit.QKRopeLayout((1, 1, 2), (24, 20, 20), 2, 1, 1, 64)
    qkv = torch.randn(1, 2, 256)
    qw, kw = torch.ones(128), torch.ones(64)
    q, k, v = dit.qk_rope_reference(qkv, qw, kw, layout)
    q0 = qkv[0, 0, :128]
    torch.testing.assert_close(q[0, 0].flatten(), q0 * torch.rsqrt(q0.square().mean() + layout.eps))
    torch.testing.assert_close(v.flatten(2), qkv[..., 192:])
    assert not torch.equal(q[0, 1, :, -2:], qkv[0, 1, :128].reshape(2, 64)[:, -2:])
    with pytest.raises(ValueError, match="geometry"):
        dit.QKRopeLayout((1, 1, 2), (24, 20, 18), 2, 1, 1, 64).validate(qkv, qw, kw)


@pytest.mark.parametrize("text_count", [0, 3])
def test_lingbot_headwise_grid_preserves_positions_and_fp32_weight_reference(text_count):
    from mirai.vendors.lingbot_video import transformer_lingbot_video as lingbot

    torch.manual_seed(17)
    grid = lingbot.LingBotVideoQKRopeGrid((2, 3, 4), (16, 24, 24), 256.0)
    count = 24 + text_count
    q = torch.randn(1, count, 3, 64, dtype=torch.bfloat16)
    q[:, :, 1] *= 3
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    norm_q, norm_k = lingbot.LingBotVideoRMSNorm(64), lingbot.LingBotVideoRMSNorm(64)
    rope = lingbot.LingBotVideoRotaryEmbedding(grid.channels, (32, 32, 32), grid.base)
    rotary = rope(lingbot.make_joint_position_ids(text_count, *grid.patches, q.device)).unsqueeze(0)
    with torch.no_grad():
        norm_q.weight.copy_(torch.linspace(0.85, 1.15, 64))
        norm_k.weight.copy_(torch.linspace(1.13, 0.87, 64))
        assert not torch.equal(norm_q.weight, norm_q.weight.bfloat16().float())
        expected_q = lingbot.apply_rotary_emb(norm_q(q), rotary)
        expected_k = lingbot.apply_rotary_emb(norm_k(k), rotary)
        with mock.patch.object(dit, "qk_rope_flashinfer", wraps=dit.qk_rope_reference) as fused:
            actual_q, actual_k = lingbot._flashinfer_grid_qk(q, k, v, rotary, grid, norm_q, norm_k)
        packed, qw, kw, layout = fused.call_args.args
        assert packed.shape == (3, 24, 3 * 64)
        assert qw.dtype == kw.dtype == torch.bfloat16
        assert (layout.heads_q, layout.heads_k, layout.heads_v) == (1, 1, 1)
    torch.testing.assert_close(actual_q, expected_q, atol=0.05, rtol=0.03)
    torch.testing.assert_close(actual_k, expected_k, atol=0.05, rtol=0.03)
    if text_count:
        assert torch.equal(actual_q[:, 24:], expected_q[:, 24:])
        assert torch.equal(actual_k[:, 24:], expected_k[:, 24:])


def test_lingbot_qk_rope_gate_defaults_off_and_cpu_falls_back():
    from mirai.vendors.lingbot_video import transformer_lingbot_video as lingbot

    assert InferenceConfig().flashinfer_dit_ops is False
    assert TrainingConfig.from_dict({"inference": {"flashinfer_dit_ops": True}}).inference.flashinfer_dit_ops
    with pytest.raises(ConfigError, match="boolean"):
        TrainingConfig.from_dict({"inference": {"flashinfer_dit_ops": "false"}})
    attn = lingbot.LingBotVideoAttention(128, 2, 1e-6, False, False).eval()
    x = torch.randn(1, 5, 128)
    grid = lingbot.LingBotVideoQKRopeGrid((1, 2, 2), (16, 24, 24), 256.0)
    rope = lingbot.LingBotVideoRotaryEmbedding(grid.channels, (16, 16, 16), grid.base)
    rotary = rope(lingbot.make_joint_position_ids(1, *grid.patches, x.device)).unsqueeze(0)
    with torch.no_grad(), mock.patch.object(lingbot, "_flashinfer_grid_qk") as fused:
        expected = attn(x, rotary, qk_rope_grid=grid)
        lingbot.set_lingbot_video_runtime_options(attn, lingbot.LingBotVideoRuntimeOptions(
            inference_flashinfer_qk_rope=True))
        actual = attn(x, rotary, qk_rope_grid=grid)
    fused.assert_not_called()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("enabled", [False, True])
def test_inference_config_reaches_lingbot_attention(enabled):
    import mirai.core.inference.session as session_module
    from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
    from mirai.vendors.lingbot_video import transformer_lingbot_video as lingbot

    cfg = TrainingConfig.from_dict({"inference": {"flashinfer_dit_ops": enabled}})
    attn = lingbot.LingBotVideoAttention(128, 2, 1e-6, False, False)
    pipeline = mock.Mock(spec=LingBotVideoPipeline)
    pipeline.transformer = attn
    pipeline._runtime_options = lingbot.LingBotVideoRuntimeOptions()
    pipeline._refiner = None
    pipeline.configure_flashinfer_dit_ops.side_effect = lambda: LingBotVideoPipeline.configure_flashinfer_dit_ops(pipeline)
    trainer = SimpleNamespace(pipeline=pipeline, weight_residency_strategy="disabled")
    with mock.patch.object(session_module, "register_builtin_components"), \
            mock.patch.object(session_module, "load_runtime_config", return_value=(cfg, [])), \
            mock.patch.object(session_module, "emit_runtime_policy_notes"), \
            mock.patch.object(session_module, "Trainer", return_value=trainer), \
            mock.patch.object(session_module, "resolve_inference_mode", return_value="native"), \
            mock.patch.object(session_module, "configure_inference_weight_residency", return_value=None), \
            mock.patch.object(session_module, "configure_inference_refiner_weight_residency", return_value=False):
        session_module.InferenceSession.from_config(
            "unused", place_on_device=False, device_fn=lambda: torch.device("cpu"),
            dtype_fn=lambda _: torch.float32,
        )
    assert lingbot._runtime_options(attn).inference_flashinfer_qk_rope is enabled
    assert pipeline.configure_flashinfer_dit_ops.call_count == int(enabled)


def test_other_native_families_reject_flashinfer_dit_ops():
    from mirai.core.models.agnes_video.pipeline import AgnesVideoPipeline
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.models.native_video import NativeVideoPipeline

    for family in (AgnesVideoPipeline, Magi2PreviewPipeline):
        assert family.configure_flashinfer_dit_ops is NativeVideoPipeline.configure_flashinfer_dit_ops
        with pytest.raises(ValueError, match="does not support"):
            family.configure_flashinfer_dit_ops(SimpleNamespace())


def test_packed_reference_is_segment_local_and_accepts_empty_segments():
    q = torch.randn(5, 2, 4)
    k, v = torch.randn_like(q), torch.randn_like(q)
    actual = dit.packed_attention_reference(q, k, v, (0, 2, 2, 5))
    expected = torch.cat([F.scaled_dot_product_attention(
        q[a:b].transpose(0, 1), k[a:b].transpose(0, 1), v[a:b].transpose(0, 1)
    ).transpose(0, 1) for a, b in ((0, 2), (2, 5))])
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="cumulative"):
        dit.packed_attention_reference(q, k, v, (0, 3, 2, 5))


def test_h3_reference_index_guard_and_order():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    p = dit.H3MLPInputs(x, torch.ones(2), torch.zeros(1, 2), torch.zeros(1, 2),
                        torch.tensor([0, -1]), torch.ones(1, 2), torch.ones_like(x))
    fc1 = torch.tensor([[1., 0.], [0., 1.], [2., 0.], [0., 3.]])
    fc2 = torch.eye(2)
    out = dit.h3_mlp_reference(p, fc1, fc2)
    n = x[0] * torch.rsqrt(x[0].square().mean() + p.eps)
    torch.testing.assert_close(out[0], 1 + F.silu(n) * n * torch.tensor([2., 3.]))
    torch.testing.assert_close(out[1], p.residual[1])
    with pytest.raises(ValueError, match="semantic recipe"):
        dit.prepare_h3_nvfp4(torch.empty(1), torch.empty(1), recipe="other",
                             fc1_global_scale=1, fc2_global_scale=1)


def test_explicit_dispatch_checks_semantics_and_reuses_offsets():
    assert ModelConfig().attention_backend == "auto"
    q = torch.randn(4, 2, 128, dtype=torch.bfloat16)
    lengths = torch.tensor([0, 1, 4], dtype=torch.int32)
    called = mock.Mock(return_value=q)
    api = SimpleNamespace(minimax_h3_sm120_varlen_attention_nvfp4=called)
    with mock.patch.object(dit, "_api", return_value=api):
        result = attention.dispatch_varlen_attention(q, q, q, cu_seqlens_q=lengths,
            cu_seqlens_k=lengths, max_seqlen_q=3, max_seqlen_k=3,
            backend="flashinfer_nvfp4_sm120", self_attention=True)
        assert result is q
        assert called.call_args.kwargs["cu_seqlens_host"] == (0, 1, 4)
    with pytest.raises(ValueError, match="explicit self-attention"):
        attention.dispatch_varlen_attention(q, q, q, cu_seqlens_q=lengths,
            cu_seqlens_k=lengths, max_seqlen_q=3, max_seqlen_k=3,
            backend="flashinfer_nvfp4_sm120")
    with pytest.raises(ValueError, match="maskless"):
        attention.dispatch_attention(q.unsqueeze(0), q.unsqueeze(0), q.unsqueeze(0),
            attn_mask=torch.ones(1), backend="flashinfer_nvfp4_sm120", self_attention=True)
    with pytest.raises(ValueError, match="equal contiguous"):
        dit.packed_attention_flashinfer(q, q[:, :1], q[:, :1], lengths, lengths,
                                        max_seqlen_q=3, max_seqlen_k=3)
    with pytest.raises(ValueError, match="segment boundaries"):
        dit.packed_attention_flashinfer(q, q, q, lengths, torch.tensor([0, 2, 4], dtype=torch.int32),
                                        max_seqlen_q=3, max_seqlen_k=3)


def test_lingbot_self_attention_dispatch_reaches_selected_operation():
    from mirai.vendors.lingbot_video.native_compat import dispatch_attention_fn
    q = torch.randn(1, 4, 2, 128, dtype=torch.bfloat16)
    called = mock.Mock(return_value=q.reshape(4, 2, 128))
    with mock.patch.object(dit, "_api", return_value=SimpleNamespace(
            minimax_h3_sm120_varlen_attention_nvfp4=called)):
        result = dispatch_attention_fn(q, q, q, backend="flashinfer_nvfp4_sm120")
    assert result.shape == q.shape
    assert called.call_count == 1


def test_capability_is_exact_sm120_before_import():
    with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
        "torch.cuda.get_device_capability", return_value=(12, 1)
    ), mock.patch.object(dit, "_api") as loader:
        status = attention.attention_backend_status(
            "flashinfer_nvfp4_sm120", device=torch.device("cuda:0"), varlen=True)
    assert not status.available and "12.0" in status.reason
    loader.assert_not_called()


def test_magi_rejects_sink_incompatible_backend():
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    holder = SimpleNamespace(model_config=SimpleNamespace(attention_backend="flashinfer_nvfp4_sm120"))
    with pytest.raises(ValueError, match="sink logits"):
        Magi2PreviewPipeline._configure_attention_backend(holder, object())


def _sm120_gpu(selector: str) -> torch.device:
    if os.environ.get(selector) != "1":
        pytest.skip(f"set {selector}=1 for the explicit SM120 contract")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    pytest.importorskip("flashinfer")
    return torch.device("cuda")


@pytest.mark.parametrize("text_count", [0, 3])
def test_sm120_lingbot_attention_qk_rope_matches_native_under_autocast(text_count):
    from mirai.vendors.lingbot_video import transformer_lingbot_video as lingbot

    device = _sm120_gpu("MIRAI_RUN_FLASHINFER_DIT_GPU")
    torch.manual_seed(29)
    attn = lingbot.LingBotVideoAttention(256, 2, 1e-6, False, False).to(
        device=device, dtype=torch.bfloat16).eval()
    attn.norm_q.float()
    attn.norm_k.float()
    grid = lingbot.LingBotVideoQKRopeGrid((2, 3, 4), (32, 48, 48), 256.0)
    x = torch.randn(1, 24 + text_count, 256, device=device, dtype=torch.bfloat16)
    rope = lingbot.LingBotVideoRotaryEmbedding(grid.channels, (32, 32, 32), grid.base)
    rotary = rope(lingbot.make_joint_position_ids(text_count, *grid.patches, device)).unsqueeze(0)
    captured = []

    def capture(q, k, v, **kwargs):
        captured.append((q.detach().clone(), k.detach().clone(), v.detach().clone()))
        return q + k + v

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        attn.norm_q.weight.copy_(torch.linspace(0.85, 1.15, 128, device=device))
        attn.norm_k.weight.copy_(torch.linspace(1.13, 0.87, 128, device=device))
        assert not torch.equal(attn.norm_q.weight, attn.norm_q.weight.bfloat16().float())
        with mock.patch.object(lingbot, "dispatch_attention_fn", side_effect=capture):
            expected = attn(x, rotary, qk_rope_grid=grid)
            lingbot.set_lingbot_video_runtime_options(attn, lingbot.LingBotVideoRuntimeOptions(
                inference_flashinfer_qk_rope=True))
            with mock.patch.object(lingbot, "_flashinfer_grid_qk", wraps=lingbot._flashinfer_grid_qk) as fused:
                actual = attn(x, rotary, qk_rope_grid=grid)
            assert fused.call_count == 1
    native_q, native_k, native_v = captured[0]
    actual_q, actual_k, actual_v = captured[1]
    torch.testing.assert_close(actual_q, native_q, atol=0.06, rtol=0.04)
    torch.testing.assert_close(actual_k, native_k, atol=0.06, rtol=0.04)
    assert torch.equal(actual_v, native_v)
    if text_count:
        assert torch.equal(actual_q[:, 24:], native_q[:, 24:])
        assert torch.equal(actual_k[:, 24:], native_k[:, 24:])
    torch.testing.assert_close(actual, expected, atol=0.1, rtol=0.05)

    with torch.enable_grad(), mock.patch.object(lingbot, "_flashinfer_grid_qk") as fused:
        with mock.patch.object(lingbot, "dispatch_attention_fn", side_effect=capture):
            attn(x, rotary, qk_rope_grid=grid)
    fused.assert_not_called()


def test_sm120_nvfp4_attention_and_bf16_norm_rope():
    device = _sm120_gpu("MIRAI_RUN_FLASHINFER_DIT_GPU")
    torch.manual_seed(2)
    q = torch.randn(7, 2, 128, device=device, dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    offsets = torch.tensor([0, 3, 7], device=device, dtype=torch.int32)
    layout = dit.QKRopeLayout((1, 2, 2), (44, 42, 42), 2, 2, 2, 128)
    qkv = torch.randn(1, 4, 768, device=device, dtype=torch.bfloat16)
    weight = torch.ones(256, device=device, dtype=torch.bfloat16)
    temb = torch.randn(1, 4, 6, 3072, device=device, dtype=torch.bfloat16)
    x = torch.randn(1, 4, 3072, device=device, dtype=torch.bfloat16)
    p = dit.ResidualAdaLN(x, torch.randn_like(x), *(temb[:, :, i, :] for i in range(3)))
    with torch.no_grad():
        actual = dit.packed_attention_flashinfer(q, k, v, offsets, offsets, max_seqlen_q=4, max_seqlen_k=4)
        expected = dit.packed_attention_reference(q, k, v, (0, 3, 7))
        actual_qkv = dit.qk_rope_flashinfer(qkv, weight, weight, layout)
        expected_qkv = dit.qk_rope_reference(qkv, weight, weight, layout)
        actual_norm, expected_norm = dit.residual_adaln_flashinfer(p), dit.residual_adaln_reference(p)
    torch.testing.assert_close(actual, expected, atol=1.0, rtol=0.1)
    for candidate, reference in zip(actual_qkv, expected_qkv):
        torch.testing.assert_close(candidate, reference, atol=0.1, rtol=0.02)
    for candidate, reference in zip(actual_norm, expected_norm):
        torch.testing.assert_close(candidate, reference, atol=0.1, rtol=0.02)


def test_sm120_h3_mlp_exact_pack():
    device = _sm120_gpu("MIRAI_RUN_FLASHINFER_H3_MLP_GPU")
    torch.manual_seed(3)
    recipe = "minimax_h3_rms_adaln_swiglu_gate_up_v1"
    fc1 = torch.randn(28672, 5376, device=device, dtype=torch.bfloat16) * 0.01
    fc2 = torch.randn(5376, 14336, device=device, dtype=torch.bfloat16) * 0.01
    x = torch.randn(2, 5376, device=device, dtype=torch.bfloat16)
    table = torch.zeros(1, 5376, device=device, dtype=torch.bfloat16)
    p = dit.H3MLPInputs(x, torch.ones(5376, device=device, dtype=torch.bfloat16), table, table,
                        torch.zeros(2, device=device, dtype=torch.int64), torch.ones_like(table), torch.zeros_like(x))
    a_scale = torch.tensor([100.0], device=device)
    y_scale = torch.tensor([100.0], device=device)
    workspace = dit.H3MLPWorkspace(
        out=torch.empty_like(x), a_q=torch.empty((2, 2688), device=device, dtype=torch.uint8),
        a_sf=torch.empty((2, 336), device=device, dtype=torch.uint8),
        y_q=torch.empty((2, 7168), device=device, dtype=torch.uint8),
        y_sf=torch.empty((2, 896), device=device, dtype=torch.uint8),
        flags=torch.empty((1,), device=device, dtype=torch.int32),
    )
    with torch.no_grad():
        pack = dit.prepare_h3_nvfp4(fc1, fc2, recipe=recipe, fc1_global_scale=100., fc2_global_scale=100.)
        candidate = dit.h3_mlp_flashinfer(p, pack, recipe=recipe, a_global_scale=a_scale,
                                           y_global_scale=y_scale, a_scale_value=100., y_scale_value=100.,
                                           workspace=workspace)
        expected = dit.h3_mlp_reference(p, fc1, fc2)
    assert candidate.data_ptr() == workspace.out.data_ptr()
    assert F.cosine_similarity(candidate.float().flatten(), expected.float().flatten(), dim=0) > 0.9
