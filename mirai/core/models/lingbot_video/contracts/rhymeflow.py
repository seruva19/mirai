"""CPU contracts for native selected-frame LingBot inference."""

import pytest
import torch

from mirai.config.schema import ModelConfig, ModelParams
from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
from mirai.core.training.preview.preview import run_native_denoise_loop


def make_pipeline(tmp_path):
    torch.manual_seed(181)
    pipeline = LingBotVideoPipeline(ModelConfig(
        type="lingbot-video", path=str(tmp_path), dtype="fp32",
        params=ModelParams(variant="tiny-video", latent_channels=2, num_experts=4,
                           experts_per_token=2, shared_experts=1, hidden_size=16,
                           num_layers=2, attention_heads=2, patch_size=2),
    )).eval()
    with torch.no_grad():
        for block in pipeline.transformer.blocks:
            block.scale_shift_table.fill_(0.35)
    return pipeline


def conditioning(device="cpu"):
    generator = torch.Generator(device="cpu").manual_seed(83)
    cond = torch.randn(1, 3, 16, generator=generator).to(device)
    uncond = torch.randn(1, 2, 16, generator=generator).to(device)
    return cond, uncond


def evaluator(pipeline, cond, uncond, scale=1.):
    return pipeline.build_rhymeflow_evaluator(
        context=cond, unconditional_context=uncond, guidance_scale=scale,
    )


def test_dense_visit_matches_native_pipeline_with_default_policies(tmp_path):
    pipeline = make_pipeline(tmp_path)
    cond, uncond = conditioning()
    sample = torch.randn(1, 2, 5, 4, 6)
    reference = pipeline(sample, torch.tensor([.85]), {"t5": cond})
    run = evaluator(pipeline, cond, uncond)
    observed = run(sample, .85, tuple(range(5)))
    torch.testing.assert_close(observed, reference, rtol=1e-5, atol=1e-5)
    assert len(run.cache[0]) == len(pipeline.transformer.blocks) - 1
    run.close()
    assert run.cache_nbytes == 0


def test_dense_visit_preserves_lora_projection(tmp_path):
    from mirai.core.models.adapters.lora import LoRALinear

    pipeline = make_pipeline(tmp_path)
    attention = pipeline.transformer.blocks[0].attn
    attention.to_q = LoRALinear(attention.to_q, rank=2, alpha=2.)
    with torch.no_grad():
        attention.to_q.lora_b.fill_(.2)
    pipeline.eval()
    cond, uncond = conditioning()
    sample = torch.randn(1, 2, 5, 4, 6)
    reference = pipeline(sample, torch.tensor([.9]), {"t5": cond})
    actual = evaluator(pipeline, cond, uncond)(sample, .9, tuple(range(5)))
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)


def test_partial_queries_keep_text_and_original_rotary_positions(tmp_path, monkeypatch):
    from mirai.core.models.lingbot_video import rhymeflow
    from mirai.vendors.lingbot_video.transformer_lingbot_video import make_joint_position_ids

    pipeline = make_pipeline(tmp_path)
    cond, uncond = conditioning()
    sample = torch.randn(1, 2, 5, 4, 6)
    run = evaluator(pipeline, cond, uncond)
    run(sample, .9, tuple(range(5)))
    seen_queries, seen_rotary = [], []
    hooks = [block.attn.to_q.register_forward_pre_hook(
        lambda module, args: seen_queries.append(args[0].shape[1]))
        for block in pipeline.transformer.blocks]
    native_rope = rhymeflow.apply_rotary_emb
    def capture(x, rotary, **kwargs):
        seen_rotary.append(rotary.detach().clone())
        return native_rope(x, rotary, **kwargs)
    monkeypatch.setattr(rhymeflow, "apply_rotary_emb", capture)
    out = run(sample, .8, (0, 4))
    for hook in hooks:
        hook.remove()
    assert out.shape == (1, 2, 2, 4, 6)
    assert seen_queries == [2 * 6 + 3] * len(hooks)
    full = pipeline.transformer.rope(make_joint_position_ids(3, 5, 2, 3, sample.device)).unsqueeze(0)
    indices = torch.tensor(list(range(6)) + list(range(24, 30)) + list(range(30, 33)))
    torch.testing.assert_close(seen_rotary[0], full.index_select(1, indices))
    torch.testing.assert_close(seen_rotary[1], full)
    torch.testing.assert_close(seen_rotary[2], full.index_select(1, indices))


def test_current_projected_nonkeys_affect_selected_queries_and_deep_cache_is_causal(tmp_path):
    pipeline = make_pipeline(tmp_path)
    cond, uncond = conditioning()
    initial = torch.randn(1, 2, 5, 4, 6)
    left, right = evaluator(pipeline, cond, uncond), evaluator(pipeline, cond, uncond)
    left(initial, .9, tuple(range(5)))
    right(initial, .9, tuple(range(5)))
    before = left.cache[0][0][0][:, 6:24].clone()
    changed = initial.clone()
    changed[:, :, 1:4] += 7.
    a = left(initial, .8, (0, 4))
    b = right(changed, .8, (0, 4))
    assert not torch.allclose(a, b, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(left.cache[0][0][0][:, 6:24], before, rtol=0, atol=0)
    torch.testing.assert_close(right.cache[0][0][0][:, 6:24], before, rtol=0, atol=0)


def test_cfg_branch_lineage_and_cache_bound(tmp_path):
    pipeline = make_pipeline(tmp_path)
    cond, uncond = conditioning()
    sample = torch.randn(1, 2, 5, 4, 6)
    guided = evaluator(pipeline, cond, uncond, scale=2.5)
    positive = evaluator(pipeline, cond, uncond)
    negative = evaluator(pipeline, uncond, cond)
    cond.zero_()
    uncond.zero_()
    for sigma, queries in ((.9, tuple(range(5))), (.8, (0, 4)), (.7, (0, 4)), (.6, tuple(range(5)))):
        a = positive(sample, sigma, queries)
        b = negative(sample, sigma, queries)
        actual = guided(sample, sigma, queries)
        torch.testing.assert_close(actual, b + 2.5 * (a - b), rtol=1e-5, atol=1e-5)
        expected_bytes = sum(t.numel() * t.element_size() for tensors in guided.cache.values()
                             for pair in tensors for t in pair)
        assert guided.cache_nbytes == expected_bytes
        assert guided.cache_nbytes <= guided.cache_bound_bytes
        assert len(guided.cache) == 2
        assert all(len(branch) == 1 for branch in guided.cache.values())
        assert guided.cache_nbytes == 2 * (33 + 32) * 16 * sample.element_size()
    assert guided.cache[0][0][0].data_ptr() != guided.cache[1][0][0].data_ptr()
    guided.close()
    with pytest.raises(RuntimeError, match="closed"):
        guided(sample, .5, (0, 4))


def test_invalid_visits_and_unsupported_attention_fail_closed(tmp_path):
    pipeline = make_pipeline(tmp_path)
    cond, uncond = conditioning()
    sample = torch.randn(1, 2, 5, 4, 6)
    run = evaluator(pipeline, cond, uncond)
    with pytest.raises(ValueError, match="previous dense"):
        run(sample, .9, (0, 4))
    run(sample, .9, tuple(range(5)))
    with pytest.raises(ValueError, match="descending"):
        run(sample, .9, (0, 4))
    with pytest.raises(ValueError, match="geometry or dtype"):
        run(sample[:, :, :, :, :4], .8, (0, 4))
    with pytest.raises(ValueError, match="indices"):
        run(sample, .8, (4, 0))
    pipeline.transformer.blocks[0].attn.backend = "flash3"
    with pytest.raises(ValueError, match="dense auto attention"):
        evaluator(pipeline, cond, uncond)


def test_cache_budget_rejects_before_any_attention_projection(tmp_path, monkeypatch):
    from mirai.core.models.lingbot_video import rhymeflow

    pipeline = make_pipeline(tmp_path)
    cond, uncond = conditioning()
    run = evaluator(pipeline, cond, uncond, scale=2.)
    monkeypatch.setattr(rhymeflow, "LINGBOT_RHYMEFLOW_CACHE_BUDGET_BYTES", 1)
    calls = []
    hook = pipeline.transformer.blocks[0].attn.to_k.register_forward_pre_hook(
        lambda module, args: calls.append(True))
    with pytest.raises(ValueError, match="K/V budget exceeded"):
        run(torch.randn(1, 2, 5, 4, 6), .9, tuple(range(5)))
    hook.remove()
    assert calls == [] and run.cache_nbytes == 0


def test_native_solver_bypass_identity_and_partial_path(tmp_path, monkeypatch):
    from mirai.core.inference import rhymeflow_scheduler
    pipeline = make_pipeline(tmp_path)
    cond, uncond = conditioning()
    kwargs = dict(pipeline=pipeline, prompt="p", negative_prompt="", cfg_scale=2., seed=12,
                  step=0, denoise_steps=5, scheduler="euler", frame_count=17,
                  height=16, width=16, solver_name="euler", encoded_context=(cond, uncond))
    reference, reference_stats = run_native_denoise_loop(**kwargs)
    original_builder = pipeline.build_rhymeflow_evaluator
    def forbidden(**kw):
        raise AssertionError("density=1 must not construct an evaluator")
    monkeypatch.setattr(pipeline, "build_rhymeflow_evaluator", forbidden)
    actual, stats = run_native_denoise_loop(**kwargs, rhymeflow_keyframe_density=1.)
    assert torch.equal(actual, reference) and stats == reference_stats
    monkeypatch.setattr(pipeline, "build_rhymeflow_evaluator", original_builder)
    selected = []
    def select(**options):
        selected.append((options["threshold"], options["max_keyframes"]))
        return (0, 1, 4)
    monkeypatch.setattr(rhymeflow_scheduler, "sequential_keyframes", select)
    result, _ = run_native_denoise_loop(**kwargs, rhymeflow_keyframe_density=.6,
                                        rhymeflow_similarity_threshold=.7)
    assert selected == [(.7, 3)]
    assert result.shape == reference.shape and torch.isfinite(result).all()
