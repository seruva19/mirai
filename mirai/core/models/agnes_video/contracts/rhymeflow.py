"""CPU contracts for Agnes joint partial-query inference."""

from types import SimpleNamespace

import pytest
import torch

from mirai.core.inference.conditioning import InferenceConditioningRequest, PreparedInferenceConditioning
from mirai.core.models.agnes_video.pipeline import AgnesVideoPipeline
from mirai.core.models.agnes_video.rhymeflow import AgnesRhymeFlowEvaluator
from mirai.core.training.preview.preview import run_native_denoise_loop
from mirai.vendors.agnes_video.dit import AgnesDiT, AgnesDiTConfig


def make_pipeline():
    config = AgnesDiTConfig(num_layers=3, hidden_size=16, head_dim=8, num_query_groups=1,
        video_in_channels=8, audio_in_channels=4, text_in_channels=12,
        mm_layers=(0, 2), sparse_moe_layers=(1,), gelu7_layers=(0,))
    model = SimpleNamespace(dtype="bf16", params=SimpleNamespace(family_params={}))
    pipeline = AgnesVideoPipeline(model, transformer=AgnesDiT(config)).eval()
    pipeline._assets = SimpleNamespace(audio_geometry=lambda: (30, 1, 4), offload_audio_vae=lambda: None)
    pipeline.prepare_inference_runtime()
    return pipeline


def media(device="cpu"):
    torch.manual_seed(204)
    return (torch.randn(1, 2, 5, 2, 2, device=device), torch.randn(1, 16, 4, device=device),
            torch.randn(1, 3, 12, device=device), torch.randn(1, 2, 12, device=device))


def test_dense_cfg_matches_native_and_source_timestep_threshold():
    pipeline = make_pipeline()
    video, audio, cond, uncond = media()
    pipeline.options.update(audio_guidance_scale=3.0, guidance_low_scale=1.5)
    with torch.inference_mode():
        conditional = pipeline(video, torch.tensor([.501]), {"t5": cond}, audio_latents=audio)
        unconditional = pipeline(video, torch.tensor([.501]), {"t5": uncond}, audio_latents=audio)
        for source_timestep, video_scale in ((501, 4.), (500, 1.5)):
            evaluator = AgnesRhymeFlowEvaluator(pipeline, context=cond, unconditional_context=uncond,
                guidance_scale=4., sigmas=(.501,), source_timesteps=(source_timestep,))
            actual = evaluator(video, audio, .501, tuple(range(5)))
            expected = tuple((u + scale * (c - u)).float() for u, c, scale in
                             zip(unconditional, conditional, (video_scale, 3.)))
            for value, reference in zip(actual, expected):
                torch.testing.assert_close(value, reference, rtol=.03, atol=.03)
            assert len(evaluator.cache) == 2
            evaluator.close()
            assert evaluator.cache_nbytes == 0


def test_partial_queries_use_full_context_coordinates_and_shorter_transformer(monkeypatch):
    pipeline = make_pipeline()
    video, audio, cond, uncond = media()
    evaluator = AgnesRhymeFlowEvaluator(pipeline, context=cond, unconditional_context=uncond,
        guidance_scale=1., sigmas=(.9, .8), source_timesteps=(900, 800))
    packed_coords, layer_sizes, attention_sizes = [], [], []
    native_adapter = pipeline.transformer.adapter.forward
    native_attention = evaluator._attention
    def adapter(tokens, coords, modalities):
        packed_coords.append(coords.clone())
        return native_adapter(tokens, coords, modalities)
    def attention(attn, q, k, v):
        attention_sizes.append((len(q), len(k)))
        return native_attention(attn, q, k, v)
    monkeypatch.setattr(pipeline.transformer.adapter, "forward", adapter)
    monkeypatch.setattr(evaluator, "_attention", attention)
    monkeypatch.setattr(pipeline.transformer, "forward", lambda *a, **k: pytest.fail("full forward called"))
    handles = [layer.mlp.register_forward_pre_hook(lambda module, args: layer_sizes.append(len(args[0])))
               for layer in pipeline.transformer.block.layers]
    try:
        evaluator(video, audio, .9, tuple(range(5)))
        partial_video, partial_audio = evaluator(video, audio, .8, (0, 4))
    finally:
        for handle in handles:
            handle.remove()
        evaluator.close()
    assert partial_video.shape == (1, 2, 2, 2, 2) and partial_audio.shape == audio.shape
    assert torch.equal(packed_coords[0], packed_coords[1])
    assert packed_coords[1][4, 0].item() == 4
    total, selected = 5 + audio.shape[1] + cond.shape[1], 2 + audio.shape[1] + cond.shape[1]
    assert layer_sizes == [total] * 3 + [selected] * 3
    assert attention_sizes == [(total, total)] * 3 + [(selected, total)] * 3


def test_cfg_history_is_primed_before_a_branch_becomes_needed():
    pipeline = make_pipeline()
    pipeline.options.update(audio_guidance_scale=1., guidance_low_scale=1.)
    video, audio, cond, uncond = media()
    # This synthetic threshold order exercises the branch transition directly.
    evaluator = AgnesRhymeFlowEvaluator(pipeline, context=cond, unconditional_context=uncond,
        guidance_scale=4., sigmas=(.9, .8), source_timesteps=(500, 501))
    evaluator(video, audio, .9, tuple(range(5)))
    assert set(evaluator.cache) == {0, 1}
    evaluator(video, audio, .8, (0, 4))
    evaluator.close()


def test_joint_sampler_preserves_pinned_video_and_frozen_audio():
    pipeline = make_pipeline()
    video, audio, cond, uncond = media()
    request = InferenceConditioningRequest(task="image_to_video", input_image="condition.png",
                                           frame_count=17, height=32, width=32)
    fixed = torch.full((1, 2, 1, 2, 2), 7.)
    prepared = PreparedInferenceConditioning(task="image_to_video", condition_latent=fixed,
        forward_media={"audio_latents": audio, "audio_lengths": torch.tensor([16]), "freeze_audio": True})
    output = pipeline.sample_native_rhymeflow(request=request, prepared=prepared, noise=video[0],
        context=cond, context_null=uncond, denoise_steps=5, guidance_scale=2.,
        generator=torch.Generator().manual_seed(7), solver_name="euler", rhymeflow_keyframe_density=.4)
    assert torch.equal(output.video[:, :1], fixed[0])
    assert torch.equal(output.audio, audio[0])
    with pytest.raises(ValueError, match="Euler"):
        pipeline.sample_native_rhymeflow(request=request, prepared=prepared, noise=video[0],
            context=cond, context_null=uncond, denoise_steps=5, guidance_scale=2.,
            generator=torch.Generator().manual_seed(7), solver_name="unipc", rhymeflow_keyframe_density=.4)


@pytest.mark.parametrize("guidance", [1., 2.])
def test_density_one_never_invokes_joint_partial_hook(monkeypatch, guidance):
    pipeline = make_pipeline()
    video, audio, cond, uncond = media()
    monkeypatch.setattr(pipeline, "sample_native_rhymeflow", lambda **kwargs: pytest.fail("partial path used"))
    prepared = PreparedInferenceConditioning(task="text_to_video", forward_media={"audio_noise": audio})
    kwargs = dict(request=InferenceConditioningRequest(frame_count=17, height=32, width=32),
        prepared=prepared, noise=video[0], context=cond, context_null=uncond, denoise_steps=2,
        guidance_scale=guidance, solver_name="unipc")
    expected = pipeline.sample_native_conditioned_media(**kwargs, generator=torch.Generator().manual_seed(7))
    monkeypatch.setattr(pipeline, "prepare_inference_conditioning", lambda *args, **kwargs: prepared)
    monkeypatch.setattr(pipeline, "preview_latent_geometry", lambda **kwargs: tuple(video.shape[1:]))
    # Inject the exact noise so the public dispatch can be compared bit-for-bit.
    original_randn = torch.randn
    def noise(*args, **kwargs):
        if args and isinstance(args[0], (tuple, torch.Size)) and tuple(args[0]) == tuple(video.shape[1:]):
            return video[0].clone()
        return original_randn(*args, **kwargs)
    monkeypatch.setattr(torch, "randn", noise)
    actual, _ = run_native_denoise_loop(pipeline=pipeline, prompt="p", negative_prompt="", cfg_scale=guidance,
        seed=7, step=0, denoise_steps=2, scheduler="unipc", solver_name="unipc",
        frame_count=17, height=32, width=32, encoded_context=(cond, uncond), rhymeflow_keyframe_density=1.)
    assert torch.equal(actual.video, expected.video) and torch.equal(actual.audio, expected.audio)


def test_preview_dispatch_supplies_full_audio_and_shifted_schedule(monkeypatch):
    from mirai.core.inference import rhymeflow_scheduler
    from mirai.core.models.agnes_video.sampler import _agnes_schedule

    pipeline = make_pipeline()
    video, audio, cond, uncond = media()
    request = InferenceConditioningRequest(frame_count=17, height=32, width=32)
    prepared = PreparedInferenceConditioning(task="text_to_video", forward_media={"audio_noise": audio})
    seen = []
    def evaluate(self, video_state, audio_state, sigma, queries):
        seen.append((video_state.clone(), audio_state.clone(), sigma, queries, self.source_timesteps[sigma]))
        return torch.ones_like(video_state[:, :, list(queries)]), torch.ones_like(audio_state) * 2
    monkeypatch.setattr(AgnesRhymeFlowEvaluator, "__call__", evaluate)
    monkeypatch.setattr(pipeline, "prepare_inference_conditioning", lambda *a, **k: prepared)
    monkeypatch.setattr(pipeline, "preview_latent_geometry", lambda **kwargs: tuple(video.shape[1:]))
    monkeypatch.setattr(pipeline, "resolve_flow_shift_for_latent_shape", lambda shape: 3.)
    selected = []
    def select(**options):
        selected.append((options["threshold"], options["max_keyframes"]))
        return (0, 1, 4)
    monkeypatch.setattr(rhymeflow_scheduler, "sequential_keyframes", select)
    output, stats = run_native_denoise_loop(pipeline=pipeline, prompt="p", negative_prompt="", cfg_scale=2.,
        seed=7, step=0, denoise_steps=5, scheduler="euler", solver_name="euler", conditioning=request,
        frame_count=17, height=32, width=32, encoded_context=(cond, uncond), rhymeflow_keyframe_density=.6,
        rhymeflow_similarity_threshold=.7)
    sigmas, source = _agnes_schedule(5, shift=3., device="cpu")
    assert stats == [] and len(seen) == 5
    assert [entry[2] for entry in seen] == [float(x) for x in sigmas]
    assert [entry[4] for entry in seen] == [int(x) for x in source]
    assert selected == [(.7, 3)]
    assert any(entry[3] == (0, 1, 4) for entry in seen)
    assert all(entry[0].shape == video.shape and entry[1].shape == audio.shape for entry in seen)
    torch.testing.assert_close(output.audio, audio[0] - 2 * float(sigmas[0]))


def test_joint_sampler_rejects_competing_cfg_and_incomplete_audio():
    pipeline = make_pipeline()
    video, audio, cond, uncond = media()
    request = InferenceConditioningRequest(frame_count=17, height=32, width=32)
    prepared = PreparedInferenceConditioning(task="text_to_video", forward_media={"audio_latents": audio[:, :-1]})
    kwargs = dict(request=request, prepared=prepared, noise=video[0], context=cond, context_null=uncond,
        denoise_steps=5, guidance_scale=2., generator=torch.Generator().manual_seed(7),
        solver_name="euler", rhymeflow_keyframe_density=.4)
    with pytest.raises(ValueError, match="sequential"):
        pipeline.sample_native_rhymeflow(**kwargs, cfg_mode="batched")
    with pytest.raises(ValueError, match="timeline"):
        pipeline.sample_native_rhymeflow(**kwargs)


def test_video_source_blend_uses_first_active_shifted_sigma(monkeypatch):
    from mirai.core.models.agnes_video.sampler import _agnes_schedule

    pipeline = make_pipeline()
    video, audio, cond, uncond = media()
    request = InferenceConditioningRequest(task="video_to_video", input_video="source.mp4",
                                           frame_count=17, height=32, width=32, denoising_strength=.6)
    source = torch.full_like(video, 2.)
    prepared = PreparedInferenceConditioning(task="video_to_video", source_latent=source,
                                              denoising_strength=.6, forward_media={"audio_noise": audio})
    calls = []
    def evaluate(self, video_state, audio_state, sigma, queries):
        calls.append((video_state.clone(), audio_state.clone(), sigma, self.source_timesteps[sigma]))
        return torch.zeros_like(video_state[:, :, list(queries)]), torch.zeros_like(audio_state)
    monkeypatch.setattr(AgnesRhymeFlowEvaluator, "__call__", evaluate)
    monkeypatch.setattr(pipeline, "resolve_flow_shift_for_latent_shape", lambda shape: 3.)
    pipeline.sample_native_rhymeflow(request=request, prepared=prepared, noise=video[0], context=cond,
        context_null=uncond, denoise_steps=5, guidance_scale=2., generator=torch.Generator().manual_seed(7),
        solver_name="euler", rhymeflow_keyframe_density=.4)
    sigmas, timesteps = _agnes_schedule(5, shift=3., device="cpu")
    assert len(calls) == 3 and calls[0][2] == float(sigmas[2]) and calls[0][3] == int(timesteps[2])
    torch.testing.assert_close(calls[0][0], (1 - sigmas[2]) * source + sigmas[2] * video, rtol=0, atol=0)
    assert torch.equal(calls[0][1], audio)
