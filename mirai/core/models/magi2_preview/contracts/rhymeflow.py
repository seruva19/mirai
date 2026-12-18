"""CPU contracts for MAGI-2 packed joint selected-query inference."""

from types import SimpleNamespace

import pytest
import torch

from mirai.core.inference.conditioning import InferenceConditioningRequest, PreparedInferenceConditioning
from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
from mirai.core.models.magi2_preview.rhymeflow import Magi2RhymeFlowEvaluator
from mirai.core.training.preview.preview import run_native_denoise_loop
from mirai.vendors.magi2_preview.common.magi2_config import DataProxyConfig, MHCConfig, ModelConfig, MoEConfig
from mirai.vendors.magi2_preview.model.magi2_preview import MultiModalityRMSNorm, Transformer
from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import CFGConfig, Magi2DataProxy
from mirai.vendors.magi2_preview.pipeline.sampler import Magi2PreviewSampler


def make_pipeline(monkeypatch, device="cpu"):
    monkeypatch.setenv("MAGI2_MHC_BACKEND", "torch")
    config = ModelConfig(num_layers=3, hidden_size=128, head_dim=32, num_query_groups=2,
        num_heads_q=4, num_heads_kv=2, video_in_channels=4, audio_in_channels=64, text_in_channels=12,
        mm_layers=[0, 2], mhc_config=MHCConfig(num_stream=2),
        moe_config=MoEConfig(num_experts=2, top_k=1, moe_layers=[1], num_heads=4,
            expert_intermediate_size=16, shared_expert_intermediate_size=16,
            modality_specific_expert_intermediate_size=16))
    torch.manual_seed(60)
    model = Transformer(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=.03)
    for norm in model.modules():
        if isinstance(norm, MultiModalityRMSNorm):
            for name in ("_forward_single_expert_torch_impl", "_forward_multi_experts_torch_impl"):
                wrapped = getattr(type(norm), name)
                if hasattr(wrapped, "__wrapped__"):
                    monkeypatch.setattr(norm, name, wrapped.__wrapped__.__get__(norm))
    for layer in model.block.layers:
        activation = layer.mlp.activation_func
        if hasattr(activation, "__wrapped__"):
            monkeypatch.setattr(layer.mlp, "activation_func", activation.__wrapped__)
        experts = getattr(layer.mlp, "moe_mlp", None)
        if experts is not None:
            monkeypatch.setattr(experts, "_native_expert_forward", experts._torch_forward)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = model.to(device).eval()
    pipeline.data_proxy = Magi2DataProxy(DataProxyConfig(time_channel_dim=8))
    pipeline.options = SimpleNamespace(audio_tokens=7)
    pipeline.runtime_config = SimpleNamespace(evaluation_config=SimpleNamespace(
        shift=3., use_cfg_trick=True, cfg_trick_start_frame=2, cfg_trick_value=1.5,
        use_dynamic_cfg=True, dynamic_cfg_start_t=800, dynamic_cfg_cutoff_value=2.,
        audio_txt_guidance_scale=3., use_ref_for_uncond=False, use_skimmed_cfg_linear=False,
        skimmed_cfg_scale=3., cfg_rescale=0.))
    pipeline._block_swap_manager = None
    pipeline._block_hook_handles = []
    pipeline._expert_feature_cache = None
    pipeline._moe_token_chunk_policy = None
    return pipeline.eval()


def media(device="cpu"):
    generator = torch.Generator(device=device).manual_seed(9)
    return (torch.randn((1, 4, 5, 2, 2), generator=generator, device=device),
            torch.randn((1, 7, 64), generator=generator, device=device),
            torch.randn((1, 3, 12), generator=generator, device=device),
            torch.randn((1, 2, 12), generator=generator, device=device))


def cfg(**kwargs):
    return CFGConfig(video_txt_guidance_scale=4., audio_txt_guidance_scale=3.,
                     use_cfg_trick=True, cfg_trick_start_frame=2, cfg_trick_value=1.5,
                     use_dynamic_cfg=True, dynamic_cfg_start_t=800, dynamic_cfg_cutoff_value=2., **kwargs)


def refs(device="cpu"):
    return dict(ref_image_feat=torch.ones(1, 1, 4, 1, 1, 1, device=device),
                ref_image_feat_len=torch.tensor([[[1, 1]]], device=device),
                ref_image_special_token_embedding=torch.ones(1, 1, 12, device=device))


def native_prediction(pipeline, video, audio, cond, uncond, options, t, reference=None):
    proxy = Magi2DataProxy(pipeline.data_proxy.config)
    sampler = Magi2PreviewSampler(pipeline.transformer, proxy, str(video.device), torch.bfloat16)
    inputs = sampler.prepare_model_input(latent=video, audio_latent=audio, txt_feat=cond,
        null_txt_feat=uncond, ref_audio_feat=audio.new_zeros((1, 0, 64)),
        cfg_config=options, t=torch.tensor(t, device=video.device), **(reference or {}))
    with torch.inference_mode():
        predictions = proxy.process_output(pipeline.transformer(*proxy.process_input(inputs)))
        scales = sampler.precalculate_cfg([torch.tensor(t, device=video.device)], video.shape[2], options)
        return sampler.cfg_velocity(predictions, scales[0][0], scales[1][0], cfg_config=options,
                                    latent=video, audio_latent=audio)


def test_dense_native_cfg_matches_packed_reference_with_images(monkeypatch):
    pipeline = make_pipeline(monkeypatch)
    video, audio, cond, uncond = media()
    options, reference = cfg(), refs()
    expected = native_prediction(pipeline, video, audio, cond, uncond, options, 900, reference)
    evaluator = Magi2RhymeFlowEvaluator(pipeline, context=cond, unconditional_context=uncond,
        cfg=options, sigmas=(.9,), timesteps=(900,), **reference)
    actual = evaluator(video, audio, .9, tuple(range(5)))
    for value, wanted in zip(actual, expected):
        torch.testing.assert_close(value, wanted, atol=.02, rtol=.03)
    assert evaluator.cache_nbytes > 0 and evaluator.cache_nbytes <= evaluator.cache_bound_bytes
    evaluator.close()
    assert evaluator.cache_nbytes == 0


def test_partial_queries_preserve_documents_coordinates_and_full_audio(monkeypatch):
    pipeline = make_pipeline(monkeypatch)
    video, audio, cond, uncond = media()
    evaluator = Magi2RhymeFlowEvaluator(pipeline, context=cond, unconditional_context=uncond,
        cfg=cfg(), sigmas=(.9, .7), timesteps=(900, 700), **refs())
    seen, mlp_sizes = [], []
    attention = evaluator._attention
    def observe(*args):
        indices, varlen = args[5], args[6]
        seen.append((indices.clone(), varlen.cu_seqlens_q.clone(), varlen.cu_seqlens_k.clone()))
        return attention(*args)
    monkeypatch.setattr(evaluator, "_attention", observe)
    handles = [layer.mlp.register_forward_pre_hook(lambda _m, args: mlp_sizes.append(len(args[0])))
               for layer in pipeline.transformer.block.layers]
    try:
        evaluator(video, audio, .9, tuple(range(5)))
        coordinates = evaluator.coordinates.clone()
        out_video, out_audio = evaluator(video, audio, .7, (0, 4))
    finally:
        for handle in handles:
            handle.remove()
    assert out_video.shape == (1, 4, 2, 2, 2) and out_audio.shape == audio.shape
    assert torch.equal(evaluator.coordinates, coordinates)
    assert all(q[-1] < k[-1] and len(q) == len(k) == 3 for _, q, k in seen[3:])
    assert all(size == mlp_sizes[0] for size in mlp_sizes[:3])
    assert all(size == mlp_sizes[3] < mlp_sizes[0] for size in mlp_sizes[3:])
    selected = seen[3][0]
    assert torch.equal(coordinates[selected[4:8]], coordinates[16:20])
    # All image special/patch tokens remain in each document's selected tail.
    for item, start in zip(evaluator.proxy.get_saved_data("simple_packed_data").items,
                           (0, evaluator.layout[2][0])):
        assert start + item.total_token_num - 1 in selected.tolist()
    evaluator.close()


def test_cfg_documents_do_not_share_cache_history(monkeypatch):
    pipeline = make_pipeline(monkeypatch)
    video, audio, cond, uncond = media()
    options = CFGConfig(video_txt_guidance_scale=0., audio_txt_guidance_scale=0.)
    results = []
    for text in (cond, cond + 20):
        evaluator = Magi2RhymeFlowEvaluator(pipeline, context=text, unconditional_context=uncond,
            cfg=options, sigmas=(.9, .7), timesteps=(900, 700))
        evaluator(video, audio, .9, tuple(range(5)))
        results.append(evaluator(video, audio, .7, (0, 4)))
        evaluator.close()
    for actual, expected in zip(*results):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_fail_closed_on_unsupported_state_and_cache_budget(monkeypatch):
    import mirai.core.models.magi2_preview.rhymeflow as module
    pipeline = make_pipeline(monkeypatch)
    video, audio, cond, uncond = media()
    kwargs = dict(context=cond, unconditional_context=uncond, cfg=cfg(), sigmas=(.9, .7), timesteps=(900, 700))
    with pytest.raises(ValueError, match="rescale or skimming"):
        Magi2RhymeFlowEvaluator(pipeline, **{**kwargs, "cfg": cfg(cfg_rescale=.1)})
    evaluator = Magi2RhymeFlowEvaluator(pipeline, **kwargs)
    with pytest.raises(ValueError, match="dense visit"):
        evaluator(video, audio, .9, (0, 4))
    evaluator.close()
    monkeypatch.setattr(module, "MAGI2_RHYMEFLOW_CACHE_BUDGET_BYTES", 1)
    evaluator = Magi2RhymeFlowEvaluator(pipeline, **kwargs)
    with pytest.raises(ValueError, match="budget exceeded"):
        evaluator(video, audio, .9, tuple(range(5)))
    evaluator.close()
    monkeypatch.undo()
    evaluator = Magi2RhymeFlowEvaluator(pipeline, **kwargs, cache_budget_bytes=1)
    with pytest.raises(ValueError, match="budget exceeded"):
        evaluator(video, audio, .9, tuple(range(5)))
    evaluator.close()
    for bad in (0, -1024, True, 1.5):
        with pytest.raises(ValueError, match="cache budget"):
            Magi2RhymeFlowEvaluator(pipeline, **kwargs, cache_budget_bytes=bad)
    pipeline._block_swap_manager = object()
    with pytest.raises(ValueError, match="resident"):
        Magi2RhymeFlowEvaluator(pipeline, **kwargs)


def test_paged_expert_graph_is_rejected(monkeypatch):
    pipeline = make_pipeline(monkeypatch)
    _, _, cond, uncond = media()
    experts = next(layer.mlp.moe_mlp for layer in pipeline.transformer.block.layers
                   if getattr(layer.mlp, "moe_mlp", None) is not None)
    experts._mirai_moe_kernel_backend = SimpleNamespace(_paged_graph_provider=object())
    with pytest.raises(ValueError, match="paged graphs"):
        Magi2RhymeFlowEvaluator(pipeline, context=cond, unconditional_context=uncond,
                                cfg=cfg(), sigmas=(.9,), timesteps=(900,))


def test_public_preview_dispatch_and_density_one_native_path(monkeypatch):
    from mirai.core.inference import rhymeflow_scheduler
    pipeline = make_pipeline(monkeypatch)
    video, _audio, cond, uncond = media()
    monkeypatch.setattr(pipeline, "preview_latent_geometry", lambda **kw: tuple(video.shape[1:]))
    seen = []
    def evaluate(self, video_state, audio_state, sigma, frames):
        seen.append((sigma, frames, audio_state.clone()))
        return torch.ones_like(video_state[:, :, list(frames)]), torch.ones_like(audio_state)
    monkeypatch.setattr(Magi2RhymeFlowEvaluator, "__call__", evaluate)
    selected = []
    def select(**options):
        selected.append((options["threshold"], options["max_keyframes"]))
        return (0, 1, 4)
    monkeypatch.setattr(rhymeflow_scheduler, "sequential_keyframes", select)
    base = dict(pipeline=pipeline, prompt="p", negative_prompt="n", cfg_scale=2., seed=7, step=0,
        denoise_steps=5, frame_count=33, height=32, width=32, cfg_mode="batched",
        encoded_context=(cond, uncond))
    output, _ = run_native_denoise_loop(**base, scheduler="euler", solver_name="euler",
                                         rhymeflow_keyframe_density=.6, rhymeflow_similarity_threshold=.7)
    assert output.shape == video[0].shape and len(seen) == 5
    assert selected == [(.7, 3)]
    assert any(frames == (0, 1, 4) for _, frames, _ in seen)
    assert all(sound.shape == (1, 7, 64) for _, _, sound in seen)
    assert not torch.equal(seen[0][2], seen[1][2])
    def stock(**kwargs):
        assert kwargs["solver_name"] == "unipc"
        return torch.randn(kwargs["noise"].shape, generator=kwargs["generator"])
    monkeypatch.setattr(pipeline, "sample_native_preview", stock)
    monkeypatch.setattr(pipeline, "sample_native_rhymeflow", lambda **kw: pytest.fail("partial hook used"))
    plain, _ = run_native_denoise_loop(**base, scheduler="unipc", solver_name="unipc")
    full, _ = run_native_denoise_loop(**base, scheduler="unipc", solver_name="unipc",
                                       rhymeflow_keyframe_density=1.)
    assert torch.equal(plain, full)


def test_density_one_matches_real_native_unipc_and_rng(monkeypatch):
    pipeline = make_pipeline(monkeypatch)
    video, _audio, cond, uncond = media()
    monkeypatch.setattr(pipeline, "preview_latent_geometry", lambda **kw: tuple(video.shape[1:]))
    generator = torch.Generator().manual_seed(11)
    initial = torch.randn(video.shape[1:], generator=generator)
    expected = pipeline.sample_native_preview(noise=initial, context=cond, context_null=uncond,
        denoise_steps=2, guidance_scale=2., generator=generator, solver_name="unipc", cfg_mode="batched")
    generator_state = generator.get_state().clone()
    native_sample = pipeline.sample_native_preview
    states = []
    def capture(**kwargs):
        result = native_sample(**kwargs)
        states.append(kwargs["generator"].get_state().clone())
        return result
    monkeypatch.setattr(pipeline, "sample_native_preview", capture)
    monkeypatch.setattr(pipeline, "sample_native_rhymeflow", lambda **kw: pytest.fail("partial hook used"))
    actual, _ = run_native_denoise_loop(pipeline=pipeline, prompt="p", negative_prompt="n", cfg_scale=2.,
        seed=11, step=0, denoise_steps=2, scheduler="unipc", solver_name="unipc", cfg_mode="batched",
        frame_count=33, height=32, width=32, encoded_context=(cond, uncond), rhymeflow_keyframe_density=1.)
    assert torch.equal(actual, expected) and torch.equal(states[0], generator_state)


def test_direct_sampler_rejects_other_solver_cfg_and_media(monkeypatch):
    pipeline = make_pipeline(monkeypatch)
    video, _audio, cond, uncond = media()
    request = InferenceConditioningRequest(frame_count=33, height=32, width=32)
    prepared = PreparedInferenceConditioning.unconditioned(request)
    kwargs = dict(request=request, prepared=prepared, noise=video[0], context=cond, context_null=uncond,
        denoise_steps=5, guidance_scale=2., generator=torch.Generator().manual_seed(7),
        solver_name="euler", rhymeflow_keyframe_density=.4, cfg_mode="batched")
    with pytest.raises(ValueError, match="Euler"):
        pipeline.sample_native_rhymeflow(**{**kwargs, "solver_name": "unipc"})
    with pytest.raises(ValueError, match="batched"):
        pipeline.sample_native_rhymeflow(**{**kwargs, "cfg_mode": "paired"})
    prepared.forward_media["audio_latents"] = torch.ones(1, 7, 64)
    with pytest.raises(ValueError, match="text-to-video"):
        pipeline.sample_native_rhymeflow(**kwargs)


def test_inference_session_passes_explicit_magi2_cfg_to_partial_dispatch(monkeypatch, tmp_path):
    from mirai.core.inference.session import InferenceSession
    from mirai.core.training.preview import preview

    pipeline = make_pipeline(monkeypatch)
    session = object.__new__(InferenceSession)
    session.pipeline = pipeline
    session.cfg = SimpleNamespace(model=SimpleNamespace(type="magi2-preview"), inference=SimpleNamespace(
        task="text_to_video", denoising_strength=1., prompt_rewriter="none", cfg_mode="batched",
        rhymeflow_keyframe_density=.4, rhymeflow_similarity_threshold=.7, input_audio=""))
    session.use_native = True
    session._expert_feature_cache = None
    session._compute_device = torch.device("cpu")
    session._compute_dtype = torch.float32
    session._base_placement_dirty = False
    session._residency_strategy = ""
    session._forward_fn = None

    class DispatchReached(Exception):
        pass

    def capture(**kwargs):
        assert kwargs["cfg_mode"] == "batched"
        assert kwargs["solver_name"] == "euler"
        assert kwargs["rhymeflow_keyframe_density"] == .4
        assert kwargs["rhymeflow_similarity_threshold"] == .7
        raise DispatchReached

    monkeypatch.setattr(preview, "run_native_denoise_loop", capture)
    with pytest.raises(DispatchReached):
        session.generate(prompt="p", negative_prompt="n", out_path=tmp_path / "video.mp4",
                         frames=33, height=32, width=32, scheduler="euler")
