"""CUDA contract for Agnes joint selected-query RhymeFlow."""

import pytest
import torch

from mirai.core.models.agnes_video.contracts.rhymeflow import make_pipeline, media
from mirai.core.models.agnes_video.rhymeflow import AgnesRhymeFlowEvaluator


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_joint_dense_parity_partial_shapes_and_branch_lifetime():
    pipeline = make_pipeline().to("cuda").eval()
    video, audio, cond, uncond = media("cuda")
    with torch.inference_mode():
        reference = pipeline(video, torch.tensor([.9], device="cuda"), {"t5": cond}, audio_latents=audio)
        single = AgnesRhymeFlowEvaluator(pipeline, context=cond, unconditional_context=uncond,
            guidance_scale=1., sigmas=(.9, .8), source_timesteps=(900, 800))
        dense = single(video, audio, .9, tuple(range(5)))
        for value, expected in zip(dense, reference):
            torch.testing.assert_close(value, expected.float(), rtol=.03, atol=.03)
        partial_video, partial_audio = single(video, audio, .8, (0, 4))
        assert partial_video.shape == (1, 2, 2, 2, 2) and partial_audio.shape == audio.shape
        assert torch.isfinite(partial_video).all() and torch.isfinite(partial_audio).all()
        assert single.cache_nbytes > 0
        single.close()
        assert single.cache_nbytes == 0
        guided = AgnesRhymeFlowEvaluator(pipeline, context=cond, unconditional_context=uncond,
            guidance_scale=3., sigmas=(.9,), source_timesteps=(900,))
        guided(video, audio, .9, tuple(range(5)))
        assert set(guided.cache) == {0, 1}
        guided.close()
        assert guided.cache_nbytes == 0
