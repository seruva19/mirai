"""GPU contract for MAGI-2 joint selected-query inference."""

import pytest
import torch

from mirai.core.models.magi2_preview.contracts.rhymeflow import cfg, make_pipeline, media, native_prediction, refs
from mirai.core.models.magi2_preview.rhymeflow import Magi2RhymeFlowEvaluator


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_dense_reference_and_partial_queries(monkeypatch):
    pipeline = make_pipeline(monkeypatch, "cuda")
    video, audio, cond, uncond = media("cuda")
    options, reference = cfg(), refs("cuda")
    expected = native_prediction(pipeline, video, audio, cond, uncond, options, 900, reference)
    evaluator = Magi2RhymeFlowEvaluator(pipeline, context=cond, unconditional_context=uncond,
        cfg=options, sigmas=(.9, .7), timesteps=(900, 700), **reference)
    observed = evaluator(video, audio, .9, tuple(range(5)))
    for actual, wanted in zip(observed, expected):
        torch.testing.assert_close(actual, wanted, atol=.04, rtol=.05)
    partial_video, partial_audio = evaluator(video, audio, .7, (0, 4))
    assert partial_video.shape == (1, 4, 2, 2, 2) and partial_audio.shape == audio.shape
    assert torch.isfinite(partial_video).all() and torch.isfinite(partial_audio).all()
    assert 0 < evaluator.cache_nbytes <= evaluator.cache_bound_bytes
    evaluator.close()
