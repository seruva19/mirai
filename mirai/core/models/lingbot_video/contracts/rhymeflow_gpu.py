"""GPU contract for native LingBot selected-query Euler evaluation."""

import pytest
import torch

from mirai.core.models.lingbot_video.contracts.rhymeflow import conditioning, evaluator, make_pipeline


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_bf16_selected_queries_and_dense_parity(tmp_path):
    pipeline = make_pipeline(tmp_path).to(device="cuda").eval()
    pipeline.transformer.to(dtype=torch.bfloat16)
    cond, uncond = conditioning("cuda")
    sample = torch.randn(1, 2, 5, 4, 6, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        reference = pipeline(sample, torch.tensor([.9], device="cuda"), {"t5": cond})
        run = evaluator(pipeline, cond, uncond, scale=2.)
        dense = run(sample, .9, tuple(range(5)))
        single = evaluator(pipeline, cond, uncond)
        single_dense = single(sample, .9, tuple(range(5)))
        torch.testing.assert_close(single_dense, reference.float(), rtol=.03, atol=.03)
        partial = run(sample, .8, (0, 4))
    assert dense.shape == sample.shape and partial.shape == (1, 2, 2, 4, 6)
    assert torch.isfinite(dense).all() and torch.isfinite(partial).all()
    assert len(run.cache) == 2
    bound = sum(t.numel() * t.element_size() for branch in run.cache.values()
                for pair in branch for t in pair)
    assert run.cache_nbytes == bound
    run.close()
    assert run.cache_nbytes == 0
