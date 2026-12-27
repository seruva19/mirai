"""Training policy integration at the LingBot attention and expert boundaries."""

from types import SimpleNamespace

import pytest
import torch

from mirai.core.models.block_sparse_video_attention import SparseVideoAttentionTrainPolicy
from mirai.core.models.fused_dit_triton import FusedDiTBlockPolicy
from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
from mirai.core.models.lingbot_video.routed_moe import LingBotRoutedTritonBackend
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy
from mirai.vendors.lingbot_video.transformer_lingbot_video import (
    LingBotVideoAttention,
    LingBotVideoQKRopeGrid,
)


@pytest.mark.parametrize("mode", ["radial", "sla"])
def test_joint_attention_respects_packed_samples_and_key_mask(mode):
    rng = torch.Generator().manual_seed(7)
    pipeline = LingBotVideoPipeline.__new__(LingBotVideoPipeline)
    torch.nn.Module.__init__(pipeline)
    attention = LingBotVideoAttention(16, 2, 1e-6, False, False).train()
    pipeline.transformer = torch.nn.Sequential(attention)
    x = torch.randn(1, 16, 16, generator=rng, requires_grad=True)
    rope = torch.polar(torch.ones(1, 16, 4), torch.randn(1, 16, 4, generator=rng))
    dense = attention(x, rope)
    pipeline.configure_fused_dit_block(FusedDiTBlockPolicy(True))
    torch.testing.assert_close(attention(x, rope), dense)
    pipeline.configure_sparse_video_attention_train(
        SparseVideoAttentionTrainPolicy(mode, block_size=2)
    )
    grid = LingBotVideoQKRopeGrid((2, 2, 2), (4, 2, 2), 1e4)
    mask = torch.ones(1, 1, 1, 16, dtype=torch.bool)
    mask[..., 7] = False
    out = attention(
        x,
        rope,
        attention_mask=mask,
        packed_indices={"cu_seqlens_kv": torch.tensor([0, 8, 16])},
        qk_rope_grid=grid,
    )
    standalone = attention(x[:, :8], rope[:, :8], attention_mask=mask[..., :8], qk_rope_grid=grid)
    torch.testing.assert_close(out[:, :8], standalone)
    grad = torch.autograd.grad(out[:, :7].sum(), x)[0]
    assert grad[:, 7:].count_nonzero() == 0 and grad[:, :7].count_nonzero()


def test_indexed_expert_mlp_with_empty_group():
    rng = torch.Generator().manual_seed(9)
    w = SimpleNamespace(
        w1=torch.randn(3, 8, 4, generator=rng),
        w3=torch.randn(3, 8, 4, generator=rng),
        w2=torch.randn(3, 4, 8, generator=rng),
    )
    ids = torch.tensor([[0, 2], [0, 2], [2, 0]])
    x = torch.randn(3, 4, generator=rng, requires_grad=True)
    scores = torch.randn(3, 2, generator=rng, requires_grad=True)
    expected = sum(
        torch.stack(
            [
                w.w2[e] @ (torch.nn.functional.silu(w.w1[e] @ t) * (w.w3[e] @ t))
                for t, e in zip(x, ids[:, j], strict=True)
            ]
        )
        * scores[:, j, None]
        for j in range(2)
    )
    policy = MoEOptimizationPolicy(moe_permutation_elision=True, moe_tile_skip_null_experts=True)
    with active_moe_optimization_policy(policy):
        out = LingBotRoutedTritonBackend("triton").execute_direct(w, x, scores, ids)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(
        torch.autograd.grad(out.sum(), (x, scores)),
        torch.autograd.grad(expected.sum(), (x, scores)),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
@pytest.mark.parametrize("mode", ["radial", "sla"])
def test_partial_attention_tile_preserves_outputs_and_gradients(mode):
    from mirai.core.models.block_sparse_video_attention import sparse_video_attention_train

    rng = torch.Generator(device="cuda").manual_seed(7)

    def sample():
        return torch.randn(2, 135, 2, 64, generator=rng, device="cuda", dtype=torch.float16)

    inputs = tuple(sample().requires_grad_() for _ in range(3))
    grad = sample()
    policy = SparseVideoAttentionTrainPolicy(mode, block_size=64)

    def run(native):
        out = sparse_video_attention_train(
            *inputs, policy=policy, grid_thw=(2, 8, 8), use_triton=native
        )
        return (out, *torch.autograd.grad(out, inputs, grad))

    torch.testing.assert_close(run(True), run(False), rtol=0.01, atol=0.003)
