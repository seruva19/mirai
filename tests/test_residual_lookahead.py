"""Contract tests for sparse-only residual expert lookahead and dense-batch guard."""

from __future__ import annotations

from mirai.config.schema import InferenceConfig
from mirai.core.models.magi2_preview import expert_lookahead


def test_residual_lookahead_schema_defaults() -> None:
    inf = InferenceConfig()
    assert hasattr(inf, "lookahead_residual_mlp"), "Missing inference.lookahead_residual_mlp"
    assert hasattr(inf, "lookahead_residual_max_active_ratio"), (
        "Missing inference.lookahead_residual_max_active_ratio"
    )
    assert hasattr(inf, "lookahead_residual_refresh_interval"), (
        "Missing inference.lookahead_residual_refresh_interval"
    )
    assert inf.lookahead_residual_mlp is False
    assert inf.lookahead_residual_max_active_ratio == 0.35
    assert inf.lookahead_residual_refresh_interval == 8


def test_residual_lookahead_corrector_exported() -> None:
    assert hasattr(expert_lookahead, "ResidualExpertLookaheadCorrector"), (
        "Expected ResidualExpertLookaheadCorrector in expert_lookahead"
    )


def test_residual_lookahead_behavior_loss_and_dense_suppression() -> None:
    import torch
    from mirai.core.models.lingbot_video.learned_expert_predictor import (
        should_suppress_dense_lookahead,
    )

    torch.manual_seed(0)
    mod = expert_lookahead.ResidualExpertLookaheadCorrector(
        in_features=8,
        num_experts=10,
        hidden_dim=16,
        alpha=0.0,
        max_active_expert_ratio=0.35,
        refresh_interval=3,
        near_zero_init=True,
    )
    x = torch.randn(4, 8)
    assert torch.allclose(mod(x), mod.linear(x))
    out_res = mod(x, alpha_override=0.5)
    assert out_res.shape == (4, 10)
    assert not torch.allclose(out_res, mod.linear(x))

    target_logits = torch.randn(4, 10)
    target_mask = (torch.rand(4, 10) > 0.7).float()
    loss = mod.loss(out_res, target_logits, target_mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert mod.fc2.weight.grad is not None

    s0 = mod.refresh_eviction_scores(out_res.detach())
    s1 = mod.refresh_eviction_scores(out_res.detach() + 10.0)
    s2 = mod.refresh_eviction_scores(out_res.detach() + 20.0)
    s3 = mod.refresh_eviction_scores(out_res.detach() + 30.0)
    assert torch.allclose(s0, s1) and torch.allclose(s0, s2)
    assert not torch.allclose(s0, s3)

    assert mod.should_suppress_prefetch(torch.tensor([0, 1, 2])) is False
    assert mod.should_suppress_prefetch(torch.tensor([0, 1, 2, 3])) is True
    assert mod.dense_batch_skips == 1
    assert should_suppress_dense_lookahead(torch.tensor([0, 1, 2]), 10, max_active_expert_ratio=0.35) is False
    assert should_suppress_dense_lookahead(torch.tensor([0, 1, 2, 3]), 10, max_active_expert_ratio=0.35) is True
