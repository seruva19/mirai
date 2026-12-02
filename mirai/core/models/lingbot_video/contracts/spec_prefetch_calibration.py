"""Contracts for bounded native speculative-prefetch trace capture."""

from __future__ import annotations

import pytest
import torch

from mirai.core.models.lingbot_video.spec_prefetch_calibration import (
    SpecPrefetchTraceCapture, _TraceBuffer,
)
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoRouter


class _Residency:
    def __init__(self, layers):
        self.layers = layers
        self.device = torch.device("cpu")
        self.active = None

    def begin_branch(self, step, branch):
        assert self.active is None
        self.active = (step, branch)

    def end_branch(self):
        assert self.active is not None
        self.active = None


def _capture(*, max_bytes=1024 * 1024, samples=3, branches=("cond", "uncond")):
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList()
    layers = []
    for index in range(3):
        block = torch.nn.Module()
        block.ffn = torch.nn.Module()
        block.ffn.router = LingBotVideoRouter(2, 4, 2, "sigmoid" if index == 1 else "softmax",
                                               True, None, None, 1.0)
        with torch.no_grad():
            block.ffn.router.weight.copy_(torch.tensor([[0.2, 0.1], [-0.2, 0.1],
                                                         [0.1, -0.2], [-0.1, -0.1]]))
            block.ffn.router.e_score_correction_bias[3] = 4.0
        model.blocks.append(block)
        layers.append(TemporalExpertLayer(f"blocks.{index}.ffn.experts", object()))
    model.eval()
    buffer = _TraceBuffer(max_rows=16, max_bytes=max_bytes)
    residency = _Residency(tuple(layers))
    capture = SpecPrefetchTraceCapture(model, residency, trajectory_id="a" * 64,
                                       prompt_sha256="b" * 64, steps=1, branches=branches,
                                       samples=samples, buffer=buffer)
    return model, residency, capture, buffer


def test_native_trace_uses_identical_valid_positions_and_native_scores_per_pair():
    model, residency, capture, buffer = _capture()
    routers = [block.ffn.router for block in model.blocks]
    mask = torch.tensor([1, 0, 1, 1, 0, 1], dtype=torch.float32)
    base = torch.tensor([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4],
                         [0.4, 0.5], [0.5, 0.6], [0.6, 0.7]])
    expected = {}
    with torch.no_grad():
        for branch, shift in (("cond", 0.0), ("uncond", 1.0)):
            inputs = [base + shift + index for index in range(3)]
            expected[branch] = (inputs, [router(tokens, valid_token_mask=mask)
                                         for router, tokens in zip(routers, inputs)])
        capture.attach()
        try:
            for branch, shift in (("cond", 0.0), ("uncond", 1.0)):
                capture.begin_branch(0, branch)
                for index, router in enumerate(routers):
                    router(base + shift + index, valid_token_mask=mask)
                capture.end_branch()
            capture.finish()
        finally:
            capture.close()
    assert residency.active is None
    assert not any(router._forward_hooks for router in routers)
    assert [(row["branch"], row["source"], row["target"]) for row in buffer.rows] == [
        (branch, f"blocks.{index}.ffn.experts", f"blocks.{index + 1}.ffn.experts")
        for branch in ("cond", "uncond") for index in range(2)
    ]
    for branch in ("cond", "uncond"):
        rows = [row for row in buffer.rows if row["branch"] == branch]
        inputs, native = expected[branch]
        positions = [int(torch.nonzero((inputs[0] == sample).all(dim=1), as_tuple=True)[0].item())
                     for sample in rows[0]["inputs"]]
        assert all(mask[position] == 1 for position in positions)
        assert torch.equal(rows[1]["inputs"], inputs[1][positions])
        for index, row in enumerate(rows):
            scores = native[index + 1][3][positions].float()
            torch.testing.assert_close(row["target_probabilities"], scores / scores.sum(dim=-1, keepdim=True))
            assert torch.equal(row["target_experts"], native[index + 1][0][positions])
            assert torch.all(row["target_experts"].eq(3).any(dim=-1))
            for value in (row["inputs"], row["target_probabilities"], row["target_experts"]):
                assert value.device.type == "cpu" and value.is_contiguous()
                assert value.untyped_storage().nbytes() == value.numel() * value.element_size()


@pytest.mark.parametrize("invalid", ["delta", "scope", "mask", "order"])
def test_capture_rejects_modified_or_misaligned_calls_and_removes_hooks(invalid):
    model, _, capture, _ = _capture(branches=("cond",))
    routers = [block.ffn.router for block in model.blocks]
    tokens = torch.ones(5, 2)
    capture.attach()
    try:
        with torch.no_grad():
            capture.begin_branch(0, "cond")
            with pytest.raises((ValueError, RuntimeError)):
                if invalid == "order":
                    routers[1](tokens)
                elif invalid == "delta":
                    routers[0](tokens, logit_delta=torch.zeros(5, 4))
                elif invalid == "scope":
                    routers[0](tokens, route_scope_mask=torch.ones(5))
                else:
                    routers[0](tokens, valid_token_mask=torch.ones(5))
                    routers[1](tokens, valid_token_mask=torch.tensor([1., 1., 1., 0., 1.]))
    finally:
        capture.close()
    assert not any(router._forward_hooks for router in routers)


def test_capture_enforces_branch_order_and_tensor_limit():
    model, _, capture, _ = _capture(max_bytes=8)
    capture.attach()
    try:
        with pytest.raises(ValueError, match="branch"):
            capture.begin_branch(0, "uncond")
        with torch.no_grad():
            capture.begin_branch(0, "cond")
            with pytest.raises(ValueError, match="byte bound"):
                model.blocks[0].ffn.router(torch.ones(5, 2))
    finally:
        capture.close()
    assert not any(block.ffn.router._forward_hooks for block in model.blocks)


def test_sample_selection_is_deterministic_for_same_trajectory():
    observations = []
    for _ in range(2):
        model, _, capture, buffer = _capture(branches=("cond",))
        capture.attach()
        try:
            with torch.no_grad():
                capture.begin_branch(0, "cond")
                for block in model.blocks:
                    block.ffn.router(torch.arange(20, dtype=torch.float32).reshape(10, 2))
                capture.end_branch()
                capture.finish()
        finally:
            capture.close()
        observations.append(buffer.rows[0]["inputs"])
    assert torch.equal(*observations)
