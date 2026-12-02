"""Synthetic CUDA probes for pruning and generation-bound cache publication."""

from __future__ import annotations

import os

import pytest
import torch

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer, TemporalExpertRun
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner


pytestmark = pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)


def test_packed_temporal_warmup_and_pruned_reference(monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("BF16 requires SM80+")
    owner = CompressedGroupedExperts.from_empty(
        num_experts=4, group_sizes=4, quant_format="int8",
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
    )
    for key, shape in (("w1", (4, 12, 8)), ("w3", (4, 12, 8)), ("w2", (4, 8, 12))):
        owner.load_dense_weight(key, torch.randn(shape) * 0.1)
    owner = owner.to(device)
    run = TemporalExpertRun(
        (TemporalExpertLayer("layer", owner),), model="m", device=device,
        planner=DeviceResidencyPlanner(1 << 20), feature_threshold=None,
        feature_span=0, feature_capacity_bytes=0, prefetch_cache=None,
        warmup_pruning=True, version_module=owner,
    )
    owner._temporal_expert_run = run
    tokens = torch.randn(3, 8, device=device, dtype=torch.bfloat16)
    routes = torch.tensor([[0, 1], [0, 2], [0, 1]], device=device)
    scores = torch.tensor([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5]], device=device)
    calls = []
    original = owner._run_expert_chunk

    def trace(*args, **kwargs):
        calls.extend(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, "_run_expert_chunk", trace)
    try:
        with torch.inference_mode():
            for step in (0, 1):
                run.begin_branch(step, "cond")
                owner.run_direct_routed(tokens, scores, routes)
                run.end_branch()
            calls.clear()
            run.begin_branch(2, "cond")
            actual = owner.run_direct_routed(tokens, scores, routes)
            run.end_branch()
            assert calls == [0, 1]
            expected = torch.zeros_like(tokens, dtype=torch.float32)
            for expert in (0, 1):
                assignments = torch.nonzero(routes == expert, as_tuple=False)
                rows, slots = assignments[:, 0], assignments[:, 1]
                weights = [owner._dequantize_expert(key, expert, dtype=tokens.dtype, device=device)
                           for key in ("w1", "w3", "w2")]
                selected = tokens.index_select(0, rows)
                gate = torch.nn.functional.linear(selected, weights[0])
                up = torch.nn.functional.linear(selected, weights[1])
                value = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, weights[2])
                expected.index_add_(0, rows, value.float() * scores[rows, slots, None])
            torch.testing.assert_close(actual, expected.to(tokens.dtype), rtol=3e-2, atol=3e-3)
    finally:
        del owner._temporal_expert_run
        run.close()


def test_cuda_reader_fence_and_late_load_generation():
    device = torch.device("cuda", torch.cuda.current_device())
    cache = ExpertDeviceCache(128)
    key = cache.key("layer:w", 0, device)
    value = (torch.ones(8, device=device), torch.ones(8, device=device))
    assert cache.put(key, value)
    lease = cache.acquire(key)
    assert lease is not None
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        result = lease.value[0].clone()
        fence = torch.cuda.Event()
        fence.record()
        lease.release(fence)
    ticket = cache.load_ticket(cache.key("layer:w", 1, device))
    cache.clear()
    assert not ticket.publish(value, fence=fence)
    torch.testing.assert_close(result.cpu(), value[0].cpu())


def test_cuda_native_scalar_folding_signed_duplicates_and_full_retention(tmp_path):
    from mirai.core.models.lingbot_video.scalar_expert_folding import (
        ScalarFoldingRun, scalar_folding_evaluation,
    )
    from mirai.core.moe.contracts.dynamic_expert_folding import _scalar_bundle, _scalar_native_fixture
    from mirai.core.moe.runtime.specs import active_moe_optimization_policy

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("BF16 requires SM80+")
    pipeline, ffn, owner = _scalar_native_fixture(device)
    tokens = torch.randn(4, 8, device=device, dtype=torch.bfloat16)
    indices = torch.tensor([[0, 1], [2, 1], [1, 2], [2, 0]], device=device)
    scores = torch.tensor([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5], [0.4, 0.6]], device=device)
    bundle, _ = _scalar_bundle(pipeline)
    path = tmp_path / "bundle.json"
    bundle.save(path)
    with torch.inference_mode(), active_moe_optimization_policy(pipeline._moe_optimization_policy):
        with scalar_folding_evaluation(pipeline, str(path), device) as run:
            run.begin_branch(0, "cond")
            actual = ffn._run_selected_experts(tokens, scores, indices)
            run.end_branch()
            values = owner._run_expert_chunk(tokens.unsqueeze(0), [0], torch.tensor([0], device=device),
                                             device=device)[0]
            factors = torch.tensor([[0.1], [-1.0], [0.5], [1.8]], device=device)
            torch.testing.assert_close(actual, (values.float() * factors).to(tokens.dtype), rtol=3e-2, atol=3e-3)
        assert not hasattr(ffn, "_mirai_scalar_folding")
        baseline = ffn._run_selected_experts(tokens, scores, indices)
        full, _ = _scalar_bundle(pipeline, retained=(0, 1, 2))
        identity = ScalarFoldingRun(pipeline, full, device)
        ffn._mirai_scalar_folding = (identity, "blocks.0.ffn")
        try:
            identity.begin_branch(0, "cond")
            actual = ffn._run_selected_experts(tokens, scores, indices)
            identity.end_branch()
            assert torch.equal(actual, baseline)
        finally:
            del ffn._mirai_scalar_folding
