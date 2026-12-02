"""Contracts for learned expert prefetch and the native token layout."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.lingbot_video.learned_expert_prefetch import (
    LearnedExpertPrefetchRun,
    _rank_scores,
    _spatial_priority,
    _temporal_priority,
)
from mirai.core.moe.adaptation.cache_aware_router import SpatialCacheRouter, TemporalCacheRouter
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer
from mirai.vendors.lingbot_video.transformer_lingbot_video import _lingbot_video_temporal_pairs


class _Router(torch.nn.Module):
    def __init__(self, target):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[2.0, 0.0], [0.0, 2.0], [-1.0, -1.0]]))
        self.cache_aware_joint_aux = TemporalCacheRouter(self.weight, capacity=2)
        self.cache_aware_joint_spatial = SpatialCacheRouter(self.weight, target_layer=target)

    def forward(self, tokens):
        logits = F.linear(tokens.float(), self.weight.float())
        weights = logits.softmax(-1)
        indices = weights.topk(1, dim=-1).indices
        return indices, weights.gather(-1, indices), logits, weights, weights


def _model_and_layers(device="cpu"):
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList()
    layers = []
    for index in range(2):
        block = torch.nn.Module()
        block.ffn = torch.nn.Module()
        block.ffn.router = _Router(f"blocks.{1 - index}.ffn.router")
        model.blocks.append(block)
        owner = SimpleNamespace(
            num_experts=3, expert_mlp_spec=SimpleNamespace(tensor_names=("w1", "w3", "w2")),
        )
        layers.append(TemporalExpertLayer(f"blocks.{index}.ffn.experts", owner))
    return model.to(device).eval(), tuple(layers)


class _Residency:
    def __init__(self, layers):
        self.layers = layers
        self.device = torch.device("cpu")
        self.prefetch_limit = 6
        self.branch = ""
        self.requests = []

    def begin_branch(self, step, branch):
        self.branch = branch

    def active_lineage(self, name):
        return (self.branch, name)

    def schedule_predictions(self, predictions):
        self.requests.append(predictions)

    def end_branch(self):
        self.branch = ""


def test_learned_prefetch_config_is_explicit_and_excludes_other_residency_policies():
    from mirai.config.schema import ConfigError, TrainingConfig

    assert TrainingConfig.from_dict({}).inference.learned_expert_prefetch is False
    with pytest.raises(ConfigError, match="boolean"):
        TrainingConfig.from_dict({"inference": {"learned_expert_prefetch": "true"}})
    with pytest.raises(ConfigError, match="requires oled_temporal"):
        TrainingConfig.from_dict({"inference": {"learned_expert_prefetch": True}})
    config = {
        "model": {"type": "lingbot-video", "params": {
            "cache_aware_routing_mode": "joint_spatiotemporal", "cache_aware_working_set": 16,
            "cache_aware_aux_weight": 0.1, "moe_balance_mode": "off",
        }},
        "memory": {"expert_device_cache_policy": "oled_temporal", "expert_device_cache_gib": 1,
                   "frozen_weight_quantization": "int8", "expert_weight_access": "chunked_dequant",
                   "expert_dequant_chunk_size": 2, "moe_kernel_backend": "torch"},
        "inference": {"learned_expert_prefetch": True},
    }
    assert TrainingConfig.from_dict(config).inference.learned_expert_prefetch is True
    with pytest.raises(ConfigError, match="excludes feature reuse"):
        TrainingConfig.from_dict({**config, "inference": {
            "learned_expert_prefetch": True, "temporal_expert_feature_cache": True,
        }})


def test_learned_scores_use_only_packed_video_predecessors_and_successors():
    previous, following = _lingbot_video_temporal_pairs(
        grid=(2, 1, 2), text_lengths=[1, 3], packed_batch=True, device="cpu",
    )
    assert previous.tolist() == [0, 1, 5, 6]
    assert following.tolist() == [2, 3, 7, 8]
    tokens = torch.arange(24, dtype=torch.float32).reshape(12, 2) / 10
    logits = torch.randn(12, 3, generator=torch.Generator().manual_seed(7))
    weight = torch.tensor([[2.0, 0.0], [0.0, 2.0], [-1.0, -1.0]])
    expected_temporal = (logits[previous].softmax(-1) + F.linear(tokens[previous], weight).softmax(-1)).sum(0)
    expected_spatial = F.linear(tokens[following], weight).softmax(-1).sum(0)
    torch.testing.assert_close(_temporal_priority(tokens, logits, previous, weight), expected_temporal)
    torch.testing.assert_close(_spatial_priority(tokens, following, weight), expected_spatial)
    tokens[[4, 9, 10, 11]] = 10_000
    logits[[4, 9, 10, 11]] = 10_000
    torch.testing.assert_close(_temporal_priority(tokens, logits, previous, weight), expected_temporal)
    torch.testing.assert_close(_spatial_priority(tokens, following, weight), expected_spatial)
    assert _rank_scores(torch.tensor([2.0, 2.0, 1.0]), 2, base=5) == ((0, 5), (1, 4))


def test_learned_hooks_keep_native_routes_branch_lineage_and_cleanup():
    model, layers = _model_and_layers()
    residency = _Residency(layers)
    run = LearnedExpertPrefetchRun(model, residency)
    tokens = torch.randn(5, 2, generator=torch.Generator().manual_seed(8))
    previous, following = _lingbot_video_temporal_pairs(
        grid=(2, 1, 2), text_lengths=[1], packed_batch=False, device="cpu",
    )
    baseline = [block.ffn.router(tokens) for block in model.blocks]
    run.attach()
    try:
        with torch.no_grad():
            for branch in ("cond", "uncond"):
                run.begin_branch(0, branch)
                run.set_layout(5, previous, following)
                for block, expected in zip(model.blocks, baseline):
                    result = block.ffn.router(tokens)
                    assert all(torch.equal(actual, original) for actual, original in zip(result, expected))
                run.end_branch()
        assert len(residency.requests) == 4
        assert list(residency.requests[0]) == [("cond", layers[0].name), ("cond", layers[1].name)]
        assert list(residency.requests[1]) == [("cond", layers[1].name)]
        assert list(residency.requests[2]) == [("uncond", layers[0].name), ("uncond", layers[1].name)]
        assert all(sum(len(experts) for experts in call.values()) * 3 <= residency.prefetch_limit
                   for call in residency.requests)
        with pytest.raises(ValueError, match="lineage"):
            run.begin_branch(0, "cond")
        with torch.no_grad():
            model.blocks[0].ffn.router.cache_aware_joint_aux.weight.add_(1)
        with pytest.raises(RuntimeError, match="changed"):
            run.begin_branch(1, "cond")
    finally:
        run.close()
    assert not hasattr(model, "_mirai_learned_prefetch_run")
    assert all(not block.ffn.router._forward_hooks for block in model.blocks)


def test_learned_hook_rejects_out_of_order_visits_and_cleans_up():
    model, layers = _model_and_layers()
    run = LearnedExpertPrefetchRun(model, _Residency(layers))
    run.attach()
    try:
        with torch.no_grad():
            run.begin_branch(0, "cond")
            run.set_layout(5, torch.tensor([0, 1]), torch.tensor([2, 3]))
            with pytest.raises(RuntimeError, match="ordered inference visit"):
                model.blocks[1].ffn.router(torch.ones(5, 2))
    finally:
        run.close()
    assert not hasattr(model, "_mirai_learned_prefetch_run")
    assert all(not block.ffn.router._forward_hooks for block in model.blocks)


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_cuda_learned_prefetch_uses_pinned_sources_and_bounded_cache():
    from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
    from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertRun
    from mirai.core.training.residency.device_residency import DeviceResidencyPlanner

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("learned expert prefetch requires SM80+")
    model, layers = _model_and_layers(device)
    for index, layer in enumerate(layers):
        owner = layer.owner
        owner._packed_source = None
        owner._packed_tensor_names = {}
        owner._expert_device_cache_namespace = f"layer{index}"
        for projection in owner.expert_mlp_spec.tensor_names:
            setattr(owner, f"{projection}_int8", torch.ones((3, 2, 2), dtype=torch.int8).pin_memory())
            setattr(owner, f"{projection}_scale", torch.ones((3, 2, 1)).pin_memory())
    cache = ExpertDeviceCache(1024, admission_policy="oled_temporal")
    residency = TemporalExpertRun(
        layers, model="model", device=device, planner=DeviceResidencyPlanner(4096),
        feature_threshold=None, feature_span=0, feature_capacity_bytes=0,
        prefetch_cache=cache, route_history=False,
    )
    run = LearnedExpertPrefetchRun(model, residency)
    run.attach()
    tokens = torch.randn((5, 2), device=device, dtype=torch.bfloat16)
    previous, following = _lingbot_video_temporal_pairs(
        grid=(2, 1, 2), text_lengths=[1], packed_batch=False, device=device,
    )
    try:
        with torch.no_grad():
            for branch in ("cond", "uncond"):
                run.begin_branch(0, branch)
                run.set_layout(5, previous, following)
                for block, layer in zip(model.blocks, layers):
                    indices, scores, *_ = block.ffn.router(tokens)
                    assert residency.execute(layer.owner, tokens, scores, indices) is None
                run.end_branch()
                assert 0 < cache.snapshot()["resident_bytes"] <= 1024
    finally:
        run.close()
        residency.close()
    assert cache.snapshot()["resident_bytes"] == 0


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_cuda_learned_prefetch_preserves_packed_expert_lora():
    from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
    from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertRun
    from mirai.core.training.residency.device_residency import DeviceResidencyPlanner

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("learned expert prefetch requires SM80+")
    torch.manual_seed(613)
    model, layer_descriptors = _model_and_layers(device)
    layers = []
    for descriptor in layer_descriptors:
        owner = CompressedGroupedExperts.from_empty(
            num_experts=3, group_sizes=2, quant_format="int8",
            expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
        )
        for projection, shape in (("w1", (3, 4, 2)), ("w3", (3, 4, 2)), ("w2", (3, 2, 4))):
            owner.load_dense_weight(projection, torch.randn(shape) / 4)
            for suffix in ("int8", "scale"):
                name = f"{projection}_{suffix}"
                setattr(owner, name, getattr(owner, name).pin_memory())
            adapter = owner.attach_expert_lora(tensor_name=projection, adapter_name="probe", rank=2, alpha=2)
            with torch.no_grad():
                adapter.lora_b.normal_(0, 0.1)
            adapter.to(device=device, dtype=torch.bfloat16)
        layers.append(TemporalExpertLayer(descriptor.name, owner))
    cache = ExpertDeviceCache(2048, admission_policy="oled_temporal")
    tokens = torch.randn((5, 2), device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        baseline = []
        for block, layer in zip(model.blocks, layers):
            indices, scores, *_ = block.ffn.router(tokens)
            baseline.append((indices.clone(), scores.clone(), layer.owner.run_direct_routed(tokens, scores, indices)))
    for index, layer in enumerate(layers):
        layer.owner.bind_expert_device_cache(cache, namespace=f"layer{index}")
    residency = TemporalExpertRun(
        tuple(layers), model="model", device=device, planner=DeviceResidencyPlanner(4096),
        feature_threshold=None, feature_span=0, feature_capacity_bytes=0,
        prefetch_cache=cache, route_history=False,
    )
    run = LearnedExpertPrefetchRun(model, residency)
    for layer in layers:
        layer.owner._temporal_expert_run = residency
    run.attach()
    previous, following = _lingbot_video_temporal_pairs(
        grid=(2, 1, 2), text_lengths=[1], packed_batch=False, device=device,
    )
    try:
        with torch.no_grad():
            for branch in ("cond", "uncond"):
                run.begin_branch(0, branch)
                run.set_layout(5, previous, following)
                for block, layer, (expected_ids, expected_scores, expected) in zip(model.blocks, layers, baseline):
                    indices, scores, *_ = block.ffn.router(tokens)
                    actual = layer.owner.run_direct_routed(tokens, scores, indices)
                    assert torch.equal(indices, expected_ids)
                    assert torch.equal(scores, expected_scores)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                run.end_branch()
                assert 0 < cache.snapshot()["resident_bytes"] <= 2048
    finally:
        run.close()
        for layer in layers:
            del layer.owner._temporal_expert_run
        residency.close()
    assert cache.snapshot()["resident_bytes"] == 0
