"""Remote CUDA contracts for speculative expert transfers and native parity."""

import os
from types import SimpleNamespace

import pytest
import torch

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.lingbot_video.spec_prefetch import SpecPrefetchRun
from mirai.core.moe.runtime.kernels import TorchChunkedKernelBackend
from mirai.core.moe.runtime.spec_prefetch import SpecPrefetchArtifact
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer, TemporalExpertRun
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock


pytestmark = pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)


def test_native_routes_scores_outputs_and_real_async_transfer_match():
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("BF16 requires SM80+")
    torch.manual_seed(94)
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList()
    layers = []
    for index in range(2):
        block = torch.nn.Module()
        ffn = LingBotVideoSparseMoeBlock(8, 16, 4, 1, 16, "softmax", False, None, None, 1.0, 0).eval()
        with torch.no_grad():
            for weight in ffn.experts.parameters():
                weight.normal_(0, 0.1)
            ffn.router.weight.zero_()
            ffn.router.weight[:, :4].copy_(torch.eye(4) * 8)
        owner = CompressedGroupedExperts(ffn.experts, group_sizes=4, quant_format="int8",
                                         expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2)
        for projection in owner.expert_mlp_spec.tensor_names:
            for suffix in ("int8", "scale"):
                name = f"{projection}_{suffix}"
                setattr(owner, name, getattr(owner, name).pin_memory())
        ffn.experts = owner
        ffn.router.to(device=device)
        ffn._mirai_moe_kernel_backend = TorchChunkedKernelBackend()
        block.ffn = ffn
        model.blocks.append(block)
        layers.append(TemporalExpertLayer(f"blocks.{index}.ffn.experts", owner))
    model.eval()
    layers = tuple(layers)
    payload = {
        "format": "mirai.spec_prefetch", "version": 1, "lineage": {"test": "same"},
        "training": {"trace_sha256": "a" * 64, "profile_sha256": "b" * 64,
                     "train_rows": 2, "held_out_rows": 1},
        "adapters": [{"source": layers[0].name, "target": layers[1].name,
                      "down": torch.eye(2, 8), "up": torch.tensor([[2., 0.], [0., 2.], [0., 0.], [-1., -1.]]),
                      "window": {"max_experts": 2, "max_bytes": 1 << 20, "window_us": 1_000_000.,
                                 "bytes_per_second": 1_000_000_000., "transfer_overhead_us": 0.}}],
    }
    artifact = SpecPrefetchArtifact.from_payload(payload, expected_lineage=payload["lineage"])
    inputs = torch.eye(4, 8, device=device, dtype=torch.bfloat16).unsqueeze(0)
    policy = MoEOptimizationPolicy(moe_pair_dequant=False, moe_batched_dequant=True,
                                   moe_dispatch="vectorized", moe_dispatch_preprocess="host")

    def execute(candidate):
        cache = ExpertDeviceCache(1 << 20, admission_policy="oled_temporal")
        for index, layer in enumerate(layers):
            layer.owner.bind_expert_device_cache(cache, namespace=f"layer{index}")
        planner = DeviceResidencyPlanner(2 << 20)
        temporal = TemporalExpertRun(layers, model="model", device=device, planner=planner,
                                     feature_threshold=None, feature_span=0, feature_capacity_bytes=0,
                                     prefetch_cache=cache)
        for layer in layers:
            layer.owner._temporal_expert_run = temporal
        wrapper = SpecPrefetchRun(model, temporal, artifact, planner) if candidate else None
        if wrapper:
            wrapper.attach()
        owner = wrapper or temporal
        observations = []
        transfer_deltas = []
        try:
            with torch.inference_mode(), active_moe_optimization_policy(policy):
                for step in range(2):
                    for branch in ("cond", "uncond"):
                        owner.begin_branch(step, branch)
                        hidden = inputs
                        before = cache.snapshot()["prefetch_transfer_bytes"]
                        for index, block in enumerate(model.blocks):
                            hidden = block.ffn(hidden)
                            observations.append((hidden.clone(), block.ffn.router.last_top_indices.clone(),
                                                 block.ffn.router.last_top_scores.clone()))
                            if index == 0:
                                transfer_deltas.append(cache.snapshot()["prefetch_transfer_bytes"] - before)
                        owner.end_branch()
                        assert cache.snapshot()["resident_bytes"] <= 1 << 20
        finally:
            if wrapper:
                wrapper.close()
            for layer in layers:
                del layer.owner._temporal_expert_run
            temporal.close()
        return observations, transfer_deltas

    baseline, _ = execute(False)
    actual, deltas = execute(True)
    assert deltas[0] > 0
    assert all(0 <= value <= 1 << 20 for value in deltas)
    for actual_visit, baseline_visit in zip(actual, baseline):
        for result, expected in zip(actual_visit, baseline_visit):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert all(not block.ffn.router._forward_pre_hooks for block in model.blocks)
