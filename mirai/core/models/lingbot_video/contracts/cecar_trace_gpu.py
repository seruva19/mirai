"""CUDA contract for native CECAR trace observation."""

import os

import pytest
import torch

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.lingbot_video.cecar import CecarTraceRun, trace_transfer_accounting
from mirai.core.moe.calibration.cecar import ReuseTraceWriter, inspect_reuse_trace
from mirai.core.moe.runtime.kernels import TorchChunkedKernelBackend
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock


pytestmark = pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)


def test_native_trace_keeps_outputs_routes_lru_and_accounted_transfers(tmp_path):
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("BF16 requires SM80+")
    torch.manual_seed(94)
    ffn = LingBotVideoSparseMoeBlock(8, 16, 4, 1, 16, "softmax", False, None, None, 1.0, 0).eval()
    with torch.no_grad():
        for weight in ffn.experts.parameters():
            weight.normal_(0, 0.1)
        ffn.router.weight.zero_()
        ffn.router.weight[:, :4].copy_(torch.eye(4) * 8)
    owner = CompressedGroupedExperts(ffn.experts, group_sizes=4, quant_format="int8",
                                     expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2)
    ffn.experts = owner
    ffn.router.to(device=device)
    ffn._mirai_moe_kernel_backend = TorchChunkedKernelBackend()
    cache = ExpertDeviceCache(1 << 20)
    owner.bind_expert_device_cache(cache, namespace="layer")
    assert trace_transfer_accounting([("layer", ffn, owner)], device) == "cpu_to_cuda_cache_load_subset"
    tokens = torch.eye(4, 8, device=device, dtype=torch.bfloat16).unsqueeze(0)
    policy = MoEOptimizationPolicy(moe_pair_dequant=False, moe_batched_dequant=True,
                                   moe_dispatch="vectorized", moe_dispatch_preprocess="host")
    lineage = {"model_sha256": "a" * 64, "adapter_sha256": "b" * 64,
               "scope": {"steps": 2, "cfg_scale": 1.0,
                         "layers": [{"name": "layer", "mapping": [0, 1, 2, 3]}]}}
    trajectories = [{"split": "train", "prompt_sha256": "c" * 64, "request_sha256": "e" * 64, "seed": 1},
                    {"split": "held_out", "prompt_sha256": "d" * 64, "request_sha256": "f" * 64, "seed": 2}]
    execution = {"format": "mirai.cecar.execution", "version": 1, "dispatch": "vectorized",
                 "preprocess": "host", "batched_dequant": True, "pair_dequant": False,
                 "batched_gather": False, "gemm_forward": "auto",
                 "layers": {"layer": {"access": "chunked_dequant", "chunk_size": 2}}}
    writer = ReuseTraceWriter(tmp_path / "trace.jsonl", lineage=lineage, trajectories=trajectories,
                              transfer_accounting="cpu_to_cuda_cache_load_subset",
                              execution=execution,
                              max_bytes=100000, max_visits=4)
    try:
        with torch.inference_mode(), active_moe_optimization_policy(policy):
            for trajectory in range(2):
                cache.clear()
                before = cache.snapshot()
                expected = []
                for _ in range(2):
                    output = ffn(tokens)
                    expected.append((output.clone(), ffn.router.last_top_indices.clone()))
                baseline = cache.snapshot()
                expected_order = tuple(cache._entries)
                assert baseline["transfer_bytes"] > before["transfer_bytes"]
                cache.clear()
                start = cache.snapshot()
                run = CecarTraceRun([("layer", ffn, owner)], writer=writer, trajectory=trajectory,
                                    device=device, cache=cache, steps=2, branches=("cond",))
                run.attach()
                try:
                    for step in range(2):
                        run.begin_branch(step, "cond")
                        actual = ffn(tokens)
                        run.end_branch()
                        torch.testing.assert_close(actual, expected[step][0], rtol=0, atol=0)
                        assert torch.equal(ffn.router.last_top_indices, expected[step][1])
                    run.finish()
                finally:
                    run.close()
                observed = cache.snapshot()
                assert tuple(cache._entries) == expected_order
                for key in ("transfer_requested_rows", "transfer_hit_rows", "transfer_miss_rows",
                            "transfer_unique_rows", "transfer_bytes"):
                    assert observed[key] - start[key] == baseline[key] - before[key]
        writer.finish(expected_visits=4)
    finally:
        writer.close()
    assert inspect_reuse_trace(tmp_path / "trace.jsonl").visits == 4
    assert not ffn._forward_hooks and not ffn.router._forward_hooks
