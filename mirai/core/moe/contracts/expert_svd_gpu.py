"""Remote CUDA contracts for SVD HOT/STAGE physical residency."""

import json
import os

import pytest
import torch

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
from mirai.core.moe.contracts.expert_svd import make_owner, make_provider
from mirai.core.moe.runtime.expert_tier_cache import measure_svd_tier_profile
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer, TemporalExpertRun
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)
def test_svd_measured_hot_stage_matches_reference_and_rejects_mutation(tmp_path):
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("expert temporal execution requires SM80+")
    provider, _, tensors, _ = make_provider(pin=True)
    owner = make_owner(provider)
    cache = ExpertDeviceCache(320, admission_policy="mira_hot_stage")
    owner.bind_expert_device_cache(cache, namespace="layer")
    layers = (TemporalExpertLayer("layer", owner),)
    profile = measure_svd_tier_profile(layers, device=device, rows=2, warmup=1, repeats=2,
                                       max_sample_bytes=1 << 20)
    path = tmp_path / "svd-profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    x = torch.randn(4, 4, device=device, dtype=torch.bfloat16)
    routes = torch.tensor([[0, 1], [1, 0], [1, 0], [0, 1]], device=device)
    scores = torch.full((4, 2), 0.5, device=device)
    owner.bind_expert_device_cache(ExpertDeviceCache(), namespace="layer")
    with torch.inference_mode():
        expected = owner.run_direct_routed(x, scores, routes)
    owner.bind_expert_device_cache(cache, namespace="layer")
    run = TemporalExpertRun(layers, model="m", device=device, planner=DeviceResidencyPlanner(4096),
                            feature_threshold=None, feature_span=0, feature_capacity_bytes=0,
                            prefetch_cache=cache, tier_profile_path=str(path))
    owner._temporal_expert_run = run
    try:
        with torch.inference_mode():
            for step in (0, 1):
                run.begin_branch(step, "cond")
                actual = owner.run_direct_routed(x, scores, routes)
                run.end_branch()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            snapshot = cache.snapshot()
            assert snapshot["resident_bytes"] <= snapshot["capacity_bytes"]
            assert snapshot["prefetch_transfer_bytes"] > 0
            tensors["w1u"].add_(1)
            with pytest.raises(RuntimeError, match="changed"):
                run.begin_branch(2, "cond")
    finally:
        del owner._temporal_expert_run
        run.close()
