"""CPU contracts for bounded expert recovery artifacts and request ownership."""

from concurrent.futures import Future
from threading import Event

import pytest
import torch

from mirai.core.moe.runtime.expert_miss_surrogate import (
    RecoveryBundle, RecoveryCompletion, RecoveryLayer, RecoveryRequest, RecoveryWorker,
    fit_recovery_layer, recovery_candidate_fingerprint,
)


def _layout():
    return {"layer": {"experts": 2, "input_width": 3, "output_width": 2,
                      "routing": {"top_k": 1}}}


def _bundle():
    return RecoveryBundle("sha256:" + "1" * 64, "sha256:" + "2" * 64, _layout(), {
        "layer": RecoveryLayer(torch.ones(2, 1, 3), torch.ones(2, 2, 1)),
    })


def test_recovery_bundle_round_trip_binds_model_routes_and_values(tmp_path):
    bundle = _bundle()
    path = tmp_path / "recovery.safetensors"
    bundle.save(path)
    restored = RecoveryBundle.load(path, baseline=bundle.baseline, layout=bundle.layout)
    assert restored.fingerprint() == bundle.fingerprint()
    assert recovery_candidate_fingerprint(restored) == recovery_candidate_fingerprint(bundle)
    with pytest.raises(ValueError, match="lineage"):
        RecoveryBundle.load(path, baseline="sha256:" + "3" * 64, layout=bundle.layout)
    different = _layout()
    different["layer"]["routing"]["top_k"] = 2
    with pytest.raises(ValueError, match="lineage"):
        RecoveryBundle.load(path, baseline=bundle.baseline, layout=different)
    restored.layers["layer"].down[0, 0, 0] = 2
    assert recovery_candidate_fingerprint(restored) != recovery_candidate_fingerprint(bundle)


@pytest.mark.parametrize("bad", [float("inf"), 3.4e38])
def test_recovery_factors_reject_nonfinite_and_bfloat16_overflow(bad):
    bundle = _bundle()
    bundle.layers["layer"].down[0, 0, 0] = bad
    with pytest.raises(ValueError, match="factors"):
        bundle.validate(baseline=bundle.baseline, layout=bundle.layout)


def test_calibration_fit_recovers_low_rank_map_and_enforces_bounds():
    torch.manual_seed(4)
    x = torch.randn(32, 3)
    weight = torch.tensor([[2.0, -1.0, 0.5], [-4.0, 2.0, -1.0]])
    y = x @ weight.T
    layer = fit_recovery_layer((x,), (y,), rank=1, ridge=1e-8, max_samples=32)
    predicted = (x @ layer.down[0].T) @ layer.up[0].T
    torch.testing.assert_close(predicted, y, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="rows"):
        fit_recovery_layer((x,), (y,), rank=1, ridge=1e-8, max_samples=31)


def test_calibration_rank_constraint_minimizes_ridge_objective_in_input_geometry():
    x = torch.diag(torch.tensor([100.0, 1.0]))
    y = torch.diag(torch.tensor([10.0, 2.0]))
    ridge = 0.1
    layer = fit_recovery_layer((x,), (y,), rank=1, ridge=ridge, max_samples=2)
    fitted = layer.down[0].T @ layer.up[0].T
    unconstrained = torch.linalg.solve(x.T @ x + ridge * torch.eye(2), x.T @ y)
    u, s, vh = torch.linalg.svd(unconstrained)
    coefficient_truncation = (u[:, :1] * s[:1]) @ vh[:1]

    def objective(weight):
        return (x @ weight - y).square().sum() + ridge * weight.square().sum()

    assert objective(fitted) + 1 < objective(coefficient_truncation)


def test_recovery_worker_has_no_queue_and_keeps_request_identity():
    entered, release = Event(), Event()
    worker = RecoveryWorker()
    request = RecoveryRequest("clip", 4, "layer", "cond", 2, 1)

    def compute():
        entered.set()
        assert release.wait(5)
        return ((0, torch.ones(1, 2)),)

    try:
        future = worker.submit(request, compute)
        assert future is not None and entered.wait(5)
        assert worker.submit(RecoveryRequest("clip", 5, "layer", "cond", 2, 2), compute) is None
        release.set()
        completion = future.result(timeout=5)
        assert isinstance(completion, RecoveryCompletion) and completion.request == request
        worker.finish(future)
        with pytest.raises(RuntimeError, match="active request"):
            worker.finish(Future())
    finally:
        release.set()
        worker.close()
    with pytest.raises(RuntimeError, match="closed"):
        worker.available()


def test_recovery_config_defaults_off_and_rejects_competing_paths():
    from mirai.config.schema import ConfigError, TrainingConfig

    assert TrainingConfig.from_dict({}).inference.expert_miss_surrogate_path == ""
    memory = {"expert_device_cache_policy": "oled_temporal", "expert_device_cache_gib": 1,
              "frozen_weight_quantization": "int8", "expert_weight_access": "chunked_dequant",
              "expert_dequant_chunk_size": 2, "moe_kernel_backend": "torch"}
    inference = {"expert_miss_surrogate_path": "recovery.safetensors"}
    cfg = TrainingConfig.from_dict({"memory": memory, "inference": inference})
    assert cfg.inference.expert_miss_surrogate_path == "recovery.safetensors"
    with pytest.raises(ConfigError, match="oled_temporal"):
        TrainingConfig.from_dict({"inference": inference})
    with pytest.raises(ConfigError, match="excludes"):
        TrainingConfig.from_dict({"memory": memory, "inference": {
            **inference, "temporal_expert_feature_cache": True,
            "temporal_expert_feature_cache_capacity_gib": 1,
        }})
