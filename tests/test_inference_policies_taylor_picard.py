"""Contract tests for higher-order Taylor forecasting and Picard step-batching."""

from __future__ import annotations

import importlib.util
import inspect

import pytest
import torch

from mirai.config.schema import ConfigError, InferenceConfig, TrainingConfig
from mirai.core.inference import diffusion_cache


def test_adaptive_cache_supports_forecast_order_parameter() -> None:
    sig = inspect.signature(diffusion_cache.AdaptivePredictionCache.__init__)
    assert "forecast_order" in sig.parameters, (
        "Expected forecast_order parameter on AdaptivePredictionCache"
    )


def test_picard_policy_module_exists() -> None:
    spec = importlib.util.find_spec("mirai.core.inference.policies.picard")
    assert spec is not None, "Expected mirai.core.inference.policies.picard module"


def test_taylor_and_picard_schema_defaults_and_mutual_exclusion() -> None:
    inf = InferenceConfig()
    assert hasattr(inf, "diffusion_cache_forecast_order"), "Missing inference.diffusion_cache_forecast_order"
    assert hasattr(inf, "picard_k2_enabled"), "Missing inference.picard_k2_enabled"
    assert hasattr(inf, "picard_k2_tol"), "Missing inference.picard_k2_tol"
    assert hasattr(inf, "picard_k2_max_iters"), "Missing inference.picard_k2_max_iters"
    assert inf.diffusion_cache_forecast_order == 1
    assert inf.picard_k2_enabled is False
    with pytest.raises(ConfigError):
        TrainingConfig.from_dict({
            "inference": {
                "diffusion_cache_threshold": 0.1,
                "picard_k2_enabled": True,
            }
        })


def test_legacy_order1_adaptive_cache_control() -> None:
    cache = diffusion_cache.AdaptivePredictionCache(
        threshold=0.5, max_reuse=2, steps=5, linear_forecast=True
    )
    x0 = torch.tensor([1.0, 2.0])
    y0 = torch.tensor([10.0, 20.0])
    t0 = torch.tensor(1.0)
    x1 = torch.tensor([1.01, 2.01])
    y1 = torch.tensor([8.0, 16.0])
    t1 = torch.tensor(0.8)
    assert cache.lookup((x0, t0)) is None
    cache.store((x0, t0), (y0,))
    assert cache.lookup((x1, t1)) is None
    cache.store((x1, t1), (y1,))
    pred = cache.lookup((torch.tensor([1.02, 2.02]), torch.tensor(0.6)))
    assert pred is not None
    assert torch.allclose(pred[0], torch.tensor([6.0, 12.0]), atol=1e-4)


def test_adaptive_cache_order2_quadratic_and_order_guards() -> None:
    with pytest.raises(ValueError):
        diffusion_cache.AdaptivePredictionCache(threshold=0.5, max_reuse=2, steps=6, linear_forecast=False, forecast_order=2)
    with pytest.raises(ValueError):
        diffusion_cache.AdaptivePredictionCache(threshold=0.5, max_reuse=2, steps=6, linear_forecast=True, forecast_order=4)

    cache = diffusion_cache.AdaptivePredictionCache(
        threshold=0.5, max_reuse=2, steps=6, linear_forecast=True, forecast_order=2
    )
    # Quadratic y(t) = t^2 sampled at t=1.0, 0.8, 0.6 -> extrapolated at t=0.4 must equal 0.16.
    for i, t_val in enumerate((1.0, 0.8, 0.6)):
        x = torch.tensor([1.0 + 0.001 * i, 2.0])
        y = torch.tensor([t_val * t_val, 2.0 * t_val * t_val])
        t = torch.tensor(t_val)
        cache.store((x, t), (y,))
    pred = cache.lookup((torch.tensor([1.003, 2.0]), torch.tensor(0.4)))
    assert pred is not None
    assert torch.allclose(pred[0], torch.tensor([0.16, 0.32]), atol=1e-4)


def test_picard_policy_convergence_odd_step_and_fallback() -> None:
    from mirai.core.inference.policies.picard import PicardBatchPolicy

    policy = PicardBatchPolicy(convergence_tol=1e-3, max_iters=4, solver_kind="rectified_flow")
    times = [0.0, 0.25, 0.5, 0.75]
    x0 = torch.tensor([1.0, -2.0])
    # Constant velocity -> exact solution x(t) = x0 + v*t in 1 Picard iteration.
    v = torch.tensor([2.0, 4.0])
    out, tel = policy.integrate(x0, times, lambda _x, _t: v)
    assert torch.allclose(out, x0 + 0.75 * v, atol=1e-5)
    assert tel.batches_attempted == 1
    assert tel.converged is True
    assert tel.fallbacks == 0
    assert tel.actual_nfe == 3  # 1 pair (2 evals) + 1 odd trailing step (1 eval)

    with pytest.raises(ValueError):
        PicardBatchPolicy(solver_kind="rk45")
    with pytest.raises(ValueError, match="Non-finite"):
        policy.integrate(x0, [0.0, 0.5, 1.0], lambda _x, _t: torch.tensor([float("nan"), 0.0]))

    # Non-constant velocity evaluates v1 once per K=2 Euler pair (no redundant NFE) and rejects non-finite v1.
    out_nc, tel_nc = policy.integrate(x0, [0.0, 0.25, 0.5], lambda x, t: x * (1.0 + t))
    assert tel_nc.actual_nfe == 2
    assert tel_nc.nfe_saved == 0
    assert bool(torch.isfinite(out_nc).all())
    with pytest.raises(ValueError, match="Non-finite"):
        policy.integrate(
            x0,
            [0.0, 0.5, 1.0],
            lambda x, t: x if t == 0.0 else torch.tensor([float("nan"), 0.0]),
        )
