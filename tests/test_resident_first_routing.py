"""Contract tests for deterministic resident-first routing policy."""

from __future__ import annotations

import pytest

from mirai.config.schema import ConfigError, InferenceConfig, TrainingConfig
from mirai.core.moe.adaptation import cache_aware_router


def test_resident_first_policy_exported() -> None:
    assert hasattr(cache_aware_router, "ResidentFirstRouterPolicy"), (
        "Expected ResidentFirstRouterPolicy in cache_aware_router"
    )


def test_resident_first_schema_defaults_and_bounds() -> None:
    inf = InferenceConfig()
    assert hasattr(inf, "resident_first_enabled"), "Missing inference.resident_first_enabled"
    assert hasattr(inf, "resident_first_max_dropped_mass"), "Missing inference.resident_first_max_dropped_mass"
    assert hasattr(inf, "resident_first_min_score_ratio"), "Missing inference.resident_first_min_score_ratio"
    assert inf.resident_first_enabled is False
    assert inf.resident_first_max_dropped_mass == 0.0
    assert inf.resident_first_min_score_ratio == 0.0
    with pytest.raises(ConfigError):
        TrainingConfig.from_dict({
            "inference": {
                "resident_first_enabled": True,
                "resident_first_max_dropped_mass": 1.5,
            }
        })


def test_legacy_ready_surrogate_policy_control() -> None:
    assert hasattr(cache_aware_router, "ReadySurrogatePolicy")
    assert hasattr(cache_aware_router, "CacheAvailability")
    assert hasattr(cache_aware_router, "require_same_generation")


def _make_availability(resident_flags: list[bool], generation: int = 1):
    layout = cache_aware_router.ExpertCacheLayout(
        namespace="layer0",
        projections=("w1",),
        logical_to_physical=tuple(range(len(resident_flags))),
    )
    return cache_aware_router.CacheAvailability(
        layout=layout,
        generation=generation,
        device="cpu",
        ready_keys=frozenset(
            key
            for logical_idx, is_res in enumerate(resident_flags)
            if is_res
            for key in layout.keys(logical_idx, "cpu")
        ),
    )


def test_resident_first_routing_bounds_and_determinism() -> None:
    import math
    import torch

    scores = torch.tensor([[0.50, 0.20, 0.15, 0.15]])
    native_idx = torch.tensor([[0, 1]], dtype=torch.int64)
    native_w = torch.tensor([[0.80, 0.20]])
    # Expert 1 is evicted; experts 2 and 3 are resident with identical scores -> pick lowest index (2).
    avail = _make_availability([True, False, True, True])

    policy = cache_aware_router.ResidentFirstRouterPolicy(
        max_dropped_mass=0.25,
        min_score_ratio=0.5,
    )
    with pytest.raises(RuntimeError, match="inference_mode"):
        policy.substitute(scores, native_idx, native_w, avail)

    with torch.inference_mode():
        routes, metrics = policy.substitute(scores, native_idx, native_w, avail)
        assert routes.indices.tolist() == [[0, 2]]
        assert metrics["evicted_extents_saved"] == 1.0
        assert metrics["dropped_mass_p95"] <= 0.25 + 1e-9
        assert math.isfinite(metrics["route_kl_div"]) and metrics["route_kl_div"] >= 0.0
        assert 0.0 <= metrics["jaccard_overlap"] <= 1.0

        # Disabled / zero-drop guard leaves routes untouched.
        noop = cache_aware_router.ResidentFirstRouterPolicy(max_dropped_mass=0.0, min_score_ratio=0.0)
        unchanged, noop_metrics = noop.substitute(scores, native_idx, native_w, avail)
        assert unchanged.indices.tolist() == native_idx.tolist()
        assert noop_metrics["evicted_extents_saved"] == 0.0
        assert noop_metrics["jaccard_overlap"] == 1.0

        # Strict score ratio blocks replacement when resident score < ratio * evicted score.
        strict = cache_aware_router.ResidentFirstRouterPolicy(max_dropped_mass=0.5, min_score_ratio=0.95)
        kept, strict_metrics = strict.substitute(scores, native_idx, native_w, avail)
        assert kept.indices.tolist() == native_idx.tolist()
        assert strict_metrics["evicted_extents_saved"] == 0.0
