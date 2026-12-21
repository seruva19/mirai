"""Contract tests for multi-seed layer reuse and coarse-to-fine hybrid relay policies."""

from __future__ import annotations

import importlib.util

import pytest

from mirai.config.schema import ConfigError, InferenceConfig, TrainingConfig
from mirai.core.inference.session import CrossClipExpertUnionPlan


def test_multiseed_and_hybrid_relay_modules_exist() -> None:
    assert importlib.util.find_spec("mirai.core.inference.policies.multi_seed_reuse") is not None, (
        "Expected mirai.core.inference.policies.multi_seed_reuse module"
    )
    assert importlib.util.find_spec("mirai.core.inference.policies.hybrid_relay") is not None, (
        "Expected mirai.core.inference.policies.hybrid_relay module"
    )


def test_multiseed_and_relay_schema_defaults_and_mutual_exclusion() -> None:
    inf = InferenceConfig()
    assert hasattr(inf, "multi_seed_layer_reuse"), "Missing inference.multi_seed_layer_reuse"
    assert hasattr(inf, "hybrid_relay_enabled"), "Missing inference.hybrid_relay_enabled"
    assert hasattr(inf, "hybrid_relay_sigma_switch"), "Missing inference.hybrid_relay_sigma_switch"
    assert hasattr(inf, "hybrid_relay_draft_provider"), "Missing inference.hybrid_relay_draft_provider"
    assert inf.multi_seed_layer_reuse is False
    assert inf.hybrid_relay_enabled is False
    with pytest.raises(ConfigError):
        TrainingConfig.from_dict({
            "inference": {
                "multi_seed_layer_reuse": True,
                "hybrid_relay_enabled": True,
                "hybrid_relay_draft_provider": "dummy_provider",
            }
        })


def test_legacy_cross_clip_union_plan_control() -> None:
    plan = CrossClipExpertUnionPlan.from_requests([]) if hasattr(CrossClipExpertUnionPlan, "from_requests") else CrossClipExpertUnionPlan
    assert plan is not None


def test_multiseed_reuse_loads_union_once_with_isolated_rng() -> None:
    import torch
    from mirai.core.inference.policies.multi_seed_reuse import (
        MultiSeedLayerReusePolicy,
        SeedExecutionRequest,
    )

    policy = MultiSeedLayerReusePolicy()
    reqs = [
        SeedExecutionRequest(seed=10, latent=torch.zeros(4)),
        SeedExecutionRequest(seed=20, latent=torch.zeros(4)),
        SeedExecutionRequest(seed=10, latent=torch.zeros(4)),
    ]
    experts_per_seed = [[0, 2], [2, 3], [0, 2]]
    loaded_ids: list[int] = []

    def load_fn(eid: int) -> torch.Tensor:
        loaded_ids.append(eid)
        return torch.full((4,), float(eid + 1))

    def apply_fn(lat: torch.Tensor, w: torch.Tensor, gen: torch.Generator, _cond) -> torch.Tensor:
        return lat + w + torch.randn(4, generator=gen)

    outs = policy.run_layer(reqs, experts_per_seed, load_fn, apply_fn)
    assert loaded_ids == [0, 2, 3]
    assert policy.expert_loads == 3
    assert policy.seeds_executed == 3
    assert torch.allclose(outs[0], outs[2])
    assert not torch.allclose(outs[0], outs[1])


def test_hybrid_relay_compatibility_and_unload_ordering() -> None:
    import torch
    from mirai.core.inference.policies.hybrid_relay import (
        HybridRelayPolicy,
        RelayCompatibilityFingerprint,
    )

    events: list[str] = []

    class FakeProvider:
        def __init__(self, name: str, fp: RelayCompatibilityFingerprint) -> None:
            self.name = name
            self._fp = fp

        def compatibility_fingerprint(self) -> RelayCompatibilityFingerprint:
            return self._fp

        def load(self) -> None:
            events.append(f"load:{self.name}")

        def unload(self) -> None:
            events.append(f"unload:{self.name}")

        def step(self, latents: torch.Tensor, sigma: float, _ctx) -> torch.Tensor:
            events.append(f"step:{self.name}:{sigma}")
            return latents + sigma

    fp_ok = RelayCompatibilityFingerprint("vae-v1", 16, "flow_zero_to_one", 3.0)
    fp_bad = RelayCompatibilityFingerprint("vae-v2", 16, "flow_zero_to_one", 3.0)
    relay = HybridRelayPolicy(sigma_switch=0.5)

    with pytest.raises(ValueError, match="VAE signature mismatch"):
        relay.run(torch.zeros(2), [0.9, 0.3], FakeProvider("d", fp_ok), FakeProvider("c", fp_bad))
    with pytest.raises(ValueError):
        HybridRelayPolicy(sigma_switch=1.0)

    out, meta = relay.run(torch.zeros(2), [0.8, 0.6, 0.4, 0.2], FakeProvider("d", fp_ok), FakeProvider("c", fp_ok))
    assert meta == {"draft_steps": 2, "corrector_steps": 2, "draft_unloaded_before_corrector": True}
    assert events.index("unload:d") < events.index("load:c")
    assert torch.allclose(out, torch.full((2,), 2.0))
