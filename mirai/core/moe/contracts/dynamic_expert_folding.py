"""Contracts for request-scoped pruning, projector state, and cache ownership."""

from __future__ import annotations

from concurrent.futures import Future
import json

import pytest
import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
from mirai.core.moe.runtime import dynamic_expert_folding as dynamic
from mirai.core.moe.runtime.dynamic_expert_folding import (
    AsyncExpertWork,
    ProjectorLineage,
    ExactExpertCompletion,
    ResidencyObservation,
    ScalarProjectorArtifact,
    VideoWarmupPruner,
    calibrate_scalar_projectors,
    fold_routes_reference,
    model_state_fingerprint,
    rank_residency_savings,
    resolve_expert_miss,
    run_pruned_reference,
    warmup_candidate_fingerprint,
)


def test_default_config_and_full_retention_are_identity():
    assert TrainingConfig.from_dict({}).inference.expert_folding_mode == "off"
    with pytest.raises(ConfigError, match="expert_folding_mode"):
        TrainingConfig.from_dict({"inference": {"expert_folding_mode": "exfold"}})
    lineage = ProjectorLineage("weights", "none", "data", "layer")
    artifact = calibrate_scalar_projectors(torch.tensor([[[1., 2.]], [[2., 4.]]]),
                                           lineage=lineage, max_experts=2)
    scores, indices = torch.tensor([[0.7, 0.3]], requires_grad=True), torch.tensor([[0, 1]])
    actual_scores, actual_indices = fold_routes_reference(scores, indices, (0, 1), artifact)
    assert actual_scores is scores and actual_indices is indices
    (actual_scores * torch.tensor([[2., 3.]])).sum().backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[2., 3.]]))
    with pytest.raises(ConfigError, match="incompatible"):
        TrainingConfig.from_dict({"inference": {"expert_folding_mode": "video_warmup_pruning",
                                               "moe_token_chunk_size": 1}})


def test_calibrated_projector_round_trip_and_lineage(tmp_path):
    lineage = ProjectorLineage("weights", "adapter", "data", "layer")
    artifact = calibrate_scalar_projectors(torch.tensor([[[1., 2.]], [[2., 4.]]]),
                                           lineage=lineage, max_experts=2)
    path = tmp_path / "projector.json"
    artifact.save(path)
    restored = ScalarProjectorArtifact.load(path, expected=lineage)
    assert restored == artifact
    assert artifact.scales[0][1] == pytest.approx(0.5)
    scores, indices = fold_routes_reference(torch.tensor([[0.8]]), torch.tensor([[0]]), (1,), restored)
    torch.testing.assert_close(scores, torch.tensor([[0.4]]))
    assert indices.tolist() == [[1]]
    with pytest.raises(ValueError, match="lineage"):
        ScalarProjectorArtifact.load(path, expected=ProjectorLineage("changed", "adapter", "data", "layer"))
    with pytest.raises(ValueError, match="nonzero energy"):
        calibrate_scalar_projectors(torch.zeros(2, 1, 2), lineage=lineage, max_experts=2)


def test_warmup_branch_isolation_resume_and_drop_mass():
    pruner = VideoWarmupPruner()
    assert pruner.observe("layer", "cond", 0, torch.tensor([[2, 2], [1, 1]]), 4) is None
    assert pruner.observe("layer", "uncond", 0, torch.tensor([[3, 3]]), 4) is None
    state = pruner.state_dict(prompt_fingerprint="prompt", weight_fingerprint="weights", adapter_fingerprint="none")
    restored = VideoWarmupPruner.from_state_dict(
        state, prompt_fingerprint="prompt", weight_fingerprint="weights", adapter_fingerprint="none",
        device=torch.device("cpu"), max_layers=1, max_experts=4,
    )
    with pytest.raises(ValueError, match="lineage"):
        VideoWarmupPruner.from_state_dict(
            state, prompt_fingerprint="other", weight_fingerprint="weights", adapter_fingerprint="none",
            device=torch.device("cpu"), max_layers=1, max_experts=4,
        )
    assert restored.observe("layer", "cond", 1, torch.tensor([[2, 1]]), 4) is None
    retained = restored.observe("layer", "cond", 2, torch.tensor([[0, 2], [0, 3]]), 4)
    assert retained.tolist() == [False, True, True, False]

    class Owner:
        num_experts = 4
        calls: list[int] = []

        def _run_expert_chunk(self, inputs, active, ids, *, device):
            self.calls.extend(active)
            return inputs * (active[0] + 1)

    owner = Owner()
    tokens = torch.tensor([[1., 2.], [3., 4.]])
    scores = torch.tensor([[0.5, 0.5], [0.2, 0.8]])
    indices = torch.tensor([[0, 2], [0, 3]])
    actual = run_pruned_reference(owner, tokens, scores, indices, retained)
    torch.testing.assert_close(actual, torch.tensor([[1.5, 3.0], [0., 0.]]))
    assert owner.calls == [2]


def test_measured_savings_are_deduplicated_and_stably_ordered():
    a, b = ("layer:gate", 0, "cuda:0"), ("layer:gate", 1, "cuda:0")
    rows = (ResidencyObservation(b, 100, 1, 1, cpu_seconds=5, transfer_seconds=2),
            ResidencyObservation(a, 100, 1, 1, cpu_seconds=5, transfer_seconds=2),
            ResidencyObservation(a, 100, 1, 1, cpu_seconds=3, transfer_seconds=10))
    ranked = rank_residency_savings(rows, staged=frozenset({a}))
    assert [row.key for row in ranked] == [a, b]
    assert ranked[0].saved_seconds == 4 and ranked[0].bytes == 100
    assert ranked[0].avoided_transfer_bytes == 100 and ranked[0].already_staged
    with pytest.raises(ValueError, match="inconsistent"):
        rank_residency_savings((rows[0], ResidencyObservation(b, 99, 1, 1, cpu_seconds=2)))


def test_cache_leases_cancellation_and_late_generation_publication():
    cache = ExpertDeviceCache(8)
    a, b = cache.key("a", 0, "cpu"), cache.key("b", 1, "cpu")
    pair = (torch.zeros(1), torch.zeros(1))
    assert cache.put(a, pair)
    lease = cache.acquire(a)
    assert lease is not None
    assert not cache.put(b, pair)
    with pytest.raises(RuntimeError, match="leased"):
        cache.clear()
    lease.release()
    canceled = cache.load_ticket(b)
    assert canceled.cancel() and not canceled.publish(pair)
    late = cache.load_ticket(b)
    old_generation, ready = cache.availability_snapshot()
    assert ready == frozenset({a})
    cache.clear()
    assert cache.availability_snapshot() == (old_generation + 1, frozenset())
    assert not late.publish(pair)
    assert not cache.contains(b)
    ticket = cache.load_ticket(b)
    assert cache.put(b, pair)
    assert not ticket.publish((torch.ones(1), torch.ones(1)))
    assert cache.get(b)[0].item() == 0


def test_snapshot_is_nonmutating_and_excludes_pending_transfers():
    cache = ExpertDeviceCache(8)
    key = cache.key("layer", 0, "cpu")
    pair = (torch.zeros(1), torch.zeros(1))
    assert cache.put(key, pair)

    class Event:
        def query(self):
            return True

        def synchronize(self):
            pass

    cache._pending[key] = (Event(), pair)
    before = cache.snapshot()
    assert cache.availability_snapshot()[1] == frozenset()
    assert cache.snapshot() == before
    assert cache.acquire(key) is None
    cache.clear()


def test_surrogate_requires_opt_in_and_pending_matching_exact_work():
    future = Future()
    work = AsyncExpertWork("clip", 2, future)
    exact = lambda: "exact"  # noqa: E731
    surrogate = lambda: "approximate"  # noqa: E731
    default = resolve_expert_miss(request="clip", generation=2, exact=exact,
                                  work=work, surrogate=surrogate)
    assert default.value == "exact" and not default.approximate
    pending = resolve_expert_miss(request="clip", generation=2, exact=exact, work=work,
                                  surrogate=surrogate, allow_approximation=True)
    assert pending.value == "approximate" and pending.approximate and pending.exact_pending
    future.set_result(ExactExpertCompletion("clip", 1, "stale"))
    stale = resolve_expert_miss(request="clip", generation=2, exact=exact, work=work,
                                surrogate=surrogate, allow_approximation=True)
    assert stale.value == "exact" and not stale.approximate
    canceled = Future()
    assert canceled.cancel()
    result = resolve_expert_miss(request="clip", generation=2, exact=exact,
                                 work=AsyncExpertWork("clip", 2, canceled),
                                 surrogate=surrogate, allow_approximation=True)
    assert result.value == "exact" and not result.exact_pending
    completed = Future()
    completed.set_result(ExactExpertCompletion("clip", 2, "ready"))
    ready = resolve_expert_miss(request="clip", generation=2, exact=exact,
                                work=AsyncExpertWork("clip", 2, completed))
    assert ready.value == "ready" and not ready.approximate


def test_fenced_release_waits_at_teardown():
    class Fence:
        done = False

        def query(self):
            return self.done

        def synchronize(self):
            self.done = True

    cache = ExpertDeviceCache(8)
    key = cache.key("a", 0, "cpu")
    pair = (torch.zeros(1), torch.zeros(1))
    assert cache.put(key, pair)
    lease = cache.acquire(key)
    assert lease is not None
    fence = Fence()
    lease.release(fence)
    assert not cache.put(cache.key("b", 0, "cpu"), pair)
    cache.clear()
    assert fence.done and cache.availability_snapshot()[1] == frozenset()


def test_candidate_fingerprint_changes_with_model_state():
    model = torch.nn.Linear(2, 2, bias=False)
    baseline = model_state_fingerprint(model)
    candidate = warmup_candidate_fingerprint(baseline)
    assert candidate != baseline
    with torch.no_grad():
        model.weight.add_(1)
    assert model_state_fingerprint(model) != baseline


def test_runtime_evidence_gate_is_model_bound(tmp_path, monkeypatch):
    root = tmp_path / "project"
    module_path = root / "mirai/core/moe/runtime/dynamic_expert_folding.py"
    monkeypatch.setattr(dynamic, "__file__", str(module_path))
    model = torch.nn.Linear(2, 2, bias=False)
    with pytest.raises(RuntimeError, match="quality evidence"):
        dynamic.require_warmup_pruning_evidence(model)
    baseline = model_state_fingerprint(model)
    evidence_path = root / "agent/evidence/dynamic_expert_folding_and_tier_cache.json"
    evidence_path.parent.mkdir(parents=True)
    evidence = {"schema_version": 1, "feature": "dynamic_expert_folding_and_tier_cache",
                "metric": "score", "direction": "higher_is_better", "held_out_split_fingerprint": "split",
                "baseline_artifact_fingerprint": baseline,
                "candidate_artifact_fingerprint": warmup_candidate_fingerprint(baseline),
                "pairs": [{"pair_id": "one", "baseline": 0.8, "candidate": 0.8}]}
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    dynamic.require_warmup_pruning_evidence(model)
    with torch.no_grad():
        model.weight.add_(1)
    with pytest.raises(ValueError, match="does not match"):
        dynamic.require_warmup_pruning_evidence(model)
