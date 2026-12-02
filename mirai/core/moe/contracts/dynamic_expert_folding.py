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
    ScalarFoldingBundle,
    ScalarFoldingLayer,
    VideoWarmupPruner,
    calibrate_scalar_projectors,
    fold_routes_reference,
    model_state_fingerprint,
    rank_residency_savings,
    resolve_expert_miss,
    scalar_folding_baseline_fingerprint,
    scalar_folding_candidate_fingerprint,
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
    overflowing = ScalarProjectorArtifact(lineage, ((1.0, 1e40), (1.0, 1.0)),
                                           ((0.0, 0.0), (0.0, 0.0)), 1)
    with pytest.raises(ValueError, match="representable"):
        fold_routes_reference(torch.tensor([[1.0]]), torch.tensor([[0]]), (1,), overflowing)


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


def _scalar_native_fixture(device):
    from types import SimpleNamespace

    from mirai.core.models.adapters.lora import LoRALinear
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
    from mirai.core.moe.runtime.kernels import TorchChunkedKernelBackend
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock

    ffn = LingBotVideoSparseMoeBlock(hidden_size=8, intermediate_size=12, num_experts=3, top_k=2,
                                    moe_intermediate_size=12, score_func="softmax", norm_topk_prob=True,
                                    n_group=None, topk_group=None, routed_scaling_factor=1.0, n_shared_experts=0)
    owner = CompressedGroupedExperts.from_empty(num_experts=3, group_sizes=4, quant_format="int8",
                                                expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2)
    for key, shape in (("w1", (3, 12, 8)), ("w3", (3, 12, 8)), ("w2", (3, 8, 12))):
        owner.load_dense_weight(key, torch.randn(shape) * 0.1)
    ffn.experts = owner
    ffn._mirai_moe_kernel_backend = TorchChunkedKernelBackend()
    layer = torch.nn.Module()
    layer.ffn = ffn
    transformer = torch.nn.Module()
    transformer.config = SimpleNamespace(hidden_size=8, num_experts=3)
    transformer.blocks = torch.nn.ModuleList([layer])
    transformer.adapter = LoRALinear(torch.nn.Linear(8, 8), rank=2, alpha=2)
    transformer = transformer.to(device).eval()
    policy = MoEOptimizationPolicy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
                                   moe_gemm_backend_forward="bmm")
    pipeline = SimpleNamespace(transformer=transformer, _moe_optimization_policy=policy,
                               _moe_routing_mode="token_choice", _cache_aware_routing_mode="off")
    return pipeline, ffn, owner


def _scalar_bundle(pipeline, retained=(0,)):
    from mirai.core.models.lingbot_video.scalar_expert_folding import scalar_folding_lineage

    lineage = scalar_folding_lineage(pipeline)
    calibration = "sha256:" + "c" * 64
    name = "blocks.0.ffn"
    projector = calibrate_scalar_projectors(
        torch.tensor([[[1., 2.]], [[-2., -4.]], [[3., 6.]]]),
        lineage=ProjectorLineage(lineage["baseline_fingerprint"], lineage["adapter_fingerprint"], calibration, name),
        max_experts=3,
    )
    bundle = ScalarFoldingBundle(lineage["baseline_fingerprint"], lineage["adapter_fingerprint"], calibration,
                                 {name: ScalarFoldingLayer(lineage["layout"][name], retained, projector)})
    return bundle, lineage


def test_scalar_bundle_rejects_stale_incomplete_and_malformed_lineage(tmp_path):
    pipeline, _, _ = _scalar_native_fixture(torch.device("cpu"))
    bundle, lineage = _scalar_bundle(pipeline)
    path = tmp_path / "bundle.json"
    bundle.save(path)
    load = lambda: ScalarFoldingBundle.load(path, baseline=lineage["baseline_fingerprint"],  # noqa: E731
                                            adapter=lineage["adapter_fingerprint"], layout=lineage["layout"])
    assert load() == bundle
    with pytest.raises(ValueError, match="lineage"):
        ScalarFoldingBundle.load(path, baseline="sha256:" + "a" * 64,
                                 adapter=lineage["adapter_fingerprint"], layout=lineage["layout"])
    changed = bundle.to_mapping()
    changed["layers"]["blocks.0.ffn"]["projector"]["scales"][0].pop()
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="dimensions"):
        load()
    changed = bundle.to_mapping()
    changed["layers"] = {}
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="coverage"):
        load()
    path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load()
    path.write_bytes(b" " * (1024 * 1024 + 64 * 9 + 1))
    with pytest.raises(ValueError, match="size bound"):
        load()


def test_scalar_config_and_unsupported_native_dispatch_fail_closed():
    from dataclasses import replace

    from mirai.core.models.lingbot_video.scalar_expert_folding import scalar_folding_layout

    with pytest.raises(ConfigError, match="bundle_path"):
        TrainingConfig.from_dict({"inference": {"expert_folding_mode": "scalar_folding"}})
    with pytest.raises(ConfigError, match="bundle_path"):
        TrainingConfig.from_dict({"inference": {"expert_folding_bundle_path": "bundle.json"}})
    config = TrainingConfig.from_dict({"inference": {"expert_folding_mode": "scalar_folding",
                                                    "expert_folding_bundle_path": "bundle.json"}})
    assert config.inference.expert_folding_mode == "scalar_folding"
    pipeline, _, _ = _scalar_native_fixture(torch.device("cpu"))
    for mode in ("device", "sonic"):
        pipeline._moe_optimization_policy = replace(pipeline._moe_optimization_policy, moe_dispatch_preprocess=mode)
        with pytest.raises(ValueError, match="host vectorized"):
            scalar_folding_layout(pipeline)


def test_scalar_evidence_binds_bundle_and_adapter_runtime(tmp_path, monkeypatch):
    from mirai.core.models.lingbot_video.scalar_expert_folding import scalar_folding_lineage

    pipeline, _, _ = _scalar_native_fixture(torch.device("cpu"))
    bundle, lineage = _scalar_bundle(pipeline)
    root = tmp_path / "project"
    monkeypatch.setattr(dynamic, "__file__", str(root / "mirai/core/moe/runtime/dynamic_expert_folding.py"))
    with pytest.raises(RuntimeError, match="quality evidence"):
        dynamic.require_scalar_folding_evidence(bundle)
    evidence_path = root / "agent/evidence/scalar_expert_folding.json"
    evidence_path.parent.mkdir(parents=True)
    evidence = {"schema_version": 1, "feature": "scalar_expert_folding", "metric": "score",
                "direction": "higher_is_better", "held_out_split_fingerprint": "sha256:" + "d" * 64,
                "baseline_artifact_fingerprint": scalar_folding_baseline_fingerprint(bundle),
                "candidate_artifact_fingerprint": scalar_folding_candidate_fingerprint(bundle),
                "pairs": [{"pair_id": "one", "baseline": 0.8, "candidate": 0.8}]}
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    dynamic.require_scalar_folding_evidence(bundle)
    altered, _ = _scalar_bundle(pipeline, retained=(1,))
    with pytest.raises(ValueError, match="bundle"):
        dynamic.require_scalar_folding_evidence(altered)
    evidence["held_out_split_fingerprint"] = bundle.calibration_fingerprint
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    with pytest.raises(ValueError, match="bundle"):
        dynamic.require_scalar_folding_evidence(bundle)
    evidence["held_out_split_fingerprint"] = "sha256:" + "d" * 64
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    pipeline.transformer.adapter.set_lora_scale(0.5)
    assert scalar_folding_lineage(pipeline)["adapter_fingerprint"] != lineage["adapter_fingerprint"]
    path = tmp_path / "bundle.json"
    bundle.save(path)
    actual = scalar_folding_lineage(pipeline)
    with pytest.raises(ValueError, match="lineage"):
        ScalarFoldingBundle.load(path, baseline=actual["baseline_fingerprint"],
                                 adapter=actual["adapter_fingerprint"], layout=actual["layout"])
    pipeline.transformer.config.hidden_size = 9
    assert scalar_folding_lineage(pipeline)["baseline_fingerprint"] != actual["baseline_fingerprint"]


def test_scalar_native_slots_preserve_signed_duplicate_contributions_and_identity():
    from mirai.core.models.lingbot_video.scalar_expert_folding import ScalarFoldingRun
    from mirai.core.moe.runtime.specs import active_moe_optimization_policy

    device = torch.device("cpu")
    pipeline, ffn, owner = _scalar_native_fixture(device)
    tokens = torch.randn(2, 8, dtype=torch.bfloat16)
    indices = torch.tensor([[0, 1], [2, 1]])
    scores = torch.tensor([[0.7, 0.3], [0.2, 0.8]])
    bundle, _ = _scalar_bundle(pipeline)
    run = ScalarFoldingRun(pipeline, bundle, device)
    ffn._mirai_scalar_folding = (run, "blocks.0.ffn")
    with torch.inference_mode(), active_moe_optimization_policy(pipeline._moe_optimization_policy):
        run.begin_branch(0, "cond")
        actual = ffn._run_selected_experts(tokens, scores, indices)
        run.end_branch()
        ids = torch.tensor([0])
        values = owner._run_expert_chunk(tokens.unsqueeze(0), [0], ids, device=device)[0]
        expected = (values.float() * torch.tensor([[0.1], [-1.0]])).to(tokens.dtype)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)
        for branch in ("uncond", "cond"):
            run.begin_branch(0 if branch == "uncond" else 1, branch)
            ffn._run_selected_experts(tokens, scores, indices)
            run.end_branch()
        pipeline.transformer.adapter.set_lora_scale(0.5)
        with pytest.raises(RuntimeError, match="adapter"):
            run.begin_branch(2, "cond")
    del ffn._mirai_scalar_folding

    full, _ = _scalar_bundle(pipeline, retained=(0, 1, 2))
    full_run = ScalarFoldingRun(pipeline, full, device)
    with torch.inference_mode(), active_moe_optimization_policy(pipeline._moe_optimization_policy):
        baseline = ffn._run_selected_experts(tokens, scores, indices)
        ffn._mirai_scalar_folding = (full_run, "blocks.0.ffn")
        full_run.begin_branch(0, "cond")
        identity = ffn._run_selected_experts(tokens, scores, indices)
        full_run.end_branch()
        assert torch.equal(identity, baseline)
    del ffn._mirai_scalar_folding
