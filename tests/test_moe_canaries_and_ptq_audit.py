"""CPU contracts for opt-in MoE canaries and rare-expert PTQ auditing."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.moe.adaptation.global_balance import (
    GlobalBatchLoadAccumulator,
    dispatch_counts,
)
from mirai.core.moe.calibration.contrast_precision import (
    apply_min_calibration_coverage_fallback,
    audit_rare_expert_ptq_degradation,
    highest_precision_candidate_format,
)
from mirai.core.moe.calibration.precision import (
    TensorPrecisionEvidence,
    allocate_tensor_precision,
)
from mirai.core.moe.monitoring.agreement import SelectionMarginProbe
from mirai.core.moe.monitoring.health import (
    ExpertOutputNormCanary,
    TimestepBucketMetricAccumulator,
    activation_outlier_tail_fraction,
    combine_weight_scale_metrics,
    expert_output_norm_ratios,
    fp32_routing_flip_rate,
    load_max_violation,
    max_tokens_per_expert,
)
from mirai.core.moe.monitoring.report import (
    ROUTER_HEALTH_METRICS,
    build_router_health_report,
)
from mirai.core.training.calibration.expert_precision import (
    ExpertPrecisionCalibrationRunReport,
)

torch = pytest.importorskip("torch")


def test_expert_output_norm_ratios_partial_and_zero_median() -> None:
    result = expert_output_norm_ratios(
        {0: [1.0, 3.0], 1: [4.0], 3: [8.0]},
        num_experts=4,
    )
    assert result["moe_expert_output_norm_coverage"] == pytest.approx(0.75)
    assert result["moe_expert_output_norm_max_over_median"] == pytest.approx(2.0)
    assert result["moe_expert_output_norm_min_over_median"] == pytest.approx(0.5)

    zero = expert_output_norm_ratios({0: [0.0], 1: [0.0], 2: [2.0]}, num_experts=3)
    assert math.isfinite(zero["moe_expert_output_norm_max_over_median"])
    assert zero["moe_expert_output_norm_max_over_median"] > 1.0
    assert zero["moe_expert_output_norm_min_over_median"] == 0.0

    empty = expert_output_norm_ratios({}, num_experts=3)
    assert all(math.isfinite(value) for value in empty.values())
    assert empty["moe_expert_output_norm_coverage"] == 0.0


def test_combine_weight_scale_and_peak_counts() -> None:
    weights = torch.tensor([[0.5, 0.5], [1.0, 0.0]])
    result = combine_weight_scale_metrics(weights)
    assert result["moe_combine_weight_l2_norm"] == pytest.approx(
        (math.sqrt(0.5) + 1.0) / 2.0
    )
    assert result["moe_combine_weight_sum"] == pytest.approx(1.0)
    indices = torch.tensor([[0, 1], [0, 2], [0, 1]], dtype=torch.int32)
    assert max_tokens_per_expert(indices, 4) == 3
    with pytest.raises(ValueError, match="outside"):
        max_tokens_per_expert(torch.tensor([-1]), 4)


def test_gate_sharpness_handles_zero_denominator_and_top1() -> None:
    probe = SelectionMarginProbe()
    probe.observe(torch.tensor([[4.0, 2.0, 0.0], [1.0, 1e-45, 0.0]]), top_k=1)
    result = probe.summary()
    assert math.isfinite(result["moe_gate_max1_over_max2"])
    assert result["moe_gate_max1_over_max2"] > 1.0

    top1 = SelectionMarginProbe()
    top1.observe(torch.tensor([[1.0]]), top_k=1)
    assert top1.summary() == {}


def test_fp32_routing_flip_rate_and_ties_are_explicit() -> None:
    active = torch.tensor([[3.0, 2.0, 1.0], [3.0, 2.0, 2.0]])
    reference = torch.tensor([[3.0, 1.0, 2.0], [3.0, 2.0, 2.0]])
    result = fp32_routing_flip_rate(active, reference, top_k=2, sample_tokens=16)
    assert result["sampled_tokens"] == 2
    assert result["tie_fraction"] == pytest.approx(0.5)
    assert result["compared_tokens"] == 1
    assert result["moe_fp32_routing_flip_rate"] == pytest.approx(1.0)

    tied = fp32_routing_flip_rate(
        torch.tensor([[2.0, 2.0, 1.0]]),
        torch.tensor([[2.0, 2.0, 1.0]]),
        top_k=1,
    )
    assert tied["tie_fraction"] == pytest.approx(1.0)
    assert tied["compared_tokens"] == 0
    assert tied["moe_fp32_routing_flip_rate"] == 0.0


def test_load_max_violation_and_global_accumulator_dtypes() -> None:
    counts = torch.tensor([4, 0, 0, 0], dtype=torch.int64)
    assert load_max_violation(counts) == pytest.approx(3.0)
    assert load_max_violation(torch.zeros(3, dtype=torch.int64)) == 0.0

    indices = torch.tensor([[0, 0], [1, 1]], dtype=torch.int64)
    micro = dispatch_counts(indices, 2)
    assert micro.dtype in (torch.float32, torch.float64)
    accumulator = GlobalBatchLoadAccumulator()
    accumulator.accumulate("layer", micro.to(torch.bfloat16))
    stored = accumulator.counts("layer")
    assert stored.dtype in (torch.float32, torch.float64)
    assert stored.dtype not in (torch.bfloat16, torch.float16)
    values = accumulator.max_violations("layer")
    assert set(values) == {"moe_max_vio_microbatch", "moe_max_vio_global"}
    accumulator.accumulate("layer", torch.tensor([0.0, 2.0]))
    assert accumulator.max_violations("layer")["moe_max_vio_global"] == pytest.approx(
        load_max_violation(torch.tensor([2.0, 4.0]))
    )


def test_ranked_topk_order_and_neutrality_are_preserved() -> None:
    def run(*, canaries: bool):
        torch.manual_seed(123)
        inputs = torch.randn(5, 4, requires_grad=True)
        weight = torch.randn(3, 4, requires_grad=True)
        logits = inputs @ weight.t()
        scores = logits.softmax(dim=-1)
        top_scores, top_indices = torch.topk(scores, k=2, dim=-1)
        output = (top_scores.square().sum(dim=-1).mean())
        output.backward()
        if canaries:
            combine_weight_scale_metrics(top_scores.detach())
            max_tokens_per_expert(top_indices.detach(), 3)
            fp32_routing_flip_rate(logits.detach(), logits.detach().float(), top_k=2)
            probe = SelectionMarginProbe()
            probe.observe(scores.detach(), top_k=2)
            probe.summary()
        return (
            top_indices.clone(),
            top_scores.clone(),
            output.detach().clone(),
            inputs.grad.clone(),
            weight.grad.clone(),
            torch.get_rng_state().clone(),
        )

    reference = run(canaries=False)
    candidate = run(canaries=True)
    for expected, actual in zip(reference, candidate, strict=True):
        assert torch.equal(expected, actual)
    # torch.topk returns ranked slots; the canary path must not reorder them.
    assert reference[0].shape == (5, 2)
    assert torch.all(reference[1][:, 0] >= reference[1][:, 1])


def test_activation_outlier_tail_is_read_only() -> None:
    values = torch.tensor([0.0, 6.0, -7.0, 1.0])
    before = values.clone()
    assert activation_outlier_tail_fraction(values, threshold=5.0) == pytest.approx(0.5)
    assert torch.equal(values, before)


def test_expert_output_observer_is_bounded_read_only_and_resets() -> None:
    canary = ExpertOutputNormCanary(num_experts=2, max_observations=4, outlier_threshold=4.0)
    indices = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    outputs = torch.tensor(
        [[3.0, 4.0], [1.0, 0.0], [2.0, 0.0], [0.0, 5.0]],
        requires_grad=True,
    )
    before = outputs.detach().clone()
    canary.bind_routes(indices)
    canary.capture_sorted(outputs, torch.tensor([0, 1, 2, 3]), num_tokens=2, top_k=2)
    result = canary.summary()
    assert torch.equal(outputs.detach(), before)
    assert outputs.grad is None
    assert result["moe_expert_output_norm_coverage"] == pytest.approx(1.0)
    assert math.isfinite(result["moe_expert_output_norm_max_over_median"])
    assert result["moe_activation_outlier_tail_fraction"] == pytest.approx(1.0 / 8.0)
    assert canary.summary() == {}


def test_timestep_bucket_accumulator_and_report_keys() -> None:
    accumulator = TimestepBucketMetricAccumulator(bucket_count=2)
    assert accumulator.observe(0.1, {"moe_combine_weight_sum": 1.0}) == 0
    assert accumulator.observe(0.9, {"moe_combine_weight_sum": 3.0}) == 1
    summary = accumulator.summary()
    assert summary["global"]["moe_combine_weight_sum"]["mean"] == pytest.approx(2.0)
    assert summary["buckets"]["q1"]["metrics"]["moe_combine_weight_sum"]["mean"] == 1.0
    assert summary["buckets"]["q2"]["metrics"]["moe_combine_weight_sum"]["mean"] == 3.0

    for key in (
        "moe_expert_output_norm_max_over_median",
        "moe_combine_weight_l2_norm",
        "moe_max_tokens_per_expert",
        "moe_gate_max1_over_max2",
        "moe_fp32_routing_flip_rate",
        "moe_fp32_routing_tie_fraction",
        "moe_max_vio_microbatch",
        "moe_max_vio_global",
        "moe_activation_outlier_tail_fraction",
    ):
        assert key in ROUTER_HEALTH_METRICS
    report = build_router_health_report([
        {"moe_combine_weight_sum": 1.0, "timestep": 0.1},
        {"moe_combine_weight_sum": 3.0, "timestep": 0.9},
    ])
    assert "timestep_buckets" in report


def test_lingbot_canaries_end_to_end_emit_metrics_without_changing_results() -> None:
    from mirai.config.schema import AdapterConfig, ModelConfig, ModelParams
    from mirai.core.builtins import register_builtin_components
    from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline

    register_builtin_components()

    def make_pipeline(enabled: bool):
        torch.manual_seed(91)
        config = ModelConfig(
            type="lingbot-video",
            path="./models/lingbot_video",
            params=ModelParams(
                variant="tiny-video",
                latent_channels=2,
                num_experts=8,
                experts_per_token=2,
                shared_experts=1,
                hidden_size=16,
                num_layers=2,
                attention_heads=2,
                patch_size=1,
                moe_routing_canaries=enabled,
            ),
        )
        pipeline = LingBotVideoPipeline(config)
        pipeline.set_adapter_config(
            AdapterConfig(type="lora", target_preset="attn_routed_experts", rank=4, alpha=4.0)
        )
        pipeline.train()
        return pipeline

    def run(pipeline):
        torch.manual_seed(7)
        output = pipeline.forward(
            torch.randn(1, 2, 4, 8, 8),
            torch.rand(1),
            {"lingbot": torch.randn(1, 3, 16)},
        )
        output.square().mean().backward()
        gradients = [
            parameter.grad.detach().clone()
            for parameter in pipeline.transformer.parameters()
            if parameter.grad is not None
        ]
        return output.detach(), torch.get_rng_state().clone(), gradients

    reference_pipeline = make_pipeline(False)
    canary_pipeline = make_pipeline(True)
    reference_output, reference_rng, reference_grads = run(reference_pipeline)
    canary_output, canary_rng, canary_grads = run(canary_pipeline)
    assert torch.equal(reference_output, canary_output)
    assert torch.equal(reference_rng, canary_rng)
    assert len(reference_grads) == len(canary_grads)
    assert all(torch.equal(left, right) for left, right in zip(reference_grads, canary_grads, strict=True))

    diagnostics = canary_pipeline.get_training_diagnostics()
    for key in (
        "moe_expert_output_norm_coverage",
        "moe_combine_weight_l2_norm",
        "moe_max_tokens_per_expert",
        "moe_max_vio_microbatch",
        "moe_max_vio_global",
        "moe_activation_outlier_tail_fraction",
    ):
        assert key in diagnostics
        assert math.isfinite(float(diagnostics[key]))
    # Without an independent FP32 reference projection, flip rate is omitted rather than emitting a fake 0.0.
    assert "moe_fp32_routing_flip_rate" not in diagnostics
    assert "moe_expert_output_norm_coverage" not in reference_pipeline.get_training_diagnostics()
    collected = canary_pipeline.collect_moe_routing_canaries()
    assert "moe_max_vio_global" in collected


def test_rare_expert_audit_observed_unobserved_clip_and_correlation() -> None:
    result = audit_rare_expert_ptq_degradation(
        {0: 0.1, 1: 0.2, 2: 0.8, 3: 0.3},
        {0: 100, 1: 50, 2: 2, 3: 0},
        gate_weighted_quant_error={0: 0.2, 1: 0.4, 2: 1.6, 3: 0.0},
        clip_count={0: 10, 1: 5, 2: 1, 3: 0},
        rare_token_threshold=10,
    )
    assert result["observed_experts"] == 3
    assert result["unobserved_experts"] == 1
    assert result["rare_expert_count"] == 1
    assert result["rare_to_common_error_ratio"] == pytest.approx(0.8 / 0.15)
    assert result["spearman_or_kendall_tau"] is not None
    assert result["spearman_or_kendall_tau"] < 0.0
    rows = {row["expert_id"]: row for row in result["experts"]}
    assert rows[3]["status"] == "unobserved"
    assert rows[3]["quant_error"] is None
    assert rows[2]["clip_count"] == 1
    assert rows[0]["gate_weighted_quant_error"] == pytest.approx(0.2)


def _tensor_rows() -> list[TensorPrecisionEvidence]:
    rows = []
    for expert_id in range(2):
        for projection in ("w1", "w2", "w3"):
            rows.append(
                TensorPrecisionEvidence(
                    module_name="moe",
                    expert_id=expert_id,
                    projection=projection,
                    weight_numel=4,
                    format_error={"nf4": 0.0, "bf16": 0.0},
                    format_bytes={"nf4": 2, "bf16": 8},
                    routing_frequency=0.5,
                )
            )
    return rows


def test_min_coverage_fallback_promotes_in_tensor_allocation() -> None:
    fallback = apply_min_calibration_coverage_fallback(
        {"moe": {0: 1, 1: 20}},
        min_calibration_tokens=2,
        candidate_formats=("bf16", "nf4"),
    )
    assert fallback["highest_precision_format"] == "bf16"
    assert fallback["fallback_promoted_experts"][0]["expert_id"] == 0
    plan = allocate_tensor_precision(
        _tensor_rows(),
        budget_bytes=30,
        allowed_formats=("bf16", "nf4"),
        dataset_snapshot_id="d",
        model_snapshot_id="m",
        config_snapshot_id="c",
        source_weight_fingerprint="f",
        minimum_expert_formats=fallback["minimum_expert_formats"],
    )
    formats = plan.formats_for_module("moe")
    assert {item.quant_format for item in plan.assignments if item.expert_id == 0} == {"bf16"}
    assert {item.quant_format for item in plan.assignments if item.expert_id == 1} == {"nf4"}
    assert all(len(formats[key]) == 2 for key in ("w1", "w2", "w3"))


def test_highest_precision_candidate_is_deterministic() -> None:
    assert highest_precision_candidate_format(("nf4", "bf16")) == "bf16"
    assert highest_precision_candidate_format(("int8", "fp8")) == "int8"
    assert highest_precision_candidate_format(
        ("int8", "fp8"), stored_bytes={"int8": 9, "fp8": 10}
    ) == "fp8"


def test_report_schema_is_default_off_and_conditionally_extended() -> None:
    report = ExpertPrecisionCalibrationRunReport(
        output_path="out",
        calibration_steps=1,
        accumulator_budget_bytes=1,
        passes=1,
        candidate_formats=("bf16",),
        estimated_bytes=1,
        weighted_error=0.0,
        modules={},
    )
    assert "rare_expert_ptq_audit" not in report.to_dict()
    audited = ExpertPrecisionCalibrationRunReport(
        output_path="out",
        calibration_steps=1,
        accumulator_budget_bytes=1,
        passes=1,
        candidate_formats=("bf16",),
        estimated_bytes=1,
        weighted_error=0.0,
        modules={},
        rare_expert_ptq_audit={"modules": {}},
    )
    assert audited.to_dict()["rare_expert_ptq_audit"] == {"modules": {}}


def test_imatrix_calibration_fallback_end_to_end(tmp_path, monkeypatch) -> None:
    from mirai.core.moe.calibration.imatrix import ExpertImportanceCalibrationTarget
    from mirai.core.training.calibration import expert_precision as calibration

    class Host:
        observer = None

        def set_importance_calibration_observer(self, observer):
            self.observer = observer

        def clear_importance_calibration_observer(self):
            self.observer = None

    def reconstruct(source, quant_format, _projection):
        stored = int(source.numel()) * (2 if quant_format == "bf16" else 1) // 2
        return source.detach().clone().float(), max(1, stored)

    host = Host()
    weights = {key: torch.ones(2, 2, 2) for key in ("w1", "w2", "w3")}
    target = ExpertImportanceCalibrationTarget(
        "moe", host, weights, reconstruct_projection=reconstruct,
    )

    def compute_loss(_batch, *, training):
        if host.observer is not None:
            host.observer.record(0, ("w1", "w3"), torch.ones(1, 2))
            host.observer.record(0, "w2", torch.ones(1, 2))
            for _ in range(3):
                host.observer.record(1, ("w1", "w3"), torch.ones(1, 2))
                host.observer.record(1, "w2", torch.ones(1, 2))

    trainer = SimpleNamespace(
        pipeline=None,
        begin_validation=lambda: None,
        end_validation=lambda _state: None,
        compute_loss=compute_loss,
    )
    memory = SimpleNamespace(
        frozen_weight_quantization="none",
        frozen_weight_packed_state_path="",
        expert_precision_plan_path="",
        expert_ptq_rare_audit=True,
        expert_ptq_min_calibration_tokens=2,
    )
    session = SimpleNamespace(
        trainer=trainer,
        rng=None,
        config=SimpleNamespace(
            model=SimpleNamespace(
                type="fixture",
                params=SimpleNamespace(expert_precision_calibration="imatrix"),
            ),
            memory=memory,
        ),
        manifest=SimpleNamespace(
            dataset_snapshot_id="d", model_snapshot_id="m", config_snapshot_id="c"
        ),
    )
    provider = SimpleNamespace(
        supports_expert_precision_calibration=lambda _config: True,
        build_expert_precision_calibration_targets=lambda _pipeline: {"moe": target},
    )
    monkeypatch.setattr(calibration, "get_model_family_provider", lambda _name: provider)
    monkeypatch.setattr(calibration, "resolve_step_sampling_context", lambda _session: None)
    monkeypatch.setattr(
        calibration, "_build_training_batch_factory", lambda **kwargs: lambda _step: {}
    )
    report = calibration.run_expert_precision_calibration_session(
        session,
        output_path=tmp_path / "plan.json",
        calibration_steps=1,
        max_accumulator_gib=1.0,
        budget_bytes=30,
        allowed_formats=("bf16", "nf4"),
    )
    formats = report.modules["moe"]["formats"]
    assert set(formats["w1"][0:1]) == {"bf16"}
    assert set(formats["w1"][1:2]) == {"nf4"}
    audit = report.modules["moe"]["rare_expert_ptq_audit"]
    assert audit["fallback_promoted_experts"][0]["expert_id"] == 0
    assert report.to_dict()["rare_expert_ptq_audit"]["modules"]["moe"] == audit


def test_contrast_and_expert_precision_wiring_is_present() -> None:
    from pathlib import Path

    contrast = Path("mirai/core/training/calibration/contrast_precision.py").read_text(encoding="utf-8")
    expert = Path("mirai/core/training/calibration/expert_precision.py").read_text(encoding="utf-8")
    for source in (contrast, expert):
        assert "audit_rare_expert_ptq_degradation" in source
        assert "apply_min_calibration_coverage_fallback" in source
        assert "fallback_promoted_experts" in source


def _config_payload(value):
    return {
        "model": {"type": "fixture", "params": {"moe_routing_canaries": value}},
        "dataset": {"path": "./x", "cache_path": "./x/c.pt"},
    }


def test_schema_defaults_and_strict_types() -> None:
    config = TrainingConfig()
    assert config.model.params.moe_routing_canaries is False
    assert config.memory.expert_ptq_rare_audit is False
    assert config.memory.expert_ptq_min_calibration_tokens == 0

    enabled = TrainingConfig.from_dict({
        "model": {"type": "fixture", "params": {"moe_routing_canaries": True}},
        "memory": {"expert_ptq_rare_audit": True, "expert_ptq_min_calibration_tokens": 3},
        "dataset": {"path": "./x", "cache_path": "./x/c.pt"},
    })
    assert enabled.model.params.moe_routing_canaries is True
    assert enabled.memory.expert_ptq_rare_audit is True
    assert enabled.memory.expert_ptq_min_calibration_tokens == 3

    for bad in (1, "true", None):
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict(_config_payload(bad))
    for bad in (1, "true"):
        payload = _config_payload(False)
        payload["memory"] = {"expert_ptq_rare_audit": bad}
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict(payload)
    for bad in (-1, 1.5, "2", True):
        payload = _config_payload(False)
        payload["memory"] = {"expert_ptq_min_calibration_tokens": bad}
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict(payload)


def test_contrast_measure_joint_candidates_handles_unrouted_expert_with_fallback() -> None:
    from types import SimpleNamespace
    from mirai.core.moe.calibration.contrast_precision import (
        RoutedExpertSamples,
        measure_joint_candidates,
    )

    torch.manual_seed(5)
    weights = {
        "w1": torch.randn(2, 8, 4),
        "w2": torch.randn(2, 4, 8),
        "w3": torch.randn(2, 8, 4),
    }
    target = SimpleNamespace(
        name="block.0",
        num_experts=2,
        weights=weights,
        reconstruct_projection=None,
        joint_expert_reference=lambda x, w: torch.nn.functional.linear(
            torch.nn.functional.silu(torch.nn.functional.linear(x, w["w1"]))
            * torch.nn.functional.linear(x, w["w3"]),
            w["w2"],
        ),
    )
    samples = RoutedExpertSamples(num_experts=2, input_dim=4, rows_per_expert=8)
    samples.record(0, "w1", torch.randn(2, 4))
    assert samples.counts[0] == 2 and samples.counts[1] == 0

    measured = measure_joint_candidates(
        target,
        samples,
        formats=("int8", "bf16"),
        execution_spec=None,
        max_workspace_bytes=128 * 1024 * 1024,
        unobserved_fallback_format="bf16",
    )
    assert len(measured[1]) == 1
    assert measured[1][0].formats == ("bf16", "bf16", "bf16")
    assert sum(measured[1][0].projection_bytes) > 0
    audit = audit_rare_expert_ptq_degradation(
        {0: 0.1, 1: 0.0},
        {0: 2, 1: 0},
        selected_formats={0: ("int8", "int8", "int8"), 1: ("bf16", "bf16", "bf16")},
    )
    assert audit["unobserved_experts"] == 1
    rows = {row["expert_id"]: row for row in audit["experts"]}
    assert rows[1]["status"] == "unobserved"
    assert rows[1]["quant_error"] is None
