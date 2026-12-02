"""Executable contracts for joint and coupled expert precision calibration."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.moe.calibration.contrast_precision import (
    BlockPrecisionCandidate,
    JointPrecisionCandidate,
    RoutedExpertSamples,
    audit_adaln_router_cancellation,
    block_pareto_frontier,
    contrast_calibrated_weights,
    coupled_model_search,
    exhaustive_model_search_reference,
    frequency_sensitivity_agreement,
    measure_joint_candidates,
)
from mirai.core.moe.calibration.imatrix import ExpertImportanceCalibrationTarget
from mirai.core.moe.calibration.precision import load_precision_plan
from mirai.core.moe.runtime.specs import CANONICAL_PACKED_EXPERT_MLP_SPEC


def test_contrast_target_preserves_ranking_and_exposes_frequency_disagreement() -> None:
    values = (0.25, 1.0, 4.0)
    weights, exponent = contrast_calibrated_weights(values)
    assert weights[0] < weights[1] < weights[2]
    q_raw = [value ** (2 * exponent) for value in values]
    q = [value / sum(q_raw) for value in q_raw]
    divergence = sum((value - 1 / 3) * math.log(value * 3) for value in q)
    assert abs(divergence - 1.0) < 1e-10
    agreement = frequency_sensitivity_agreement((3, 2, 1), values)
    assert agreement["kendall_tau_b"] == -1.0
    assert agreement["low_agreement"] is True
    assert frequency_sensitivity_agreement((1, 1), (2, 3))["kendall_tau_b"] is None


def test_contrast_config_requires_uncompressed_source_and_default_is_off() -> None:
    assert TrainingConfig.from_dict({}).model.params.expert_precision_calibration == "off"
    config = TrainingConfig.from_dict({"model": {"params": {"expert_precision_calibration": "contrast"}}})
    assert config.model.params.expert_precision_calibration == "contrast"
    with pytest.raises(ConfigError, match="floating-point source"):
        TrainingConfig.from_dict({
            "model": {"params": {"expert_precision_calibration": "contrast"}},
            "memory": {"frozen_weight_quantization": "int8"},
        })


def test_routed_samples_count_w1_once_and_reject_missing_experts() -> None:
    samples = RoutedExpertSamples(num_experts=2, input_dim=1, rows_per_expert=1)
    samples.record(0, ("w1", "w3"), torch.tensor([[2.0], [3.0]]))
    samples.record(0, "w3", torch.tensor([[2.0], [3.0]]))
    assert samples.counts == [2, 0]
    torch.testing.assert_close(samples.inputs(0), torch.tensor([[2.0]]))
    with pytest.raises(ValueError, match="increase calibration steps"):
        samples.inputs(1)


def test_task_gradient_observes_actual_lingbot_mixer_weights_once() -> None:
    from mirai.core.training.calibration.contrast_gradient import RoutedOutputGradientObserver
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock

    torch.manual_seed(7)
    block = LingBotVideoSparseMoeBlock(
        hidden_size=2, intermediate_size=4, num_experts=2, top_k=2,
        moe_intermediate_size=3, score_func="softmax", norm_topk_prob=True,
        n_group=None, topk_group=None, routed_scaling_factor=1.0, n_shared_experts=0,
    ).eval()
    with torch.no_grad():
        for weight in (block.experts.w1, block.experts.w2, block.experts.w3):
            weight.normal_()
            weight.requires_grad_(False)
    tokens = torch.tensor([[0.7, -0.3], [0.2, 0.9]], requires_grad=True)
    indices = torch.tensor([[0, 1], [1, 0]])
    scores = torch.tensor([[0.2, 0.8], [0.65, 0.35]])
    observer = RoutedOutputGradientObserver(2)
    block.set_expert_output_observer(observer)
    observer.begin_batch()
    output = block._run_selected_experts(tokens, scores, indices, drop_slots=False)
    torch.autograd.grad(output.square().sum(), tokens)
    observer.finish_batch()
    expected = []
    for expert in range(2):
        rows, slots = (indices == expert).nonzero(as_tuple=True)
        gradient = 2 * output.detach()[rows] * scores[rows, slots, None]
        expected.append(gradient.double().square().mean().item())
    torch.testing.assert_close(torch.tensor(observer.sensitivity()), torch.tensor(expected))
    assert observer.counts.tolist() == [2, 2]


def test_task_gradient_rejects_missing_active_route() -> None:
    from mirai.core.training.calibration.contrast_gradient import RoutedOutputGradientObserver

    observer = RoutedOutputGradientObserver(2)
    observer.begin_batch()
    observer.bind_routes(torch.tensor([[0, 1]]), torch.tensor([[0.2, 0.8]]))
    observer.begin_routes(num_tokens=1, top_k=2, device="cpu")
    observer.capture_routes(torch.ones(1, 2, requires_grad=True), torch.tensor([0]))
    with pytest.raises(ValueError, match="missed active routes"):
        observer.end_routes()
    observer.abort_batch()


def test_joint_measurement_rejects_encoder_workspace_before_pack(monkeypatch) -> None:
    import mirai.core.models.compressed_weights.quantization.sensitivity as sensitivity

    model = torch.nn.Module()
    for name in ("w1", "w2", "w3"):
        model.register_parameter(name, torch.nn.Parameter(torch.ones(2, 16, 16), requires_grad=False))
    host = SimpleNamespace(
        set_importance_calibration_observer=lambda _observer: None,
        clear_importance_calibration_observer=lambda: None,
    )
    target = ExpertImportanceCalibrationTarget(
        name="moe.experts", host=host, weights={key: getattr(model, key) for key in ("w1", "w2", "w3")},
    ).validate()
    samples = RoutedExpertSamples(num_experts=2, input_dim=16, rows_per_expert=1)
    samples.record(0, ("w1", "w3"), torch.ones(1, 16))
    monkeypatch.setattr(sensitivity, "reconstruct_projection_format", lambda *_args, **_kwargs: pytest.fail("packing began before preflight"))
    with pytest.raises(ValueError, match="workspace bound"):
        measure_joint_candidates(target, samples, formats=("gguf_iq2",), execution_spec=CANONICAL_PACKED_EXPERT_MLP_SPEC, max_workspace_bytes=1024 * 1024)


def test_adaln_shift_prevents_naive_router_scale_cancellation() -> None:
    audit = audit_adaln_router_cancellation(
        torch.tensor([[1.0, 1.5]]), torch.ones(2), torch.tensor([1.0, 0.0]),
        torch.eye(2), torch.tensor([4.0, 1.0]), top_k=1,
    )
    torch.testing.assert_close(audit.reference_logits, torch.tensor([[2.0, 1.5]]))
    torch.testing.assert_close(audit.transformed_logits, torch.tensor([[1.25, 1.5]]))
    assert audit.max_score_error > 0.0
    assert not audit.indices_equal


def test_router_cancellation_audits_choice_bias_and_finite_precision_ties() -> None:
    audit = audit_adaln_router_cancellation(
        torch.tensor([[1.0, 1.0], [1.0, 1.5]]), torch.ones(2), torch.zeros(2),
        torch.eye(2), torch.tensor([2.0, 0.5]), top_k=1,
        score_function="sigmoid", correction_bias=torch.tensor([0.0, 0.0]),
    )
    assert audit.reference_scores[0, 0] == audit.reference_scores[0, 1]
    assert audit.max_logit_error == 0.0
    assert audit.max_score_error == 0.0
    assert audit.indices_equal


def _candidate(name: str, fmt: str, size: int, distortion: float) -> JointPrecisionCandidate:
    return JointPrecisionCandidate(name, 0, (fmt, fmt, fmt), (size, size, size), distortion)


def test_model_search_scores_cross_block_coupling_and_matches_exhaustive() -> None:
    a0, a1 = _candidate("a", "int8", 1, 1), _candidate("a", "bf16", 2, 0)
    b0, b1 = _candidate("b", "int8", 1, 100), _candidate("b", "bf16", 2, 0)
    fronts = (
        (BlockPrecisionCandidate("a", (a0,), 3, 1), BlockPrecisionCandidate("a", (a1,), 6, 0)),
        (BlockPrecisionCandidate("b", (b0,), 3, 100), BlockPrecisionCandidate("b", (b1,), 6, 0)),
    )

    def coupled(blocks):
        selected = tuple(block.experts[0].formats[0] for block in blocks)
        return {("int8", "int8"): 20, ("bf16", "int8"): 1, ("int8", "bf16"): 2, ("bf16", "bf16"): 9}[selected]

    actual, score = coupled_model_search(fronts, budget_bytes=9, score_model=coupled)
    reference, reference_score = exhaustive_model_search_reference(fronts, budget_bytes=9, score_model=coupled)
    assert (actual, score) == (reference, reference_score)
    assert actual[0].experts[0].formats == ("bf16",) * 3
    assert actual[1].experts[0].formats == ("int8",) * 3
    with pytest.raises(ValueError, match="max_model_evaluations"):
        coupled_model_search(fronts, budget_bytes=9, score_model=coupled, max_model_evaluations=1)


def _reconstruct(source, fmt, _projection):
    return (source.clone() if fmt == "bf16" else torch.zeros_like(source), 2 if fmt == "bf16" else 1)


def _fixture(monkeypatch, *, fail_on_prediction=0):
    from mirai.core.training.calibration import contrast_precision as run

    class Host:
        observer = None

        def set_importance_calibration_observer(self, observer):
            self.observer = observer

        def get_importance_calibration_observer(self):
            return self.observer

        def clear_importance_calibration_observer(self):
            self.observer = None

    model = torch.nn.Module()
    for name in ("w1", "w2", "w3"):
        model.register_parameter(name, torch.nn.Parameter(torch.tensor([[[4.0]], [[1.0]]]), requires_grad=False))
    model.register_parameter("router", torch.nn.Parameter(torch.tensor([[1.0], [2.0]]), requires_grad=False))
    host = Host()
    target = ExpertImportanceCalibrationTarget(
        name="block.experts", host=host, weights={key: getattr(model, key) for key in ("w1", "w2", "w3")},
        router_weight=model.router, reconstruct_projection=_reconstruct,
        reconstruct_workspace_bytes=lambda numel, _fmt: int(numel) * 16 + 1024,
    )

    class Trainer:
        pipeline = SimpleNamespace(get_training_model=lambda: model)
        calls = 0

        def begin_validation(self):
            return {}

        def end_validation(self, _state):
            pass

        def prepare_calibration_inputs(self, batch, *, training):
            return batch

        def predict_calibration_inputs(self, _inputs):
            self.calls += 1
            if self.calls == fail_on_prediction:
                raise RuntimeError("replay failure")
            outputs = []
            for expert in range(2):
                inputs = torch.ones(1 if expert == 0 else 3, 1)
                if host.observer is not None:
                    host.observer.record(expert, ("w1", "w3"), inputs)
                gate = F.linear(inputs, model.w1[expert])
                up = F.linear(inputs, model.w3[expert])
                outputs.append(F.linear(F.silu(gate) * up, model.w2[expert]))
            return torch.cat(outputs)

    provider = SimpleNamespace(
        supports_expert_precision_calibration=lambda _config: True,
        build_expert_precision_calibration_targets=lambda _pipeline: {target.name: target},
        expert_mlp_execution_spec=CANONICAL_PACKED_EXPERT_MLP_SPEC,
    )
    monkeypatch.setattr(run, "get_model_family_provider", lambda _name: provider)
    monkeypatch.setattr(run, "resolve_step_sampling_context", lambda _session: None)
    monkeypatch.setattr(run, "_build_training_batch_factory", lambda **_kwargs: lambda step: step)
    session = SimpleNamespace(
        trainer=Trainer(), rng=None,
        config=SimpleNamespace(
            model=SimpleNamespace(type="fixture", params=SimpleNamespace(expert_precision_calibration="contrast", expert_precision_router_norm_fraction=0)),
            training=SimpleNamespace(blocks_to_swap=0),
            memory=SimpleNamespace(frozen_weight_quantization="none", frozen_weight_packed_state_path="", expert_precision_plan_path="", weight_residency_strategy="disabled"),
        ),
        manifest=SimpleNamespace(dataset_snapshot_id="data", model_snapshot_id="model", config_snapshot_id="config"),
    )
    return run, session, model, host, target


def test_joint_candidates_and_model_replay_outperform_uniform_and_frequency(tmp_path, monkeypatch) -> None:
    run, session, model, host, target = _fixture(monkeypatch)
    samples = RoutedExpertSamples(num_experts=2, input_dim=1, rows_per_expert=1)
    for expert in range(2):
        samples.record(expert, ("w1", "w3"), torch.ones(1, 1))
    candidates = measure_joint_candidates(target, samples, formats=("int8", "bf16"), execution_spec=CANONICAL_PACKED_EXPERT_MLP_SPEC, max_workspace_bytes=4096)
    frontier = block_pareto_frontier(candidates, {0: 1.0, 1: 1.0}, budget_bytes=9)
    assert any(block.experts[0].formats == ("bf16",) * 3 for block in frontier)
    original = {key: getattr(model, key).detach().clone() for key in ("w1", "w2", "w3")}
    report = run.run_contrast_precision_calibration_session(
        session, output_path=tmp_path / "plan.json", calibration_steps=1,
        max_accumulator_gib=0.01, budget_bytes=9, allowed_formats=("int8", "bf16"),
    )
    plan = load_precision_plan(tmp_path / "plan.json")
    assert plan.estimated_bytes == 9
    assert all(plan.formats_for_module("block.experts")[key] == ("bf16", "int8") for key in ("w1", "w2", "w3"))
    frequency_only_mse = float((F.silu(torch.tensor(4.0)) * 16).square() / 4)
    uniform_mse = frequency_only_mse + float(3 * F.silu(torch.tensor(1.0)).square() / 4)
    assert report.model_output_mse < frequency_only_mse
    assert report.model_output_mse < uniform_mse
    assert report.modules["block.experts"]["frequency_sensitivity_agreement"]["kendall_tau_b"] == -1.0
    assert host.observer is None
    assert all(torch.equal(getattr(model, key), original[key]) for key in original)


def test_off_mode_does_not_attach_calibration_observers(tmp_path, monkeypatch) -> None:
    from mirai.core.training.calibration.expert_precision import run_expert_precision_calibration_session

    _run, session, _model, host, _target = _fixture(monkeypatch)
    session.config.model.params.expert_precision_calibration = "off"
    with pytest.raises(ValueError, match="requires"):
        run_expert_precision_calibration_session(
            session, output_path=tmp_path / "plan.json", calibration_steps=1,
            max_accumulator_gib=0.01, budget_bytes=9, allowed_formats=("int8", "bf16"),
        )
    assert host.observer is None
    assert not (tmp_path / "plan.json").exists()


def test_failed_model_replay_restores_weights_and_observer(tmp_path, monkeypatch) -> None:
    run, session, model, host, _target = _fixture(monkeypatch, fail_on_prediction=3)
    original = {key: getattr(model, key).detach().clone() for key in ("w1", "w2", "w3")}
    with pytest.raises(RuntimeError, match="replay failure"):
        run.run_contrast_precision_calibration_session(
            session, output_path=tmp_path / "plan.json", calibration_steps=1,
            max_accumulator_gib=0.01, budget_bytes=9, allowed_formats=("int8", "bf16"),
        )
    assert not (tmp_path / "plan.json").exists()
    assert host.observer is None
    assert all(torch.equal(getattr(model, key), original[key]) for key in original)
