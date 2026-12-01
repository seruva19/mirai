"""CPU contracts for routing-consistent mixed-expert input scales."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mirai.config.schema import (
    AdapterConfig, ConfigError, MemoryConfig, ModelConfig, ModelParams,
    StrategyConfig, TrainingConfig, TrainingSection,
)
from mirai.core.models.adapters.lora import apply_lora_to_linear_modules
from mirai.core.models.compressed_weights.execution.mixed_precision import MixedPrecisionGroupedExperts
from mirai.core.models.lingbot_video.pipeline import LingBotVideoModelFamilyProvider
from mirai.core.moe.calibration.expert_input_scale import (
    ExpertInputScale,
    ExpertInputScaleArtifact,
    precision_plan_fingerprint,
    target_fingerprints,
    validate_scale_lineage,
)
from mirai.core.moe.calibration.precision import TensorPrecisionAssignment, TensorPrecisionPlan
from mirai.core.moe.calibration.router_repair import router_tensor_fingerprint
from mirai.core.moe.runtime.kernels import build_moe_kernel_backend
from mirai.core.training.calibration import expert_input_scale as calibration
from mirai.core.training.strategies.base import TrainingInputs
from mirai.core.training.residency.device_placement import place_pipeline_on_device
from mirai.vendors.lingbot_video.transformer_lingbot_video import (
    LingBotVideoRuntimeOptions,
    LingBotVideoSparseMoeBlock,
    set_lingbot_video_runtime_options,
)


def _block() -> LingBotVideoSparseMoeBlock:
    torch.manual_seed(71)
    block = LingBotVideoSparseMoeBlock(
        hidden_size=16, intermediate_size=32, num_experts=2, top_k=2,
        moe_intermediate_size=16, score_func="softmax", norm_topk_prob=True,
        n_group=None, topk_group=None, routed_scaling_factor=1.0, n_shared_experts=1,
    )
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.normal_(std=0.1)
        block.router.e_score_correction_bias.copy_(torch.tensor([0.03, -0.02]))
    set_lingbot_video_runtime_options(block, LingBotVideoRuntimeOptions(moe_expert_backend="loop"))
    return block


def _targets_and_plan(block):
    model = nn.Sequential(block)
    provider = LingBotVideoModelFamilyProvider()
    pipeline = SimpleNamespace(get_training_model=lambda: model)
    targets = provider.build_expert_input_scale_targets(pipeline)
    source = router_tensor_fingerprint({
        f"{name}.{projection}": value
        for name, target in targets.items() for projection, value in target.weights.items()
    })
    assignments = tuple(
        TensorPrecisionAssignment(name, expert, projection, "gguf_iq2" if expert == 0 else "bf16", 1, 0.0)
        for name in targets for expert in range(2) for projection in ("w1", "w2", "w3")
    )
    plan = TensorPrecisionPlan(
        schema_version=2, assignments=assignments, estimated_bytes=len(assignments),
        weighted_error=0.0, budget_bytes=len(assignments), dataset_snapshot_id="data",
        model_snapshot_id="model", config_snapshot_id="config", source_weight_fingerprint=source,
    ).validate()
    return model, provider, pipeline, targets, plan


def _artifact(targets, plan):
    source, _, topology = target_fingerprints(targets)
    return ExpertInputScaleArtifact(
        precision_plan_fingerprint(plan), source, topology, "data", "model", "config",
        {name: tuple(1.0 for _ in range(target.width)) for name, target in targets.items()},
        0.25, 0.20,
    )


def test_scale_preserves_router_shared_adjugate_and_gradients() -> None:
    base = _block()
    apply_lora_to_linear_modules(
        base.shared_experts, target_preset="shared", target_modules=["gate_proj"], rank=2, alpha=2.0,
    )
    with torch.no_grad():
        base.shared_experts.gate_proj.lora_b.fill_(0.1)
    formats = {key: ("gguf_iq2", "bf16") for key in ("w1", "w2", "w3")}
    base.experts = MixedPrecisionGroupedExperts(base.experts, formats=formats, group_sizes="auto", nvfp4_scale_rule="standard")
    base._mirai_moe_kernel_backend = build_moe_kernel_backend("torch_chunked", direct_routed=True)
    reference, actual = copy.deepcopy(base), copy.deepcopy(base)

    class Adjugate:
        tokens = None

        def output_contribution(self, tokens, _indices, _scores):
            self.tokens = tokens.detach().clone()
            return tokens * 0.125

    adjugate = Adjugate()
    actual.set_adjugate_expert_extension(adjugate)
    scale = torch.linspace(0.65, 1.35, 16)
    actual.set_expert_input_scale(ExpertInputScale(scale))
    data = torch.randn(2, 3, 16)
    x = data.clone().requires_grad_()
    y = data.clone().requires_grad_()
    observed = actual(x)
    tokens = y.reshape(-1, 16)
    indices, scores, _logits, _probabilities, _choice = reference.router(tokens)
    routed = reference._run_selected_experts(tokens * scale, scores, indices)
    expected = routed.reshape_as(y) + reference.shared_experts(y) + y * 0.125
    torch.testing.assert_close(observed, expected)
    assert torch.equal(actual.router.last_top_indices, reference.router.last_top_indices)
    torch.testing.assert_close(actual.router.last_top_scores, reference.router.last_top_scores)
    torch.testing.assert_close(adjugate.tokens, data.reshape(-1, 16))
    observed_loss, expected_loss = observed.square().mean(), expected.square().mean()
    torch.testing.assert_close(observed_loss, expected_loss)
    observed_loss.backward()
    expected_loss.backward()
    torch.testing.assert_close(x.grad, y.grad)
    torch.testing.assert_close(actual.router.weight.grad, reference.router.weight.grad)
    torch.testing.assert_close(actual.shared_experts.gate_proj.lora_b.grad, reference.shared_experts.gate_proj.lora_b.grad)


def test_disabled_and_identity_scale_agree() -> None:
    disabled = _block()
    enabled = copy.deepcopy(disabled)
    enabled.set_expert_input_scale(ExpertInputScale(torch.ones(16)))
    x = torch.randn(1, 4, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    left, right = disabled(x), enabled(y)
    torch.testing.assert_close(left, right, rtol=0, atol=0)
    left.sum().backward()
    right.sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    assert disabled._mirai_expert_input_scale is None


def test_artifact_roundtrip_lineage_and_atomic_overwrite(tmp_path, monkeypatch) -> None:
    block = _block()
    _, provider, pipeline, targets, plan = _targets_and_plan(block)
    artifact = _artifact(targets, plan)
    output = artifact.save(tmp_path / "scale.json")
    original = output.read_bytes()
    assert ExpertInputScaleArtifact.load(output) == artifact
    validate_scale_lineage(artifact, plan, targets)
    with pytest.raises(FileExistsError):
        artifact.save(output)
    assert output.read_bytes() == original

    def fail_replace(*_args):
        raise OSError("replacement failed")

    monkeypatch.setattr("mirai.core.moe.calibration.expert_input_scale.os.replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        artifact.save(output, overwrite=True)
    assert output.read_bytes() == original
    original_bias = block.router.e_score_correction_bias.clone()
    with torch.no_grad():
        block.router.e_score_correction_bias[0].add_(0.1)
    changed = provider.build_expert_input_scale_targets(pipeline)
    with pytest.raises(ValueError, match="lineage"):
        validate_scale_lineage(artifact, plan, changed)
    with torch.no_grad():
        block.router.e_score_correction_bias.copy_(original_bias)
    block.router.top_k = 1
    changed = provider.build_expert_input_scale_targets(pipeline)
    with pytest.raises(ValueError, match="lineage"):
        validate_scale_lineage(artifact, plan, changed)


def test_config_default_and_unsupported_combinations() -> None:
    assert TrainingConfig.from_dict({}).memory.expert_input_scale_path == ""
    with pytest.raises(ConfigError, match="expert_input_scale_path requires"):
        TrainingConfig.from_dict({"memory": {"expert_input_scale_path": "scale.json"}})
    with pytest.raises(ConfigError, match="expert_input_scale_path requires"):
        TrainingConfig.from_dict({"memory": {"frozen_weight_quantization": "int8", "expert_precision_plan_path": "plan.json", "expert_input_scale_path": "scale.json", "quantize_experts_on_load": True}})


def test_inference_construction_passes_scale_and_plan_to_provider(monkeypatch) -> None:
    from mirai.core.inference import session as inference
    from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline

    config = TrainingConfig(
        model=ModelConfig(type="lingbot-video", path="./unused", params=ModelParams(
            variant="tiny-video", strict_native_assets=False, latent_channels=1,
            num_experts=2, experts_per_token=1, shared_experts=1,
            hidden_size=16, num_layers=1, attention_heads=2, patch_size=1,
        )),
        strategy=StrategyConfig(type="text_to_video", params={}),
        training=TrainingSection(seed=11, batch_size=1, max_steps=1),
        adapter=AdapterConfig(target_preset="attn_only", rank=2, alpha=2.0),
        memory=MemoryConfig(frozen_weight_quantization="int8", expert_precision_plan_path="plan.json",
                            expert_input_scale_path="scale.json"),
    )
    observed = {}

    class ReachedProvider(Exception):
        pass

    def observe_quantization(_self, _scheme, **kwargs):
        observed.update(kwargs)
        raise ReachedProvider

    monkeypatch.setattr(inference, "load_runtime_config", lambda *_args, **_kwargs: (config, []))
    monkeypatch.setattr(LingBotVideoPipeline, "enable_quantized_frozen_weights", observe_quantization)
    with pytest.raises(ReachedProvider):
        inference.InferenceSession.from_config("unused.toml", place_on_device=False)
    assert observed["precision_plan_path"] == "plan.json"
    assert observed["expert_input_scale_path"] == "scale.json"


def test_calibration_placement_preserves_native_dtypes() -> None:
    class Pipeline:
        def __init__(self):
            self.model = nn.Linear(2, 2, dtype=torch.float32)
            self.model.register_buffer("routing_bias", torch.ones(2, dtype=torch.float64))
            self.autocast = None

        def get_training_model(self):
            return self.model

        def validate_device_placement(self, *, device):
            assert device.type == "cpu"

        def set_compute_autocast_dtype(self, dtype):
            self.autocast = dtype

        def has_quantized_frozen_weights(self):
            return False

        def preserves_native_parameter_dtypes(self):
            return False

    native, ordinary = Pipeline(), Pipeline()
    place_pipeline_on_device(native, device=torch.device("cpu"), dtype=torch.bfloat16,
                             residency_strategy="disabled", preserve_native_parameter_dtypes=True)
    place_pipeline_on_device(ordinary, device=torch.device("cpu"), dtype=torch.bfloat16,
                             residency_strategy="disabled")
    assert native.model.weight.dtype == torch.float32 and native.model.routing_bias.dtype == torch.float64
    assert ordinary.model.weight.dtype == torch.bfloat16 and ordinary.model.routing_bias.dtype == torch.bfloat16
    assert native.autocast == torch.bfloat16


def _fit_fixture(monkeypatch, tmp_path, *, fail_call=0):
    block = _block()
    model, provider, pipeline, _targets, plan = _targets_and_plan(block)
    plan_path = plan.save(tmp_path / "plan.json")

    class Trainer:
        calls = 0

        def __init__(self):
            self.pipeline = pipeline

        def begin_validation(self):
            previous = model.training
            model.eval()
            return previous

        def end_validation(self, state):
            model.train(state)

        def prepare_calibration_inputs(self, batch, *, training):
            assert not training
            return TrainingInputs(noisy_latents=batch, timestep=torch.ones(1), noise=batch,
                                  clean_latents=batch, text_embeds={}, objective_timestep=None,
                                  loss_mask=None, extra_forward_kwargs={})

        def predict_calibration_inputs(self, inputs):
            self.calls += 1
            if self.calls == fail_call:
                raise RuntimeError("replay failed")
            return block(inputs.noisy_latents)

    monkeypatch.setattr(calibration, "get_model_family_provider", lambda _name: provider)
    monkeypatch.setattr(calibration, "resolve_step_sampling_context", lambda _session: None)
    monkeypatch.setattr(calibration, "_build_training_batch_factory", lambda **_kwargs: lambda i: torch.full((1, 2, 16), 0.2 + i * 0.1))
    session = SimpleNamespace(
        trainer=Trainer(), compute_device="cpu", rng=None,
        manifest=SimpleNamespace(dataset_snapshot_id="data", model_snapshot_id="model", config_snapshot_id="config"),
        config=SimpleNamespace(model=SimpleNamespace(type="lingbot-video"),
            memory=SimpleNamespace(frozen_weight_quantization="none", frozen_weight_packed_state_path="",
                expert_precision_plan_path="", expert_input_scale_path="", quantize_experts_on_load=False,
                router_quantization="disabled", weight_residency_strategy="disabled", nvfp4_scale_rule="standard"),
            training=SimpleNamespace(blocks_to_swap=0)),
    )
    return session, plan_path, block


def test_fit_replays_packed_plan_and_restores_source(monkeypatch, tmp_path) -> None:
    session, plan_path, block = _fit_fixture(monkeypatch, tmp_path)
    original, backend = block.experts, block._mirai_moe_kernel_backend
    report = calibration.fit_expert_input_scale_session(
        session, plan_path=plan_path, train_examples=1, holdout_examples=1,
        iterations=1, max_evaluations=6, step_size=0.05, max_workspace_bytes=128 * 1024 * 1024,
    )
    assert report.evaluations == 6
    assert report.artifact.fitted_mse <= report.artifact.baseline_mse
    assert block.experts is original and block._mirai_moe_kernel_backend is backend
    assert block._mirai_expert_input_scale is None


def test_failed_fit_restores_packed_hosts_and_scale(monkeypatch, tmp_path) -> None:
    session, plan_path, block = _fit_fixture(monkeypatch, tmp_path, fail_call=3)
    original, backend = block.experts, block._mirai_moe_kernel_backend
    with pytest.raises(RuntimeError, match="replay failed"):
        calibration.fit_expert_input_scale_session(
            session, plan_path=plan_path, train_examples=1, holdout_examples=1,
            iterations=1, max_evaluations=6, step_size=0.05, max_workspace_bytes=128 * 1024 * 1024,
        )
    assert block.experts is original and block._mirai_moe_kernel_backend is backend
    assert block._mirai_expert_input_scale is None


def test_fit_workspace_is_checked_before_packed_factory(monkeypatch, tmp_path) -> None:
    session, plan_path, block = _fit_fixture(monkeypatch, tmp_path)
    original = block.experts
    monkeypatch.setattr(
        "mirai.core.models.lingbot_video.pipeline.MixedPrecisionGroupedExperts",
        lambda *_args, **_kwargs: pytest.fail("packed factory ran before workspace preflight"),
    )
    with pytest.raises(ValueError, match="workspace bound"):
        calibration.fit_expert_input_scale_session(
            session, plan_path=plan_path, train_examples=1, holdout_examples=1,
            iterations=1, max_evaluations=6, step_size=0.05, max_workspace_bytes=8 * 1024 * 1024,
        )
    assert block.experts is original and block._mirai_expert_input_scale is None
