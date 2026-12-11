"""CPU contract for MAGI-2 inference-decoupled top-k."""

import json
from types import SimpleNamespace

import pytest
import torch

from mirai.config.runtime_policy import validate_runtime_compatibility
from mirai.config.schema import InferenceConfig, TrainingConfig
from mirai.core.models.magi2_preview.inference_topk import (
    Magi2InferenceTopKLayerTelemetry,
    parse_moe_inference_topk_schedule,
)
from mirai.vendors.magi2_preview.flash_mh_moe.route import compute_topk_probs_and_indices
from mirai.vendors.magi2_preview.model.magi2_preview import (
    CoreMultiHeadMoE,
    CoreMultiHeadMoEConfig,
)


def make_moe(*, top_k=2, experts=6, score_func="sigmoid", route_norm=True):
    torch.manual_seed(1234)
    config = CoreMultiHeadMoEConfig(
        hidden_size=8,
        num_heads=2,
        num_experts=experts,
        top_k=top_k,
        expert_intermediate_size=5,
        num_layers=1,
        params_dtype=torch.float32,
        score_func=score_func,
        route_norm=route_norm,
    )
    module = CoreMultiHeadMoE(config)
    with torch.no_grad():
        for parameter in (module.gate, module.W_gate, module.W_up, module.W_down):
            parameter.normal_(0.0, 0.03)
        module.router.expert_bias.normal_(0.0, 0.02)
    module.eval()
    return module


def copy_moe(module):
    torch.manual_seed(4321)
    duplicate = CoreMultiHeadMoE(module.config)
    duplicate.load_state_dict(module.state_dict())
    duplicate.eval()
    return duplicate


def test_reference_parity_at_training_topk_and_bias_selection():
    torch.manual_seed(7)
    logits = torch.randn(2, 5, 6)
    bias = torch.randn(2, 6)
    baseline_p, baseline_i = compute_topk_probs_and_indices(
        logits, 2, score_func="sigmoid", expert_bias=bias, route_norm=True
    )
    hooked_p, hooked_i = compute_topk_probs_and_indices(
        logits, 2, score_func="sigmoid", expert_bias=bias, route_norm=True, norm_topk=2
    )
    assert torch.equal(hooked_i, baseline_i)
    assert torch.equal(hooked_p, baseline_p)

    module = make_moe(top_k=2)
    reference = copy_moe(module)
    module._mirai_inference_decoupled_topk = (2, 2)
    x = torch.randn(7, 8)
    with torch.no_grad():
        routed = module(x)
        original = reference(x)
    assert torch.equal(routed, original)


def test_reference_parity_top_one_and_forward():
    module = make_moe(top_k=1)
    reference = copy_moe(module)
    module._mirai_inference_decoupled_topk = (1, 1)
    x = torch.randn(4, 8)
    with torch.no_grad():
        assert torch.equal(module(x), reference(x))


def test_exact_decoupled_math_and_bounds():
    torch.manual_seed(11)
    logits = torch.randn(2, 4, 6)
    bias = torch.randn(2, 6)
    for k1, k2 in ((1, 2), (1, 4), (2, 2), (2, 4)):
        probs, indices = compute_topk_probs_and_indices(
            logits, k1, score_func="sigmoid", expert_bias=bias, route_norm=True, norm_topk=k2
        )
        scores = torch.sigmoid(logits)
        selection = scores + bias.view(2, 1, 6)
        _, norm_indices = torch.topk(selection, k2, dim=-1)
        norm_probs = scores.gather(-1, norm_indices)
        expected = (norm_probs / norm_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12))[..., :k1]
        assert torch.equal(indices, norm_indices[..., :k1])
        assert torch.allclose(probs, expected, atol=0, rtol=0)

    for k1, k2 in ((3, 2), (1, 7), (0, 2)):
        with pytest.raises(ValueError, match="Decoupled routing"):
            compute_topk_probs_and_indices(logits, k1, score_func="sigmoid", route_norm=True, norm_topk=k2)

    module = make_moe(top_k=2, experts=6)
    x = torch.randn(3, 8)
    for override in ((3, 3), (1, 7), (2, 1)):
        module._mirai_inference_decoupled_topk = override
        with torch.no_grad(), pytest.raises(ValueError, match="Decoupled routing"):
            module(x)


def test_triton_wrapper_cpu_launch_contract(monkeypatch):
    from mirai.core.models.magi2_preview import router_triton

    torch.manual_seed(13)
    logits = torch.randn(2, 3, 6)
    bias = torch.randn(2, 6)

    class Launcher:
        def __getitem__(self, grid):
            assert grid == (6,)
            def launch(logits_arg, bias_arg, probs, indices, tokens, experts, top_k, norm_topk, normalize, *_args, **_kwargs):
                scores = torch.sigmoid(logits_arg.float()).view(2, tokens, experts)
                selection = scores + bias_arg.float().view(2, 1, experts)
                _, chosen = torch.topk(selection, norm_topk, dim=-1)
                chosen_scores = scores.gather(-1, chosen)
                if normalize:
                    chosen_scores = chosen_scores / chosen_scores.sum(-1, keepdim=True).clamp_min(1e-12)
                probs.copy_(chosen_scores[..., :top_k].reshape_as(probs))
                indices.copy_(chosen[..., :top_k].reshape_as(indices))
            return launch

    monkeypatch.setattr(router_triton, "_router_kernel", lambda: Launcher())
    probs, indices = router_triton.sigmoid_topk(logits, bias, top_k=1, normalize=True, norm_topk=4)
    scores = torch.sigmoid(logits)
    _, expected_indices = torch.topk(scores + bias.view(2, 1, 6), 4, dim=-1)
    expected_scores = scores.gather(-1, expected_indices)
    expected = (expected_scores / expected_scores.sum(-1, keepdim=True).clamp_min(1e-12))[..., :1]
    assert torch.equal(indices, expected_indices[..., :1])
    assert torch.equal(probs, expected)


def test_schedule_parse_resolve_file_and_malformed(tmp_path):
    payload = {
        "global": {"k1": 2, "k2": 4},
        "layers": {"0-1": {"k1": 1, "k2": 3}},
        "timesteps": {"0.5-1.0": {"k1": 2, "k2": 5}},
        "layer_timesteps": {"0": {"0.75": {"k1": 1, "k2": 6}}},
    }
    schedule_path = tmp_path / "schedule.json"
    schedule_path.write_text(json.dumps(payload), encoding="utf-8")
    schedule = parse_moe_inference_topk_schedule(str(schedule_path))
    assert schedule.resolve_inference_decoupled_topk(0, 0.75) == (1, 6)
    assert schedule.resolve_inference_decoupled_topk(1, 0.2) == (1, 3)
    assert schedule.resolve_inference_decoupled_topk(4, 0.6) == (2, 5)
    assert schedule.resolve_inference_decoupled_topk(4, 0.2) == (2, 4)

    malformed = [
        "{bad",
        '{"global":{"k1":true,"k2":2}}',
        '{"global":{"k1":0,"k2":1}}',
        '{"global":{"k1":3,"k2":2}}',
        '{"layers":{"x":{"k1":1,"k2":2}}}',
    ]
    for text in malformed:
        with pytest.raises(ValueError):
            parse_moe_inference_topk_schedule(text)


def test_fail_closed_training_family_and_router_modes():
    inference = InferenceConfig(moe_inference_topk=1)
    assert inference.moe_inference_topk == 1
    with pytest.raises(Exception):
        InferenceConfig(moe_inference_topk=True)
    with pytest.raises(Exception):
        InferenceConfig(moe_inference_topk=2, moe_inference_norm_topk=1)
    with pytest.raises(Exception):
        InferenceConfig(moe_inference_norm_topk=2)

    import mirai.core.models.magi2_preview.pipeline  # noqa: F401 - register provider
    import mirai.core.models.lingbot_video.pipeline  # noqa: F401 - register provider

    cfg = TrainingConfig()
    cfg.inference.moe_inference_topk = 1
    cfg.model.type = "magi2-preview"
    with pytest.raises(ValueError, match="inference-only"):
        validate_runtime_compatibility(cfg, entrypoint="train")
    cfg.model.type = "lingbot-video"
    with pytest.raises(ValueError, match="does not support"):
        validate_runtime_compatibility(cfg, entrypoint="infer")

    x = torch.randn(3, 8)
    module = make_moe()
    module._mirai_inference_decoupled_topk = (1, 2)
    module.train()
    with torch.no_grad(), pytest.raises(ValueError, match="eval mode"):
        module(x)
    module.eval()
    with pytest.raises(ValueError, match="disabled gradients"):
        module(x)
    for kwargs, message in (
        (dict(route_norm=False), "route_norm=True"),
        (dict(score_func="unknown"), "sigmoid or softmax"),
    ):
        bad = make_moe(**kwargs)
        bad._mirai_inference_decoupled_topk = (1, 2)
        with torch.no_grad(), pytest.raises(ValueError, match=message):
            bad(x)



def test_prepared_graph_rejects_decoupled_hook(monkeypatch):
    import mirai.core.models.magi2_preview.prepared_transformer_graph as graph

    module = make_moe()
    module._mirai_inference_decoupled_topk = (1, 2)
    module._validate_fixed_forward_support = lambda: None
    monkeypatch.setattr(graph.native, "Transformer", CoreMultiHeadMoE)
    with pytest.raises(ValueError, match="decoupled top-k"):
        graph._validate_model(module)


def test_pipeline_wiring_and_telemetry_report():
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    module = make_moe(top_k=2, experts=6)
    root = torch.nn.Module()
    root.block = torch.nn.Module()
    root.block.layers = torch.nn.ModuleList([torch.nn.Module()])
    root.block.layers[0].mlp = torch.nn.Module()
    root.block.layers[0].mlp.moe_mlp = module
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = root
    pipeline._sampler_graph_mode = "off"
    pipeline._inference_decoupled_topk_schedule = parse_moe_inference_topk_schedule(
        '{"global":{"k1":1,"k2":4}}'
    )
    pipeline._inference_decoupled_topk_telemetry = {}
    pipeline._inference_decoupled_topk_timestep_bucket = None
    pipeline._configure_inference_decoupled_topk()
    assert callable(module._mirai_inference_decoupled_topk)
    assert module._mirai_inference_decoupled_topk(module) == (1, 4)

    x = torch.randn(3, 8)
    with torch.no_grad():
        module(x)
    telemetry = next(iter(pipeline._inference_decoupled_topk_telemetry.values()))
    report = telemetry.report()
    assert report["k1"] == 1
    assert report["k2"] == 4
    assert report["k_train"] == 2
    assert 0.0 < report["unique_experts_union_fraction"] <= 1.0

    class Reader:
        def snapshot(self):
            return {"read_bytes": 123, "read_ops": 2}
    store = SimpleNamespace(_packed_range_reader=Reader())
    pipeline._expert_stores = {"block.layers.0.mlp.moe_mlp": store}
    full = Magi2PreviewPipeline.get_inference_decoupled_topk_report(pipeline)
    assert full["enabled"] is True
    assert full["overall"]["unique_experts_union_fraction"] == pytest.approx(
        report["unique_experts_union_fraction"]
    )
    assert full["stream_disk"]["read_bytes"] == 123
    assert full["stream_disk_read_bytes"] == 123


def test_layer_telemetry_union_accumulates_without_route_sync():
    telemetry = Magi2InferenceTopKLayerTelemetry(
        layer_index=0, module_name="layer0", total_experts=12, num_heads=2, head_experts=6
    )
    telemetry.observe(torch.tensor([[[0], [1]]]), 1, 2, 2)
    telemetry.observe(torch.tensor([[[0], [5]]]), 1, 2, 2)
    report = telemetry.report()
    # Head-local IDs 0 and 1/5 become flattened expert IDs (0,6) then (0,11).
    assert report["unique_experts"] == 3
    assert report["unique_experts_union_fraction"] == pytest.approx(3 / 12)
    assert report["observations"] == 2


def test_scoped_trainer_accepts_inference_topk(monkeypatch):
    from mirai.config.runtime_policy import shared_inference_model_constructor
    from mirai.core.builtins import register_builtin_components
    from mirai.core.training import trainer
    from mirai.core.training.runtime import trainer as runtime

    register_builtin_components()
    cfg = TrainingConfig()
    cfg.model.type = "magi2-preview"
    cfg.inference.moe_inference_topk = 1
    monkeypatch.setattr(trainer, "validate_native_backend_availability", lambda *a, **k: None)
    monkeypatch.setattr(trainer, "_instantiate_model_pipeline", lambda *a: torch.nn.Identity())

    class PolicyAccepted(Exception):
        pass

    def stop_before_device_setup(memory):
        raise PolicyAccepted

    monkeypatch.setattr(runtime, "apply_hardware_memory_plan", stop_before_device_setup)
    with shared_inference_model_constructor(entrypoint="infer"), pytest.raises(PolicyAccepted):
        trainer.Trainer(cfg)
    with pytest.raises(ValueError, match="inference-only"):
        validate_runtime_compatibility(cfg, entrypoint="trainer")


def test_discard_refiner_resets_frame_settings_and_seed():
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._refiner_context_pair = (torch.ones(1), torch.ones(1))
    pipeline._refine_settings = object()
    pipeline._refiner_generator_state = torch.Generator().manual_seed(7).get_state()
    pipeline.discard_refiner_context()
    assert pipeline._refiner_context_pair is pipeline._refine_settings is None
    assert pipeline.refiner_noise_generator(seed=91, device=torch.device("cpu")).initial_seed() == 91
