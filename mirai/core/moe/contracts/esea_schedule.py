"""Contracts for ESEA calibration, routing, lineage and exact allocation."""

from __future__ import annotations

from itertools import product
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from mirai.config.schema import TrainingConfig  # noqa: E402
from mirai.core.moe.routing.esea_schedule import (  # noqa: E402
    ESEABinding, ESEACalibrator, ESEALayerTopology, ESEALineage, ESEASchedule,
    fingerprint_model, select_routes, solve_exact_budget, topology_from_targets,
)
from mirai.core.moe.routing.layer_policy import LayerRouterPolicy  # noqa: E402
from mirai.core.models.lingbot_video.esea import build_esea_target  # noqa: E402
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock  # noqa: E402


def _block_and_target():
    block = LingBotVideoSparseMoeBlock(
        hidden_size=4, intermediate_size=8, num_experts=3, top_k=2,
        moe_intermediate_size=6, score_func="softmax", norm_topk_prob=True,
        n_group=1, topk_group=1, routed_scaling_factor=1.0, n_shared_experts=0,
    )
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, mean=0.0, std=0.2)
    block.eval()
    target = SimpleNamespace(name="blocks.0.ffn.experts", host=block, num_experts=3,
                             top_k=2, n_group=1, topk_group=1,
                             norm_topk_prob=True, route_scale=1.0)
    return block, build_esea_target(target)


def _schedule(target, model_hash="1" * 64, width=1):
    topology = ESEALayerTopology(target.name, 3, 2, 1, 1, True, 1.0)
    lineage = ESEALineage(model_hash, "2" * 64, "lingbot-video", "euler", (1.0,),
                          (1, 16, 16), "sequential", 3.0, (topology,))
    matrix = (((1.0, 0.95, 0.0), (0.95, 1.0, 0.0), (0.0, 0.0, 1.0)),)
    return ESEASchedule(lineage, ((width,),), matrix, (((0.1, 0.0),),), ((4,),), 0.9, 1.0, width)


def test_exact_budget_matches_exhaustive_oracle_and_beats_greedy():
    cases = [
        (((5, 4, 0), (5, 3.5, 3.5)), 4),
        (((0, 0, 0), (0, 0), (0, 0)), 5),
        (((3, 5), (7, -2, 1), (2, 1)), 4),
    ]
    for costs, budget in cases:
        result = solve_exact_budget(costs, budget)
        choices = [item for item in product(*(range(1, len(row) + 1) for row in costs)) if sum(item) == budget]
        objective = lambda item, table=costs: sum(table[i][k - 1] for i, k in enumerate(item))
        assert sum(result) == budget
        assert objective(result) == min(map(objective, choices))
        assert solve_exact_budget(costs, budget) == result
    assert solve_exact_budget(cases[0][0], 4) == (3, 1)
    with pytest.raises(ValueError, match="feasible"):
        solve_exact_budget(((1, 2),), 3)


def test_full_width_preserves_identity_and_low_width_uses_choice_scores_and_gradients():
    choice = torch.tensor([[0.3, 0.9, 0.4]])
    ids = torch.tensor([[1, 0, 2]])
    matrix = torch.tensor([[1.0, 0.95, 0.0], [0.95, 1.0, 0.0], [0.0, 0.0, 1.0]])
    matrix_before = matrix.clone()
    weights = torch.tensor([[0.2, 0.3, 0.5]], requires_grad=True)
    full = select_routes(choice, ids, weights, width=3, similarity=matrix, threshold=0.9)
    assert full.top_indices is ids and full.top_weights is weights
    selected = select_routes(choice, ids, weights, width=2, similarity=matrix, threshold=0.9)
    assert selected.top_indices.tolist() == [[1, 2]]
    torch.testing.assert_close(selected.top_weights, torch.tensor([[0.5, 0.5]]))
    assert torch.equal(matrix, matrix_before)
    x = torch.tensor([[2.0, 3.0]], requires_grad=True)
    adapter = torch.tensor([[1.0, 2.0], [3.0, 1.0], [2.0, -1.0]], requires_grad=True)
    expert = x @ adapter.T
    actual = (expert.gather(1, selected.top_indices) * selected.top_weights).sum().square()
    actual_grads = torch.autograd.grad(actual, (x, adapter, weights), retain_graph=True)
    reference = (expert[:, 1] * (weights[:, 0] + weights[:, 1]) + expert[:, 2] * weights[:, 2]).square().sum()
    reference_grads = torch.autograd.grad(reference, (x, adapter, weights))
    torch.testing.assert_close(actual, reference)
    for left, right in zip(actual_grads, reference_grads):
        torch.testing.assert_close(left, right)


def test_capture_uses_real_lingbot_expert_outputs_and_enforces_memory_limit():
    block, target = _block_and_target()
    collector = ESEACalibrator((target,), tokens_per_call=3, max_capture_bytes=100000)
    with collector, torch.no_grad():
        collector.begin_run(sampler="euler", timesteps=(1.0,), geometry=(1, 16, 16),
                            cfg_mode="sequential", cfg_scale=3.0)
        collector.set_step(0)
        block(torch.randn(1, 5, 4))
    schedule = collector.finish(model_sha256=fingerprint_model(block), split_sha256="2" * 64,
                                model_type="lingbot-video", budget=1)
    assert schedule.sample_counts == ((3,),)
    assert 0 <= schedule.errors[0][0][0] <= 2
    assert schedule.errors[0][0][1] == 0
    assert schedule.widths == ((1,),)
    assert block.get_diet_capture_observer() is None
    limited = ESEACalibrator((target,), tokens_per_call=3, max_capture_bytes=1)
    with pytest.raises(MemoryError, match="max_capture_bytes"):
        with limited, torch.no_grad():
            limited.begin_run(sampler="euler", timesteps=(1.0,), geometry=(1, 16, 16),
                              cfg_mode="sequential", cfg_scale=3.0)
            limited.set_step(0)
            block(torch.randn(1, 5, 4))
    assert block.get_diet_capture_observer() is None


def test_binding_changes_actual_lingbot_router_and_restores_it():
    block, target = _block_and_target()
    policy = LayerRouterPolicy((), num_layers=1, num_experts=3, fallback_top_k=2,
                               fallback_subset_fraction=1.0, fallback_z_loss_weight=0.0)
    tokens = torch.randn(4, 4)
    baseline = block.router(tokens)
    with ESEABinding((target,), _schedule(target, width=2), policy) as binding:
        binding.set_step(0)
        full = block.router(tokens)
        assert torch.equal(full[0], baseline[0])
        assert torch.equal(full[1], baseline[1])
    with ESEABinding((target,), _schedule(target), policy) as binding:
        binding.set_step(0)
        reduced = block.router(tokens)
        assert reduced[0].shape == (4, 1)
        assert all(int(x) in native.tolist() for x, native in zip(reduced[0][:, 0], baseline[0]))
    assert block.router._route_selection_extension is None
    assert torch.equal(block.router(tokens)[0], baseline[0])


def test_full_width_preserves_lingbot_output_loss_and_gradients():
    from torch.nn.utils import parametrize
    from mirai.core.models.adapters.lora import LoRAExpertTensorParametrization

    block, target = _block_and_target()
    adapter = LoRAExpertTensorParametrization(
        adapter_name="w1", shape=tuple(block.experts.w1.shape),
        layout=("expert", "out", "in"), rank=2, alpha=2.0,
    )
    torch.nn.init.normal_(adapter.lora_b, std=0.1)
    parametrize.register_parametrization(block.experts, "w1", adapter)
    policy = LayerRouterPolicy((), num_layers=1, num_experts=3, fallback_top_k=2,
                               fallback_subset_fraction=1.0, fallback_z_loss_weight=0.0)
    sample = torch.randn(1, 5, 4)
    x_reference = sample.clone().requires_grad_()
    reference = block(x_reference)
    reference_loss = reference.square().mean()
    reference_grads = torch.autograd.grad(reference_loss, (x_reference, block.router.weight, adapter.lora_a, adapter.lora_b))
    x_scheduled = sample.clone().requires_grad_()
    with ESEABinding((target,), _schedule(target, width=2), policy) as binding:
        binding.set_step(0)
        actual = block(x_scheduled)
        actual_loss = actual.square().mean()
        actual_grads = torch.autograd.grad(actual_loss, (x_scheduled, block.router.weight, adapter.lora_a, adapter.lora_b))
    assert torch.equal(actual, reference)
    assert torch.equal(actual_loss, reference_loss)
    for left, right in zip(actual_grads, reference_grads):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_provider_checks_model_sampler_and_binds_real_denoiser():
    from mirai.core.models.providers import get_model_family_provider
    from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline

    config = TrainingConfig.from_dict({"model": {"params": {
        "variant": "tiny-video", "hidden_size": 12, "attention_heads": 2,
        "num_layers": 3, "num_experts": 4, "experts_per_token": 2,
        "shared_experts": 0, "latent_channels": 1,
    }}})
    pipeline = LingBotVideoPipeline.from_training_config(config)
    model = pipeline.get_training_model()
    model.eval()
    provider = get_model_family_provider("lingbot-video")
    targets = tuple(provider.build_esea_calibration_targets(pipeline).values())
    topology = topology_from_targets(targets)
    lineage = ESEALineage(fingerprint_model(model), "2" * 64, provider.model_type,
                          "euler", (1.0,), (1, 16, 16), "sequential", 3.0, topology)
    similarities = tuple(tuple(tuple(float(i == j) for j in range(t.num_experts))
                               for i in range(t.num_experts)) for t in topology)
    widths = (tuple(1 for _ in topology),)
    errors = (tuple(tuple(0.0 for _ in range(t.top_k)) for t in topology),)
    schedule = ESEASchedule(lineage, widths, similarities, errors,
                            (tuple(1 for _ in topology),), 0.9, 1.0, len(topology)).validate()
    sampling = dict(sampler="euler", timesteps=(1.0,), geometry=(1, 16, 16),
                    cfg_mode="sequential", cfg_scale=3.0)
    with provider.bind_esea_schedule(pipeline, schedule, **sampling) as binding:
        binding.set_step(0)
        assert all(t.get_selector() is not None for t in targets)
        first_router = pipeline._moe_router_modules[0]
        assert first_router(torch.randn(5, 12))[0].shape == (5, 1)
    assert all(t.get_selector() is None for t in targets)
    with pytest.raises(ValueError, match="sampler"):
        provider.bind_esea_schedule(pipeline, schedule, **{**sampling, "sampler": "unipc"})
    next(model.parameters()).data.add_(1)
    with pytest.raises(ValueError, match="model tensors"):
        provider.bind_esea_schedule(pipeline, schedule, **sampling)


def test_artifact_round_trip_tamper_no_clobber_and_disabled_config(tmp_path):
    block, target = _block_and_target()
    schedule = _schedule(target, fingerprint_model(block))
    path = tmp_path / "schedule.json"
    schedule.save(path)
    assert ESEASchedule.load(path) == schedule
    with pytest.raises(FileExistsError):
        schedule.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["schedule"]["widths"][0][0] = 2
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        ESEASchedule.load(path)
    assert TrainingConfig.from_dict({}).inference.esea_schedule_path == ""
