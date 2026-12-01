"""Behavioral contracts for experimental backward compaction."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mirai.core.moe.runtime.routed_gemm import RoutedGroupLayout
from mirai.core.training.objectives.backward_compaction import (
    BackwardCompaction,
    active_backward_compaction,
    compacted_linear,
    grouped_weight_gradient,
    select_velocity_tokens,
)


def _expert_pass(fraction, *, step=0, warmup=0):
    x = torch.tensor([[1., 2.], [3., -1.], [2., 4.]], requires_grad=True)
    a = torch.tensor([[1., -1.], [0.5, 2.]], requires_grad=True)
    b = torch.tensor([[2., 1.], [-1., 3.]], requires_grad=True)
    gate = torch.tensor([0.3, 0.4, 0.3], requires_grad=True)
    with active_backward_compaction(BackwardCompaction("lrmoe", fraction, warmup, step)):
        delta = compacted_linear(compacted_linear(x, a), b)
        loss = (delta * gate[:, None]).square().mean()
        loss.backward()
    return loss.detach(), x.grad, a.grad, b.grad, gate.grad


def test_full_budget_is_exact_and_warmup_survives_step_restore():
    full = _expert_pass(1.)
    warmed = _expert_pass(0., step=2, warmup=3)
    for left, right in zip(full, warmed):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    resumed = _expert_pass(0., step=3, warmup=3)
    for left, right in zip(resumed, _expert_pass(0., step=3, warmup=3)):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert torch.count_nonzero(resumed[2]) == 0
    assert torch.count_nonzero(resumed[3]) == 0


def test_zero_budget_only_changes_parameter_gradients():
    full, none = _expert_pass(1.), _expert_pass(0.)
    for index in (0, 1, 4):
        torch.testing.assert_close(full[index], none[index], rtol=0, atol=0)
    assert torch.count_nonzero(none[2]) == 0
    assert torch.count_nonzero(none[3]) == 0


def test_factor_scores_use_each_actual_projection_operand():
    x = torch.tensor([[3., 0.], [0., 2.]], requires_grad=True)
    a = torch.eye(2, requires_grad=True)
    b = torch.tensor([[0.1, 0.], [0., 10.]], requires_grad=True)
    upstream = torch.tensor([[10., 0.], [0., 1.]])
    with active_backward_compaction(BackwardCompaction("lrmoe", .5)):
        y = compacted_linear(compacted_linear(x, a), b)
        (y * upstream).sum().backward()
    # dB keeps row zero (30 versus 2), whereas dA keeps row one (3 versus 20).
    torch.testing.assert_close(b.grad, torch.tensor([[30., 0.], [0., 0.]]))
    torch.testing.assert_close(a.grad, torch.tensor([[0., 0.], [0., 20.]]))
    torch.testing.assert_close(x.grad, upstream @ b.detach())


def test_segment_selection_permutation_stable_ties_and_empty_groups():
    x = torch.tensor([[1.], [1.], [2.], [1.]])
    dy = torch.ones_like(x)
    # The canonical slots, rather than grouped input order, break ties.
    layout = RoutedGroupLayout(torch.tensor([0, 3, 4]), torch.tensor([2, 0, 3, 1]), 4, 1, 3)
    actual = grouped_weight_gradient(x, dy, layout, .34)
    torch.testing.assert_close(actual.reshape(-1), torch.tensor([0., 3., 1.]))
    permutation = torch.tensor([1, 2, 0, 3])
    shuffled = RoutedGroupLayout(layout.boundaries, layout.assignment_rows[permutation], 4, 1, 3)
    torch.testing.assert_close(actual, grouped_weight_gradient(x[permutation], dy[permutation], shuffled, .34))
    empty = RoutedGroupLayout(torch.tensor([0, 0]), torch.empty(0, dtype=torch.long), 0, 1, 2)
    assert grouped_weight_gradient(torch.empty(0, 2), torch.empty(0, 3), empty, .5).shape == (2, 3, 2)
    assert torch.count_nonzero(grouped_weight_gradient(x, dy, layout, 0.)) == 0
    tied = RoutedGroupLayout(torch.tensor([2]), torch.tensor([1, 0]), 2, 1, 1)
    basis = torch.eye(2)
    torch.testing.assert_close(
        grouped_weight_gradient(basis, basis, tied, .5)[0],
        torch.tensor([[0., 0.], [0., 1.]]),
    )


def test_token_selection_keeps_original_mean_and_mixing_propagates_upstream():
    x = torch.arange(1., 5., requires_grad=True).reshape(1, 1, 4)
    x.retain_grad()
    mixed = x + x.mean(dim=-1, keepdim=True)
    selected = select_velocity_tokens(mixed, .5)
    loss = selected.square().mean()
    torch.testing.assert_close(loss, mixed.square().mean())
    loss.backward()
    # Positions one and three have no direct loss contribution, but their inputs
    # still receive gradients via the mean-mixing layer.
    assert x.grad[0, 0, 1] != 0 and x.grad[0, 0, 3] != 0
    reference = mixed.detach().requires_grad_()
    ((reference[..., 0].square() + reference[..., 2].square()) / 4).sum().backward()
    with torch.no_grad():
        expected = reference.grad + reference.grad.mean(dim=-1, keepdim=True)
    torch.testing.assert_close(x.grad, expected)


def test_masked_tokens_zero_even_with_nonfinite_incoming_gradient():
    x = torch.ones(1, 1, 4, requires_grad=True)
    y = select_velocity_tokens(x, .5)
    y.backward(torch.tensor([[[1., float("nan"), 2., float("inf")]]]))
    torch.testing.assert_close(x.grad, torch.tensor([[[1., 0., 2., 0.]]]))
    z = torch.ones(1, 1, 4, requires_grad=True)
    select_velocity_tokens(z, 0).sum().backward()
    assert torch.count_nonzero(z.grad) == 0


def test_velocity_engine_retains_mask_denominator_source_weight_and_auxiliary():
    from mirai.config.schema import StrategyConfig, TrainingConfig
    from mirai.core.training.objectives.engine import compute_training_loss
    from mirai.core.training.objectives.flow_matching import FlowMatchingObjective
    from mirai.core.training.strategies.base import TrainingInputs
    from mirai.core.training.strategies.text_to_video import TextToVideoStrategy

    prediction = torch.tensor([[[1., 2., 3., 4.]]], requires_grad=True)
    inputs = TrainingInputs(
        noisy_latents=prediction.detach(), timestep=torch.zeros(1),
        noise=torch.zeros_like(prediction), clean_latents=torch.zeros_like(prediction),
        text_embeds={}, loss_mask=torch.tensor([[[1., 1., 0., 1.]]]),
    )

    class Strategy(TextToVideoStrategy):
        def prepare_inputs(self, **kwargs):
            return inputs

    class Pipeline:
        def compute_target(self, **kwargs):
            return torch.zeros_like(prediction)

        def get_training_auxiliary_losses(self):
            return {}

        def get_training_diagnostics(self):
            return {}

    config = TrainingConfig()
    config.training.backward_compaction_mode = "token_hypothesis"
    with active_backward_compaction(BackwardCompaction("token_hypothesis", .5)):
        result = compute_training_loss(
            config=config, batch={"source_loss_multiplier": [3.]}, pipeline=Pipeline(),
            strategy=Strategy(StrategyConfig()), objective=FlowMatchingObjective(),
            loss_fn=lambda value, target: (value - target).square(),
            timestep_sampler=None, noise_generator=None, predict=lambda _: prediction,
            strategy_prepare_accepts_training=False, gradient_accumulation=2,
            prediction_auxiliary_losses=lambda **kwargs: {"aux": kwargs["prediction"].sum()},
        )
        result.loss.backward()
    expected_loss = (torch.tensor((1. + 4. + 16.) / 3.) * 3 + prediction.detach().sum()) / 2
    torch.testing.assert_close(result.loss, expected_loss)
    # Position zero is selected and unmasked; position two is selected but
    # masked. The auxiliary sum contributes one half at every position.
    torch.testing.assert_close(prediction.grad, torch.tensor([[[1.5, .5, .5, .5]]]))


def test_accumulation_and_autocast_factor_gradients():
    base = torch.nn.Linear(4, 3, bias=False)
    other = copy.deepcopy(base)
    batches = [torch.randn(3, 4), torch.randn(2, 4)]
    for x in batches:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            with active_backward_compaction(BackwardCompaction("lrmoe", .5)):
                compacted_linear(x, base.weight).float().square().mean().div(2).backward()
    for x in batches:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            with active_backward_compaction(BackwardCompaction("lrmoe", .5)):
                compacted_linear(x, other.weight).float().square().mean().div(2).backward()
    assert base.weight.grad.dtype == base.weight.dtype
    torch.testing.assert_close(base.weight.grad, other.weight.grad)


def test_training_accumulation_reaches_real_adapter_and_rejects_missing_route():
    from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA
    from mirai.core.training.objectives.engine import TrainingLossResult
    from mirai.core.training.runtime.execution import accumulate_training_gradients

    adapter = ActiveExpertLoRA(
        adapter_name="expert", num_experts=1, in_features=2, out_features=2,
        rank=2, alpha=2.,
    )
    with torch.no_grad():
        adapter.lora_b.fill_(.5)

    class Trainer:
        config = SimpleNamespace(training=SimpleNamespace(backward_compaction_mode="lrmoe"))

        def __init__(self, use_adapter):
            self.use_adapter = use_adapter

        def compute_loss_result(self, batch):
            x = batch["input"]
            prediction = adapter(x, expert_idx=0) if self.use_adapter else x * 2
            loss = prediction.square().mean() / 2
            return TrainingLossResult(
                loss=loss, loss_pre_accum=loss * 2, per_sample_loss=loss[None],
                per_sample_loss_normalized=loss[None], loss_weights=x.new_ones(1),
                weighted_loss=loss[None], timesteps=x.new_zeros(1),
            )

    inputs = [torch.randn(3, 2, requires_grad=True) for _ in range(2)]
    with active_backward_compaction(BackwardCompaction("lrmoe", 0.)):
        accumulate_training_gradients(
            trainer=Trainer(True), grad_accum=2,
            build_batch=lambda i: {"input": inputs[i]}, params=list(adapter.parameters()),
            gradient_cpu_offload=False,
        )
    assert adapter.lora_a.grad is not None and torch.count_nonzero(adapter.lora_a.grad) == 0
    assert adapter.lora_b.grad is not None and torch.count_nonzero(adapter.lora_b.grad) == 0
    assert all(value.grad is not None for value in inputs)
    with active_backward_compaction(BackwardCompaction("lrmoe", .5)):
        with pytest.raises(RuntimeError, match="supported routed expert LoRA"):
            accumulate_training_gradients(
                trainer=Trainer(False), grad_accum=1,
                build_batch=lambda _: {"input": inputs[0]}, params=[],
                gradient_cpu_offload=False,
            )


def test_disabled_and_full_budget_use_native_linear():
    x, w = torch.randn(3, 4), torch.randn(2, 4)
    torch.testing.assert_close(compacted_linear(x, w), F.linear(x, w), rtol=0, atol=0)
    with active_backward_compaction(BackwardCompaction("lrmoe", 1)):
        torch.testing.assert_close(compacted_linear(x, w), F.linear(x, w), rtol=0, atol=0)


@pytest.mark.parametrize("fraction", [-.1, 1.1, float("nan")])
def test_invalid_fraction_rejected(fraction):
    with pytest.raises(ValueError):
        BackwardCompaction("lrmoe", fraction)


def test_config_guards_warmup_and_unsupported_combinations():
    from mirai.config.schema import ConfigError, TrainingConfig

    config = TrainingConfig.from_dict({"training": {
        "backward_compaction_mode": "token_hypothesis",
        "backward_compaction_fraction": .5,
        "backward_compaction_warmup_steps": 3,
    }})
    assert config.training.backward_compaction_warmup_steps == 3
    for warmup in (1.5, True, "2"):
        with pytest.raises(ConfigError, match="integer"):
            TrainingConfig.from_dict({"training": {"backward_compaction_warmup_steps": warmup}})
    with pytest.raises(ConfigError, match="contrastive"):
        TrainingConfig.from_dict({"training": {
            "backward_compaction_mode": "token_hypothesis", "contrastive_flow_weight": .1,
        }})
    with pytest.raises(ConfigError, match="checkpointing"):
        TrainingConfig.from_dict({
            "model": {"params": {"moe_expert_backend": "loop"}},
            "adapter": {"type": "lora", "expert_tensor_lora_backend": "activation"},
            "training": {"backward_compaction_mode": "lrmoe", "gradient_checkpointing": "standard"},
        })
