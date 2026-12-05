from __future__ import annotations

import copy
import itertools
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mirai.config.schema import ModelConfig, ModelParams, StrategyConfig, TrainingConfig, TrainingSection
from mirai.core.builtins import register_builtin_components
from mirai.core.models.adapters.lora import LoRALinear
from mirai.core.models.attention_backends import dispatch_attention
from mirai.core.models.lazy_sparse_backward_attention import (
    BlockSelection, LazySparseBackwardPolicy, select_backward_blocks, selected_block_vjp,
)
from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
from mirai.core.training.lifecycle.session_state import capture_torch_rng_state, restore_torch_rng_state
from mirai.core.training.lifecycle.resume_validation import _resume_contract_from_config
from mirai.core.training.trainer import Trainer
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoAttention


def _inputs():
    torch.manual_seed(101)
    return [torch.randn(1, 4, 1, 3, dtype=torch.float64, requires_grad=True) for _ in range(3)]


def test_full_budget_preserves_forward_gradients_and_rng():
    values = _inputs()
    reference = [t.detach().clone().requires_grad_() for t in values]
    mask = torch.tensor([[True, True, False, True]]).expand(4, -1)
    before = torch.get_rng_state().clone()
    output = dispatch_attention(*values, attn_mask=mask, training=True,
        lazy_sparse_backward=LazySparseBackwardPolicy(energy_fraction=1))
    assert torch.equal(before, torch.get_rng_state())
    expected = dispatch_attention(*reference, attn_mask=mask)
    grad = torch.randn_like(output)
    actual_grads = torch.autograd.grad(output, values, grad)
    expected_grads = torch.autograd.grad(expected, reference, grad)
    assert torch.equal(output, expected)
    for actual, expected_grad in zip(actual_grads, expected_grads):
        assert torch.equal(actual, expected_grad)


def test_exact_tail_expectation_and_monte_carlo_vjps():
    values = _inputs()
    upstream = torch.tensor([[[[1., -2., 1.]], [[.5, 1., 2.]],
                              [[-1., 1., 0.]], [[2., -1., 1.]]]], dtype=torch.float64)
    mask = torch.tensor([[1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    policy = LazySparseBackwardPolicy(energy_fraction=0, tail_probability=.5, block_size=2)
    dense = dispatch_attention(*values, attn_mask=mask)
    expected = torch.autograd.grad(dense, values, upstream)
    partials = []
    for block in range(2):
        weights = torch.zeros(1, 1, 2, dtype=torch.float64)
        weights[0, 0, block] = 1
        partials.append(selected_block_vjp(*values, upstream, policy=policy, backend="auto",
            self_attention=False, attn_mask=mask,
            selection=BlockSelection(torch.zeros_like(weights, dtype=torch.bool), weights)))
    estimates = []
    for choices in itertools.product((0., 2.), repeat=2):
        weights = torch.tensor(choices, dtype=torch.float64).reshape(1, 1, 2)
        estimates.append(selected_block_vjp(*values, upstream, policy=policy, backend="auto",
            self_attention=False, attn_mask=mask,
            selection=BlockSelection(torch.zeros_like(weights, dtype=torch.bool), weights)))
    for index, dense_grad in enumerate(expected):
        mean = torch.stack([result[index] for result in estimates]).mean(0)
        torch.testing.assert_close(mean, dense_grad, atol=1e-12, rtol=1e-12)
    heavy_policy = LazySparseBackwardPolicy(energy_fraction=.5, tail_probability=.5, block_size=2)
    heavy_estimates = []
    for draw in (0., .75):
        selected = select_backward_blocks(upstream, heavy_policy,
            draws=torch.tensor([[[0., draw]]]))
        assert selected.heavy.tolist() == [[[True, False]]]
        heavy_estimates.append(selected_block_vjp(*values, upstream, policy=heavy_policy,
            backend="auto", self_attention=False, attn_mask=mask, selection=selected))
    for index, dense_grad in enumerate(expected):
        mean = torch.stack([result[index] for result in heavy_estimates]).mean(0)
        torch.testing.assert_close(mean, dense_grad, atol=1e-12, rtol=1e-12)
    sample_weights = torch.stack([
        select_backward_blocks(upstream, LazySparseBackwardPolicy(
            energy_fraction=0, tail_probability=.5, block_size=2, seed=seed)).weights[0, 0]
        for seed in range(4096)
    ]).mean(0)
    for index, dense_grad in enumerate(expected):
        estimate = sum(sample_weights[b] * partials[b][index] for b in range(2))
        tolerance = .08 * sum(partials[b][index].abs() for b in range(2)) + 1e-12
        assert torch.all((estimate - dense_grad).abs() <= tolerance)


def test_deterministic_heavy_set_and_positive_tail_probability():
    upstream = torch.tensor([[[[3.]], [[2.]], [[1.]], [[1.]]]])
    policy = LazySparseBackwardPolicy(energy_fraction=.6, tail_probability=.5, block_size=1, seed=5)
    selected = select_backward_blocks(upstream, policy)
    assert selected.heavy.tolist() == [[[True, False, False, False]]]
    assert torch.equal(selected.weights, select_backward_blocks(upstream, policy).weights)
    with pytest.raises(ValueError, match="tail probability"):
        select_backward_blocks(upstream, LazySparseBackwardPolicy(tail_probability=0))
    ties = select_backward_blocks(torch.ones_like(upstream),
        LazySparseBackwardPolicy(energy_fraction=.25, tail_probability=1, block_size=1))
    assert ties.heavy.tolist() == [[[True, False, False, False]]]
    tiny = select_backward_blocks(upstream,
        LazySparseBackwardPolicy(energy_fraction=0, tail_probability=1e-300, block_size=1),
        draws=torch.zeros(1, 1, 4))
    assert torch.equal(tiny.weights, torch.full((1, 1, 4), 65536., dtype=torch.float64))


def test_selected_replay_preserves_masks_and_skips_query_blocks(monkeypatch):
    import mirai.core.models.attention_backends as attention

    values = _inputs()
    policy = LazySparseBackwardPolicy(energy_fraction=0, tail_probability=.5, block_size=2, seed=4)
    mask = torch.tensor([[1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    reference = dispatch_attention(*values, attn_mask=mask)
    output = dispatch_attention(*values, attn_mask=mask, training=True, lazy_sparse_backward=policy)
    assert torch.equal(output, reference)
    calls = []
    original = attention.dispatch_attention

    def observe(q, k, v, **kwargs):
        calls.append((q.shape[1], kwargs.get("attn_mask").clone()))
        return original(q, k, v, **kwargs)

    monkeypatch.setattr(attention, "dispatch_attention", observe)
    # Force exactly the second original block to be replayed.
    monkeypatch.setattr("mirai.core.models.lazy_sparse_backward_attention.select_backward_blocks",
        lambda *_args, **_kwargs: BlockSelection(torch.zeros(1, 1, 2, dtype=torch.bool),
                                                torch.tensor([[[0., 2.]]])))
    output.sum().backward()
    assert len(calls) == 1 and calls[0][0] == 2
    assert torch.equal(calls[0][1], mask[None, None, 2:4])


def test_fully_masked_selected_rows_have_zero_finite_vjp(monkeypatch):
    values = _inputs()
    reference = [t.detach().clone().requires_grad_() for t in values]
    policy = LazySparseBackwardPolicy(energy_fraction=.5, tail_probability=.5, block_size=2)
    weights = torch.tensor([[[2., 0.]]], dtype=torch.float64)
    monkeypatch.setattr("mirai.core.models.lazy_sparse_backward_attention.select_backward_blocks",
                        lambda *_args, **_kwargs: BlockSelection(weights.bool(), weights))
    mask = torch.tensor([[1, 0, 1, 1], [0, 0, 0, 0],
                         [1, 1, 1, 1], [1, 1, 1, 1]])
    actual = dispatch_attention(*values, attn_mask=mask, training=True, lazy_sparse_backward=policy)
    expected = dispatch_attention(*reference, attn_mask=mask)
    upstream = torch.randn_like(actual)
    weighted = upstream.clone()
    weighted[:, :2] *= 2
    weighted[:, 2:] = 0
    gradients = torch.autograd.grad(actual, values, upstream)
    reference_gradients = torch.autograd.grad(expected, reference, weighted)
    assert torch.equal(actual, expected)
    for grad, expected_grad in zip(gradients, reference_gradients):
        assert torch.isfinite(grad).all()
        torch.testing.assert_close(grad, expected_grad, rtol=1e-12, atol=1e-12)
    assert torch.count_nonzero(gradients[0][:, 1]) == 0
    assert torch.count_nonzero(gradients[0][:, 2:]) == 0


def test_gqa_shared_kv_gradients_are_accumulated():
    torch.manual_seed(21)
    values = [torch.randn(1, 4, h, 4, requires_grad=True) for h in (4, 2, 2)]
    reference = [t.detach().clone().requires_grad_() for t in values]
    policy = LazySparseBackwardPolicy(energy_fraction=.5, tail_probability=1, block_size=2)
    actual = dispatch_attention(*values, backend="flex", training=True, lazy_sparse_backward=policy)
    expected = dispatch_attention(*reference, backend="flex")
    upstream = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, values, upstream)
    expected_grads = torch.autograd.grad(expected, reference, upstream)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-5, atol=2e-5)
    with pytest.raises(ValueError, match="GQA"):
        dispatch_attention(*values, backend="auto", training=True, lazy_sparse_backward=policy)


def _lingbot_attention(policy):
    module = LingBotVideoAttention(8, 2, 1e-6, True, True)
    module.to_q = LoRALinear(module.to_q, rank=2, alpha=2)
    with torch.no_grad():
        module.to_q.lora_b.normal_()
    LingBotVideoPipeline.configure_lazy_sparse_backward(
        SimpleNamespace(transformer=nn.Sequential(module)), policy)
    return module


def test_provider_reference_input_and_lora_gradients_and_rng_restore():
    torch.manual_seed(77)
    policy = LazySparseBackwardPolicy(energy_fraction=.5, tail_probability=1, block_size=2)
    actual = _lingbot_attention(policy)
    expected = copy.deepcopy(actual)
    del expected._mirai_lazy_sparse_backward_policy
    left = torch.randn(1, 4, 8, requires_grad=True)
    right = left.detach().clone().requires_grad_()
    rotary = torch.ones(1, 4, 2, dtype=torch.complex64)
    snapshot = capture_torch_rng_state()
    actual_out = actual(left, rotary)
    after = torch.get_rng_state().clone()
    expected_out = expected(right, rotary)
    torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)
    actual_out.square().sum().backward()
    expected_out.square().sum().backward()
    torch.testing.assert_close(left.grad, right.grad, rtol=3e-5, atol=3e-5)
    for name in ("lora_a", "lora_b"):
        torch.testing.assert_close(getattr(actual.to_q, name).grad,
                                   getattr(expected.to_q, name).grad, rtol=3e-5, atol=3e-5)
    restore_torch_rng_state(snapshot)
    replay = actual(left.detach().clone().requires_grad_(), rotary)
    assert torch.equal(after, torch.get_rng_state())
    assert torch.equal(replay, actual_out)


def test_provider_sampled_gradients_repeat_after_rng_restore_and_full_budget_is_inert():
    torch.manual_seed(811)
    module = _lingbot_attention(LazySparseBackwardPolicy(
        energy_fraction=0, tail_probability=.5, block_size=1))
    source = torch.randn(1, 4, 8)
    rotary = torch.ones(1, 4, 2, dtype=torch.complex64)
    snapshot = capture_torch_rng_state()

    def run():
        module.zero_grad(set_to_none=True)
        inputs = source.detach().clone().requires_grad_()
        module(inputs, rotary).square().sum().backward()
        return (inputs.grad.clone(), module.to_q.lora_a.grad.clone(),
                module.to_q.lora_b.grad.clone(), torch.get_rng_state().clone())

    first = run()
    restore_torch_rng_state(snapshot)
    replay = run()
    assert all(torch.equal(left, right) for left, right in zip(first, replay))
    module._mirai_lazy_sparse_backward_policy = LazySparseBackwardPolicy(energy_fraction=1)
    before = torch.get_rng_state().clone()
    module(source.requires_grad_(), rotary).sum().backward()
    assert torch.equal(before, torch.get_rng_state())


def test_trainer_config_binds_lingbot_fixed_attention():
    register_builtin_components()
    cfg = TrainingConfig(
        model=ModelConfig(type="lingbot-video", path="./models/lingbot_video",
            params=ModelParams(variant="tiny-video", latent_channels=2, num_experts=4,
                experts_per_token=2, shared_experts=1, hidden_size=16, num_layers=1,
                attention_heads=2, patch_size=1)),
        strategy=StrategyConfig(type="text_to_video", params={}),
        training=TrainingSection(seed=12, batch_size=1, gradient_checkpointing="off",
            lazy_sparse_attention_backward=True, lazy_sparse_attention_energy_fraction=.5,
            lazy_sparse_attention_tail_probability=1, lazy_sparse_attention_block_size=2),
    )
    trainer = Trainer(cfg)
    modules = [module for module in trainer.pipeline.transformer.modules()
               if isinstance(module, LingBotVideoAttention)]
    assert modules and all(isinstance(module._mirai_lazy_sparse_backward_policy,
                                      LazySparseBackwardPolicy) for module in modules)
    loss, _ = trainer.compute_loss({"latents": torch.randn(1, 2, 1, 2, 2),
                                    "text_embeds": torch.randn(1, 3, 16)})
    loss.backward()
    assert all(
        any(param.requires_grad for param in module.to_q.parameters())
        and all(param.grad is not None for param in module.to_q.parameters() if param.requires_grad)
        for module in modules
    )


def test_guards_and_config_contract():
    cfg = TrainingConfig()
    assert cfg.training.lazy_sparse_attention_backward is False
    cfg.training.lazy_sparse_attention_backward = True
    with pytest.raises(ValueError, match="checkpointing"):
        LazySparseBackwardPolicy.from_training_config(cfg)
    cfg.training.gradient_checkpointing = "off"
    assert LazySparseBackwardPolicy.from_training_config(cfg).block_size == 128
    values = _inputs()
    policy = LazySparseBackwardPolicy()
    with pytest.raises(ValueError, match="training mode"):
        dispatch_attention(*values, lazy_sparse_backward=policy)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="autocast"):
        dispatch_attention(*values, training=True, lazy_sparse_backward=policy)
    module = _lingbot_attention(policy)
    rotary = torch.ones(1, 4, 2, dtype=torch.complex64)
    with pytest.raises(ValueError, match="fixed, unsharded"):
        module(torch.randn(1, 4, 8), rotary, packed_indices={})


def test_resume_contract_binds_policy_and_accepts_prior_default_snapshot():
    current = TrainingConfig()
    old_snapshot = {"training": {"seed": current.training.seed}}
    assert _resume_contract_from_config(old_snapshot)["training"] == _resume_contract_from_config(current)["training"]
    current.training.lazy_sparse_attention_backward = True
    current.training.lazy_sparse_attention_tail_probability = .5
    assert (_resume_contract_from_config(old_snapshot)["training"]
            != _resume_contract_from_config(current)["training"])
