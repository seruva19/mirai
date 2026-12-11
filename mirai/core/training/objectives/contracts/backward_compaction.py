"""Behavioral contracts for experimental backward compaction."""

import copy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mirai.core.moe.runtime.routed_gemm import RoutedGroupLayout
from mirai.core.training.objectives.backward_compaction import (
    BackwardCompaction,
    NativeExpertBank,
    _mxfp4_bf16_dw_exact_bound,
    active_backward_compaction,
    bind_native_expert_compaction,
    compacted_linear,
    grouped_weight_gradient,
    select_velocity_tokens,
)


def test_mxfp4_multirow_dw_admits_exact_fp32_lattice():
    # 256 * 255**2 fits FP32's exact integer range. The second feature
    # shares the same coefficients at a different binary exponent.
    magnitude = torch.full((256, 1), 255 / 128, dtype=torch.bfloat16)
    x = torch.cat((magnitude, magnitude * 2**-10), dim=1)
    dy = magnitude.clone()
    dy[::2].neg_()
    assert _mxfp4_bf16_dw_exact_bound(x, dy)


def test_mxfp4_multirow_dw_rejects_order_sensitive_and_nonfinite_inputs():
    # Computing 2**24 + 1 in FP32 before cancellation would lose the 1.
    x = torch.tensor([[2**24], [1.0], [-2**24]], dtype=torch.bfloat16)
    dy = torch.ones_like(x)
    assert not _mxfp4_bf16_dw_exact_bound(x, dy)
    x[0, 0] = float("nan")
    assert not _mxfp4_bf16_dw_exact_bound(x, dy)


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
        with pytest.raises(RuntimeError, match="supported routed expert projection"):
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


def _native_block(*, enabled, dtype=torch.float32, device="cpu", selected_ids=(1,)):
    from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW
    from mirai.vendors.lingbot_video.transformer_lingbot_video import (
        LingBotVideoRuntimeOptions, LingBotVideoSparseMoeBlock, set_lingbot_video_runtime_options,
    )

    block = LingBotVideoSparseMoeBlock(
        hidden_size=4, intermediate_size=8, num_experts=3, top_k=2,
        moe_intermediate_size=6, score_func="softmax", norm_topk_prob=True,
        n_group=None, topk_group=None, routed_scaling_factor=1., n_shared_experts=0,
    ).to(device=device, dtype=dtype).train()
    set_lingbot_video_runtime_options(block, LingBotVideoRuntimeOptions(moe_expert_backend="loop"))
    with torch.no_grad():
        for index, key in enumerate(("w1", "w2", "w3")):
            weight = getattr(block.experts, key)
            weight.copy_(torch.linspace(.05 + index * .02, .8, weight.numel()).reshape_as(weight))
    weights = tuple(getattr(block.experts, key) for key in ("w1", "w2", "w3"))
    optimizer = SelectedExpertAdamW(weights, expert_ids=selected_ids, lr=.01, weight_decay=.1)
    if enabled:
        bank = NativeExpertBank(weights, selected_ids)
        executor = bind_native_expert_compaction(optimizer, {"experts": bank})["experts"]
        block.experts.set_linear_extension(executor)
    return block, optimizer


def _routed_pass(block, fraction, *, dtype=torch.float32, warmup=0, step=0):
    device = block.experts.w1.device
    values = torch.tensor([[1., 0., -.5, .2], [0., 1., .3, -.4],
                           [.4, -.1, 1., .5]], dtype=dtype, device=device).requires_grad_()
    scores = torch.tensor([[.4, .6], [.3, .7], [.8, .2]], dtype=dtype, device=device).requires_grad_()
    indices = torch.tensor([[1, 1], [1, 0], [2, 1]], device=device)
    context = (active_backward_compaction(BackwardCompaction("lrmoe", fraction, warmup, step))
               if block.experts.linear_extension() is not None else active_backward_compaction(
                   BackwardCompaction("off", 1.)))
    with context:
        output = block._run_selected_experts(values, scores, indices, drop_slots=False)
        loss = output.float().square().sum()
        loss.backward()
    grads = tuple(getattr(block.experts, key).grad.detach().clone() for key in ("w1", "w2", "w3"))
    return output.detach(), loss.detach(), values.grad, scores.grad, grads


@pytest.mark.parametrize("fraction,warmup,step", [(1., 0, 0), (0., 3, 2), (0., 0, 0), (.5, 0, 0)])
def test_native_selected_rows_preserve_forward_input_router_and_dense_other_rows(fraction, warmup, step):
    dense, _ = _native_block(enabled=False)
    compact, optimizer = _native_block(enabled=True)
    baseline = _routed_pass(dense, 1.)
    actual = _routed_pass(compact, fraction, warmup=warmup, step=step)
    for left, right in zip(baseline[:4], actual[:4]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for full, candidate in zip(baseline[4], actual[4]):
        torch.testing.assert_close(full[[0, 2]], candidate[[0, 2]], rtol=0, atol=0)
        if fraction == 1 or step < warmup:
            torch.testing.assert_close(full[1], candidate[1], rtol=0, atol=0)
        elif fraction == 0:
            assert torch.count_nonzero(candidate[1]) == 0
    before = [weight.detach().clone() for weight in compact.experts.parameters()]
    optimizer.step()
    for old, weight in zip(before, compact.experts.parameters()):
        torch.testing.assert_close(old[[0, 2]], weight[[0, 2]], rtol=0, atol=0)


@pytest.mark.parametrize("grouped", [False, True])
def test_native_duplicate_routes_break_equal_scores_by_assignment_order(grouped):
    block, _ = _native_block(enabled=True)
    if grouped:
        block.experts.linear_extension()._grouped_cuda = lambda _: True
    with torch.no_grad():
        for weight in block.experts.parameters():
            weight.fill_(1.)
    values = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]], requires_grad=True)
    indices = torch.tensor([[1, 1], [1, 1]])
    scores = torch.full((2, 2), .5, requires_grad=True)
    with active_backward_compaction(BackwardCompaction("lrmoe", .25)):
        block._run_selected_experts(values, scores, indices, drop_slots=False).sum().backward()
    for key in ("w1", "w3"):
        grad = getattr(block.experts, key).grad[1]
        assert torch.count_nonzero(grad[:, 0]) > 0
        assert torch.count_nonzero(grad[:, 1:]) == 0


def _multi_expert_pass(block, fraction):
    device, dtype = block.experts.w1.device, block.experts.w1.dtype
    values = torch.tensor([[1., 0., -.5, .2], [0., 1., .3, -.4],
                           [.4, -.1, 1., .5], [-.1, .6, .3, .8],
                           [.2, -.7, .4, .9]], device=device, dtype=dtype).requires_grad_()
    scores = torch.tensor([[.4, .6], [.3, .7], [.8, .2], [.6, .4], [.5, .5]],
                          device=device, dtype=dtype).requires_grad_()
    indices = torch.tensor([[0, 1], [0, 1], [0, 2], [1, 2], [0, 1]], device=device)
    with active_backward_compaction(BackwardCompaction("lrmoe", fraction)):
        output = block._run_selected_experts(values, scores, indices, drop_slots=False)
        loss = output.float().square().sum()
        loss.backward()
    grads = tuple(getattr(block.experts, key).grad.detach().clone() for key in ("w1", "w2", "w3"))
    return output.detach(), loss.detach(), values.grad, scores.grad, grads


@pytest.mark.parametrize("fraction", [0., .5, 1.])
@pytest.mark.parametrize("selected_ids", [(0, 1), (0, 1, 2)])
def test_native_grouped_projection_matches_loop_and_batches_equal_counts(monkeypatch, fraction, selected_ids):
    reference, _ = _native_block(enabled=True, selected_ids=selected_ids)
    grouped, _ = _native_block(enabled=True, selected_ids=selected_ids)
    expected = _multi_expert_pass(reference, fraction)
    grouped.experts.linear_extension()._grouped_cuda = lambda _: True
    batches = []
    original_bmm = torch.bmm

    def record_bmm(left, right):
        batches.append((tuple(left.shape), tuple(right.shape)))
        return original_bmm(left, right)

    monkeypatch.setattr(torch, "bmm", record_bmm)
    actual = _multi_expert_pass(grouped, fraction)
    for left, right in zip(expected[:4], actual[:4]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for left, right in zip(expected[4], actual[4]):
        torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)
    if fraction == .5:
        assert sum(left[0] == 2 for left, _ in batches) >= 3
        if len(selected_ids) == 3:
            assert any(left[0] == 1 for left, _ in batches)
    else:
        assert not batches


def test_native_grouped_projection_uses_forward_autocast_dtype():
    reference, _ = _native_block(enabled=True, selected_ids=(0, 1))
    grouped, _ = _native_block(enabled=True, selected_ids=(0, 1))
    grouped.experts.linear_extension()._grouped_cuda = lambda _: True
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        expected = _multi_expert_pass(reference, .5)
        actual = _multi_expert_pass(grouped, .5)
    for left, right in zip(expected[:4], actual[:4]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for left, right in zip(expected[4], actual[4]):
        torch.testing.assert_close(left, right, rtol=.02, atol=.02)


def test_native_grouped_projection_rejects_higher_order_backward():
    block, _ = _native_block(enabled=True, selected_ids=(0, 1))
    block.experts.linear_extension()._grouped_cuda = lambda _: True
    values = torch.ones(4, 4, requires_grad=True)
    with active_backward_compaction(BackwardCompaction("lrmoe", .5)):
        output = block.experts.linear_extension().run_for_loop(
            block.experts, values, torch.tensor([2, 2, 0]),
        )
        with pytest.raises(RuntimeError, match="first-order"):
            torch.autograd.grad(output.sum(), values, create_graph=True)


def test_grouped_weight_gradient_chunks_rows_and_matrix_tiles(monkeypatch):
    from mirai.core.training.objectives import backward_compaction as compaction

    monkeypatch.setattr(compaction, "_GROUPED_STAGING_BYTES", 1024)
    monkeypatch.setattr(compaction, "_GROUPED_MATRIX_TILE", 2)
    generator = torch.Generator().manual_seed(19)
    activation = torch.randn(80, 4, generator=generator)
    grad_output = torch.randn(80, 6, generator=generator)
    layout = RoutedGroupLayout(torch.tensor([40, 80]), torch.arange(80), 80, 1, 2)
    expected = grouped_weight_gradient(activation, grad_output, layout, .5)
    batch_rows = []
    original_bmm = torch.bmm

    def record_bmm(left, right):
        batch_rows.append((left.shape[0], right.shape[1]))
        return original_bmm(left, right)

    monkeypatch.setattr(torch, "bmm", record_bmm)
    actual = compaction._grouped_native_weight_gradient(
        tuple(activation.split(40)), tuple(grad_output.split(40)), (0, 1), .5,
        (2, 6, 4), activation.dtype, activation.device,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert any(batch == 2 and rows < 20 for batch, rows in batch_rows)


def test_grouped_weight_gradient_rejects_unbounded_scoring(monkeypatch):
    from mirai.core.training.objectives import backward_compaction as compaction

    monkeypatch.setattr(compaction, "_GROUPED_STAGING_BYTES", 64)
    with pytest.raises(ValueError, match="staging buffer limit"):
        compaction._grouped_native_weight_gradient(
            (torch.ones(2, 16),), (torch.ones(2, 16),), (0,), .5,
            (1, 16, 16), torch.float32, torch.device("cpu"),
        )


def test_native_selected_projection_gradients_match_independent_outer_products():
    block, _ = _native_block(enabled=True)
    executor = block.experts.linear_extension()
    values = torch.tensor([[1., 0., .3, -.2], [0., .7, .5, .2],
                           [.4, .1, -.3, 1.], [.2, -.8, .6, .1]])
    source = values.clone().requires_grad_()
    reference = values.clone().requires_grad_()
    w1, w2, w3 = [weight.detach().clone().requires_grad_() for weight in executor.bank.weights]
    gate = reference @ w1[1].t()
    up = reference @ w3[1].t()
    hidden = F.silu(gate) * up
    output = hidden @ w2[1].t()
    upstream = torch.tensor([[1., .2, -.1, .5], [.1, -.4, .8, .3],
                             [.9, .3, .1, -.2], [-.3, .5, .4, .7]])
    loss = (output * upstream).sum()
    gate_grad, up_grad, output_grad = torch.autograd.grad(loss, (gate, up, output))

    def selected_outer(x, dy):
        score = x.detach().float().norm(dim=1) * dy.detach().float().norm(dim=1)
        chosen = torch.argsort(score, descending=True, stable=True)[:2]
        return dy[chosen].t() @ x[chosen]

    expected = (selected_outer(reference, gate_grad), selected_outer(hidden, output_grad),
                selected_outer(reference, up_grad))
    with active_backward_compaction(BackwardCompaction("lrmoe", .26)):
        actual = executor.run_for_loop(block.experts, source, torch.tensor([0, 4, 0]))
        (actual * upstream).sum().backward()
    for weight, gradient in zip(executor.bank.weights, expected):
        torch.testing.assert_close(weight.grad[1], gradient, rtol=1e-6, atol=1e-7)


def test_native_rejects_missing_scope_limits_hooks_aliases_and_hidden_mesh():
    from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW
    from mirai.core.training.optim.selected_expert_skew_mesh import SelectedExpertMESH

    block, optimizer = _native_block(enabled=True)
    executor = block.experts.linear_extension()
    values = torch.ones(2, 4)
    counts = torch.tensor([0, 2, 0])
    with pytest.raises(RuntimeError, match="training-step context"):
        executor.run_for_loop(block.experts, values, counts)
    executor.max_rows_per_expert = 1
    with active_backward_compaction(BackwardCompaction("lrmoe", .5)):
        with pytest.raises(ValueError, match="row limit"):
            executor.run_for_loop(block.experts, values, counts)
    executor.max_rows_per_expert = 131_072
    hook = block.experts.w1.register_hook(lambda grad: grad)
    with pytest.raises(ValueError, match="gradient hooks"):
        bind_native_expert_compaction(optimizer, {"experts": executor.bank})
    hook.remove()
    alias = torch.nn.Parameter(block.experts.w1.detach())
    aliased = SelectedExpertAdamW([*executor.bank.weights, alias], expert_ids=(1,))
    with pytest.raises(ValueError, match="aliases"):
        bind_native_expert_compaction(aliased, {"experts": executor.bank})
    hidden = SelectedExpertMESH(executor.bank.weights, expert_ids=(1,))
    with pytest.raises(ValueError, match="gradient buffers"):
        bind_native_expert_compaction(hidden, {"experts": executor.bank})


def test_native_selected_accumulation_and_optimizer_checkpoint_resume():
    block, optimizer = _native_block(enabled=True)
    for _ in range(2):
        _routed_pass(block, .5)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    saved_model = copy.deepcopy(block.state_dict())
    saved_optimizer = copy.deepcopy(optimizer.state_dict())
    resumed, resumed_optimizer = _native_block(enabled=True)
    resumed.load_state_dict(saved_model)
    resumed_optimizer.load_state_dict(saved_optimizer)
    _routed_pass(block, .5, warmup=2, step=2)
    _routed_pass(resumed, .5, warmup=2, step=2)
    optimizer.step()
    resumed_optimizer.step()
    for left, right in zip(block.parameters(), resumed.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_native_autocast_preserves_forward_and_input_gradients():
    dense, _ = _native_block(enabled=False)
    compact, _ = _native_block(enabled=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        baseline = _routed_pass(dense, 1.)
        actual = _routed_pass(compact, 0.)
    for left, right in zip(baseline[:4], actual[:4]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert all(grad.dtype == torch.float32 for grad in actual[4])


def test_native_selected_config_rejects_hidden_mesh_and_unstable_dispatch():
    from mirai.config.schema import ConfigError, TrainingConfig
    from mirai.core.training.optim.contracts.selected_expert_mixed_roles import _config
    from mirai.core.training.runtime.contract import validate_training_runtime_config

    payload = {"model": {"params": {"moe_expert_backend": "loop"}},
               "adapter": {"type": "selected_expert"},
               "optimizer": {"type": "selected_expert_mesh"},
               "training": {"backward_compaction_mode": "lrmoe", "gradient_checkpointing": "off"}}
    with pytest.raises(ConfigError, match="hidden MESH"):
        TrainingConfig.from_dict(payload)
    config = _config("selected_expert_skew_adam")
    config.training.backward_compaction_mode = "lrmoe"
    config.model.params.moe_reorder_backend = "triton_pack"
    with pytest.raises(ValueError, match="stable sort"):
        validate_training_runtime_config(config)


def test_native_mixed_role_training_and_selected_checkpoint_resume():
    from mirai.core.builtins import register_builtin_components
    from mirai.core.training.optim.contracts.selected_expert_mixed_roles import _config, _create

    register_builtin_components()
    dense_config = _config("selected_expert_skew_adam")
    compact_config = copy.deepcopy(dense_config)
    compact_config.training.backward_compaction_mode = "lrmoe"
    compact_config.training.backward_compaction_fraction = 0.
    dense, dense_optimizer = _create(dense_config)
    compact, compact_optimizer = _create(compact_config)

    def run(trainer, enabled):
        torch.manual_seed(19)
        latent = torch.randn(1, 2, 1, 1, 1).requires_grad_()
        batch = {"latents": latent, "text_embeds": torch.ones(1, 16)}
        torch.manual_seed(23)
        policy = BackwardCompaction("lrmoe" if enabled else "off", 0.)
        with active_backward_compaction(policy):
            loss, _ = trainer.compute_loss(batch)
            loss.backward()
        return loss.detach(), latent.grad, policy.projections

    baseline = run(dense, False)
    actual = run(compact, True)
    assert actual[2] > 0
    torch.testing.assert_close(baseline[0], actual[0], rtol=0, atol=0)
    torch.testing.assert_close(baseline[1], actual[1], rtol=1e-6, atol=1e-7)
    plan = compact.pipeline.get_selected_expert_parameter_plan()
    dense_named = dict(dense.get_named_trainable_parameters())
    compact_named = dict(compact.get_named_trainable_parameters())
    for name in compact_named:
        left, right = dense_named[name].grad, compact_named[name].grad
        assert (left is None) == (right is None)
        if left is None:
            continue
        if name in plan:
            assert torch.count_nonzero(right[list(plan[name])]) == 0
        else:
            torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)
    dense_optimizer.step()
    compact_optimizer.step()
    compact_optimizer.zero_grad(set_to_none=True)
    saved = copy.deepcopy(compact.state_dict())
    optimizer_state = copy.deepcopy(compact_optimizer.state_dict())
    restored, restored_optimizer = _create(compact_config)
    restored.load_state_dict(saved)
    restored_optimizer.load_state_dict(optimizer_state)
    run(compact, True)
    run(restored, True)
    compact_optimizer.step()
    restored_optimizer.step()
    for left, right in zip(compact.get_trainable_parameters(), restored.get_trainable_parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def _tiled_fp4_pass(block, fraction, registry=None, pre_backward=None):
    from mirai.core.training.objectives.fp4_training_recipe import (
        active_fp32_gradient_producer_registry,
    )

    device, dtype = block.experts.w1.device, block.experts.w1.dtype
    values = torch.tensor([[1., 0., -.5, .2], [0., 1., .3, -.4],
                           [.4, -.1, 1., .5], [-.1, .6, .3, .8],
                           [.2, -.7, .4, .9]], device=device, dtype=dtype).requires_grad_()
    scores = torch.tensor([[.4, .6], [.3, .7], [.8, .2], [.6, .4], [.5, .5]],
                          device=device, dtype=dtype).requires_grad_()
    indices = torch.tensor([[0, 1], [0, 1], [0, 2], [1, 2], [0, 1]], device=device)
    forward_context = (active_fp32_gradient_producer_registry(registry)
                       if registry is not None else nullcontext())
    with active_backward_compaction(BackwardCompaction("lrmoe", fraction)):
        with forward_context:
            output = block._run_selected_experts(values, scores, indices, drop_slots=False)
        if pre_backward is not None:
            pre_backward()
        loss = output.float().square().sum()
        loss.backward()
    grads = tuple(getattr(block.experts, key).grad for key in ("w1", "w2", "w3"))
    return output.detach(), loss.detach(), values.grad, scores.grad, grads


def _fp4_registry(weights, format, seed):
    from mirai.core.training.objectives.fp4_training_recipe import (
        FP32GradientAccumulator, FP32GradientProducerRegistry, FP32GradientProducerTarget,
        RandomStreams,
    )

    streams = RandomStreams(seed)
    accumulators = [FP32GradientAccumulator(format, streams, key) for key in ("w1", "w2", "w3")]
    targets = [FP32GradientProducerTarget(weight, accumulator)
               for weight, accumulator in zip(weights, accumulators)]
    return FP32GradientProducerRegistry(targets), accumulators, streams


def exercise_native_grouped_tiled_fp4_matches_dense_harvest(
    format, *, device, dtype=torch.float32, monkeypatch,
):
    from mirai.core.training.objectives import backward_compaction as compaction

    producer_iterations = {}
    producer_refs = {}
    original_iter_tiles = compaction._GroupedNativeGradientTileProducer.iter_tiles

    def count_producer_passes(producer):
        key = id(producer)
        producer_refs[key] = producer
        producer_iterations[key] = producer_iterations.get(key, 0) + 1
        yield from original_iter_tiles(producer)

    monkeypatch.setattr(
        compaction._GroupedNativeGradientTileProducer, "iter_tiles", count_producer_passes,
    )
    tiled, _ = _native_block(enabled=True, dtype=dtype, device=device, selected_ids=(0, 1, 2))
    reference, _ = _native_block(enabled=True, dtype=dtype, device=device, selected_ids=(0, 1, 2))
    for block in (tiled, reference):
        block.experts.linear_extension()._grouped_cuda = lambda _: True
    weights = tuple(getattr(tiled.experts, key) for key in ("w1", "w2", "w3"))
    registry, accumulators, _ = _fp4_registry(weights, format, 37)
    actual = _tiled_fp4_pass(tiled, .5, registry)
    assert all(grad is None for grad in actual[4])
    assert all(accumulator.count == 1 and not accumulator.overflow for accumulator in accumulators)
    expected_passes = 1 if format == "mxfp4" else 2
    assert len(producer_refs) == 3
    assert len(producer_iterations) == 3
    assert set(producer_iterations.values()) == {expected_passes}

    expected = _tiled_fp4_pass(reference, .5)
    assert all(grad is not None for grad in expected[4])
    reference_streams_accumulators = []
    from mirai.core.training.objectives.fp4_training_recipe import FP32GradientAccumulator, RandomStreams
    streams = RandomStreams(37)
    for key, grad in zip(("w1", "w2", "w3"), expected[4]):
        accumulator = FP32GradientAccumulator(format, streams, key)
        accumulator.add(grad)
        reference_streams_accumulators.append(accumulator)
    for index in range(4):
        torch.testing.assert_close(actual[index], expected[index], rtol=0, atol=0)
    for tiled_accumulator, dense_accumulator in zip(accumulators, reference_streams_accumulators):
        assert torch.equal(tiled_accumulator.buffer.view(torch.int32),
                           dense_accumulator.buffer.view(torch.int32))


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_native_grouped_tiled_fp4_matches_dense_harvest_cpu(format, monkeypatch):
    exercise_native_grouped_tiled_fp4_matches_dense_harvest(
        format, device="cpu", monkeypatch=monkeypatch,
    )


def exercise_native_grouped_mixed_fp4(monkeypatch, format, *, device, dtype, autocast):
    from mirai.core.training.objectives import backward_compaction as compaction
    from mirai.core.training.objectives.fp4_training_recipe import FP32GradientAccumulator, RandomStreams

    actual, _ = _native_block(enabled=True, dtype=dtype, device=device, selected_ids=(0, 1))
    reference, _ = _native_block(enabled=True, dtype=dtype, device=device, selected_ids=(0, 1))
    for block in (actual, reference):
        block.experts.linear_extension()._grouped_cuda = lambda _: True
    weights = tuple(getattr(actual.experts, key) for key in ("w1", "w2", "w3"))
    registry, accumulators, streams = _fp4_registry(weights, format, 61)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=autocast):
        expected = _tiled_fp4_pass(reference, .5)

    captured = {}
    with monkeypatch.context() as patch:
        def unexpected_dense(*_args, **_kwargs):
            raise AssertionError("mixed direct production materialized a bank gradient")

        patch.setattr(compaction, "_grouped_native_weight_gradient", unexpected_dense)
        zeros = torch.zeros
        bank_shapes = {tuple(weight.shape) for weight in weights}

        def guarded_zeros(*args, **kwargs):
            size = args[0] if len(args) == 1 else args
            if isinstance(size, (tuple, list, torch.Size)) and tuple(size) in bank_shapes:
                raise AssertionError("mixed direct production allocated a dense bank gradient")
            return zeros(*args, **kwargs)

        patch.setattr(torch, "zeros", guarded_zeros)
        for key, accumulator in zip(("w1", "w2", "w3"), accumulators):
            add_tiles_method = (
                "_add_trusted_mxfp4_tiles" if format == "mxfp4" else "add_tiles"
            )
            add_tiles = getattr(accumulator, add_tiles_method)

            def capture(producer, key=key, add_tiles=add_tiles):
                captured[key] = torch.cat([tile.values.clone() for tile in producer.iter_tiles()]).reshape(
                    producer.shape
                )
                add_tiles(producer)

            patch.setattr(accumulator, add_tiles_method, capture)

        def before_backward():
            assert all(registry.ticket_for(weight) is not None for weight in weights)
            assert all(accumulator.count == 0 for accumulator in accumulators)

        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=autocast):
            result = _tiled_fp4_pass(actual, .5, registry, before_backward)

    assert all(grad is None for grad in result[4])
    assert all(accumulator.count == 1 and not accumulator.overflow for accumulator in accumulators)
    for left, right in zip(result[:2], expected[:2]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    tolerance = .02 if dtype == torch.bfloat16 or autocast else 1e-5
    for left, right in zip(result[2:4], expected[2:4]):
        torch.testing.assert_close(left, right, rtol=tolerance, atol=tolerance)
    expected_streams = RandomStreams(61)
    for key, accumulator, dense in zip(("w1", "w2", "w3"), accumulators, expected[4]):
        value = captured[key]
        assert torch.equal(value[2], dense[2])
        torch.testing.assert_close(value[:2], dense[:2], rtol=tolerance, atol=tolerance)
        replay = FP32GradientAccumulator(format, expected_streams, key)
        replay.add(value)
        assert torch.equal(accumulator.buffer.view(torch.int32), replay.buffer.view(torch.int32))
    assert streams.state_dict() == expected_streams.state_dict()


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("dtype,autocast", [
    (torch.float32, False), (torch.bfloat16, False), (torch.float32, True),
])
def test_native_grouped_mixed_fp4_cpu(monkeypatch, format, dtype, autocast):
    exercise_native_grouped_mixed_fp4(
        monkeypatch, format, device="cpu", dtype=dtype, autocast=autocast,
    )


def test_native_mixed_fp4_only_detaches_registered_projection():
    actual, _ = _native_block(enabled=True, selected_ids=(0, 1))
    reference, _ = _native_block(enabled=True, selected_ids=(0, 1))
    for block in (actual, reference):
        block.experts.linear_extension()._grouped_cuda = lambda _: True
    registry, accumulators, _ = _fp4_registry((actual.experts.w1,), "mxfp4", 67)
    expected = _tiled_fp4_pass(reference, .5)
    result = _tiled_fp4_pass(actual, .5, registry)
    assert result[4][0] is None and accumulators[0].count == 1
    for left, right in zip(result[:4], expected[:4]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for left, right in zip(result[4][1:], expected[4][1:]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_native_mixed_fp4_layout_and_staging_limit(monkeypatch):
    from mirai.core.training.objectives import backward_compaction as compaction

    weight = torch.nn.Parameter(torch.empty(2, 4, 4))
    active = [(0, torch.empty(4, 4))]
    bound = 4 * 4 * 8 + 2 * 4 * 4 * 8 + 2 * compaction._GROUPED_PRODUCER_TILE_ELEMENTS * 8
    monkeypatch.setattr(compaction, "_GROUPED_STAGING_BYTES", bound)
    assert compaction._mixed_native_projection_supported(weight, active)
    monkeypatch.setattr(compaction, "_GROUPED_STAGING_BYTES", bound - 1)
    assert not compaction._mixed_native_projection_supported(weight, active)
    monkeypatch.setattr(compaction, "_GROUPED_STAGING_BYTES", bound * 2)
    assert not compaction._mixed_native_projection_supported(weight, [(0, active[0][1].t())])
    assert not compaction._mixed_native_projection_supported(torch.nn.Parameter(torch.empty(2, 1, 4)), active)
    assert not compaction._mixed_native_projection_supported(torch.nn.Parameter(torch.empty(2, 4, 1)), active)


def test_native_mixed_fp4_tiles_one_full_gemm_per_unselected_expert(monkeypatch):
    import weakref
    from torch.utils._python_dispatch import TorchDispatchMode
    from mirai.core.training.objectives import backward_compaction as compaction

    monkeypatch.setattr(compaction, "_GROUPED_PRODUCER_TILE_ELEMENTS", 7)
    generator = torch.Generator().manual_seed(73)
    xs = tuple(torch.randn(3, 13, generator=generator).bfloat16() for _ in range(3))
    dys = tuple(torch.randn(3, 5, generator=generator).bfloat16() for _ in range(3))
    shape = (4, 5, 13)
    expected = [dy.t().mm(x).float() for x, dy in zip(xs[1:], dys[1:])]
    producer = compaction._GroupedNativeGradientTileProducer(
        xs, dys, (0, 1, 2), .5, shape, torch.float32, torch.device("cpu"), (0,),
    )
    selected_producer = compaction._GroupedNativeGradientTileProducer(
        xs[:1], dys[:1], (0,), .5, shape, torch.float32, torch.device("cpu"),
    )
    selected = torch.cat([tile.values for tile in selected_producer.iter_tiles()]).reshape(shape)[0]
    original = compaction._full_native_weight_gradient
    full_refs, mm_shapes = [], []

    def record_full(x, dy, dtype):
        if full_refs:
            assert full_refs[-1]() is None
        result = original(x, dy, dtype)
        full_refs.append(weakref.ref(result))
        return result

    class RecordMM(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.mm.default:
                mm_shapes.append((tuple(args[0].shape), tuple(args[1].shape)))
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(compaction, "_full_native_weight_gradient", record_full)
    with RecordMM():
        tiles = list(producer.iter_tiles())
    assert len(full_refs) == 2 and full_refs[-1]() is None
    assert mm_shapes.count(((5, 3), (3, 13))) == 2
    assert all(tile.values.numel() <= 7 for tile in tiles)
    result = torch.cat([tile.values for tile in tiles]).reshape(shape)
    assert torch.equal(result[0], selected)
    assert torch.equal(result[1], expected[0]) and torch.equal(result[2], expected[1])
    assert torch.count_nonzero(result[3]) == 0


@pytest.mark.parametrize("dtype,autocast", [
    (torch.float32, False), (torch.bfloat16, False), (torch.float32, True),
])
def test_native_mixed_fp4_multiple_uses_keep_dense_gradients(dtype, autocast):
    from mirai.core.training.objectives.fp4_training_recipe import active_fp32_gradient_producer_registry

    actual, _ = _native_block(enabled=True, dtype=dtype, selected_ids=(0, 1))
    reference, _ = _native_block(enabled=True, dtype=dtype, selected_ids=(0, 1))
    for block in (actual, reference):
        block.experts.linear_extension()._grouped_cuda = lambda _: True
    weights = tuple(getattr(actual.experts, key) for key in ("w1", "w2", "w3"))
    registry, accumulators, _ = _fp4_registry(weights, "mxfp4", 71)

    def run(block, producer_registry):
        context = (active_fp32_gradient_producer_registry(producer_registry)
                   if producer_registry is not None else nullcontext())
        outputs, inputs = [], []
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=autocast):
            with active_backward_compaction(BackwardCompaction("lrmoe", .5)):
                with context:
                    for scale in (.7, 1., 1.3):
                        values = torch.tensor([[1., -.2, .5, .3], [-.3, .7, .4, 1.]],
                                              dtype=dtype).mul(scale).requires_grad_()
                        scores = torch.tensor([[.4, .6], [.3, .7]], dtype=dtype).requires_grad_()
                        indices = torch.tensor([[0, 2], [1, 2]])
                        inputs.append((values, scores))
                        outputs.append(block._run_selected_experts(values, scores, indices, drop_slots=False))
                if producer_registry is not None:
                    assert all(producer_registry.ticket_for(weight) is None for weight in weights)
                    assert all(accumulator.count == 0 for accumulator in accumulators)
                for output in outputs:
                    output.float().square().sum().backward()
        return outputs, inputs

    result, result_inputs = run(actual, registry)
    expected, expected_inputs = run(reference, None)
    tolerance = .02 if dtype == torch.bfloat16 or autocast else 1e-5
    for left, right in zip(result, expected):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for pair, reference_pair in zip(result_inputs, expected_inputs):
        for value, reference_value in zip(pair, reference_pair):
            torch.testing.assert_close(value.grad, reference_value.grad, rtol=tolerance, atol=tolerance)
    assert all(accumulator.count == 0 for accumulator in accumulators)
    for weight, key in zip(weights, ("w1", "w2", "w3")):
        assert weight.grad is not None
        torch.testing.assert_close(weight.grad, getattr(reference.experts, key).grad,
                                   rtol=tolerance, atol=tolerance)


def exercise_native_grouped_fp4_fallbacks(monkeypatch, *, device, dtype=torch.float32):
    from mirai.core.training.objectives import backward_compaction as compaction

    unrouted, _ = _native_block(enabled=True, dtype=dtype, device=device, selected_ids=(0, 1))
    unrouted_reference, _ = _native_block(enabled=True, dtype=dtype, device=device, selected_ids=(0, 1))
    for block in (unrouted, unrouted_reference):
        block.experts.linear_extension()._grouped_cuda = lambda _: True
    weights = tuple(getattr(unrouted.experts, key) for key in ("w1", "w2", "w3"))
    registry, accumulators, _ = _fp4_registry(weights, "mxfp4", 41)
    with monkeypatch.context() as patch:
        patch.setattr(compaction, "_GROUPED_STAGING_BYTES", 16 * 1024)
        actual = _tiled_fp4_pass(unrouted, .5, registry)
        expected = _tiled_fp4_pass(unrouted_reference, .5)
    # The mixed producer's explicit staging bound rejects this geometry.
    assert all(grad is not None for grad in actual[4])
    assert all(accumulator.count == 0 for accumulator in accumulators)
    for left, right in zip(actual[4], expected[4]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    reused, _ = _native_block(enabled=True, dtype=dtype, device=device, selected_ids=(0, 1, 2))
    reused.experts.linear_extension()._grouped_cuda = lambda _: True
    weights = tuple(getattr(reused.experts, key) for key in ("w1", "w2", "w3"))
    registry, accumulators, _ = _fp4_registry(weights, "mxfp4", 43)
    device_values = reused.experts.w1.device
    from mirai.core.training.objectives.fp4_training_recipe import (
        active_fp32_gradient_producer_registry,
    )
    values = torch.tensor([[1., 0., -.5, .2], [0., 1., .3, -.4]],
                          device=device_values, dtype=dtype).requires_grad_()
    scores = torch.tensor([[.4, .6], [.3, .7]], device=device_values, dtype=dtype).requires_grad_()
    indices = torch.tensor([[0, 1], [1, 2]], device=device_values)
    with active_backward_compaction(BackwardCompaction("lrmoe", .5)):
        with active_fp32_gradient_producer_registry(registry):
            first = reused._run_selected_experts(values, scores, indices, drop_slots=False)
            second = reused._run_selected_experts(values, scores, indices, drop_slots=False)
        (first.float().square().sum() + second.float().square().sum()).backward()
    assert all(getattr(reused.experts, key).grad is not None for key in ("w1", "w2", "w3"))
    assert all(accumulator.count == 0 for accumulator in accumulators)


def test_native_grouped_fp4_fallbacks_cpu(monkeypatch):
    exercise_native_grouped_fp4_fallbacks(monkeypatch, device="cpu")


def _reused_native_fp4_pass(block, other, forward_reversed, backward_reversed, registry):
    from mirai.core.training.objectives.fp4_training_recipe import (
        active_fp32_gradient_producer_registry,
    )

    device, dtype = block.experts.w1.device, block.experts.w1.dtype
    extension = block.experts.linear_extension()
    forward_order = ("other", "selected") if forward_reversed else ("selected", "other")
    backward_order = ("other", "selected") if backward_reversed else ("selected", "other")
    routes = {
        "selected": [[0, 1], [1, 0]],
        "other": ([[0, 2], [1, 2]] if other == "mixed" else
                  [[2, 2], [2, 2]] if other == "unselected" else [[0, 1], [1, 0]]),
    }
    outputs, inputs = {}, {}
    policy = BackwardCompaction("lrmoe", .5)
    forward_context = (active_fp32_gradient_producer_registry(registry)
                       if registry is not None else nullcontext())
    with active_backward_compaction(policy):
        with forward_context:
            for kind in forward_order:
                is_other = kind == "other"
                extension._grouped_cuda = lambda _, grouped=not (is_other and other == "loop"): grouped
                policy.fraction = 1. if is_other and other == "full_budget" else .5
                block.experts.train(not (is_other and other == "eval"))
                values = torch.tensor([[1., -.2, .5, .3], [-.3, .7, .4, 1.]],
                                      device=device, dtype=dtype).requires_grad_()
                scores = torch.tensor([[.4, .6], [.3, .7]],
                                      device=device, dtype=dtype).requires_grad_()
                indices = torch.tensor(routes[kind], device=device)
                inputs[kind] = (values, scores)
                outputs[kind] = block._run_selected_experts(values, scores, indices, drop_slots=False)
        block.experts.train()
        if registry is not None:
            assert all(registry.ticket_for(getattr(block.experts, key)) is None
                       for key in ("w1", "w2", "w3"))
        for kind in backward_order:
            outputs[kind].float().square().sum().backward()
    return outputs, inputs


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("other", ["mixed", "unselected", "loop", "full_budget", "eval"])
@pytest.mark.parametrize("forward_reversed", [False, True])
@pytest.mark.parametrize("backward_reversed", [False, True])
def test_reused_native_fp4_bank_harvests_one_dense_gradient(
    format, other, forward_reversed, backward_reversed,
):
    actual, _ = _native_block(enabled=True, selected_ids=(0, 1))
    reference, _ = _native_block(enabled=True, selected_ids=(0, 1))
    actual_weights = tuple(getattr(actual.experts, key) for key in ("w1", "w2", "w3"))
    reference_weights = tuple(getattr(reference.experts, key) for key in ("w1", "w2", "w3"))
    registry, accumulators, streams = _fp4_registry(actual_weights, format, 53)
    _, reference_accumulators, reference_streams = _fp4_registry(reference_weights, format, 53)
    for weight, accumulator, expected in zip(actual_weights, accumulators, reference_accumulators):
        prior = torch.full_like(weight, .125)
        accumulator.add(prior)
        expected.add(prior)
    actual_outputs, actual_inputs = _reused_native_fp4_pass(
        actual, other, forward_reversed, backward_reversed, registry,
    )
    expected_outputs, expected_inputs = _reused_native_fp4_pass(
        reference, other, forward_reversed, backward_reversed, None,
    )
    assert all(accumulator.count == 1 for accumulator in accumulators)
    assert streams.state_dict() == reference_streams.state_dict()
    for kind in ("selected", "other"):
        torch.testing.assert_close(actual_outputs[kind], expected_outputs[kind], rtol=0, atol=0)
        for value, expected in zip(actual_inputs[kind], expected_inputs[kind]):
            torch.testing.assert_close(value.grad, expected.grad, rtol=0, atol=0)
    for weight, reference_weight, accumulator, expected in zip(
        actual_weights, reference_weights, accumulators, reference_accumulators,
    ):
        assert weight.grad is not None and reference_weight.grad is not None
        torch.testing.assert_close(weight.grad, reference_weight.grad, rtol=0, atol=0)
        accumulator.add(weight.grad)
        expected.add(reference_weight.grad)
        assert accumulator.count == expected.count == 2
        assert torch.equal(accumulator.buffer.view(torch.int32), expected.buffer.view(torch.int32))
    assert streams.state_dict() == reference_streams.state_dict()


def test_native_fp4_registry_ignores_empty_and_no_grad_uses():
    from mirai.core.training.objectives.fp4_training_recipe import (
        active_fp32_gradient_producer_registry,
    )

    block, _ = _native_block(enabled=True, selected_ids=(0, 1, 2))
    extension = block.experts.linear_extension()
    extension._grouped_cuda = lambda _: True
    weights = tuple(getattr(block.experts, key) for key in ("w1", "w2", "w3"))
    registry, accumulators, _ = _fp4_registry(weights, "mxfp4", 59)
    values = torch.tensor([[1., 0., -.5, .2], [0., 1., .3, -.4]], requires_grad=True)
    scores = torch.full((2, 2), .5, requires_grad=True)
    indices = torch.tensor([[0, 1], [1, 2]])
    with active_backward_compaction(BackwardCompaction("lrmoe", .5)):
        with active_fp32_gradient_producer_registry(registry):
            extension.run_for_loop(block.experts, torch.empty(0, 4), torch.tensor([0, 0, 0]))
            with torch.no_grad():
                block._run_selected_experts(values, scores, indices, drop_slots=False)
            output = block._run_selected_experts(values, scores, indices, drop_slots=False)
        assert all(registry.ticket_for(weight) is not None for weight in weights)
        output.square().sum().backward()
    assert all(weight.grad is None for weight in weights)
    assert all(accumulator.count == 1 for accumulator in accumulators)


def test_grouped_native_tile_producer_writes_single_chunk_mm_out_with_reference_parity():
    from torch.utils._python_dispatch import TorchDispatchMode
    from mirai.core.training.objectives import backward_compaction as compaction

    x = torch.tensor([
        [-0.0, 1.0], [0.0, -0.0], [1.0, -1.0], [2.0, 0.0],
    ], requires_grad=True)
    dy = torch.tensor([
        [1.0, -0.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 0.0, 2.0], [0.0, 1.0, -1.0],
    ], requires_grad=True)
    producer = compaction._GroupedNativeGradientTileProducer(
        (x,), (dy,), (0,), 1.0, (1, 3, 2), torch.float32, torch.device("cpu"),
    )
    chosen = producer._selected_rows(x, dy)
    with torch.no_grad():
        x_batch = torch.empty((chosen.numel(), 2), dtype=torch.float32)
        dy_batch = torch.empty((chosen.numel(), 3), dtype=torch.float32)
        x_batch.copy_(x.detach().index_select(0, chosen))
        dy_batch.copy_(dy.detach().index_select(0, chosen))
        expected = torch.zeros((3, 2), dtype=torch.float32)
        expected.add_(dy_batch.transpose(0, 1) @ x_batch)

    class RecordMM(TorchDispatchMode):
        def __init__(self):
            self.default_calls = 0
            self.out_calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.mm.default:
                self.default_calls += 1
            elif func is torch.ops.aten.mm.out:
                self.out_calls += 1
            return func(*args, **(kwargs or {}))

    recorded = RecordMM()
    with recorded:
        tiles = list(producer.iter_tiles())
    assert recorded.out_calls == 1 and recorded.default_calls == 0
    assert len(tiles) == 1 and tiles[0].start == 0
    assert tiles[0].values.dtype == torch.float32 and not tiles[0].values.requires_grad
    assert torch.equal(tiles[0].values.view(torch.int32), expected.reshape(-1).view(torch.int32))


def test_grouped_native_tile_producer_keeps_ordered_mm_add_for_multiple_chunks(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode
    from mirai.core.training.objectives import backward_compaction as compaction

    generator = torch.Generator().manual_seed(29)
    x = torch.randn(4, 2, generator=generator)
    dy = torch.randn(4, 3, generator=generator)
    producer = compaction._GroupedNativeGradientTileProducer(
        (x,), (dy,), (0,), 1.0, (1, 3, 2), torch.float32, torch.device("cpu"),
    )
    chosen = producer._selected_rows(x, dy)
    output_bytes = 3 * 2 * torch.empty((), dtype=torch.float32).element_size()
    row_bytes = (3 + 2) * torch.empty((), dtype=torch.float32).element_size()
    monkeypatch.setattr(
        compaction, "_GROUPED_STAGING_BYTES",
        2 * output_bytes + chosen.numel() * 8 + 2 * row_bytes,
    )
    row_chunk = (
        compaction._GROUPED_STAGING_BYTES - 2 * output_bytes - chosen.numel() * 8
    ) // row_bytes
    assert row_chunk == 2
    with torch.no_grad():
        expected = torch.zeros((3, 2), dtype=torch.float32)
        for row_start in range(0, chosen.numel(), row_chunk):
            ids = chosen[row_start:row_start + row_chunk]
            x_batch = torch.empty((ids.numel(), 2), dtype=torch.float32)
            dy_batch = torch.empty((ids.numel(), 3), dtype=torch.float32)
            x_batch.copy_(x.index_select(0, ids))
            dy_batch.copy_(dy.index_select(0, ids))
            product = dy_batch.transpose(0, 1) @ x_batch
            expected.add_(product)

    class RecordMM(TorchDispatchMode):
        def __init__(self):
            self.default_calls = 0
            self.out_calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.mm.default:
                self.default_calls += 1
            elif func is torch.ops.aten.mm.out:
                self.out_calls += 1
            return func(*args, **(kwargs or {}))

    recorded = RecordMM()
    with recorded:
        tiles = list(producer.iter_tiles())
    assert recorded.default_calls == 2 and recorded.out_calls == 0
    assert torch.equal(tiles[0].values.view(torch.int32), expected.reshape(-1).view(torch.int32))


def test_grouped_native_tile_producer_matches_materialized_gradient_and_covers_rows():
    from mirai.core.training.objectives.backward_compaction import (
        _GroupedNativeGradientTileProducer, _grouped_native_weight_gradient,
    )

    generator = torch.Generator().manual_seed(11)
    weight_shape = (3, 5, 4)
    activations = (torch.randn(3, 4, generator=generator),
                   torch.randn(2, 4, generator=generator),
                   torch.randn(2, 4, generator=generator))
    grad_outputs = (torch.randn(3, 5, generator=generator),
                    torch.randn(2, 5, generator=generator),
                    None)
    expert_ids = (0, 1, 2)
    dense = _grouped_native_weight_gradient(
        activations, grad_outputs, expert_ids, .5, weight_shape, torch.float32, torch.device("cpu"),
    )
    producer = _GroupedNativeGradientTileProducer(
        activations, grad_outputs, expert_ids, .5, weight_shape, torch.float32, torch.device("cpu"),
    )
    assert producer.shape == weight_shape and producer.replayable is True
    assert producer.device == torch.device("cpu") and producer.dtype == torch.float32
    tiles = list(producer.iter_tiles())
    expected = 0
    for tile in tiles:
        assert tile.start == expected and tile.values.ndim == 1 and tile.values.numel()
        assert tile.values.numel() <= producer.max_tile_elements
        expected += tile.values.numel()
    assert expected == dense.numel()
    flat = torch.cat([tile.values for tile in tiles]).reshape(weight_shape)
    torch.testing.assert_close(flat, dense, rtol=0, atol=0)
    replayed = torch.cat([tile.values for tile in producer.iter_tiles()]).reshape(weight_shape)
    torch.testing.assert_close(replayed, dense, rtol=0, atol=0)


def test_grouped_native_tile_producer_validates_operands():
    from mirai.core.training.objectives.backward_compaction import _GroupedNativeGradientTileProducer

    with pytest.raises(ValueError, match="incompatible"):
        _GroupedNativeGradientTileProducer(
            (torch.randn(2, 4),), (torch.randn(3, 5),), (0,), .5,
            (1, 5, 4), torch.float32, torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="input width"):
        _GroupedNativeGradientTileProducer(
            (torch.randn(2, 3),), (torch.randn(2, 5),), (0,), .5,
            (1, 5, 4), torch.float32, torch.device("cpu"),
        )


@pytest.mark.parametrize("algorithm", ["adamw", "muon"])
@pytest.mark.parametrize("fraction", [0., .5, 1.])
def test_compact_expert_storage_clipping_and_update(algorithm, fraction):
    from mirai.core.training.optim.gradients import clip_grad_norm_with_offload, has_non_finite_gradients
    from mirai.core.training.optim.selected_expert_muon import SelectedExpertMuon
    from mirai.core.training.optim.selected_expert_plan import compact_gradient

    def execute(compact):
        block, optimizer = _native_block(enabled=True, selected_ids=(0, 2))
        weights = tuple(getattr(block.experts, name) for name in ("w1", "w2", "w3"))
        if algorithm == "muon":
            optimizer = SelectedExpertMuon(weights, expert_ids=(0, 2))
            bank = NativeExpertBank(weights, (0, 2))
            executor = bind_native_expert_compaction(optimizer, {"experts": bank})["experts"]
            block.experts.set_linear_extension(executor)
        x = torch.linspace(-.9, .8, 36).reshape(9, 4).requires_grad_()
        with active_backward_compaction(BackwardCompaction("lrmoe", fraction, compact_selected=compact)):
            output = block.experts.linear_extension().run_for_loop(
                block.experts, x, torch.tensor([2, 4, 3]),
            )
            output.square().sum().backward()
        assert not has_non_finite_gradients(weights)
        gradients = []
        for weight in weights:
            if compact:
                assert weight.grad is None
                values = compact_gradient(weight).values
                assert values.untyped_storage().nbytes() * 3 == weight.nbytes * 2
            else:
                values = weight.grad[[0, 2]]
            gradients.append(values.clone())
        norm = clip_grad_norm_with_offload(weights, max_norm=.1)
        optimizer.step()
        if compact:
            compact_gradient(weights[0]).other_squared.fill_(float("inf"))
            assert has_non_finite_gradients(weights)
        optimizer.zero_grad()
        assert all(compact_gradient(w) is None for w in weights)
        return output, x.grad, gradients, norm, weights

    reference = execute(False)
    actual = execute(True)
    for left, right in zip(reference[:3], actual[:3]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert actual[3] == pytest.approx(reference[3], rel=2e-7)
    torch.testing.assert_close(actual[4], reference[4], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("rows", [1, 64, 65, 143])
def test_unselected_gram_and_tiled_norm(rows):
    from mirai.core.training.objectives.backward_compaction import _unselected_squared_norm

    rng = torch.Generator().manual_seed(7)
    x = torch.randn(rows, 527, dtype=torch.float64, generator=rng)
    dy = torch.randn(rows, 529, dtype=torch.float64, generator=rng)
    expected = (dy.T @ x).square().sum()
    torch.testing.assert_close(_unselected_squared_norm(x, dy, x.dtype), expected, rtol=1e-12, atol=0)


def test_compact_gradient_reset_and_reused_bank_cross_terms():
    from mirai.core.training.data.batches import named_grad_norms
    from mirai.core.training.optim.gradients import compute_grad_norm_with_offload
    from mirai.core.training.optim.selected_expert_plan import compact_gradient

    block, optimizer = _native_block(enabled=True)
    owner = block.experts
    weights = (owner.w1, owner.w2, owner.w3)
    x = torch.linspace(-1, 1, 32).view(8, 4)
    counts = torch.tensor([3, 2, 3])

    def run(compact, repeated):
        with active_backward_compaction(BackwardCompaction("lrmoe", 1., compact_selected=compact)):
            project = owner.linear_extension().run_for_loop
            y = project(owner, x, counts)
            if repeated:
                y = y + project(owner, x * .25, counts)
            y.sum().backward()
        return compute_grad_norm_with_offload(weights)

    expected = run(False, False)
    named = named_grad_norms([("w1", owner.w1)])
    optimizer.zero_grad()
    assert run(True, False) == pytest.approx(expected, rel=2e-7)
    assert named_grad_norms([("w1", owner.w1)]) == pytest.approx(named, rel=2e-7)
    optimizer.zero_grad(set_to_none=False)
    assert compute_grad_norm_with_offload(weights) == 0
    assert run(True, False) == pytest.approx(expected, rel=2e-7)
    optimizer.zero_grad()
    expected = run(False, True)
    dense = [w.grad.clone() for w in weights]
    optimizer.zero_grad()
    assert run(True, True) == expected
    for weight, reference in zip(weights, dense):
        assert compact_gradient(weight) is None
        torch.testing.assert_close(weight.grad, reference, rtol=0, atol=0)
