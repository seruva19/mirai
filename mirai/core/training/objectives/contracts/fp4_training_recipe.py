"""CPU contracts for portable FP4 recipes and teacher-forced QAD."""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.training.objectives.engine import TrainingLossResult
from mirai.core.training.objectives import fp4_training_recipe as fp4_recipe
from mirai.core.training.objectives.fp4_training_recipe import (
    AltoDeoscillation,
    FP32GradientAccumulator,
    HybridFP4ExpertExecutor,
    RandomStreams,
    TheseusQAD,
    hybrid_fp4_linear,
    hybrid_expert_seed,
    ms_eden_rotated,
    quantize_gradient,
    quantize_tiles,
    randomized_hadamard,
    theseus_budgets,
    theseus_widths,
)
from mirai.core.training.runtime.execution import accumulate_training_gradients


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("shape", [(1, 33), (17, 1), (19, 35), (33, 17), (64, 64)])
def test_tile_payload_is_exactly_transposition_invariant(format, shape):
    x = torch.linspace(-3.9, 4.1, shape[0] * shape[1]).reshape(shape)
    x[-1, -1] = 2.0**100
    original = quantize_tiles(x, format=format)
    forward_t = original.transpose()
    encoded_t = quantize_tiles(x.t(), format=format)
    assert torch.equal(forward_t.codes, encoded_t.codes)
    assert torch.equal(forward_t.scales, encoded_t.scales)
    assert torch.equal(forward_t.global_scale, encoded_t.global_scale)
    assert torch.equal(forward_t.decode(), original.decode().t())
    assert torch.equal(forward_t.transpose().codes, original.codes)


def test_nvfp4_tile_global_max_does_not_spuriously_overflow():
    for maximum in (0.1, 1.0, 3.1415927, 2.0**-120, 2.0**120):
        value = torch.tensor([[maximum, -maximum / 3], [0.0, maximum / 7]])
        payload = quantize_tiles(value, format="nvfp4")
        payload.validate()
        assert torch.isfinite(payload.decode()).all()
        assert torch.equal(payload.transpose().codes, quantize_tiles(value.t(), format="nvfp4").codes)


def test_random_stream_resume_and_checkpoint_replay():
    streams = RandomStreams(42)
    first = streams.uniform((7,), device=torch.device("cpu"), stream="a")
    saved = streams.state_dict()
    later = streams.uniform((7,), device=torch.device("cpu"), stream="a")
    unrelated = streams.uniform((7,), device=torch.device("cpu"), stream="b")
    after = streams.state_dict()
    resumed = RandomStreams.from_state_dict(saved)
    assert torch.equal(later, resumed.uniform((7,), device=torch.device("cpu"), stream="a"))
    assert torch.equal(unrelated, resumed.uniform((7,), device=torch.device("cpu"), stream="b"))
    with streams.replay(saved):
        assert torch.equal(later, streams.uniform((7,), device=torch.device("cpu"), stream="a"))
    assert streams.state_dict() == after
    assert not torch.equal(first, later)


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_fp32_accumulation_uses_each_quantized_microbatch_and_resets(format):
    parts = [torch.linspace(-1, 1, 17), torch.linspace(1, -0.5, 17)]
    reference_streams = RandomStreams(17)
    expected = sum(quantize_gradient(part, reference_streams, format=format, stream="p") for part in parts)
    accumulator = FP32GradientAccumulator(format, RandomStreams(17), "p")
    for part in parts:
        accumulator.add(part)
    assert accumulator.buffer.dtype == torch.float32
    torch.testing.assert_close(accumulator.buffer, expected, rtol=0, atol=0)
    parameter = nn.Parameter(torch.zeros(17, dtype=torch.bfloat16))
    accumulator.commit(parameter)
    assert torch.equal(parameter.grad, expected.to(parameter.dtype))
    assert accumulator.count == 0 and accumulator.buffer is None
    accumulator.add(torch.full((17,), torch.inf))
    assert accumulator.overflow and accumulator.buffer is None
    with pytest.raises(RuntimeError):
        accumulator.add(parts[0])
    accumulator.discard()
    accumulator.add(parts[0])
    assert not accumulator.overflow and accumulator.count == 1


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_chunked_gradient_accumulation_matches_reference_and_streams(monkeypatch, format, dtype):
    exercise_chunked_gradient_accumulation(monkeypatch, format, dtype, device="cpu")


def exercise_chunked_gradient_accumulation(monkeypatch, format, dtype, *, device):
    monkeypatch.setattr(fp4_recipe, "_GRADIENT_CHUNK_ELEMENTS", 64)
    first = torch.linspace(-1, 1, 9 * 19, dtype=dtype, device=device).reshape(9, 19).t()
    first[-1, -1] = 123456
    parts = [first, first * -0.125, first * 0.03125]
    reference_streams = RandomStreams(89)
    reference = None
    expected = []
    model_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(device) if device != "cpu" else None
    for part in parts:
        quantized = quantize_gradient(part, reference_streams, format=format, stream="p")
        reference = quantized if reference is None else reference + quantized
        expected.append(reference)

    streams = RandomStreams(89)
    draws = []
    uniform = streams.uniform
    def observe_uniform(shape, **kwargs):
        draws.append(tuple(shape))
        return uniform(shape, **kwargs)
    monkeypatch.setattr(streams, "uniform", observe_uniform)
    decoded_sizes = []
    decode = fp4_recipe._decode_e2m1
    def observe_decode(codes):
        decoded_sizes.append(codes.numel())
        return decode(codes)
    monkeypatch.setattr(fp4_recipe, "_decode_e2m1", observe_decode)

    accumulator = FP32GradientAccumulator(format, streams, "p")
    for index, part in enumerate(parts):
        accumulator.add(part)
        assert torch.equal(accumulator.buffer.view(torch.int32), expected[index].view(torch.int32))
        assert accumulator.count == index + 1 and not accumulator.overflow
    assert draws == []
    assert decoded_sizes and max(decoded_sizes) <= 64
    assert streams.state_dict() == reference_streams.state_dict()
    assert torch.equal(streams.uniform((7,), device=first.device, stream="other"),
                       reference_streams.uniform((7,), device=first.device, stream="other"))
    assert torch.equal(torch.random.get_rng_state(), model_rng)
    if cuda_rng is not None:
        assert torch.equal(torch.cuda.get_rng_state(device), cuda_rng)


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_chunked_gradient_failure_preserves_previous_buffer(monkeypatch, format):
    exercise_chunked_gradient_failure(monkeypatch, format, device="cpu")


def exercise_chunked_gradient_failure(monkeypatch, format, *, device):
    monkeypatch.setattr(fp4_recipe, "_GRADIENT_CHUNK_ELEMENTS", 64)
    streams = RandomStreams(12)
    accumulator = FP32GradientAccumulator(format, streams, "p")
    gradient = torch.linspace(-1, 1, 145, device=device)
    accumulator.add(gradient)
    saved_buffer, saved_state = accumulator.buffer.clone(), streams.state_dict()
    with pytest.raises(ValueError, match="layout changed"):
        accumulator.add(torch.zeros(2, device=device))
    assert torch.equal(accumulator.buffer, saved_buffer) and streams.state_dict() == saved_state
    with pytest.raises(FloatingPointError, match="non-finite gradient"):
        accumulator.add(torch.full((145,), 1e100, dtype=torch.float64, device=device))
    assert torch.equal(accumulator.buffer, saved_buffer) and streams.state_dict() == saved_state

    decode = fp4_recipe._decode_e2m1
    calls = 0
    def fail_after_one_chunk(codes):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected chunk failure")
        return decode(codes)
    monkeypatch.setattr(fp4_recipe, "_decode_e2m1", fail_after_one_chunk)
    with pytest.raises(RuntimeError, match="injected chunk failure"):
        accumulator.add(gradient)
    assert torch.equal(accumulator.buffer, saved_buffer)
    assert accumulator.count == 1 and not accumulator.overflow
    assert streams.state_dict() == saved_state


def test_hadamard_inverse_and_shared_reduction_cancellation():
    signs = torch.where(torch.arange(128) % 3 == 0, -1.0, 1.0)
    left = torch.arange(5 * 128, dtype=torch.float32).reshape(5, 128) / 100
    right = torch.arange(3 * 128, dtype=torch.float32).reshape(3, 128) / 80
    rotated_left = randomized_hadamard(left, signs)
    rotated_right = randomized_hadamard(right, signs)
    torch.testing.assert_close(randomized_hadamard(rotated_left, signs, inverse=True), left,
                               rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(rotated_left @ rotated_right.t(), left @ right.t(),
                               rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_hybrid_linear_output_gradients_and_recomputed_seed(format):
    from mirai.core.models.compressed_weights.execution.pact_nvfp4_lora import pack_pact_tensor
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling,
        quantize_microscaling,
    )

    x = torch.linspace(-1, 1, 5 * 19).reshape(5, 19).requires_grad_()
    w = torch.linspace(-2, 2, 7 * 19).reshape(7, 19).requires_grad_()
    tile = 16 if format == "nvfp4" else 32
    padded = torch.nn.functional.pad(x.detach(), (0, (-x.shape[-1]) % tile))
    if format == "nvfp4":
        xq = pack_pact_tensor(padded).decode(dtype=torch.float32, device=x.device)[:, :19]
    else:
        codes, scales, global_scale, meta = quantize_microscaling("mxfp4", padded)
        xq = dequantize_microscaling(codes, scales, global_scale, meta,
                                    dtype=torch.float32, device=x.device)[:, :19]
    expected = xq @ quantize_tiles(w, format=format).decode().t()
    seed = RandomStreams(44).reserve_seed("linear")
    output = checkpoint(lambda a, b: hybrid_fp4_linear(a, b, format=format, seed=seed),
                        x, w, use_reentrant=False)
    torch.testing.assert_close(output, expected)
    output.square().sum().backward()
    first_x, first_w = x.grad.clone(), w.grad.clone()
    assert torch.isfinite(first_x).all() and torch.isfinite(first_w).all()
    x.grad = w.grad = None
    hybrid_fp4_linear(x, w, format=format, seed=seed).square().sum().backward()
    assert torch.equal(x.grad, first_x) and torch.equal(w.grad, first_w)


def test_ms_eden_emits_pact_payload_and_replays_its_rotated_sample():
    x = torch.linspace(-2, 2, 256).reshape(2, 128)
    streams = RandomStreams(981)
    before = streams.state_dict()
    payload, signs = ms_eden_rotated(x, streams, stream="dgrad")
    payload.validate()
    decoded = payload.decode(dtype=torch.float32, device=x.device)
    assert decoded.shape == x.shape and torch.isfinite(decoded).all()
    with streams.replay(before):
        repeated, repeated_signs = ms_eden_rotated(x, streams, stream="dgrad")
    assert torch.equal(signs, repeated_signs)
    assert all(torch.equal(a, b) for a, b in zip(payload.tensors(), repeated.tensors()))
    assert torch.linalg.vector_norm(decoded - randomized_hadamard(x, signs)) < 2


def test_alto_window_and_optimizer_hook_keep_parameter_identity():
    parameter = nn.Parameter(torch.tensor([[0.49]]))
    optimizer = torch.optim.SGD([parameter], lr=0.02)
    policy = AltoDeoscillation(optimizer, torch.round, warmup=0, period=4, threshold=4)
    identity = id(parameter)
    policy.attach()
    for gradient in (-1.0, 1.0, -1.0, 1.0):
        parameter.grad = torch.tensor([[gradient]])
        optimizer.step()
    assert id(optimizer.param_groups[0]["params"][0]) == identity
    torch.testing.assert_close(parameter, torch.zeros_like(parameter))
    saved = policy.state_dict()
    restored = AltoDeoscillation(optimizer, torch.round, warmup=0, period=4, threshold=4)
    restored.load_state_dict(saved)
    assert restored.step == 4 and restored.within_window == 0
    policy.close()


def test_theseus_teacher_detachment_eval_schedule_and_optimizer_resume():
    teacher = [nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3), nn.Dropout()) for _ in range(2)]
    student = [nn.Linear(3, 3) for _ in range(2)]
    optimizer = torch.optim.AdamW([p for block in student for p in block.parameters()])
    qad = TheseusQAD(teacher, student, steps=2, gamma=1, layout_id="two-block-v1")
    x = torch.randn(4, 3)
    with pytest.raises(ValueError, match="evaluation"):
        qad.loss(x)
    for block in teacher:
        block.eval()
    before = [copy.deepcopy(block.state_dict()) for block in teacher]
    identities = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert qad.width == 1
    qad.training_step(optimizer, x)
    assert qad.width == 2
    saved = qad.state_dict()
    restored = TheseusQAD(teacher, student, steps=2, gamma=1, layout_id="two-block-v1")
    restored.load_state_dict(saved)
    restored.training_step(optimizer, x)
    assert restored.width is None
    restored.training_step(optimizer, x, task_loss=lambda: student[1](student[0](x)).square().mean())
    assert identities == [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert all(p.grad is None for block in teacher for p in block.parameters())
    for state, block in zip(before, teacher):
        assert all(torch.equal(value, block.state_dict()[key]) for key, value in state.items())
    mismatch = TheseusQAD(teacher, student, steps=2, gamma=1, layout_id="other-layout")
    with pytest.raises(ValueError, match="schedule mismatch"):
        mismatch.load_state_dict(saved)
    assert theseus_widths(28) == (1, 2, 4, 8, 16, 28)
    assert sum(theseus_budgets(28, 10000, 2)) == 10000


def test_configured_gradient_route_accumulates_and_replays_with_checkpointing():
    p = nn.Parameter(torch.linspace(-1, 1, 32))
    config = SimpleNamespace(training=SimpleNamespace(fp4_training_recipe="mxfp4_grad"))

    def compute(batch):
        def forward(x):
            return (torch.nn.functional.dropout(x, p=0.25, training=True) * p).sum()

        loss = checkpoint(forward, batch["x"], use_reentrant=False)
        return TrainingLossResult(loss, loss.detach(), [], [], [], [], [], diagnostics={})

    trainer = SimpleNamespace(config=config, compute_loss_result=compute)
    torch.manual_seed(303)
    before = torch.get_rng_state()

    def run():
        p.grad = None
        return accumulate_training_gradients(trainer=trainer, grad_accum=2,
            build_batch=lambda _: {"x": torch.ones(32, requires_grad=True)},
            params=[p], gradient_cpu_offload=False, fp4_seed=987)

    result = run()
    assert not result.non_finite_loss and not result.non_finite_gradient
    first = p.grad.clone()
    torch.set_rng_state(before)
    result = run()
    assert not result.non_finite_gradient
    assert torch.equal(first, p.grad)


def test_configured_gradient_route_discards_overflow():
    p = nn.Parameter(torch.zeros(1))
    config = SimpleNamespace(training=SimpleNamespace(fp4_training_recipe="mxfp4_grad"))

    def compute(_batch):
        loss = (p * 2e38).sum()
        return TrainingLossResult(loss, loss.detach(), [], [], [], [], [], diagnostics={})

    result = accumulate_training_gradients(trainer=SimpleNamespace(config=config, compute_loss_result=compute),
        grad_accum=2, build_batch=lambda _: {}, params=[p], gradient_cpu_offload=False, fp4_seed=12)
    assert result.non_finite_gradient and p.grad is None


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_configured_gradient_route_rolls_back_all_commits_on_dtype_overflow(format):
    exercise_configured_gradient_overflow(format, device="cpu")


def exercise_configured_gradient_overflow(format, *, device):
    first = nn.Parameter(torch.ones(1, device=device))
    second = nn.Parameter(torch.zeros(1, dtype=torch.float16, device=device))
    config = SimpleNamespace(training=SimpleNamespace(fp4_training_recipe=f"{format}_grad"))
    def compute(_batch):
        loss = first.sum() + second.float().sum() * 40000
        return TrainingLossResult(loss, loss.detach(), [], [], [], [], [], diagnostics={})
    result = accumulate_training_gradients(
        trainer=SimpleNamespace(config=config, compute_loss_result=compute),
        grad_accum=2, build_batch=lambda _: {}, params=[first, second],
        gradient_cpu_offload=False, fp4_seed=12,
    )
    assert result.non_finite_gradient
    assert first.grad is None and second.grad is None


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_chunked_gradient_route_preserves_selected_expert_optimizer(monkeypatch, format):
    exercise_chunked_selected_expert_optimizer(monkeypatch, format, device="cpu")


def exercise_chunked_selected_expert_optimizer(monkeypatch, format, *, device):
    from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW

    monkeypatch.setattr(fp4_recipe, "_GRADIENT_CHUNK_ELEMENTS", 64)
    initial = torch.full((3, 5, 11), 0.5, device=device)
    actual = nn.Parameter(initial.clone())
    reference = nn.Parameter(initial.clone())
    base = torch.linspace(-1, 1, initial.numel(), device=device).reshape_as(initial)
    batches = [base, base * -0.5, base * 0.125]
    config = SimpleNamespace(training=SimpleNamespace(fp4_training_recipe=f"{format}_grad"))
    def compute(batch):
        loss = (actual * batch).sum()
        return TrainingLossResult(loss, loss.detach(), [], [], [], [], [], diagnostics={})
    result = accumulate_training_gradients(
        trainer=SimpleNamespace(config=config, compute_loss_result=compute),
        grad_accum=len(batches), build_batch=lambda index: batches[index], params=[actual],
        gradient_cpu_offload=False, fp4_seed=45,
    )
    streams = RandomStreams(45)
    expected = None
    for batch in batches:
        part = quantize_gradient(batch, streams, format=format, stream="parameter.0")
        expected = part if expected is None else expected + part
    reference.grad = expected
    assert not result.non_finite_gradient and torch.equal(actual.grad, reference.grad)
    actual_optimizer = SelectedExpertAdamW([actual], expert_ids=(1,), lr=0.01)
    reference_optimizer = SelectedExpertAdamW([reference], expert_ids=(1,), lr=0.01)
    actual_optimizer.step()
    reference_optimizer.step()
    assert torch.equal(actual, reference)
    assert torch.equal(actual[[0, 2]], initial[[0, 2]])
    assert not torch.equal(actual[1], initial[1])
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(actual_optimizer.state[actual][key], reference_optimizer.state[reference][key])


def test_fp4_config_is_default_off_and_rejects_unsupported_combinations():
    assert TrainingConfig.from_dict({}).training.fp4_training_recipe == "off"
    cfg = TrainingConfig.from_dict({"training": {"fp4_training_recipe": "mxfp4_grad"}})
    assert cfg.training.fp4_training_recipe == "mxfp4_grad"
    with pytest.raises(ConfigError, match="requires deferred"):
        TrainingConfig.from_dict({"training": {"fp4_training_recipe": "nvfp4_grad",
                                               "gradient_cpu_offload": True}})
    with pytest.raises(ConfigError, match="must be off"):
        TrainingConfig.from_dict({"training": {"fp4_training_recipe": "unknown"}})


def _hybrid_block(format: str):
    from mirai.vendors.lingbot_video.transformer_lingbot_video import (
        LingBotVideoRuntimeOptions, LingBotVideoSparseMoeBlock, set_lingbot_video_runtime_options,
    )

    block = LingBotVideoSparseMoeBlock(
        hidden_size=4, intermediate_size=8, num_experts=3, top_k=2,
        moe_intermediate_size=6, score_func="softmax", norm_topk_prob=True,
        n_group=None, topk_group=None, routed_scaling_factor=1.0, n_shared_experts=0,
    )
    set_lingbot_video_runtime_options(block, LingBotVideoRuntimeOptions(moe_expert_backend="loop"))
    with torch.no_grad():
        block.router.weight.copy_(torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]]))
        for weight in (block.experts.w1, block.experts.w2, block.experts.w3):
            weight.copy_(torch.linspace(-0.4, 0.6, weight.numel()).reshape_as(weight))
    extension = HybridFP4ExpertExecutor(format=format, layer="blocks.0.experts", selected_ids=(1,))
    block.experts.set_linear_extension(extension)
    return block.train(), extension


def _hybrid_composed_reference(block, x, scores, indices, *, format, step_seed, microbatch):
    tokens, counts, positions, sorted_scores, num_tokens, top_k = block._reorder_tokens(
        x, scores, indices, 3, drop_slots=False,
    )
    rows_by_expert = torch.split(tokens, counts.tolist(), dim=0)
    outputs = []
    for expert, rows in enumerate(rows_by_expert):
        if not rows.numel():
            continue
        def linear(projection, value, expert=expert):
            weight = getattr(block.experts, projection)[expert]
            if expert != 1:
                weight = weight.detach()
            seed = hybrid_expert_seed(step_seed, microbatch, "blocks.0.experts", projection, expert)
            return hybrid_fp4_linear(value, weight, format=format, seed=seed)
        gate = linear("w1", rows)
        up = linear("w3", rows)
        outputs.append(linear("w2", torch.nn.functional.silu(gate) * up))
    return block._restore_tokens(torch.cat(outputs), positions, sorted_scores, num_tokens, top_k)


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_hybrid_native_forward_preserves_router_decisions(format):
    actual, extension = _hybrid_block(format)
    reference, _ = _hybrid_block(format)
    extension.set_microbatch(902, 3)
    x = torch.tensor([[[1., 0., -1., 0.], [0., 1., -1., 0.],
                       [-1., 0., 1., 0.], [0., -1., 1., 0.]]], requires_grad=True)
    y = x.detach().clone().requires_grad_()
    output = actual(x)
    indices, scores, _, _, _ = reference.router(y.reshape(-1, 4))
    expected = _hybrid_composed_reference(reference, y.reshape(-1, 4), scores, indices,
                                          format=format, step_seed=902, microbatch=3).reshape_as(y)
    assert torch.equal(actual.router.last_top_indices, indices)
    torch.testing.assert_close(actual.router.last_top_scores, scores)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    output.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_hybrid_resident_dispatch_matches_composed_reference_and_selected_rows(format):
    actual, extension = _hybrid_block(format)
    reference, _ = _hybrid_block(format)
    x = torch.linspace(-1, 1, 20).reshape(5, 4).requires_grad_()
    y = x.detach().clone().requires_grad_()
    indices = torch.tensor([[2, 1], [0, 1], [1, 2], [0, 2], [1, 0]])
    scores = torch.tensor([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4], [0.1, 0.9], [0.3, 0.7]])
    extension.set_microbatch(902, 3)
    output = actual._run_selected_experts(x, scores, indices, drop_slots=False)
    expected = _hybrid_composed_reference(reference, y, scores, indices,
                                          format=format, step_seed=902, microbatch=3)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(output.square().sum(), expected.square().sum(), rtol=0, atol=0)
    output.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
    for key in ("w1", "w2", "w3"):
        grad = getattr(actual.experts, key).grad
        torch.testing.assert_close(grad, getattr(reference.experts, key).grad, rtol=0, atol=0)
        assert torch.count_nonzero(grad[1]) > 0
        assert torch.count_nonzero(grad[[0, 2]]) == 0


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("reentrant", [False, True])
def test_hybrid_microbatch_seed_replays_checkpoint_and_distinguishes_coordinates(format, reentrant):
    indices = torch.tensor([[0, 1], [1, 2], [2, 1]])
    scores = torch.tensor([[0.3, 0.7], [0.5, 0.5], [0.8, 0.2]])
    def run(checkpointed):
        block, extension = _hybrid_block(format)
        gradients = []
        for microbatch in range(2):
            extension.set_microbatch(1204, microbatch)
            x = torch.linspace(-1, 1, 12).reshape(3, 4).requires_grad_()
            fn = lambda value: block._run_selected_experts(value, scores, indices, drop_slots=False)
            output = checkpoint(fn, x, use_reentrant=reentrant) if checkpointed else fn(x)
            output.square().sum().backward()
            gradients.append((x.grad.clone(), block.experts.w1.grad.clone()))
            block.zero_grad(set_to_none=True)
        extension.set_microbatch(None)
        return gradients
    direct, recomputed = run(False), run(True)
    for left, right in zip(direct, recomputed):
        for observed, expected in zip(left, right):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    keys = {hybrid_expert_seed(step, microbatch, layer, projection, expert)
            for step in (1, 2) for microbatch in (0, 1) for layer in ("a", "b")
            for projection in ("w1", "w2", "w3") for expert in (0, 1)}
    assert len(keys) == 48
    assert not torch.equal(direct[0][1], direct[1][1])


def test_hybrid_frozen_rows_do_not_retain_bf16_expert_storage():
    block, extension = _hybrid_block("mxfp4")
    block.to(dtype=torch.bfloat16)
    extension.set_microbatch(2, 0)
    weight_storage = {getattr(block.experts, key).untyped_storage().data_ptr() for key in ("w1", "w2", "w3")}
    saved_storage = []
    def save(tensor):
        saved_storage.append(tensor.untyped_storage().data_ptr())
        return tensor
    x = torch.ones(3, 4, dtype=torch.bfloat16, requires_grad=True)
    indices = torch.tensor([[0], [2], [0]])
    scores = torch.ones(3, 1)
    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        output = block._run_selected_experts(x, scores, indices, drop_slots=False)
        output.float().sum().backward()
    assert not weight_storage.intersection(saved_storage)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(torch.count_nonzero(getattr(block.experts, key).grad) == 0 for key in ("w1", "w2", "w3"))


def test_hybrid_frozen_only_routes_preserve_selected_optimizer_step():
    from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW

    hybrid, extension = _hybrid_block("mxfp4")
    dense, _ = _hybrid_block("mxfp4")
    dense.experts.set_linear_extension(None)
    extension.set_microbatch(22, 0)
    hybrid_weights = [getattr(hybrid.experts, key) for key in ("w1", "w2", "w3")]
    dense_weights = [getattr(dense.experts, key) for key in ("w1", "w2", "w3")]
    hybrid_optimizer = SelectedExpertAdamW(hybrid_weights, expert_ids=(1,), lr=0.1, weight_decay=0.2)
    dense_optimizer = SelectedExpertAdamW(dense_weights, expert_ids=(1,), lr=0.1, weight_decay=0.2)
    x, scores = torch.ones(3, 4), torch.ones(3, 1)
    indices = torch.tensor([[0], [2], [0]])
    hybrid._run_selected_experts(x, scores, indices, drop_slots=False).sum().backward()
    dense._run_selected_experts(x, scores, indices, drop_slots=False).sum().backward()
    hybrid_optimizer.step()
    dense_optimizer.step()
    for left, right in zip(hybrid_weights, dense_weights):
        torch.testing.assert_close(left[1], right[1], rtol=0, atol=0)
        assert hybrid_optimizer.state[left]["step"] == dense_optimizer.state[right]["step"]


def test_hybrid_frozen_only_routes_do_not_read_unrouted_selected_values():
    block, extension = _hybrid_block("mxfp4")
    with torch.no_grad():
        block.experts.w1[1, 0, 0] = float("nan")
    extension.set_microbatch(3, 0)
    output = block._run_selected_experts(torch.ones(2, 4), torch.ones(2, 1),
                                         torch.tensor([[0], [2]]), drop_slots=False)
    assert torch.isfinite(output).all()
    output.sum().backward()
    assert torch.count_nonzero(block.experts.w1.grad) == 0


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_hybrid_selected_optimizer_frozen_rows_and_toy_convergence(format):
    from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW

    block, extension = _hybrid_block(format)
    with torch.no_grad():
        for key in ("w1", "w2", "w3"):
            getattr(block.experts, key)[1].fill_(0.4)
    weights = [getattr(block.experts, key) for key in ("w1", "w2", "w3")]
    frozen = [weight.detach().clone() for weight in weights]
    optimizer = SelectedExpertAdamW(weights, expert_ids=(1,), lr=0.03)
    indices, scores = torch.ones(4, 1, dtype=torch.long), torch.ones(4, 1)
    losses = []
    for step in range(24):
        extension.set_microbatch(step, 0)
        loss = block._run_selected_experts(torch.ones(4, 4), scores, indices, drop_slots=False).square().mean()
        assert torch.isfinite(loss)
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    assert losses[-1] < losses[0] * 0.5
    assert any(not torch.equal(weight[1], original[1]) for weight, original in zip(weights, frozen))
    assert all(torch.equal(weight[[0, 2]], original[[0, 2]]) for weight, original in zip(weights, frozen))


def test_hybrid_fails_closed_for_bypassing_backend_and_missing_seed():
    block, extension = _hybrid_block("mxfp4")
    x, scores, indices = torch.ones(1, 4), torch.ones(1, 1), torch.ones(1, 1, dtype=torch.long)
    with pytest.raises(RuntimeError, match="microbatch seed"):
        block._run_selected_experts(x, scores, indices, drop_slots=False)
    extension.set_microbatch(1, 0)
    block._mirai_moe_kernel_backend = object()
    with pytest.raises(RuntimeError, match="requires loop dispatch"):
        block._run_selected_experts(x, scores, indices, drop_slots=False)
    block._mirai_moe_kernel_backend = None
    block.eval()
    with pytest.raises(RuntimeError, match="disabled autograd"):
        block._run_selected_experts(x, scores, indices, drop_slots=False)
    with torch.no_grad():
        assert torch.isfinite(block._run_selected_experts(x, scores, indices, drop_slots=False)).all()


def test_hybrid_accumulation_scopes_seed_through_each_backward_and_clears_on_failure():
    block, extension = _hybrid_block("mxfp4")
    calls = []
    class Pipeline:
        def set_hybrid_fp4_microbatch_seed(self, seed, microbatch=None):
            calls.append((seed, microbatch))
            extension.set_microbatch(seed, microbatch)
    def compute(batch):
        output = block._run_selected_experts(batch["x"], torch.ones(2, 1),
                                             torch.ones(2, 1, dtype=torch.long), drop_slots=False)
        loss = output.square().mean()
        return TrainingLossResult(loss, loss.detach(), [], [], [], [], [], diagnostics={})
    trainer = SimpleNamespace(config=SimpleNamespace(training=SimpleNamespace(fp4_training_recipe="mxfp4_hybrid")),
                              pipeline=Pipeline(), compute_loss_result=compute)
    params = [block.experts.w1, block.experts.w2, block.experts.w3]
    result = accumulate_training_gradients(
        trainer=trainer, grad_accum=2, build_batch=lambda _: {"x": torch.ones(2, 4, requires_grad=True)},
        params=params, gradient_cpu_offload=False, fp4_seed=55,
    )
    assert not result.non_finite_loss and not result.non_finite_gradient
    assert calls == [(55, 0), (55, 1), (None, None)]
    assert all(parameter.grad is not None for parameter in params)
    block.zero_grad(set_to_none=True)
    def fail(_batch):
        raise ValueError("failure during forward")
    trainer.compute_loss_result = fail
    with pytest.raises(ValueError, match="failure during forward"):
        accumulate_training_gradients(trainer=trainer, grad_accum=1, build_batch=lambda _: {},
                                      params=params, gradient_cpu_offload=False, fp4_seed=55)
    assert calls[-1] == (None, None)
    assert extension._step_seed is None and extension._microbatch is None


@pytest.mark.parametrize("override", [
    {"model": {"params": {"moe_expert_backend": "grouped_mm"}}},
    {"adapter": {"expert_selection": "esft_gate"}},
    {"memory": {"moe_routed_gemm": "triton"}},
    {"training": {"moe_token_chunk_size": 4}},
    {"training": {"compile": True}},
])
def test_hybrid_config_rejects_unsupported_compositions(override):
    config = {"model": {"params": {"moe_expert_backend": "loop"}},
              "adapter": {"type": "selected_expert"},
              "optimizer": {"type": "selected_expert_adamw", "selected_expert_ids": [1]},
              "training": {"fp4_training_recipe": "mxfp4_hybrid"}}
    for section, values in override.items():
        for key, value in values.items():
            if key == "params":
                config.setdefault(section, {}).setdefault(key, {}).update(value)
            else:
                config.setdefault(section, {})[key] = value
    with pytest.raises(ConfigError, match="Hybrid FP4"):
        TrainingConfig.from_dict(config)


class _DenseSliceProducer:
    """Replayable canonical tiles backed by slices of one dense tensor."""

    replayable = True

    def __init__(self, gradient, tile_elements):
        self.shape = tuple(gradient.shape)
        self.device = gradient.device
        self.dtype = gradient.dtype
        self.max_tile_elements = tile_elements
        self._flat = gradient.detach().reshape(-1).contiguous()
        self.iterations = 0

    def iter_tiles(self):
        from mirai.core.training.objectives.fp4_training_recipe import CanonicalGradientTile

        self.iterations += 1
        numel = self._flat.numel()
        for start in range(0, numel, self.max_tile_elements):
            stop = min(numel, start + self.max_tile_elements)
            yield CanonicalGradientTile(start, self._flat[start:stop].clone())


def _produce_trusted_lrmoe_tiles(accumulator, producer):
    from mirai.core.training.objectives.fp4_training_recipe import (
        FP32GradientProducerRegistry,
        FP32GradientProducerTarget,
        _TRUSTED_LRMOE_MXFP4_PRODUCER,
    )

    producer._mxfp4_single_pass_token = _TRUSTED_LRMOE_MXFP4_PRODUCER
    parameter = nn.Parameter(torch.zeros(
        producer.shape, device=producer.device, dtype=producer.dtype,
    ))
    registry = FP32GradientProducerRegistry([
        FP32GradientProducerTarget(parameter, accumulator),
    ])
    registry.note_projection(parameter)
    ticket = registry.ticket_for(parameter)
    assert ticket is not None
    registry.produce(ticket, producer)


def test_triton_gradient_epilogue_policy_is_mxfp4_only():
    assert not FP32GradientAccumulator("mxfp4", RandomStreams(1), "p").triton_epilogue
    assert FP32GradientAccumulator(
        "mxfp4", RandomStreams(1), "p", triton_epilogue=True,
    ).triton_epilogue
    with pytest.raises(TypeError, match="boolean"):
        FP32GradientAccumulator(
            "mxfp4", RandomStreams(1), "p", triton_epilogue=1,
        )
    with pytest.raises(ValueError, match="requires MXFP4"):
        FP32GradientAccumulator("nvfp4", RandomStreams(1), "p", triton_epilogue=True)


def test_triton_gradient_epilogue_mock_matches_trusted_lrmoe_reference(monkeypatch):
    from mirai.core.training.objectives import fp4_gradient_epilogue_triton as triton_epilogue

    monkeypatch.setattr(fp4_recipe, "_GRADIENT_CHUNK_ELEMENTS", 64)
    calls = []

    def mocked_epilogue(rows, scale, draw, prior, *, valid):
        random = draw.tile(rows.shape, rows.device)
        calls.append((
            tuple(rows.shape), tuple(scale.shape), tuple(random.shape),
            None if prior is None else prior.clone(), valid,
        ))
        normalized = rows / scale[:, None]
        codes = fp4_recipe.stochastic_e2m1(normalized, random)
        decoded = (fp4_recipe._decode_e2m1(codes) * scale[:, None]).reshape(-1)[:valid]
        return decoded if prior is None else prior + decoded

    monkeypatch.setattr(triton_epilogue, "mxfp4_gradient_epilogue", mocked_epilogue)
    reference_streams = RandomStreams(941)
    reference = FP32GradientAccumulator("mxfp4", reference_streams, "lrmoe")
    fused_streams = RandomStreams(941)
    fused = FP32GradientAccumulator(
        "mxfp4", fused_streams, "lrmoe", triton_epilogue=True,
    )
    parts = [
        torch.linspace(-1.5, 2.1, 73),
        torch.cos(torch.arange(73, dtype=torch.float32) * 0.07),
    ]
    first_reference = None
    for index, part in enumerate(parts):
        reference.add(part)
        _produce_trusted_lrmoe_tiles(fused, _DenseSliceProducer(part, 17))
        assert torch.equal(fused.buffer.view(torch.int32), reference.buffer.view(torch.int32))
        assert fused.count == reference.count and not fused.overflow
        assert fused_streams.state_dict() == reference_streams.state_dict()
        if index == 0:
            first_reference = reference.buffer.clone()

    assert [call[0] for call in calls] == [(2, 32), (1, 32), (2, 32), (1, 32)]
    assert [call[1] for call in calls] == [(2,), (1,), (2,), (1,)]
    assert [call[2] for call in calls] == [(2, 32), (1, 32), (2, 32), (1, 32)]
    assert [call[4] for call in calls] == [64, 9, 64, 9]
    assert calls[0][3] is None and calls[1][3] is None
    assert torch.equal(calls[2][3], first_reference[:64])
    assert torch.equal(calls[3][3], first_reference[64:])


def test_triton_gradient_epilogue_is_not_used_for_dense_or_replay_paths(monkeypatch):
    from mirai.core.training.objectives import fp4_gradient_epilogue_triton as triton_epilogue

    calls = []
    monkeypatch.setattr(
        triton_epilogue,
        "mxfp4_gradient_epilogue",
        lambda *args, **kwargs: (calls.append((args, kwargs))
                                 or torch.zeros(kwargs["valid"], dtype=torch.float32)),
    )
    gradient = torch.linspace(-1, 1, 73)
    expected = FP32GradientAccumulator("mxfp4", RandomStreams(947), "lrmoe")
    dense = FP32GradientAccumulator(
        "mxfp4", RandomStreams(947), "lrmoe", triton_epilogue=True,
    )
    expected.add(gradient)
    dense.add(gradient)
    assert torch.equal(dense.buffer.view(torch.int32), expected.buffer.view(torch.int32))
    assert calls == []

    expected_tiles = FP32GradientAccumulator("mxfp4", RandomStreams(953), "lrmoe")
    replay = FP32GradientAccumulator(
        "mxfp4", RandomStreams(953), "lrmoe", triton_epilogue=True,
    )
    expected_tiles.add(gradient)
    producer = _DenseSliceProducer(gradient, 17)
    replay.add_tiles(producer)
    assert producer.iterations == 2
    assert torch.equal(replay.buffer.view(torch.int32), expected_tiles.buffer.view(torch.int32))
    assert calls == []


@pytest.mark.parametrize("failure", ["normalized_overflow", "unsupported_device"])
def test_triton_gradient_epilogue_failure_preserves_transaction(monkeypatch, failure):
    gradient = torch.linspace(-1, 1, 64)
    streams = RandomStreams(967)
    accumulator = FP32GradientAccumulator(
        "mxfp4", streams, "lrmoe", triton_epilogue=True,
    )
    accumulator.add(gradient * 0.25)
    saved_buffer = accumulator.buffer
    saved_values = saved_buffer.clone()
    saved_count = accumulator.count
    saved_state = streams.state_dict()
    saved_version = accumulator.transaction_version
    producer_gradient = torch.full((64,), 7.0) if failure == "normalized_overflow" else gradient

    if failure == "normalized_overflow":
        from mirai.core.training.objectives import fp4_gradient_epilogue_triton as triton_epilogue

        calls = []
        monkeypatch.setattr(
            fp4_recipe,
            "_gradient_scale_from_maxima",
            lambda maxima, _format: torch.ones_like(maxima),
        )
        monkeypatch.setattr(
            triton_epilogue,
            "mxfp4_gradient_epilogue",
            lambda *args, **kwargs: calls.append((args, kwargs)),
        )
        message = "stochastic FP4 input exceeds representable range"
        error = OverflowError
    else:
        from mirai.core.training.objectives import fp4_gradient_epilogue_triton as triton_epilogue

        # Exercise the real function's CPU device guard without requiring Triton.
        monkeypatch.setattr(triton_epilogue, "_torch", torch)
        monkeypatch.setattr(triton_epilogue, "_triton", object())
        message = "requires CUDA tensors"
        error = ValueError

    with pytest.raises(error, match=message):
        _produce_trusted_lrmoe_tiles(
            accumulator, _DenseSliceProducer(producer_gradient, 32),
        )

    assert accumulator.buffer is saved_buffer
    assert torch.equal(accumulator.buffer.view(torch.int32), saved_values.view(torch.int32))
    assert accumulator.count == saved_count and not accumulator.overflow
    assert accumulator.transaction_version == saved_version
    assert streams.state_dict() == saved_state
    if failure == "normalized_overflow":
        assert calls == []


def test_fused_mxfp4_multirow_launch_failure_rolls_back_whole_bank(monkeypatch):
    from mirai.core.training.objectives import fp4_gradient_epilogue_triton as epilogue

    gradient = torch.ones((2, 1, 32), dtype=torch.bfloat16)
    producer = _DenseSliceProducer(gradient, 32)
    producer.prepare_mxfp4_fused = lambda: ({0: None, 1: None}, frozenset({0, 1}))
    operands = (torch.ones((2, 32), dtype=torch.bfloat16),
                torch.ones((2, 1), dtype=torch.bfloat16))
    producer.mxfp4_fused_block_operands = lambda expert: operands
    launches = []

    def launch(x, dy, scale_lut, random, prior, output):
        launches.append((random.offset, prior.clone()))
        if len(launches) == 2:
            raise RuntimeError("second expert launch failed")
        output.fill_(123.0)
        return output

    from mirai.core.training.objectives import fp4_training_recipe as recipe_module

    monkeypatch.setattr(epilogue, "mxfp4_dw_fused_block_epilogue", launch)
    monkeypatch.setattr(
        recipe_module,
        "_mxfp4_bf16_scale_lut",
        lambda device: torch.ones((1 << 15,), device=device, dtype=torch.float32),
    )
    streams = RandomStreams(961)
    accumulator = FP32GradientAccumulator("mxfp4", streams, "lrmoe", triton_epilogue=True)
    accumulator.add(gradient)
    prior = accumulator.buffer
    values = prior.clone()
    state = streams.state_dict()
    version = accumulator.transaction_version
    with pytest.raises(RuntimeError, match="second expert launch failed"):
        _produce_trusted_lrmoe_tiles(accumulator, producer)

    assert len(launches) == 2 and producer.iterations == 0
    assert accumulator.buffer is prior and torch.equal(prior, values)
    assert accumulator.transaction_version == version
    assert streams.state_dict() == state


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("shape", [(19, 35), (3, 5, 11)])
def test_canonical_tile_accumulation_bitwise_matches_dense_reference(format, shape):
    from mirai.core.training.objectives.fp4_training_recipe import FP32GradientAccumulator

    generator = torch.Generator().manual_seed(17)
    parts = [torch.randn(shape, generator=generator) * scale for scale in (1.0, -0.125, 0.03125)]
    tile_elements = max(1, math.prod(shape) // 5 + 1)
    reference_streams = RandomStreams(91)
    reference = FP32GradientAccumulator(format, reference_streams, "p")
    tiled_streams = RandomStreams(91)
    tiled = FP32GradientAccumulator(format, tiled_streams, "p")
    for part in parts:
        reference.add(part)
        producer = _DenseSliceProducer(part, tile_elements)
        tiled.add_tiles(producer)
        assert producer.iterations == 2
        assert torch.equal(tiled.buffer.view(torch.int32), reference.buffer.view(torch.int32))
        assert tiled.count == reference.count and not tiled.overflow
    assert tiled_streams.state_dict() == reference_streams.state_dict()


@pytest.mark.parametrize(("format", "iterations"), [("mxfp4", 1), ("nvfp4", 2)])
def test_trusted_lrmoe_tiles_match_dense_reference_with_format_specific_pass_count(format, iterations):
    shape = (3, 5, 37)
    generator = torch.Generator().manual_seed(307)
    parts = [torch.randn(shape, generator=generator) * scale for scale in (0.25, -0.5, 0.125)]
    reference_streams = RandomStreams(719)
    reference = FP32GradientAccumulator(format, reference_streams, "lrmoe")
    tiled_streams = RandomStreams(719)
    tiled = FP32GradientAccumulator(format, tiled_streams, "lrmoe")
    for part in parts:
        reference.add(part)
        producer = _DenseSliceProducer(part, 47)
        _produce_trusted_lrmoe_tiles(tiled, producer)
        assert producer.iterations == iterations
        assert torch.equal(tiled.buffer.view(torch.int32), reference.buffer.view(torch.int32))
        assert tiled.count == reference.count and not tiled.overflow
        assert tiled_streams.state_dict() == reference_streams.state_dict()


@pytest.mark.parametrize("failure", ["nonfinite", "partial", "exception"])
def test_trusted_lrmoe_mxfp4_failure_preserves_transaction_and_stream(failure):
    from mirai.core.training.objectives.fp4_training_recipe import CanonicalGradientTile

    gradient = torch.linspace(-1, 1, 4 * 32)
    streams = RandomStreams(811)
    accumulator = FP32GradientAccumulator("mxfp4", streams, "lrmoe")
    accumulator.add(gradient * 0.25)
    saved_buffer = accumulator.buffer
    saved_values = saved_buffer.clone()
    saved_state = streams.state_dict()
    saved_version = accumulator.transaction_version

    if failure == "nonfinite":
        bad = gradient.clone()
        bad[-1] = float("nan")
        producer = _DenseSliceProducer(bad, 32)
    elif failure == "partial":
        class PartialProducer(_DenseSliceProducer):
            def iter_tiles(self):
                self.iterations += 1
                yield CanonicalGradientTile(0, self._flat[:32].clone())

        producer = PartialProducer(gradient, 32)
    else:
        class RaisingProducer(_DenseSliceProducer):
            def iter_tiles(self):
                self.iterations += 1
                yield CanonicalGradientTile(0, self._flat[:32].clone())
                raise RuntimeError("LRMoE tile producer failed")

        producer = RaisingProducer(gradient, 32)

    if failure == "nonfinite":
        _produce_trusted_lrmoe_tiles(accumulator, producer)
        assert accumulator.buffer is None and accumulator.count == 0 and accumulator.overflow
        assert accumulator.transaction_version == saved_version + 1
    else:
        message = "ended before covering" if failure == "partial" else "producer failed"
        error = ValueError if failure == "partial" else RuntimeError
        with pytest.raises(error, match=message):
            _produce_trusted_lrmoe_tiles(accumulator, producer)
        assert accumulator.buffer is saved_buffer
        assert torch.equal(accumulator.buffer.view(torch.int32), saved_values.view(torch.int32))
        assert accumulator.count == 1 and not accumulator.overflow
        assert accumulator.transaction_version == saved_version
    assert producer.iterations == 1
    assert streams.state_dict() == saved_state


def test_trusted_lrmoe_mxfp4_overflow_does_not_commit_draw():
    gradient = torch.full((64,), 2.3e38, dtype=torch.float32)
    streams = RandomStreams(823)
    accumulator = FP32GradientAccumulator("mxfp4", streams, "lrmoe")
    accumulator.buffer = torch.full_like(gradient, 2.0e38)
    accumulator.count = 1
    accumulator._state_changed()
    saved_version = accumulator.transaction_version

    _produce_trusted_lrmoe_tiles(accumulator, _DenseSliceProducer(gradient, 32))

    assert accumulator.buffer is None and accumulator.count == 0 and accumulator.overflow
    assert accumulator.transaction_version == saved_version + 2
    assert streams.state_dict()["counters"] == {}


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("chunk_rows", [1, 2])
def test_canonical_chunks_reassemble_fragmented_tiles_and_match_dense(monkeypatch, format, dtype, chunk_rows):
    from mirai.core.training.objectives.fp4_training_recipe import CanonicalGradientTile

    size = 32 if format == "mxfp4" else 16
    cap = 1 if chunk_rows == 1 else 2 * size + 1
    monkeypatch.setattr(fp4_recipe, "_GRADIENT_CHUNK_ELEMENTS", cap)
    first = torch.linspace(-1, 1, 7 * size + 3).reshape(1, -1).to(dtype)
    first[:, 2 * size:3 * size] = 0
    first[:, -3:] = torch.tensor([-2.7, 0.4, 3.2], dtype=dtype)
    parts = [first, first.flip(-1) * -0.25]
    reference_streams = RandomStreams(391)
    expected = []
    running = None
    for part in parts:
        decoded = quantize_gradient(part, reference_streams, format=format, stream="p")
        running = decoded if running is None else running + decoded
        expected.append(running.clone())

    class FragmentProducer(_DenseSliceProducer):
        def __init__(self, gradient):
            super().__init__(gradient, 2 * size)

        def iter_tiles(self):
            self.iterations += 1
            lengths = (3, size + 5, 1, size - 2, 2 * size - 3, 5)
            if self.iterations == 2:
                lengths = lengths[::-1]
            start = 0
            index = 0
            while start < self._flat.numel():
                stop = min(start + lengths[index % len(lengths)], self._flat.numel())
                yield CanonicalGradientTile(start, self._flat[start:stop].clone())
                start = stop
                index += 1

    snapshots = []
    original_reader = fp4_recipe._iter_canonical_chunks

    def observe_chunks(*args, **kwargs):
        for block, valid, rows in original_reader(*args, **kwargs):
            snapshots.append((block, valid, rows.clone(), rows.data_ptr()))
            yield block, valid, rows

    monkeypatch.setattr(fp4_recipe, "_iter_canonical_chunks", observe_chunks)
    shapes = []
    original_round = fp4_recipe.stochastic_e2m1

    def observe_round(values, random):
        shapes.append((tuple(values.shape), tuple(random.shape)))
        return original_round(values, random)

    monkeypatch.setattr(fp4_recipe, "stochastic_e2m1", observe_round)
    streams = RandomStreams(391)
    draws = []
    original_uniform = streams.uniform

    def observe_uniform(shape, **kwargs):
        draws.append(tuple(shape))
        return original_uniform(shape, **kwargs)

    monkeypatch.setattr(streams, "uniform", observe_uniform)
    accumulator = FP32GradientAccumulator(format, streams, "p")
    for index, part in enumerate(parts):
        producer = FragmentProducer(part)
        accumulator.add_tiles(producer)
        assert producer.iterations == 2
        assert torch.equal(accumulator.buffer.view(torch.int32), expected[index].view(torch.int32))
        chunks_per_pass = 8 // chunk_rows
        start = index * 2 * chunks_per_pass
        for pass_index in range(2):
            begin = start + pass_index * chunks_per_pass
            chunks = snapshots[begin:begin + chunks_per_pass]
            assert [chunk[0] for chunk in chunks] == list(range(0, 8, chunk_rows))
            assert [chunk[1] for chunk in chunks] == [
                min(chunk_rows * size, part.numel() - block * size)
                for block in range(0, 8, chunk_rows)
            ]
            assert all(tuple(chunk[2].shape) == (chunk_rows, size) for chunk in chunks)
            rebuilt = torch.cat([rows.reshape(-1)[:valid] for _, valid, rows, _ in chunks])
            assert torch.equal(rebuilt, part.reshape(-1).float())
            assert torch.count_nonzero(chunks[-1][2].reshape(-1)[chunks[-1][1]:]) == 0
        assert len({chunk[3] for chunk in snapshots[start:start + 2 * chunks_per_pass]}) == 1
    assert shapes == [((chunk_rows, size), (chunk_rows, size))] * (2 * chunks_per_pass)
    assert draws == []
    assert streams.state_dict() == reference_streams.state_dict()


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize(("dtype", "bad_value"), [
    (torch.float32, float("nan")), (torch.float32, float("inf")), (torch.float64, 1e100),
])
def test_canonical_first_pass_overflow_does_not_consume_random(monkeypatch, format, dtype, bad_value):
    size = 32 if format == "mxfp4" else 16
    monkeypatch.setattr(fp4_recipe, "_GRADIENT_CHUNK_ELEMENTS", 2 * size)
    gradient = torch.linspace(-1, 1, 6 * size + 5)
    streams = RandomStreams(51)
    accumulator = FP32GradientAccumulator(format, streams, "p")
    accumulator.add_tiles(_DenseSliceProducer(gradient, size + 3))
    saved_state = streams.state_dict()
    saved_version = accumulator.transaction_version
    bad = gradient.to(dtype=dtype)
    bad[-1] = bad_value
    accumulator.add_tiles(_DenseSliceProducer(bad, size + 3))
    assert accumulator.buffer is None and accumulator.count == 0 and accumulator.overflow
    assert accumulator.transaction_version == saved_version + 1
    assert streams.state_dict() == saved_state


def test_canonical_first_pass_validates_coverage_after_nonfinite(monkeypatch):
    from mirai.core.training.objectives.fp4_training_recipe import CanonicalGradientTile

    monkeypatch.setattr(fp4_recipe, "_GRADIENT_CHUNK_ELEMENTS", 64)
    gradient = torch.linspace(-1, 1, 70)
    streams = RandomStreams(12)
    accumulator = FP32GradientAccumulator("mxfp4", streams, "p")
    accumulator.add_tiles(_DenseSliceProducer(gradient, 70))
    saved_buffer = accumulator.buffer
    saved_values = saved_buffer.clone()
    saved_state = streams.state_dict()
    saved_version = accumulator.transaction_version

    class GapAfterNonfinite(_DenseSliceProducer):
        def iter_tiles(self):
            yield CanonicalGradientTile(0, torch.tensor([float("nan")]))
            yield CanonicalGradientTile(2, self._flat[2:].clone())

    with pytest.raises(ValueError, match="row-major order"):
        accumulator.add_tiles(GapAfterNonfinite(gradient, 70))
    assert accumulator.buffer is saved_buffer and torch.equal(accumulator.buffer, saved_values)
    assert accumulator.count == 1 and not accumulator.overflow
    assert accumulator.transaction_version == saved_version and streams.state_dict() == saved_state


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("failure", ["maximum", "nonfinite", "metadata"])
def test_canonical_late_replay_failure_preserves_transaction(monkeypatch, format, failure):
    from mirai.core.training.objectives.fp4_training_recipe import CanonicalGradientTile

    size = 32 if format == "mxfp4" else 16
    monkeypatch.setattr(fp4_recipe, "_GRADIENT_CHUNK_ELEMENTS", 2 * size)
    gradient = torch.arange(1, 6 * size + 6, dtype=torch.float32) / (6 * size + 5)
    streams = RandomStreams(71)
    accumulator = FP32GradientAccumulator(format, streams, "p")
    accumulator.add_tiles(_DenseSliceProducer(gradient * 0.5, size + 3))
    saved_buffer = accumulator.buffer
    saved_values = saved_buffer.clone()
    saved_version = accumulator.transaction_version
    saved_state = streams.state_dict()
    draws = []
    original_uniform = streams.uniform

    def observe_uniform(shape, **kwargs):
        draws.append(tuple(shape))
        return original_uniform(shape, **kwargs)

    monkeypatch.setattr(streams, "uniform", observe_uniform)
    rounded = []
    original_round = fp4_recipe.stochastic_e2m1

    def observe_round(values, random):
        rounded.append(tuple(values.shape))
        return original_round(values, random)

    monkeypatch.setattr(fp4_recipe, "stochastic_e2m1", observe_round)

    class LateDivergingProducer(_DenseSliceProducer):
        def iter_tiles(self):
            self.iterations += 1
            for start in range(0, self._flat.numel(), self.max_tile_elements):
                stop = min(start + self.max_tile_elements, self._flat.numel())
                values = self._flat[start:stop].clone()
                if self.iterations == 2 and stop == self._flat.numel():
                    if failure == "maximum":
                        values[-1] *= 2
                    elif failure == "nonfinite":
                        values[-1] = float("inf")
                yield CanonicalGradientTile(start, values)
            if self.iterations == 2 and failure == "metadata":
                self.max_tile_elements += 1

    error = ValueError if failure == "metadata" else RuntimeError
    message = "metadata changed" if failure == "metadata" else "replay diverged"
    with pytest.raises(error, match=message):
        accumulator.add_tiles(LateDivergingProducer(gradient, size + 3))
    assert accumulator.buffer is saved_buffer
    assert torch.equal(accumulator.buffer.view(torch.int32), saved_values.view(torch.int32))
    assert accumulator.count == 1 and not accumulator.overflow
    assert accumulator.transaction_version == saved_version
    assert streams.state_dict() == saved_state
    assert draws == []
    assert rounded == ([(2, size)] * 3 + ([(1, size)] if failure == "metadata" else []))


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_canonical_tile_producer_validates_coverage_dtype_and_replay(format):
    from mirai.core.training.objectives.fp4_training_recipe import (
        CanonicalGradientTile, FP32GradientAccumulator,
    )

    gradient = torch.linspace(-1, 1, 70)
    streams = RandomStreams(3)
    accumulator = FP32GradientAccumulator(format, streams, "p")

    class GapProducer(_DenseSliceProducer):
        def iter_tiles(self):
            yield CanonicalGradientTile(0, self._flat[:16].clone())
            yield CanonicalGradientTile(32, self._flat[32:48].clone())

    with pytest.raises(ValueError, match="row-major order"):
        accumulator.add_tiles(GapProducer(gradient, 64))

    class OverflowingTileProducer(_DenseSliceProducer):
        def iter_tiles(self):
            yield CanonicalGradientTile(0, self._flat[:70].clone())

    with pytest.raises(ValueError, match="tile payload|tile bound"):
        accumulator.add_tiles(OverflowingTileProducer(gradient, 32))

    class DivergingProducer(_DenseSliceProducer):
        def iter_tiles(self):
            self.iterations += 1
            scale = 1.0 if self.iterations == 1 else 2.0
            for start in range(0, self._flat.numel(), 32):
                stop = min(self._flat.numel(), start + 32)
                yield CanonicalGradientTile(start, self._flat[start:stop].clone() * scale)

    with pytest.raises(RuntimeError, match="replay diverged"):
        accumulator.add_tiles(DivergingProducer(gradient, 32))
    assert accumulator.buffer is None and accumulator.count == 0 and not accumulator.overflow

    class NonReplayable(_DenseSliceProducer):
        replayable = False

    with pytest.raises(ValueError, match="replayable"):
        accumulator.add_tiles(NonReplayable(gradient, 32))


def test_fp32_producer_registry_enforces_single_use_ticket_state_and_close():
    from mirai.core.training.objectives.fp4_training_recipe import (
        FP32GradientAccumulator,
        FP32GradientProducerRegistry,
        FP32GradientProducerTarget,
        active_fp32_gradient_producer_registry,
    )

    first = nn.Parameter(torch.zeros(4))
    second = nn.Parameter(torch.zeros(4))
    other = nn.Parameter(torch.zeros(4))
    accumulators = [FP32GradientAccumulator("mxfp4", RandomStreams(5), name)
                    for name in ("a", "b")]
    targets = [FP32GradientProducerTarget(first, accumulators[0]),
               FP32GradientProducerTarget(second, accumulators[1])]
    registry = FP32GradientProducerRegistry(targets)
    with active_fp32_gradient_producer_registry(registry) as active:
        assert active is registry
        assert registry.ticket_for(first) is None
        registry.note_projection(first)
        registry.note_projection(first)
        registry.note_projection(second)
        assert registry.ticket_for(first) is None
    assert not registry.open
    ticket = registry.ticket_for(second)
    assert ticket is not None
    assert registry.ticket_for(other) is None
    gradient = torch.linspace(-1, 1, 4)
    producer = _DenseSliceProducer(gradient, 2)
    registry.produce(ticket, producer)
    assert producer.iterations == 2
    assert accumulators[0].count == 0 and accumulators[1].count == 1
    with pytest.raises(RuntimeError, match="one contribution"):
        registry.produce(registry.ticket_for(second), _DenseSliceProducer(gradient, 2))
    versioned = registry.ticket_for(second)
    assert versioned is not None
    accumulators[1].commit(second)
    second.grad = None
    with pytest.raises(RuntimeError, match="stale"):
        registry.produce(versioned, _DenseSliceProducer(gradient, 2))
    with pytest.raises(RuntimeError, match="empty or overflowed"):
        accumulators[0].commit(first)
    with pytest.raises(ValueError, match="typed and open"):
        with active_fp32_gradient_producer_registry(registry):
            pass


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("dense_source", ["backward", "callback"])
def test_fp4_producer_and_dense_gradient_fail_before_harvest(monkeypatch, format, dense_source):
    from mirai.core.training.objectives.fp4_training_recipe import (
        FP32GradientAccumulator,
        current_fp32_gradient_producer_registry,
    )

    first = nn.Parameter(torch.ones(8))
    second = nn.Parameter(torch.ones(8))
    discarded = []
    original_discard = FP32GradientAccumulator.discard

    def record_discard(accumulator):
        discarded.append((accumulator.count, accumulator.buffer is not None))
        original_discard(accumulator)

    monkeypatch.setattr(FP32GradientAccumulator, "discard", record_discard)

    class ProducerWithBypass(torch.autograd.Function):
        @staticmethod
        def forward(ctx, weight):
            ctx.weight = weight
            ctx.registry = current_fp32_gradient_producer_registry()
            ctx.registry.note_projection(weight)
            return weight.sum()

        @staticmethod
        def backward(ctx, grad_output):
            gradient = torch.ones_like(ctx.weight) * grad_output
            ticket = ctx.registry.ticket_for(ctx.weight)
            assert ticket is not None
            ctx.registry.produce(ticket, _DenseSliceProducer(gradient, 4))
            return gradient if dense_source == "backward" else None

    config = SimpleNamespace(training=SimpleNamespace(fp4_training_recipe=f"{format}_grad"))

    def compute(batch):
        contribution = second.sum() if batch["index"] == 0 else ProducerWithBypass.apply(second)
        loss = first.sum() + contribution
        return TrainingLossResult(loss, loss.detach(), [], [], [], [], [], diagnostics={})

    callbacks = []

    def after_backward(_loss):
        callbacks.append(None)
        if dense_source == "callback" and len(callbacks) == 2:
            second.grad = torch.ones_like(second)

    with pytest.raises(RuntimeError, match="sole ownership"):
        accumulate_training_gradients(
            trainer=SimpleNamespace(config=config, compute_loss_result=compute),
            grad_accum=2, build_batch=lambda index: {"index": index},
            params=[first, second], gradient_cpu_offload=False, fp4_seed=71,
            on_backward_completed=after_backward,
        )
    assert len(callbacks) == 2
    assert discarded == [(1, True), (2, True)]
    assert first.grad is None and second.grad is None


def test_lrmoe_selected_expert_config_admits_only_fp4_accumulator_modes():
    base = {"model": {"params": {"moe_expert_backend": "loop"}},
            "adapter": {"type": "selected_expert"},
            "optimizer": {"type": "selected_expert_adamw", "selected_expert_ids": [1]},
            "training": {
                "backward_compaction_mode": "lrmoe",
                "gradient_checkpointing": "off",
            }}
    for mode in ("mxfp4_grad", "nvfp4_grad"):
        payload = copy.deepcopy(base)
        payload["training"]["fp4_training_recipe"] = mode
        config = TrainingConfig.from_dict(payload)
        assert config.training.fp4_training_recipe == mode
    for mode in ("mxfp4_hybrid", "nvfp4_hybrid"):
        payload = copy.deepcopy(base)
        payload["training"]["fp4_training_recipe"] = mode
        with pytest.raises(ConfigError, match="no competing execution or offload policy"):
            TrainingConfig.from_dict(payload)


@pytest.mark.parametrize("power", [-10, -20])
def test_mxfp4_nextafter_scale_covers_finite_maximum(power):
    boundary = torch.tensor(6. * 2. ** power)
    above = torch.nextafter(boundary, torch.tensor(float("inf")))
    scale = fp4_recipe._gradient_scale_from_maxima(torch.stack([boundary, above]), "mxfp4")
    assert scale.tolist() == [2. ** power, 2. ** (power + 1)]
    accumulator = FP32GradientAccumulator("mxfp4", RandomStreams(9), "p")
    accumulator.add(above.expand(32))
    assert torch.isfinite(accumulator.buffer).all()


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_philox_resume_offsets_and_in_place_window(monkeypatch, format):
    from mirai.core.training.optim.philox_adamw import _philox_words

    monkeypatch.setattr(fp4_recipe, "_GRADIENT_CHUNK_ELEMENTS", 64)
    gradient = torch.linspace(-1, 1, 309)
    streams = RandomStreams(0x87654321)
    draw = streams.preview("parameter.7")
    offsets = torch.arange(2 ** 32 - 3, 2 ** 32 + 5)
    words, _ = _philox_words(offsets, 0, draw.key)
    assert torch.equal(draw.at(int(offsets[0])).tile((8,), "cpu"), (words >> 8).float() / 2 ** 24)
    sizes = []
    tile = fp4_recipe.PhiloxDraw.tile

    def observe(self, shape, device):
        sizes.append(math.prod(shape))
        return tile(self, shape, device)

    monkeypatch.setattr(fp4_recipe.PhiloxDraw, "tile", observe)
    monkeypatch.setattr(torch, "rand", lambda *a, **k: pytest.fail("unexpected generator draw"))
    acc = FP32GradientAccumulator(format, streams, "parameter.7")
    streams.microbatch = 0
    acc.add(gradient)
    ptr = acc.buffer.data_ptr()
    first = acc.buffer.clone()
    state = streams.state_dict()
    assert state["rng_version"] == 2
    resumed = RandomStreams.from_state_dict(state)
    streams.microbatch = 1
    acc.add(gradient)
    assert acc.buffer.data_ptr() == ptr
    replay = quantize_gradient(gradient, resumed, format=format, stream="parameter.7")
    assert not torch.equal(replay, first)
    assert torch.equal(acc.buffer, first + replay)
    assert streams.state_dict() == resumed.state_dict()
    assert sizes and max(sizes) == 64
    for legacy in ({"version": 1, "seed": 3, "counters": {}}, dict(state, rng_version=1)):
        with pytest.raises(ValueError, match="rng_version=2"):
            RandomStreams.from_state_dict(legacy)


def test_fp4_training_checkpoint_requires_philox_version():
    import random
    from mirai.core.training.lifecycle.session_state import build_checkpoint_payload, init_training_run_state
    from mirai.core.training.lifecycle.resume_validation import validate_resume_checkpoint_compatibility

    config = TrainingConfig.from_dict({"training": {"fp4_training_recipe": "mxfp4_grad"}})
    trainer = SimpleNamespace(state_dict=dict, strategy=SimpleNamespace(get_checkpoint_metadata=dict))
    payload = build_checkpoint_payload(
        step=7, trainer=trainer, optimizer=trainer, scheduler=trainer, rng=random.Random(44),
        state=init_training_run_state(trainer=trainer, config=config), config=config, manifest_sha256="fixture",
    )
    assert payload["rng_version"] == 2
    payload.update(optimizer_identity={}, runtime_overrides={})
    kwargs = dict(config=config, resume_path="fixture", dataset_snapshot_id="", cache_snapshot_id="",
                  model_snapshot_id="")
    assert validate_resume_checkpoint_compatibility(payload=payload, **kwargs).checkpoint_global_step == 7
    for version in (1, 3, 2.0, None):
        with pytest.raises(ValueError, match="rng_version=2"):
            validate_resume_checkpoint_compatibility(payload=dict(payload, rng_version=version), **kwargs)
    del payload["rng_version"]
    with pytest.raises(ValueError, match="rng_version=2"):
        validate_resume_checkpoint_compatibility(payload=payload, **kwargs)
