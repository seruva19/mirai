"""CPU contracts for portable FP4 recipes and teacher-forced QAD."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.training.objectives.engine import TrainingLossResult
from mirai.core.training.objectives.fp4_training_recipe import (
    AltoDeoscillation,
    FP32GradientAccumulator,
    RandomStreams,
    TheseusQAD,
    hybrid_fp4_linear,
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


def test_fp4_config_is_default_off_and_rejects_unsupported_combinations():
    assert TrainingConfig.from_dict({}).training.fp4_training_recipe == "off"
    cfg = TrainingConfig.from_dict({"training": {"fp4_training_recipe": "mxfp4_grad"}})
    assert cfg.training.fp4_training_recipe == "mxfp4_grad"
    with pytest.raises(ConfigError, match="requires deferred"):
        TrainingConfig.from_dict({"training": {"fp4_training_recipe": "nvfp4_grad",
                                               "gradient_cpu_offload": True}})
    with pytest.raises(ConfigError, match="must be off"):
        TrainingConfig.from_dict({"training": {"fp4_training_recipe": "unknown"}})
