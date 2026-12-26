from __future__ import annotations

import unittest

from mirai.config.schema import ModelConfig, ModelParams, StrategyConfig, TrainingConfig, TrainingSection
from mirai.core.builtins import register_builtin_components
from mirai.core.parity.gradient_harness import run_gradient_harness
from mirai.core.training.optim.gradients import PendingGradientOffload, _pack_sparse_gradient, offload_gradients_to_cpu

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class GradientHarnessTests(unittest.TestCase):
    def test_zero_bitmap_maps_every_byte_pattern_and_pads_tail(self) -> None:
        from mirai.core.training.residency.zero_bitpack import pack_zero_bitmap, unpack_zero_bitmap

        patterns = torch.arange(256, dtype=torch.int16)
        lanes = ((patterns[:, None] >> torch.arange(8)) & 1).flatten().to(torch.int8)
        values = torch.cat((lanes, torch.tensor([1, 0, 1], dtype=torch.int8)))
        stored, mask = pack_zero_bitmap(values)
        torch.testing.assert_close(mask, torch.cat((patterns.to(torch.uint8), torch.tensor([5], dtype=torch.uint8))))
        torch.testing.assert_close(unpack_zero_bitmap(stored, mask, values.shape, dtype=torch.int8), values)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_sparse_gradient_bitpacking_preserves_bits_and_skips_dense_payloads(self) -> None:
        grad = torch.zeros(16385, device="cuda", dtype=torch.float32)
        grad[::32] = 0.75
        grad[3] = -0.0
        grad[-1] = float("nan")
        packed = _pack_sparse_gradient(grad)
        self.assertIsNotNone(packed.mask)
        self.assertLess(packed.values.nbytes + packed.mask.nbytes, grad.nbytes)
        self.assertIsNone(_pack_sparse_gradient(torch.ones_like(grad)).mask)

        parameter = torch.nn.Parameter(torch.empty_like(grad))
        parameter.grad = grad
        transfers = PendingGradientOffload(bitpack=True)
        self.assertEqual(offload_gradients_to_cpu([parameter], pending=transfers), 1)
        transfers.finish()
        torch.testing.assert_close(parameter._mirai_cpu_grad.view(torch.int32), grad.cpu().view(torch.int32), rtol=0, atol=0)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_cuda_gradient_offload_drains_previous_microbatch_in_order(self) -> None:
        parameter = torch.nn.Parameter(torch.ones(5, device="cuda", dtype=torch.bfloat16))
        transfers = PendingGradientOffload()
        (parameter * 2).sum().backward()
        self.assertEqual(offload_gradients_to_cpu([parameter], pending=transfers), 1)
        self.assertIsNone(parameter.grad)
        self.assertFalse(hasattr(parameter, "_mirai_cpu_grad"))

        (parameter * 3).sum().backward()
        transfers.finish()
        self.assertEqual(offload_gradients_to_cpu([parameter], pending=transfers), 1)
        transfers.finish()
        transfers.finish()
        self.assertIsNone(parameter.grad)
        self.assertFalse(parameter._mirai_cpu_grad.is_pinned())
        torch.testing.assert_close(parameter._mirai_cpu_grad, torch.full((5,), 5.0), rtol=0, atol=0)

    def test_cpu_gradient_offload_accumulates_each_microbatch_once(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        (parameter * 2.0).backward()
        offload_gradients_to_cpu([parameter])
        self.assertIsNone(parameter.grad)
        (parameter * 3.0).backward()
        offload_gradients_to_cpu([parameter])
        torch.testing.assert_close(
            parameter._mirai_cpu_grad,  # type: ignore[attr-defined]
            torch.tensor(5.0),
        )

    def test_parameter_deltas_are_deterministic(self) -> None:
        register_builtin_components()
        cfg = TrainingConfig(
            preset=None,
            model=ModelConfig(
                type="sparse_moe_test",
                path="./models/sparse_moe_test",
                dtype="bf16",
                attention_backend="auto",
                params=ModelParams(variant="tiny-video", flow_shift=3.0, vae_chunk_size=16),
            ),
            strategy=StrategyConfig(type="text_to_video", params={}),
            training=TrainingSection(
                seed=99,
                batch_size=2,
                gradient_accumulation=1,
                max_steps=8,
                loss_function="mse",
                loss_weighting="uniform",
                min_snr_gamma=5.0,
                timestep_eps=1e-5,
            ),
        )
        first = run_gradient_harness(cfg, steps=8)
        second = run_gradient_harness(cfg, steps=8)

        self.assertEqual(first.steps, 8)
        self.assertEqual(first.param_deltas.keys(), second.param_deltas.keys())
        changed = []
        for key in first.param_deltas:
            self.assertAlmostEqual(first.param_deltas[key], second.param_deltas[key], places=10)
            changed.append(first.param_deltas[key] > 0.0)
        self.assertTrue(any(changed))


def test_grouped_gradient_reductions():
    from torch.utils._python_dispatch import TorchDispatchMode
    from mirai.core.training.optim.gradients import (
        clip_grad_norm_with_offload, compute_grad_norm_with_offload, has_non_finite_gradients,
    )

    class ScalarCounter(TorchDispatchMode):
        reads = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                self.reads += 1
            return func(*args, **(kwargs or {}))

    params = []
    for i in range(256):
        grad = torch.arange(1, i % 7 + 3, dtype=(torch.float32, torch.bfloat16)[i % 2])
        param = torch.nn.Parameter(torch.zeros_like(grad))
        param.grad = grad
        params.append(param)
    expected = torch.cat([p.grad.double() for p in params]).norm().item()
    counter = ScalarCounter()
    with counter:
        assert not has_non_finite_gradients(params)
        norm = compute_grad_norm_with_offload(iter(params))
        clipped = clip_grad_norm_with_offload(params, max_norm=2.0)
    assert counter.reads == 3
    assert abs(norm - expected) < 1e-10 and clipped == norm
    for p in params:
        original = torch.arange(1, p.numel() + 1, dtype=torch.float64)
        torch.testing.assert_close(p.grad, (original * (2 / (expected + 1e-6))).to(p.dtype))
    for bad in (float("inf"), float("nan")):
        params[-1].grad[0] = bad
        assert has_non_finite_gradients(params)


def test_grouped_gradient_extremes_and_sparse():
    from mirai.core.training.optim.gradients import (
        clip_grad_norm_with_offload, compute_grad_norm_with_offload, has_non_finite_gradients,
    )

    p = torch.nn.Parameter(torch.zeros(2))
    assert compute_grad_norm_with_offload([p]) == 0 and not has_non_finite_gradients([])
    for size in (1e20, 1e30):
        p.grad = torch.tensor([3 * size, 4 * size])
        expected = p.grad.double().norm().item()
        assert not has_non_finite_gradients([p])
        assert abs(clip_grad_norm_with_offload([p], max_norm=5) / expected - 1) < 1e-12
        torch.testing.assert_close(p.grad, torch.tensor([3., 4.]))
    p.grad = None
    p._mirai_cpu_grad = torch.tensor([3., 4.])
    q = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
    q.grad = torch.tensor([12.], dtype=q.dtype)
    assert clip_grad_norm_with_offload([p, q], max_norm=6.5) == 13
    torch.testing.assert_close(p._mirai_cpu_grad, torch.tensor([1.5, 2.]))
    assert q.grad.item() == 6
    del p._mirai_cpu_grad
    p.grad = torch.sparse_coo_tensor([[0, 0, 1]], [1., 2., 4.], (2,))
    assert clip_grad_norm_with_offload([p], max_norm=2.5) == 5
    torch.testing.assert_close(p.grad.to_dense(), torch.tensor([1.5, 2.]))


def test_pinned_slots_reused_across_microbatches(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from mirai.core.training.optim import gradients

    allocations = []
    empty = torch.empty

    def allocate(*args, **kwargs):
        if kwargs.pop("pin_memory", False):
            allocations.append(args)
        return empty(*args, **kwargs)

    stream = Mock()
    monkeypatch.setattr(gradients, "training_cuda_copy_streams", lambda device: (stream, None))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    monkeypatch.setattr(torch, "empty", allocate)
    p = torch.nn.Parameter(torch.zeros(3))
    transfers = PendingGradientOffload()
    for i in range(16):
        assert transfers.submit(p, torch.full((3,), i, dtype=torch.bfloat16))
        transfers.finish()
    assert len(allocations) == 1
    torch.testing.assert_close(p._mirai_cpu_grad, torch.full((3,), 120.))


if __name__ == "__main__":
    unittest.main()
