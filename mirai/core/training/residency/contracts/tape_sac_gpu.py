"""Leased-GPU full-step peak and gradient probe for TapeSAC."""

from __future__ import annotations

import unittest

import torch

from mirai.core.training.residency.tape_sac import TapeSACController


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TapeSACGPUContract(unittest.TestCase):
    def test_full_step_peak_and_gradients(self):
        device = torch.device("cuda")
        torch.manual_seed(23)
        x = torch.randn(1024, 1024, device=device, requires_grad=True)
        adapter = torch.nn.Linear(1, 1, bias=False, device=device)
        budget = 64 * 1024**2
        controller = TapeSACController(budget)

        def forward():
            loss = None
            for index in range(12):
                activation = torch.sin(x * adapter.weight.view(()) + float(index))
                term = activation.square().mean()
                loss = term if loss is None else loss + term
            return loss

        def run(use_tape):
            x.grad = None
            adapter.weight.grad = None
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            if use_tape:
                with controller.context((x,), adapter) as tape:
                    loss = forward()
                    tape.set_output(loss)
            else:
                loss = forward()
            loss.backward()
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            return (peak, loss.detach().cpu(), x.grad.detach().cpu(),
                    adapter.weight.grad.detach().cpu())

        baseline = run(False)
        run(True)  # Profiles this bucket without discarding its saved tensors.
        candidate = run(True)
        plan = next(iter(controller.plans.values()))
        self.assertTrue(plan.recompute_slots)
        self.assertLessEqual(plan.mandatory_bytes + plan.retained_bytes + plan.transient_bytes, budget)
        self.assertLess(candidate[0], baseline[0], (baseline[0], candidate[0]))
        for observed, expected in zip(candidate[1:], baseline[1:], strict=True):
            torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-6)
