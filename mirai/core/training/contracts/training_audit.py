"""Behavioral contracts for 2-step LoRA-A/B, immutability, routing & autocast audit."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from mirai.core.models.adapters.lora import LoRALinear
from mirai.core.models.magi2_preview.router_triton import bitwise_sigmoid_topk_reference
from mirai.core.training.runtime.training_audit import (
    TwoStepTrainingAuditor,
    run_two_step_training_audit,
)


class _ToyLoRAModel(nn.Module):
    def __init__(self, *, force_fp32_out: bool = False) -> None:
        super().__init__()
        self.force_fp32_out = force_fp32_out
        base1 = nn.Linear(16, 16, bias=True)
        base2 = nn.Linear(16, 8, bias=True)
        for p in (*base1.parameters(), *base2.parameters()):
            p.requires_grad_(False)
        self.l1 = LoRALinear(base1, rank=4, alpha=8.0)
        self.l2 = LoRALinear(base2, rank=4, alpha=8.0)
        self.register_buffer("packed_scale", torch.ones(4, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.l1(x))
        out = self.l2(h)
        if self.force_fp32_out:
            return out.float()
        return out


class TrainingAuditContract(unittest.TestCase):
    def test_clean_two_step_lora_audit_passes(self) -> None:
        torch.manual_seed(601)
        model = _ToyLoRAModel()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        x = torch.randn(4, 16)
        logits = torch.tensor([[[0.5, 0.5, 0.5, 0.1, 0.1, 0.1]]], dtype=torch.float32)
        bias = torch.zeros(1, 6, dtype=torch.float32)

        def routes(_step: int):
            w1, i1 = bitwise_sigmoid_topk_reference(logits, bias, top_k=2, normalize=True)
            w2, i2 = bitwise_sigmoid_topk_reference(logits.clone(), bias, top_k=2, normalize=True)
            return [(i1, w1)], [(i2, w2)]

        report = run_two_step_training_audit(
            model,
            opt,
            lambda _step: model(x).pow(2).mean(),
            route_collector=routes,
            autocast_device_type="cpu",
            expected_autocast_dtype=torch.bfloat16,
            watched_autocast_types=(LoRALinear,),
        )
        self.assertTrue(report.passed, msg=f"Unexpected violations: {report.all_violations}")
        self.assertEqual(report.step1.lora_a_zero_or_none, report.step1.lora_a_total)
        self.assertEqual(report.step1.lora_b_nonzero_finite, report.step1.lora_b_total)
        self.assertEqual(report.step2.lora_a_nonzero_finite, report.step2.lora_a_total)
        self.assertEqual(report.step2.lora_b_nonzero_finite, report.step2.lora_b_total)
        self.assertGreaterEqual(report.frozen_checked, 5)

    def test_audit_catches_frozen_weight_mutation(self) -> None:
        torch.manual_seed(602)
        model = _ToyLoRAModel()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        x = torch.randn(4, 16)

        def mutating_loss(step: int) -> torch.Tensor:
            if step == 2:
                with torch.no_grad():
                    model.l1.base.weight.add_(1e-3)
            return model(x).pow(2).mean()

        report = TwoStepTrainingAuditor(expected_autocast_dtype=None).run(model, opt, mutating_loss)
        self.assertFalse(report.passed)
        self.assertTrue(
            any("frozen_sha256_changed" in v or "frozen_version_changed" in v for v in report.immutability_violations)
        )

    def test_audit_catches_zero_grad_on_step2(self) -> None:
        torch.manual_seed(603)
        model = _ToyLoRAModel()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        x = torch.randn(4, 16)

        def detached_loss(step: int) -> torch.Tensor:
            if step == 2:
                # Zero out l2.lora_b again so l2.lora_a gets zero grad on step 2.
                with torch.no_grad():
                    model.l2.lora_b.zero_()
            return model(x).pow(2).mean()

        report = TwoStepTrainingAuditor(expected_autocast_dtype=None).run(model, opt, detached_loss)
        self.assertFalse(report.passed)
        self.assertTrue(any("step2_lora_a_grad_zero" in v for v in report.step2.violations))

    def test_audit_catches_fp32_autocast_promotion(self) -> None:
        torch.manual_seed(604)

        class _BadFp32Linear(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inner = LoRALinear(nn.Linear(16, 8), rank=4, alpha=8.0)
                for p in self.inner.base.parameters():
                    p.requires_grad_(False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.inner(x).float()

        model = _BadFp32Linear()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        x = torch.randn(4, 16)
        report = TwoStepTrainingAuditor(
            expected_autocast_dtype=torch.bfloat16,
            watched_autocast_types=(_BadFp32Linear,),
        ).run(model, opt, lambda _s: model(x).pow(2).mean(), autocast_device_type="cpu")
        self.assertFalse(report.passed)
        self.assertTrue(len(report.autocast_violations) > 0)

    def test_audit_catches_routing_tie_drift(self) -> None:
        torch.manual_seed(605)
        model = _ToyLoRAModel()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        x = torch.randn(4, 16)

        def drifting_routes(_step: int):
            w = torch.tensor([[0.5, 0.5]])
            return [(torch.tensor([[0, 1]]), w)], [(torch.tensor([[1, 0]]), w)]

        report = TwoStepTrainingAuditor(expected_autocast_dtype=None).run(
            model, opt, lambda _s: model(x).pow(2).mean(), route_collector=drifting_routes
        )
        self.assertFalse(report.passed)
        self.assertTrue(any("routing_index_mismatch" in v for v in report.routing_violations))
