"""Contract tests for hybrid vectorized LoRA-Muon + AdamW (lora_muon_hybrid)."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn as nn

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.adapters.lora import LoRALinear
from mirai.core.models.magi2_preview.pipeline import LowRankWeight
from mirai.core.moe.adaptation.perft_e import PerftEAdapter
from mirai.core.training.optim.lora_muon import (
    LoRAMuon,
    LoRAMuonHybrid,
    estimate_lora_muon_hybrid_state_bytes,
    lora_muon_factor_directions,
    lora_muon_factor_directions_batched,
    matrix_sign_newton_schulz,
    matrix_sign_newton_schulz_batched,
    psd_inverse_sqrt_newton_schulz,
    psd_inverse_sqrt_newton_schulz_batched,
)
from mirai.core.training.optim.lora_pairs import (
    LoRAFactorPair,
    collect_lora_factor_pairs,
)
from mirai.core.training.optim.optimizer import build_optimizer
from mirai.core.training.optim.scheduler import build_scheduler
from mirai.core.training.runtime.contract import (
    _PAIRED_LORA_OPTIMIZER_TYPES,
    validate_training_runtime_config,
)


class _DummyCompactableExpertLoRA(nn.Module):
    """Minimal grouped expert LoRA with ESFT compaction to verify post-compaction pairing."""

    def __init__(self, num_experts: int, in_dim: int, out_dim: int, rank: int) -> None:
        super().__init__()
        self.lora_alpha = float(rank)
        self.rank = int(rank)
        self._lora_scale = 1.0
        self._rank_schedule_scale = 1.0
        self.lora_a = nn.Parameter(torch.randn(num_experts, rank, in_dim))
        self.lora_b = nn.Parameter(torch.zeros(num_experts, out_dim, rank))

    def compact_selected_experts(self, selected_ids: list[int]) -> None:
        idx = torch.tensor(selected_ids, dtype=torch.long)
        self.lora_a = nn.Parameter(self.lora_a.detach().index_select(0, idx).clone())
        self.lora_b = nn.Parameter(self.lora_b.detach().index_select(0, idx).clone())


class LoRAMuonHybridContractTests(unittest.TestCase):
    def test_lora_pairs_has_no_model_family_imports(self) -> None:
        source_path = (
            Path(__file__).resolve().parents[1]
            / "mirai"
            / "core"
            / "training"
            / "optim"
            / "lora_pairs.py"
        )
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("mirai.core.models.magi2", node.module)
                self.assertNotIn("mirai.core.models.lingbot", node.module)
                self.assertNotIn("mirai.core.moe.adaptation", node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("mirai.core.models.magi2", alias.name)
                    self.assertNotIn("mirai.core.models.lingbot", alias.name)
                    self.assertNotIn("mirai.core.moe.adaptation", alias.name)

    def test_batched_primitives_match_per_expert_reference(self) -> None:
        gen = torch.Generator().manual_seed(17)
        num_experts, rank, in_dim, out_dim = 6, 4, 12, 10
        lora_a = torch.randn(num_experts, rank, in_dim, generator=gen)
        lora_b = torch.randn(num_experts, out_dim, rank, generator=gen)
        moment_a = torch.randn(num_experts, rank, in_dim, generator=gen)
        moment_b = torch.randn(num_experts, out_dim, rank, generator=gen)

        batched_a, batched_b = lora_muon_factor_directions_batched(
            lora_a=lora_a,
            lora_b=lora_b,
            moment_a=moment_a,
            moment_b=moment_b,
            scale=2.0,
            ns_steps=5,
            eps=1e-8,
            rms_target=0.2,
        )
        for idx in range(num_experts):
            ref_a, ref_b = lora_muon_factor_directions(
                lora_a=lora_a[idx],
                lora_b=lora_b[idx],
                moment_a=moment_a[idx],
                moment_b=moment_b[idx],
                scale=2.0,
                numerical="newton_schulz",
            )
            torch.testing.assert_close(batched_a[idx], ref_a, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(batched_b[idx], ref_b, rtol=1e-4, atol=1e-4)

        # Verify ns_steps > 8 triggers fixed-point refinement without instability.
        refined_sign = matrix_sign_newton_schulz_batched(lora_b, ns_steps=10, eps=1e-8)
        base_sign = torch.stack([matrix_sign_newton_schulz(lora_b[i]) for i in range(num_experts)])
        torch.testing.assert_close(refined_sign, base_sign, rtol=2e-2, atol=2e-2)
        psd = torch.bmm(lora_a, lora_a.mT)
        refined_inv = psd_inverse_sqrt_newton_schulz_batched(psd, ns_steps=10, eps=1e-8)
        base_inv = torch.stack([psd_inverse_sqrt_newton_schulz(psd[i]) for i in range(num_experts)])
        torch.testing.assert_close(refined_inv, base_inv, rtol=2e-2, atol=2e-2)

    def test_multi_step_parity_with_lora_muon_including_momentum_and_gauge(self) -> None:
        gen = torch.Generator().manual_seed(29)
        a0 = torch.randn(4, 3, 8, generator=gen)
        b0 = torch.randn(4, 6, 3, generator=gen)

        a_ref = nn.Parameter(a0.clone())
        b_ref = nn.Parameter(b0.clone())
        pair_ref = LoRAFactorPair("expert", a_ref, b_ref, scale=1.5)
        opt_ref = LoRAMuon(
            [a_ref, b_ref],
            pairs=[pair_ref],
            lr=0.02,
            momentum=0.9,
            weight_decay=0.05,
            gauge_rebalance_interval=2,
            gauge_rebalance_alpha=0.75,
        )

        a_hyb = nn.Parameter(a0.clone())
        b_hyb = nn.Parameter(b0.clone())
        pair_hyb = LoRAFactorPair("expert", a_hyb, b_hyb, scale=1.5)
        opt_hyb = LoRAMuonHybrid(
            [a_hyb, b_hyb],
            pairs=[pair_hyb],
            lr=0.02,
            momentum=0.9,
            nesterov=False,
            ns_steps=5,
            eps=1e-8,
            rms_target=0.2,
            weight_decay=0.05,
            gauge_rebalance_interval=2,
            gauge_rebalance_alpha=0.75,
        )

        for step_idx in range(4):
            ga = torch.randn(a0.shape, generator=gen) * (0.5 + 0.1 * step_idx)
            gb = torch.randn(b0.shape, generator=gen) * (0.5 + 0.1 * step_idx)
            a_ref.grad, b_ref.grad = ga.clone(), gb.clone()
            a_hyb.grad, b_hyb.grad = ga.clone(), gb.clone()
            opt_ref.step()
            opt_hyb.step()

        torch.testing.assert_close(a_hyb, a_ref, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(b_hyb, b_ref, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(
            opt_hyb.state[a_hyb]["moment_a"],
            opt_ref.state[a_ref]["moment_a"],
            rtol=2e-4,
            atol=2e-4,
        )
        torch.testing.assert_close(
            opt_hyb.state[a_hyb]["moment_b"],
            opt_ref.state[b_ref]["moment_b"]
            if b_ref in opt_ref.state
            else opt_ref.state[a_ref]["moment_b"],
            rtol=2e-4,
            atol=2e-4,
        )

    def test_inactive_fp64_factors_preserve_precision(self):
        a = nn.Parameter(torch.full((2, 2, 4), 1 + 2**-30, dtype=torch.float64))
        b = nn.Parameter(torch.zeros(2, 4, 2, dtype=torch.float64))
        opt = LoRAMuonHybrid(
            [a, b], pairs=[LoRAFactorPair("routed", a, b, scale=1.0)],
            lr=0.01, weight_decay=0.0, gauge_rebalance_interval=0,
        )
        before = a.detach().clone()
        a.grad, b.grad = torch.zeros_like(a), torch.zeros_like(b)
        opt.step()
        self.assertTrue(torch.equal(a.view(torch.int64), before.view(torch.int64)))

    def test_inactive_experts_remain_bit_exact_and_finite_bf16(self) -> None:
        gen = torch.Generator().manual_seed(41)
        num_experts = 8
        lora_a = nn.Parameter(torch.randn(num_experts, 4, 16, generator=gen, dtype=torch.bfloat16))
        lora_b = nn.Parameter(torch.zeros(num_experts, 12, 4, dtype=torch.bfloat16))
        pair = LoRAFactorPair("routed", lora_a, lora_b, scale=1.0)
        opt = LoRAMuonHybrid(
            [lora_a, lora_b],
            pairs=[pair],
            lr=0.01,
            momentum=0.9,
            nesterov=True,
            weight_decay=0.0,
            gauge_rebalance_interval=1,
            stochastic_rounding=True,
        )
        before_a = lora_a.detach().clone()
        before_b = lora_b.detach().clone()

        # Only experts 1 and 5 are active; remaining 6 experts have zero gradients.
        grad_a = torch.zeros_like(lora_a)
        grad_b = torch.zeros_like(lora_b)
        grad_b[1] = 0.25
        grad_b[5] = -0.35
        lora_a.grad = grad_a
        lora_b.grad = grad_b

        opt.step()

        self.assertTrue(bool(torch.isfinite(lora_a).all()))
        self.assertTrue(bool(torch.isfinite(lora_b).all()))
        for idx in (0, 2, 3, 4, 6, 7):
            self.assertTrue(torch.equal(lora_a[idx], before_a[idx]))
            self.assertTrue(torch.equal(lora_b[idx], before_b[idx]))
        self.assertTrue(bool((lora_b[1] != 0).any()))
        self.assertTrue(bool((lora_b[5] != 0).any()))
        self.assertEqual(opt.state[lora_a]["moment_a"].dtype, torch.float32)
        self.assertEqual(opt.state[lora_a]["moment_b"].dtype, torch.float32)

    def test_all_three_lora_formats_dynamic_scale_and_zero_scale_skip(self) -> None:
        class _MixedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                base = nn.Linear(8, 8, bias=False)
                base.weight.requires_grad_(False)
                self.std_lora = LoRALinear(base, rank=4, alpha=8.0)
                self.perft_e = PerftEAdapter(hidden_size=8, num_experts=4, top_k=2, rank=4, alpha=8.0)
                self.magi_lr = LowRankWeight((8, 8), rank=4, alpha=8.0)
                self.norm = nn.LayerNorm(8)
                self.moe_gate = nn.Module()
                self.moe_gate.mlp = nn.Module()
                self.moe_gate.mlp.moe_mlp = nn.Module()
                self.moe_gate.mlp.moe_mlp.gate = nn.Linear(8, 4, bias=False)

        model = _MixedModel()
        named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in named_trainable]

        pairs = collect_lora_factor_pairs(
            model,
            consumer="LoRA-Muon-Hybrid",
            include_only_trainable=True,
            allow_zero_runtime_scale=True,
            trainable_param_ids={id(p) for p in params},
        )
        pair_names = {pair.name for pair in pairs}
        self.assertEqual(pair_names, {"std_lora", "perft_e", "magi_lr"})
        for pair in pairs:
            self.assertAlmostEqual(pair.scale, 2.0)
            self.assertAlmostEqual(pair.effective_scale(), 2.0)

        # Signature must stay invariant when dynamic runtime_scale mutates (including to 0.0).
        sig_before = [pair.signature() for pair in pairs]
        model.std_lora._lora_scale = 0.5
        model.perft_e.set_lora_scale(0.0)
        model.magi_lr.runtime_scale = 0.25
        sig_after = [pair.signature() for pair in pairs]
        self.assertEqual(sig_before, sig_after)

        pair_by_name = {pair.name: pair for pair in pairs}
        self.assertAlmostEqual(pair_by_name["std_lora"].effective_scale(), 1.0)
        self.assertAlmostEqual(pair_by_name["perft_e"].effective_scale(), 0.0)
        self.assertAlmostEqual(pair_by_name["magi_lr"].effective_scale(), 0.5)

        result = build_optimizer(
            params=params,
            named_params=named_trainable,
            optimizer_type="lora_muon_hybrid",
            lr=1e-2,
            weight_decay=0.01,
            weight_decay_filter="router_aware",
            allow_fallback=False,
            lora_pairs=pairs,
            router_lr_scale=0.1,
        )
        opt = result.optimizer
        self.assertIsInstance(opt, LoRAMuonHybrid)
        assert isinstance(opt, LoRAMuonHybrid)

        # Strict id(p) partition: zero overlap, zero misses.
        all_ids = {id(p) for p in params}
        self.assertTrue(opt.muon_param_ids.isdisjoint(opt.adamw_param_ids))
        self.assertEqual(opt.muon_param_ids.union(opt.adamw_param_ids), all_ids)
        self.assertEqual(len(opt.muon_param_ids), 6)  # 3 pairs x 2 factors
        self.assertIn(id(model.perft_e.router_weight), opt.adamw_param_ids)
        self.assertIn(id(model.moe_gate.mlp.moe_mlp.gate.weight), opt.adamw_param_ids)
        self.assertIn(id(model.norm.weight), opt.adamw_param_ids)
        self.assertIn(id(model.norm.bias), opt.adamw_param_ids)

        # Verify router_lr_scale applied to both PerftEAdapter.router_weight and moe_mlp.gate.
        lr_by_id = {
            id(p): group["lr"]
            for group in opt.param_groups
            for p in group["params"]
        }
        self.assertAlmostEqual(lr_by_id[id(model.perft_e.router_weight)], 1e-3)
        self.assertAlmostEqual(lr_by_id[id(model.moe_gate.mlp.moe_mlp.gate.weight)], 1e-3)
        self.assertAlmostEqual(lr_by_id[id(model.norm.weight)], 1e-2)
        self.assertAlmostEqual(lr_by_id[id(model.std_lora.lora_a)], 1e-2)
        self.assertAlmostEqual(lr_by_id[id(model.std_lora.lora_b)], 1e-2)

        # Verify scheduler scales both Muon and AdamW/router groups cleanly.
        scheduler = build_scheduler(
            opt,
            warmup_steps=0,
            total_steps=10,
            scheduler="linear",
        )
        perft_a_before = model.perft_e.lora_a.detach().clone()
        perft_b_before = model.perft_e.lora_b.detach().clone()
        router_before = model.perft_e.router_weight.detach().clone()
        norm_before = model.norm.weight.detach().clone()
        for p in params:
            p.grad = torch.full_like(p, 0.1)

        opt.step()
        scheduler.step()

        # Zero runtime_scale on perft_e -> skipped without NaN/div-by-zero; router & norm still updated!
        self.assertTrue(torch.equal(model.perft_e.lora_a, perft_a_before))
        self.assertTrue(torch.equal(model.perft_e.lora_b, perft_b_before))
        self.assertFalse(torch.equal(model.perft_e.router_weight, router_before))
        self.assertFalse(torch.equal(model.norm.weight, norm_before))
        for p in params:
            self.assertTrue(bool(torch.isfinite(p).all()))
        self.assertEqual(
            opt.estimated_state_bytes,
            estimate_lora_muon_hybrid_state_bytes(pairs, opt._adamw_params),
        )

    def test_rms_target_and_nesterov_hyperparameters_take_effect(self) -> None:
        gen = torch.Generator().manual_seed(53)
        a0 = torch.randn(3, 6, generator=gen)
        b0 = torch.randn(5, 3, generator=gen)
        ga_steps = [torch.randn(3, 6, generator=gen), torch.randn(3, 6, generator=gen)]
        gb_steps = [torch.randn(5, 3, generator=gen), torch.randn(5, 3, generator=gen)]

        def _run(*, rms_target: float, nesterov: bool) -> tuple[torch.Tensor, torch.Tensor]:
            a = nn.Parameter(a0.clone())
            b = nn.Parameter(b0.clone())
            opt = LoRAMuonHybrid(
                [a, b],
                pairs=[LoRAFactorPair("p", a, b, scale=1.0)],
                lr=0.01,
                momentum=0.9,
                nesterov=nesterov,
                rms_target=rms_target,
            )
            for ga, gb in zip(ga_steps, gb_steps):
                a.grad = ga.clone()
                b.grad = gb.clone()
                opt.step()
            return a.detach() - a0, b.detach() - b0

        da_base, db_base = _run(rms_target=0.2, nesterov=False)
        da_double, db_double = _run(rms_target=0.4, nesterov=False)
        da_nest, _ = _run(rms_target=0.2, nesterov=True)

        # First-order scaling check: doubling rms_target increases step size.
        self.assertGreater(float(da_double.norm().item()), float(da_base.norm().item()) * 1.4)
        self.assertGreater(float(db_double.norm().item()), float(db_base.norm().item()) * 1.4)
        self.assertFalse(torch.allclose(da_nest, da_base))

    def test_post_esft_compaction_pair_collection(self) -> None:
        module = _DummyCompactableExpertLoRA(num_experts=8, in_dim=10, out_dim=12, rank=4)
        module.compact_selected_experts([1, 4, 6])
        pairs = collect_lora_factor_pairs(
            module,
            consumer="LoRA-Muon-Hybrid",
            include_only_trainable=True,
            allow_zero_runtime_scale=True,
        )
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].batch_size, 3)
        self.assertEqual(tuple(pairs[0].lora_a.shape), (3, 4, 10))
        self.assertEqual(tuple(pairs[0].lora_b.shape), (3, 12, 4))

    def test_clean_subprocess_state_dict_save_load_resume_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "hybrid_ckpt.pt"
            script = f"""
import torch
import torch.nn as nn
from mirai.core.moe.adaptation.perft_e import PerftEAdapter
from mirai.core.training.optim.lora_pairs import collect_lora_factor_pairs
from mirai.core.training.optim.optimizer import build_optimizer

torch.manual_seed(7)
adapter = PerftEAdapter(hidden_size=8, num_experts=4, top_k=2, rank=4, alpha=8.0, dtype=torch.bfloat16)
named = list(adapter.named_parameters())
params = [p for _, p in named]
pairs = collect_lora_factor_pairs(
    adapter,
    consumer="LoRA-Muon-Hybrid",
    include_only_trainable=True,
    allow_zero_runtime_scale=True,
    trainable_param_ids={{id(p) for p in params}},
)
opt = build_optimizer(
    params=params,
    named_params=named,
    optimizer_type="lora_muon_hybrid",
    lr=1e-2,
    weight_decay=0.01,
    weight_decay_filter="router_aware",
    allow_fallback=False,
    lora_pairs=pairs,
    router_lr_scale=0.25,
    stochastic_rounding=True,
).optimizer

for _ in range(2):
    for p in params:
        p.grad = torch.full_like(p, 0.05)
    opt.step()

torch.save({{"model": adapter.state_dict(), "opt": opt.state_dict()}}, r"{ckpt_path}")
"""
            subprocess.run([sys.executable, "-c", script], check=True)

            resume_script = f"""
import torch
from mirai.core.moe.adaptation.perft_e import PerftEAdapter
from mirai.core.training.optim.lora_pairs import collect_lora_factor_pairs
from mirai.core.training.optim.optimizer import build_optimizer

payload = torch.load(r"{ckpt_path}", weights_only=False)
adapter = PerftEAdapter(hidden_size=8, num_experts=4, top_k=2, rank=4, alpha=8.0, dtype=torch.bfloat16)
adapter.load_state_dict(payload["model"])
# Dynamic runtime_scale change must not break checkpoint resume signature!
adapter.set_lora_scale(0.5)
named = list(adapter.named_parameters())
params = [p for _, p in named]
pairs = collect_lora_factor_pairs(
    adapter,
    consumer="LoRA-Muon-Hybrid",
    include_only_trainable=True,
    allow_zero_runtime_scale=True,
    trainable_param_ids={{id(p) for p in params}},
)
opt = build_optimizer(
    params=params,
    named_params=named,
    optimizer_type="lora_muon_hybrid",
    lr=1e-2,
    weight_decay=0.01,
    weight_decay_filter="router_aware",
    allow_fallback=False,
    lora_pairs=pairs,
    router_lr_scale=0.25,
    stochastic_rounding=True,
).optimizer
opt.load_state_dict(payload["opt"])
assert opt.state[adapter.lora_a]["moment_a"].dtype == torch.float32
assert opt.state[adapter.lora_a]["moment_b"].dtype == torch.float32
assert opt.state[adapter.router_weight]["exp_avg"].dtype == torch.float32
assert opt.state[adapter.router_weight]["exp_avg_sq"].dtype == torch.float32
assert int(opt.state[adapter.lora_a]["step"].item()) == 2
assert int(opt.state[adapter.router_weight]["step"].item()) == 2
for p in params:
    p.grad = torch.full_like(p, 0.05)
opt.step()
assert int(opt.state[adapter.lora_a]["step"].item()) == 3
assert int(opt.state[adapter.router_weight]["step"].item()) == 3
for p in params:
    assert bool(torch.isfinite(p).all())
"""
            subprocess.run([sys.executable, "-c", resume_script], check=True)

    def test_contract_validation_and_paired_lora_isolation(self) -> None:
        # _PAIRED_LORA_OPTIMIZER_TYPES must NOT be expanded with lora_muon_hybrid.
        self.assertNotIn("lora_muon_hybrid", _PAIRED_LORA_OPTIMIZER_TYPES)

        # Default config leaves router_lr_scale=1.0 and optimizer.type="adamw".
        default_cfg = TrainingConfig.from_dict({})
        self.assertEqual(default_cfg.optimizer.type, "adamw")
        self.assertEqual(default_cfg.optimizer.router_lr_scale, 1.0)

        # Invalid router_lr_scale rejected by schema.
        for bad_scale in (0.0, -0.5, math.nan, math.inf):
            with self.assertRaises(ConfigError):
                TrainingConfig.from_dict({"optimizer": {"router_lr_scale": bad_scale}})

        # lora_muon_hybrid allows perft_e_enabled=True, expert_selection!=all,
        # adaptive_uncertainty, and router_lr_scale!=1.0.
        valid_cfg = TrainingConfig.from_dict(
            {
                "model": {
                    "type": "magi2-preview",
                },
                "adapter": {
                    "type": "lora",
                    "target_preset": "attn_router_routed_experts",
                    "perft_e_enabled": True,
                    "perft_e_experts": 2,
                    "perft_e_top_k": 1,
                    "perft_e_rank": 4,
                    "expert_selection": "esft_gate",
                    "esft_selection_mass": 0.2,
                    "esft_calibration_samples": 4,
                    "train_router": True,
                },
                "optimizer": {
                    "type": "lora_muon_hybrid",
                    "weight_decay": 0.01,
                    "weight_decay_filter": "router_aware",
                    "router_lr_scale": 0.2,
                },
                "training": {
                    "loss_weighting": "adaptive_uncertainty",
                },
            }
        )
        validate_training_runtime_config(valid_cfg)

        # Fail-closed combinations on lora_muon_hybrid.
        for bad_overrides in (
            {"adapter": {"use_dora": True}},
            {"optimizer": {"loraplus_lr_ratio": 2.0}},
            {"training": {"optimizer_cpu_offload": True}},
        ):
            payload = {
                "adapter": {"type": "lora", **bad_overrides.get("adapter", {})},
                "optimizer": {"type": "lora_muon_hybrid", **bad_overrides.get("optimizer", {})},
                "training": {**bad_overrides.get("training", {})},
            }
            cfg = TrainingConfig.from_dict(payload)
            with self.assertRaises(ValueError):
                validate_training_runtime_config(cfg)

        # Equal-shaped named residual AdamW parameters fail closed if reordered across checkpoints.
        p_a = nn.Parameter(torch.randn(2, 4))
        p_b = nn.Parameter(torch.randn(4, 2))
        r1 = nn.Parameter(torch.randn(4))
        r2 = nn.Parameter(torch.randn(4))
        opt_save = LoRAMuonHybrid(
            [p_a, p_b, r1, r2],
            pairs=[LoRAFactorPair("p", p_a, p_b, scale=1.0)],
            named_params=[("p.lora_a", p_a), ("p.lora_b", p_b), ("norm1.weight", r1), ("norm2.weight", r2)],
            lr=1e-2,
        )
        for param in (p_a, p_b, r1, r2):
            param.grad = torch.ones_like(param)
        opt_save.step()
        saved = opt_save.state_dict()

        p_a2 = nn.Parameter(p_a.detach().clone())
        p_b2 = nn.Parameter(p_b.detach().clone())
        r1_swapped = nn.Parameter(r1.detach().clone())
        r2_swapped = nn.Parameter(r2.detach().clone())
        opt_reordered = LoRAMuonHybrid(
            [p_a2, p_b2, r2_swapped, r1_swapped],
            pairs=[LoRAFactorPair("p", p_a2, p_b2, scale=1.0)],
            named_params=[
                ("p.lora_a", p_a2),
                ("p.lora_b", p_b2),
                ("norm2.weight", r2_swapped),
                ("norm1.weight", r1_swapped),
            ],
            lr=1e-2,
        )
        with self.assertRaises(ValueError):
            opt_reordered.load_state_dict(saved)


if __name__ == "__main__":
    unittest.main()


def test_muon_host_step_resume(monkeypatch):
    import copy

    torch.manual_seed(123)
    for cls in (LoRAMuon, LoRAMuonHybrid):
        def build(a, b, cls=cls):
            return cls([a, b], pairs=[LoRAFactorPair("w", a, b, scale=1.5)],
                       gauge_rebalance_interval=1)

        a = nn.Parameter(torch.randn(3, 2, 5))
        b = nn.Parameter(torch.randn(3, 4, 2))
        opt = build(a, b)
        a.grad, b.grad = torch.randn_like(a), torch.randn_like(b)
        a.grad[1].zero_()
        b.grad[1].zero_()
        opt.step()
        legacy = copy.deepcopy(opt.state_dict())
        legacy["state"][0]["step"] = torch.tensor(1, dtype=torch.int64)
        c, d = nn.Parameter(a.clone()), nn.Parameter(b.clone())
        restored = build(c, d)
        restored.load_state_dict(legacy)
        c.grad, d.grad = a.grad.clone(), b.grad.clone()
        opt.step()
        reads = []
        original = torch.Tensor.item

        def track(t, reads=reads, original=original):
            reads.append((t.device.type, t.dtype))
            return original(t)

        with monkeypatch.context() as m:
            m.setattr(torch.Tensor, "item", track)
            restored.step()
        assert all(device == "cpu" and dtype == torch.int64 for device, dtype in reads)
        assert restored.state[c]["step"].device.type == "cpu"
        torch.testing.assert_close((a, b, opt.state[a]), (c, d, restored.state[c]), atol=0, rtol=0)
