from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

from mirai.config.loader import load_config
from mirai.config.schema import TrainingConfig
from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
from mirai.core.moe.calibration.esft import (
    ESFTAffinityAccumulator,
    ESFTCalibrationCapture,
    ESFTCalibrationTarget,
    build_esft_selection_plan,
    select_esft_experts,
)
from mirai.core.training.calibration import esft as esft_runtime
from mirai.core.training.optim.optimizer import (
    build_optimizer,
    build_param_groups,
    warmup_optimizer_warning,
)
from mirai.core.training.optim.lora_muon import (
    LoRAMuon,
    estimate_lora_muon_state_bytes,
    lora_muon_factor_directions,
    matrix_sign_newton_schulz,
    matrix_sign_reference,
    psd_inverse_sqrt_newton_schulz,
    psd_inverse_sqrt_reference,
    rebalance_lora_muon_gauge,
)
from mirai.core.training.optim.lora_pairs import LoRAFactorPair
from mirai.core.training.optim.lora_pro import (
    LoRAProAdamW,
    estimate_lora_pro_state_bytes,
    lora_pro_correct_gradients,
    lora_pro_equivalent_gradient,
    solve_positive_sylvester,
)
from mirai.core.training.optim.low_bit_state import (
    SOLO_4_2_BETAS,
    SOLO_4_2_STATE_FORMAT,
    SIGNED_DE_4BIT_LEVELS,
    decode_signed_de_4bit,
    decode_solo_4_2_moments,
    decode_unsigned_qema_2bit,
    encode_signed_de_4bit,
    encode_unsigned_qema_2bit,
    packed_solo_4_2_state_nbytes,
)
from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW
from mirai.core.training.optim.selected_expert_skew_mesh import (
    OptimizerParameterRole,
    SelectedExpertMESHFull,
    SelectedExpertSkewAdam,
    _skew_direction,
    optimizer_owned_tensor_bytes,
)
from mirai.core.training.optim.selected_expert_adam_mini import (
    SelectedExpertAdamMini,
    estimate_selected_expert_adam_mini_state_bytes,
)
from mirai.core.training.optim.selected_expert_muon import (
    SelectedExpertAdaMuon,
    SelectedExpertMuon,
    adamuon_matrix_direction,
    estimate_selected_expert_muon_state_bytes,
    muon_matrix_direction,
    orthogonalize_matrix_newton_schulz,
    orthogonalize_matrix_reference,
)
from mirai.core.training.policies.momentum_anchor import (
    MomentumAnchoredOrthogonalProjection,
)
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.training_policy import TrainingPolicySet
from mirai.core.training.training_policy import validate_training_policy_configs

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class AsyncAdamWTests(unittest.TestCase):
    def build(self, param, kind, name="block.lora_b"):
        result = build_optimizer(params=[param], named_params=[(name, param)], optimizer_type=kind,
                                 lr=0.01, weight_decay=0.03, allow_fallback=False)
        self.assertEqual(result.resolved_type, kind)
        self.assertFalse(result.used_fallback)
        return result.optimizer

    def test_async_adamw_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            for name in ("async_cpu_adamw", "async_cpu_flash_adamw"):
                path.write_text(
                    'preset = "sparse_moe_test"\n[model]\ntype = "sparse_moe_test"\n'
                    f'[optimizer]\ntype = "{name}"\n', encoding="utf-8")
                cfg = load_config(path)
                validate_training_runtime_config(cfg)
                cfg.training.optimizer_cpu_offload = True
                with self.assertRaisesRegex(ValueError, "Asynchronous CPU"):
                    validate_training_runtime_config(cfg)

    def test_async_adamw_delayed_oracle_and_restore(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for compressed in (True, False):
                with self.subTest(device=device, compressed=compressed):
                    self.compare_updates(device, compressed)

    def compare_updates(self, device, compressed):
        kind = "async_cpu_flash_adamw" if compressed else "async_cpu_adamw"
        dtype = torch.bfloat16 if compressed else torch.float32
        p = torch.nn.Parameter(torch.linspace(-1, 1, 67, device=device, dtype=dtype))
        master = torch.nn.Parameter(p.detach().cpu().clone())
        reference = self.build(master, "flash_adamw" if compressed else "adamw")
        opt = self.build(p, kind)
        self.addCleanup(opt.close_async_updates)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.8)
        published = master.detach().clone()
        for step in range(5):
            torch.testing.assert_close(p.cpu(), published, atol=0, rtol=0)
            grad = (published.float() * 0.125 + step + 1).to(dtype)
            if step == 3:
                p._mirai_cpu_grad = grad.clone()
            else:
                p.grad = grad.to(device).clone()
            reference.param_groups[0]["lr"] = opt.param_groups[0]["lr"]
            published = master.detach().clone()
            master.grad = grad
            reference.step()
            opt.step()
            scheduler.step()
            opt.zero_grad(set_to_none=True)
            torch.testing.assert_close(p.cpu(), published, atol=0, rtol=0)
            if step == 1:
                payload = opt.state_dict()
                self.assertTrue(payload["async_adamw"]["pending"])
                torch.testing.assert_close(payload["async_adamw"]["masters"][0], master, atol=0, rtol=0)
                torch.testing.assert_close(p.cpu(), published, atol=0, rtol=0)
                if compressed:
                    self.assertEqual(payload["state"][0]["exp_avg::quantized"].dtype, torch.int8)
                    self.assertEqual(payload["state"][0]["exp_avg_sq::quantized"].dtype, torch.uint8)
                schedule_state = scheduler.state_dict()
                opt.close_async_updates()
                p = torch.nn.Parameter(p.detach().clone())
                opt = self.build(p, kind)
                self.addCleanup(opt.close_async_updates)
                scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.8)
                with self.assertRaisesRegex(ValueError, "topology"):
                    opt.load_state_dict({**payload, "async_adamw": {**payload["async_adamw"], "names": ["other"]}})
                opt.load_state_dict(payload)
                scheduler.load_state_dict(schedule_state)
        opt.publish_pending_update()
        torch.testing.assert_close(p.cpu(), master, atol=0, rtol=0)
        self.assertFalse(opt.state_dict()["async_adamw"]["pending"])
        self.assertEqual(opt.owned_state_bytes_by_role()["masters"], p.nbytes)

    def test_async_adamw_worker_owns_gradient_and_scheduler_snapshot(self):
        from threading import Event

        p = torch.nn.Parameter(torch.tensor([2., 1.]))
        optimizer = self.build(p, "async_cpu_adamw")
        release, started = Event(), Event()
        original = optimizer._update

        def delayed():
            started.set()
            if not release.wait(10):
                raise TimeoutError("update was not released")
            original()

        optimizer._update = delayed
        try:
            p.grad = torch.ones_like(p)
            optimizer.step()
            self.assertTrue(started.wait(5))
            p.grad.neg_()
            optimizer.param_groups[0]["lr"] = 0.
            torch.testing.assert_close(p, torch.tensor([2., 1.]))
            release.set()
            optimizer.publish_pending_update()
            self.assertTrue(torch.all(p < torch.tensor([2., 1.])))
        finally:
            release.set()
            optimizer.close_async_updates()

    def test_async_adamw_skip_keeps_pending_version_and_group_rates(self):
        from mirai.core.training.runtime.execution import apply_optimizer_update

        a = torch.nn.Parameter(torch.ones(8))
        b = torch.nn.Parameter(torch.ones(8))
        opt = build_optimizer(
            params=[a, b], named_params=[("ffn.lora_a", a), ("ffn.lora_b", b)],
            optimizer_type="async_cpu_adamw", lr=0.1, weight_decay=0., loraplus_lr_ratio=2,
            allow_fallback=False,
        ).optimizer
        self.addCleanup(opt.close_async_updates)
        a.grad, b.grad = torch.ones_like(a), torch.ones_like(b)
        opt.step()
        opt.zero_grad()
        a.grad = torch.full_like(a, torch.inf)
        result = apply_optimizer_update(
            params=[a, b], optimizer=opt, scheduler=None,
            pipeline=SimpleNamespace(discard_optimizer_step=lambda: None, supports_runtime_offload_flush=lambda: False),
            max_grad_norm=1., optimizer_cpu_offload=False, non_finite_gradients=True,
            non_finite_grad_policy="skip_step", consecutive_skipped_steps=0,
            max_consecutive_skipped_steps=2, skipped_steps=0, global_step=1,
        )
        self.assertFalse(result.advanced)
        self.assertTrue(opt.state_dict()["async_adamw"]["pending"])
        self.assertTrue(torch.equal(a, torch.ones_like(a)) and torch.equal(b, torch.ones_like(b)))
        opt.publish_pending_update()
        torch.testing.assert_close(a, torch.full_like(a, 0.9))
        torch.testing.assert_close(b, torch.full_like(b, 0.8))

    def test_async_adamw_worker_failure_propagates_without_publication(self):
        p = torch.nn.Parameter(torch.tensor([2., 1.]))
        optimizer = self.build(p, "async_cpu_adamw")

        def broken():
            raise RuntimeError("update failed")

        optimizer._update = broken
        p.grad = torch.ones_like(p)
        optimizer.step()
        for action in (optimizer.state_dict, optimizer.publish_pending_update, optimizer.close_async_updates):
            with self.assertRaisesRegex(RuntimeError, "update failed"):
                action()
        torch.testing.assert_close(p, torch.tensor([2., 1.]))
        self.assertFalse(hasattr(self.build(p, "adamw"), "publish_pending_update"))


class OptimizerConfigurationTests(unittest.TestCase):
    def test_grouped_adamw_runtime_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            for name in ("adamw_foreach", "adamw_fused"):
                path.write_text(
                    'preset = "sparse_moe_test"\n[model]\ntype = "sparse_moe_test"\n'
                    f'[optimizer]\ntype = "{name}"\n', encoding="utf-8",
                )
                cfg = load_config(path)
                self.assertEqual(cfg.optimizer.type, name)
                validate_training_runtime_config(cfg)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_grouped_adamw_preserves_clipped_updates_and_resume(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for name in ("adamw_foreach", "adamw_fused"):
                with self.subTest(device=device, optimizer=name):
                    self._compare_grouped_updates(name, device)

    def _compare_grouped_updates(self, name, device):
        def make(kind):
            params = [torch.nn.Parameter(torch.linspace(-1, 1, 16, device=device).reshape(4, 4) + i / 10)
                      for i in range(8)]
            named = [(f"layer.{i}.lora_{'a' if i % 2 else 'b'}", p) for i, p in enumerate(params)]
            result = build_optimizer(params=params, named_params=named, optimizer_type=kind, lr=0.002,
                                     weight_decay=0.01, loraplus_lr_ratio=2, allow_fallback=False)
            self.assertEqual(result.resolved_type, kind)
            self.assertFalse(result.used_fallback)
            return params, result.optimizer

        reference, baseline = make("adamw")
        params, opt = make(name)
        self.assertIsNone(baseline.defaults["foreach"])
        self.assertIsNone(baseline.defaults["fused"])
        self.assertEqual(len(opt.param_groups), 2)
        self.assertTrue(all(g[name.split("_")[1]] for g in opt.param_groups))
        for step in range(4):
            if step == 2:
                previous = params
                state = copy.deepcopy(opt.state_dict())
                params, opt = make(name)
                for new, old in zip(params, previous, strict=True):
                    new.detach().copy_(old)
                opt.load_state_dict(state)
            for tensors, optimizer in ((reference, baseline), (params, opt)):
                optimizer.zero_grad(set_to_none=True)
                for micro in range(2):
                    loss = sum((p * (micro + 1)).square().mean() for i, p in enumerate(tensors) if i != step)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(tensors, 0.1)
                optimizer.step()
            for i, (p, ref) in enumerate(zip(params, reference, strict=True)):
                torch.testing.assert_close(p, ref, rtol=2e-6, atol=1e-7)
                if ref in baseline.state:
                    self.assertEqual(opt.state[p]["step"].item(), step + 1 - int(i <= step))
                    for key in ("exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(opt.state[p][key], baseline.state[ref][key], rtol=2e-6, atol=1e-7)
                else:
                    self.assertNotIn(p, opt.state)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_grouped_adamw_rejects_stochastic_rounding(self):
        for kind in ("adamw_fused", "adamw_foreach"):
            with self.assertRaisesRegex(ValueError, "stochastic rounding"):
                build_optimizer(params=[torch.nn.Parameter(torch.ones(2))], optimizer_type=kind,
                                lr=0.001, weight_decay=0, stochastic_rounding=True, allow_fallback=False)

    def test_maop_policy_is_default_off_validated_and_resumable(self) -> None:
        self.assertNotIn(
            "momentum_anchor",
            TrainingPolicySet.from_config(TrainingConfig()).active_names,
        )
        config = TrainingConfig()
        config.training.policy_options = {
            "momentum_anchor": {"enabled": True, "start_after_steps": 3}
        }
        self.assertEqual(validate_training_policy_configs(config), [])
        policies = TrainingPolicySet.from_config(config)
        policy = policies._policies[0]
        policy.applied_steps = 4
        policy.projection_steps = 2
        payload = policies.state_dict()
        restored = TrainingPolicySet.from_config(config)
        restored.load_state_dict(payload)
        self.assertEqual(restored.state_dict(), payload)

        config.optimizer.type = "paged_adamw_8bit"
        errors = validate_training_policy_configs(config)
        self.assertTrue(any("optimizer.type='adamw'" in error for error in errors))

    def test_prodigy_controls_parse_and_validate(self) -> None:
        config = TrainingConfig.from_dict(
            {
                "optimizer": {
                    "type": "prodigy",
                    "prodigy_beta3": 0.95,
                    "prodigy_decouple": False,
                    "prodigy_use_bias_correction": True,
                    "prodigy_safeguard_warmup": True,
                    "prodigy_d0": 2e-6,
                    "prodigy_d_coef": 1.5,
                    "prodigy_growth_rate": 1.2,
                    "prodigy_slice_p": 3,
                }
            }
        )
        self.assertEqual(config.optimizer.prodigy_beta3, 0.95)
        self.assertFalse(config.optimizer.prodigy_decouple)
        self.assertTrue(config.optimizer.prodigy_use_bias_correction)
        self.assertTrue(config.optimizer.prodigy_safeguard_warmup)
        self.assertEqual(config.optimizer.prodigy_d0, 2e-6)
        self.assertEqual(config.optimizer.prodigy_d_coef, 1.5)
        self.assertEqual(config.optimizer.prodigy_growth_rate, 1.2)
        self.assertEqual(config.optimizer.prodigy_slice_p, 3)

        for key, value in {
            "prodigy_beta3": 1.0,
            "prodigy_d0": 0.0,
            "prodigy_d_coef": float("inf"),
            "prodigy_growth_rate": 0.9,
            "prodigy_slice_p": 0,
        }.items():
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    TrainingConfig.from_dict({"optimizer": {key: value}})

    def test_prodigy_warns_about_external_warmup(self) -> None:
        warning = warmup_optimizer_warning(optimizer_type="prodigy", warmup_steps=10)
        self.assertIsNotNone(warning)
        assert warning is not None
        self.assertIn("warmup_steps=0", warning)

    def test_shipped_prodigy_preset_disables_external_warmup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                'preset = "sparse_moe_test"\n\n[model]\ntype = "sparse_moe_test"\n',
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
        self.assertEqual(cfg.optimizer.type, "prodigy")
        self.assertEqual(cfg.training.warmup_steps, 0)

@unittest.skipIf(torch is None, "torch not installed")
class OptimizerRuntimeTests(unittest.TestCase):
    def test_maop_conflicting_global_gradient_is_orthogonalized(self) -> None:
        first = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
        second = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        optimizer = torch.optim.AdamW([first, second], lr=0.1)
        optimizer.state[first]["exp_avg"] = torch.tensor([1.0, 2.0])
        optimizer.state[second]["exp_avg"] = torch.tensor([3.0])
        first.grad = torch.tensor([-2.0, 1.0])
        second.grad = torch.tensor([-1.0])

        result = MomentumAnchoredOrthogonalProjection(chunk_size=1).apply(optimizer)

        self.assertTrue(result.projected)
        projected = torch.cat((first.grad, second.grad))
        anchor = torch.tensor([1.0, 2.0, 3.0])
        self.assertAlmostEqual(float(torch.dot(projected, anchor)), 0.0, places=6)
        expected = torch.tensor([-2.0, 1.0, -1.0]) - (-3.0 / 14.0) * anchor
        torch.testing.assert_close(projected, expected)

    def test_maop_synergistic_and_missing_anchor_paths_are_unchanged(self) -> None:
        parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
        optimizer = torch.optim.AdamW([parameter], lr=0.1)
        parameter.grad = torch.tensor([1.0, 2.0])
        original = parameter.grad.clone()
        projection = MomentumAnchoredOrthogonalProjection()
        self.assertFalse(projection.apply(optimizer).projected)
        torch.testing.assert_close(parameter.grad, original)

        optimizer.state[parameter]["exp_avg"] = torch.tensor([2.0, 1.0])
        self.assertFalse(projection.apply(optimizer).projected)
        torch.testing.assert_close(parameter.grad, original)

    def test_prodigy_builder_forwards_all_typed_controls(self) -> None:
        parameter = torch.nn.Parameter(torch.ones(4))
        result = build_optimizer(
            params=[parameter],
            optimizer_type="prodigy",
            lr=0.7,
            weight_decay=0.03,
            allow_fallback=False,
            prodigy_beta3=0.91,
            prodigy_decouple=False,
            prodigy_use_bias_correction=True,
            prodigy_safeguard_warmup=True,
            prodigy_d0=3e-6,
            prodigy_d_coef=1.4,
            prodigy_growth_rate=1.1,
            prodigy_slice_p=2,
        )
        group = result.optimizer.param_groups[0]
        self.assertEqual(result.resolved_type, "prodigy")
        self.assertEqual(group["beta3"], 0.91)
        self.assertFalse(group["decouple"])
        self.assertTrue(group["use_bias_correction"])
        self.assertTrue(group["safeguard_warmup"])
        self.assertEqual(group["d"], 3e-6)
        self.assertEqual(group["d_coef"], 1.4)
        self.assertEqual(group["growth_rate"], 1.1)
        self.assertEqual(group["slice_p"], 2)

    @unittest.skipIf(torch is None, "torch is required")
    def test_selected_expert_optimizer_updates_and_persists_only_selected_rows(self) -> None:
        parameter = torch.nn.Parameter(torch.zeros(4, 3))
        parameter.grad = torch.ones_like(parameter)
        optimizer = SelectedExpertAdamW(
            [parameter],
            expert_ids=(1, 3),
            lr=0.1,
        )
        optimizer.step()
        torch.testing.assert_close(parameter[0], torch.zeros(3))
        torch.testing.assert_close(parameter[2], torch.zeros(3))
        self.assertTrue(bool((parameter[1] != 0).all()))
        self.assertTrue(bool((parameter[3] != 0).all()))
        state = optimizer.state[parameter]
        self.assertEqual(tuple(state["exp_avg"].shape), (2, 3))
        payload = optimizer.state_dict()
        restored_parameter = torch.nn.Parameter(parameter.detach().clone())
        restored = SelectedExpertAdamW(
            [restored_parameter],
            expert_ids=(1, 3),
            lr=0.1,
        )
        restored.load_state_dict(payload)
        self.assertEqual(
            tuple(restored.state[restored_parameter]["expert_ids"].tolist()),
            (1, 3),
        )

    def test_selected_expert_optimizer_owns_per_parameter_rows(self) -> None:
        first = torch.nn.Parameter(torch.zeros(4, 2))
        second = torch.nn.Parameter(torch.zeros(4, 2))
        first.grad = torch.ones_like(first)
        second.grad = torch.ones_like(second)
        optimizer = SelectedExpertAdamW(
            [first, second],
            named_params=[("first", first), ("second", second)],
            expert_ids_by_name={"first": (0, 2), "second": (1,)},
            lr=0.1,
        )
        optimizer.step()

        self.assertTrue(bool((first[[0, 2]] != 0).all()))
        self.assertTrue(bool((first[[1, 3]] == 0).all()))
        self.assertTrue(bool((second[1] != 0).all()))
        self.assertTrue(bool((second[[0, 2, 3]] == 0).all()))
        self.assertEqual(tuple(optimizer.state[first]["exp_avg"].shape), (2, 2))
        self.assertEqual(tuple(optimizer.state[second]["exp_avg"].shape), (1, 2))

        payload = optimizer.state_dict()
        incompatible_first = torch.nn.Parameter(first.detach().clone())
        incompatible_second = torch.nn.Parameter(second.detach().clone())
        incompatible = SelectedExpertAdamW(
            [incompatible_first, incompatible_second],
            named_params=[
                ("first", incompatible_first),
                ("second", incompatible_second),
            ],
            expert_ids_by_name={"first": (0,), "second": (1,)},
            lr=0.1,
        )
        with self.assertRaisesRegex(ValueError, "selection mismatch"):
            incompatible.load_state_dict(payload)

    def test_solo_sparse_second_step_matches_dense_adamw(self):
        for zeros in (0, 10, 50, 98):
            with self.subTest(zeros=zeros), torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                grad = torch.zeros(1, 10, 10)
                grad.flatten()[:100 - zeros] = torch.tensor([1., 0.4375]).repeat((100 - zeros) // 2)
                param = torch.nn.Parameter(torch.zeros_like(grad))
                dense = torch.nn.Parameter(torch.zeros_like(grad))
                options = dict(lr=0.001, weight_decay=0., betas=SOLO_4_2_BETAS)
                solo = SelectedExpertAdamW(
                    [param], expert_ids=(0,), state_format=SOLO_4_2_STATE_FORMAT, **options
                )
                reference = torch.optim.AdamW([dense], **options)
                param.grad = dense.grad = grad
                solo.step()
                reference.step()
                before, baseline = param.detach().clone(), dense.detach().clone()
                param.grad = dense.grad = torch.zeros_like(grad)
                solo.step()
                reference.step()
                torch.testing.assert_close(param - before, dense - baseline, atol=1e-9, rtol=1e-5)

    def test_solo_sparse_legacy_collapsed_block(self):
        first = encode_signed_de_4bit(torch.tensor([1., 0.4375, 0.]))
        second = encode_unsigned_qema_2bit(torch.tensor([1., 0., 0.]))
        m, v = decode_solo_4_2_moments(first.state_dict(), second.state_dict(), device="cpu")
        self.assertTrue((v[m != 0] > 0).all())
        self.assertEqual(v[2], 0.)

    def test_solo_sparse_qema_boundaries(self):
        for values in ([0.] * 128, [0., 1., 0.], [1e-12] * 3, [0., 1e-12, 1.]):
            with self.subTest(values=values[:3]):
                source = torch.tensor(values)
                decoded = decode_unsigned_qema_2bit(encode_unsigned_qema_2bit(source))
                self.assertTrue(torch.isfinite(decoded).all())
                self.assertTrue((decoded[source > 0] > 0).all())
                if source.unique().numel() <= 2:
                    self.assertTrue(torch.equal(decoded, source))

    def test_solo_4_2_codecs_match_exact_levels_and_pack_tail(self) -> None:
        first = torch.tensor(SIGNED_DE_4BIT_LEVELS).repeat(8)
        first_payload = encode_signed_de_4bit(first)
        self.assertEqual(first_payload.codes.dtype, torch.uint8)
        self.assertEqual(first_payload.codes.numel(), 64)
        torch.testing.assert_close(decode_signed_de_4bit(first_payload), first)

        tail_payload = encode_signed_de_4bit(torch.linspace(-1.0, 1.0, 130))
        self.assertEqual(tuple(decode_signed_de_4bit(tail_payload).shape), (130,))
        self.assertTrue(bool(torch.isfinite(decode_signed_de_4bit(tail_payload)).all()))

        second = torch.tensor([1.0, 0.5, 0.25, 0.125]).repeat(32)
        second_payload = encode_unsigned_qema_2bit(second)
        self.assertEqual(second_payload.codes.dtype, torch.uint8)
        self.assertEqual(second_payload.codes.numel(), 32)
        torch.testing.assert_close(decode_unsigned_qema_2bit(second_payload), second)

    def test_solo_4_2_selected_expert_state_is_compact_and_exactly_resumable(
        self,
    ) -> None:
        parameter = torch.nn.Parameter(torch.zeros(4, 8, 8))
        gradient = torch.linspace(-1.0, 1.0, parameter.numel()).view_as(parameter)
        parameter.grad = gradient.clone()
        optimizer = SelectedExpertAdamW(
            [parameter],
            expert_ids=(1, 3),
            lr=0.01,
            betas=SOLO_4_2_BETAS,
            state_format=SOLO_4_2_STATE_FORMAT,
        )
        torch.manual_seed(123)
        optimizer.step()

        torch.testing.assert_close(parameter[[0, 2]], torch.zeros(2, 8, 8))
        state = optimizer.state[parameter]
        self.assertIsInstance(state["exp_avg"], dict)
        self.assertIsInstance(state["exp_avg_sq"], dict)
        packed_bytes = packed_solo_4_2_state_nbytes(
            state["exp_avg"],
            state["exp_avg_sq"],
        )
        native_bf16_bytes = 2 * 2 * 8 * 8 * 2
        self.assertLess(packed_bytes, native_bf16_bytes)

        payload = copy.deepcopy(optimizer.state_dict())
        saved_parameter = parameter.detach().clone()
        saved_rng = torch.random.get_rng_state()
        next_gradient = gradient.flip(0)
        parameter.grad = next_gradient.clone()
        optimizer.step()
        expected = parameter.detach().clone()

        restored_parameter = torch.nn.Parameter(saved_parameter)
        restored = SelectedExpertAdamW(
            [restored_parameter],
            expert_ids=(1, 3),
            lr=0.01,
            betas=SOLO_4_2_BETAS,
            state_format=SOLO_4_2_STATE_FORMAT,
        )
        restored.load_state_dict(payload)
        torch.random.set_rng_state(saved_rng)
        restored_parameter.grad = next_gradient.clone()
        restored.step()
        torch.testing.assert_close(restored_parameter, expected, rtol=0, atol=0)

        native = SelectedExpertAdamW(
            [torch.nn.Parameter(saved_parameter.clone())],
            expert_ids=(1, 3),
            lr=0.01,
        )
        with self.assertRaisesRegex(ValueError, "execution policy mismatch"):
            native.load_state_dict(payload)

        malformed = copy.deepcopy(payload)
        parameter_id = malformed["param_groups"][0]["params"][0]
        malformed["state"][parameter_id]["exp_avg"]["shape"] = (1, 16, 8)
        incompatible = SelectedExpertAdamW(
            [torch.nn.Parameter(saved_parameter.clone())],
            expert_ids=(1, 3),
            lr=0.01,
            betas=SOLO_4_2_BETAS,
            state_format=SOLO_4_2_STATE_FORMAT,
        )
        with self.assertRaisesRegex(ValueError, "topology mismatch"):
            incompatible.load_state_dict(malformed)

    def test_solo_4_2_optimizer_registry_selects_canonical_finetune_betas(
        self,
    ) -> None:
        parameter = torch.nn.Parameter(torch.zeros(4, 8, 8))
        result = build_optimizer(
            params=[parameter],
            optimizer_type="selected_expert_adamw_4_2bit",
            lr=1e-3,
            weight_decay=0.0,
            allow_fallback=False,
            selected_expert_ids=(0, 2),
        )
        self.assertEqual(result.resolved_type, "selected_expert_adamw_4_2bit")
        self.assertEqual(result.optimizer.param_groups[0]["betas"], SOLO_4_2_BETAS)

    def test_selected_expert_adam_mini_matches_neuron_partition_oracle(
        self,
    ) -> None:
        parameter = torch.nn.Parameter(torch.zeros(4, 3, 8))
        gradient = torch.arange(1, parameter.numel() + 1, dtype=torch.float32).view_as(
            parameter
        )
        parameter.grad = gradient.clone()
        optimizer = SelectedExpertAdamMini(
            [parameter],
            expert_ids=(1, 3),
            lr=0.1,
            betas=(0.0, 0.0),
            eps=0.0,
        )
        optimizer.step()

        selected_gradient = gradient[[1, 3]]
        expected = -0.1 * selected_gradient / selected_gradient.square().mean(
            dim=-1,
            keepdim=True,
        ).sqrt()
        torch.testing.assert_close(parameter[[1, 3]], expected)
        torch.testing.assert_close(parameter[[0, 2]], torch.zeros(2, 3, 8))
        state = optimizer.state[parameter]
        self.assertEqual(tuple(state["exp_avg"].shape), (2, 3, 8))
        self.assertEqual(tuple(state["exp_avg_sq_mean"].shape), (2, 3, 1))
        native_selected_adam_bytes = 2 * selected_gradient.numel() * 4
        self.assertLess(
            estimate_selected_expert_adam_mini_state_bytes(optimizer),
            native_selected_adam_bytes,
        )

    def test_selected_expert_adam_mini_resume_and_topology_are_exact(self) -> None:
        parameter = torch.nn.Parameter(torch.zeros(4, 4, 8))
        first_gradient = torch.linspace(-1.0, 1.0, parameter.numel()).view_as(
            parameter
        )
        parameter.grad = first_gradient.clone()
        optimizer = SelectedExpertAdamMini(
            [parameter],
            expert_ids=(0, 2),
            lr=0.01,
        )
        optimizer.step()
        payload = copy.deepcopy(optimizer.state_dict())
        saved_parameter = parameter.detach().clone()

        next_gradient = first_gradient.flip(-1)
        parameter.grad = next_gradient.clone()
        optimizer.step()
        expected = parameter.detach().clone()

        restored_parameter = torch.nn.Parameter(saved_parameter.clone())
        restored = SelectedExpertAdamMini(
            [restored_parameter],
            expert_ids=(0, 2),
            lr=0.01,
        )
        restored.load_state_dict(payload)
        restored_parameter.grad = next_gradient.clone()
        restored.step()
        torch.testing.assert_close(restored_parameter, expected, rtol=0, atol=0)

        malformed = copy.deepcopy(payload)
        parameter_id = malformed["param_groups"][0]["params"][0]
        malformed["state"][parameter_id]["exp_avg_sq_mean"] = torch.zeros(2, 2, 1)
        incompatible = SelectedExpertAdamMini(
            [torch.nn.Parameter(saved_parameter.clone())],
            expert_ids=(0, 2),
            lr=0.01,
        )
        with self.assertRaisesRegex(ValueError, "second-moment topology"):
            incompatible.load_state_dict(malformed)

    def test_selected_expert_adam_mini_registry_uses_exact_plan(self) -> None:
        parameter = torch.nn.Parameter(torch.zeros(4, 3, 8))
        result = build_optimizer(
            params=[parameter],
            optimizer_type="selected_expert_adam_mini",
            lr=1e-3,
            weight_decay=0.0,
            allow_fallback=False,
            selected_expert_ids=(1, 3),
        )
        self.assertEqual(result.resolved_type, "selected_expert_adam_mini")
        self.assertIsInstance(result.optimizer, SelectedExpertAdamMini)
        self.assertEqual(result.optimizer.expert_ids, (1, 3))

    def test_selected_expert_muon_matches_reference_and_keeps_compact_state(
        self,
    ) -> None:
        parameter = torch.nn.Parameter(torch.zeros(4, 3, 2))
        gradient = torch.tensor(
            [
                [[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]],
                [[2.0, 1.0], [4.0, 3.0], [6.0, 5.0]],
                [[1.0, -1.0], [2.0, -3.0], [5.0, -8.0]],
                [[3.0, 2.0], [1.0, 4.0], [5.0, 7.0]],
            ]
        )
        parameter.grad = gradient.clone()
        optimizer = SelectedExpertMuon(
            [parameter],
            expert_ids=(1, 3),
            lr=0.1,
            momentum=0.0,
            nesterov=False,
            reference_orthogonalization=True,
        )
        expected_direction = muon_matrix_direction(
            gradient[[1, 3]],
            ns_steps=5,
            rms_target=0.2,
            reference=True,
        )
        optimizer.step()

        torch.testing.assert_close(
            parameter[[1, 3]],
            -0.1 * expected_direction,
        )
        torch.testing.assert_close(parameter[[0, 2]], torch.zeros(2, 3, 2))
        state = optimizer.state[parameter]
        self.assertEqual(tuple(state["momentum_buffer"].shape), (2, 3, 2))
        self.assertEqual(state["momentum_buffer"].dtype, torch.float32)
        self.assertEqual(
            estimate_selected_expert_muon_state_bytes(optimizer),
            2 * 3 * 2 * 4 + 4 * 8,
        )

    def test_selected_expert_adamuon_matches_algorithm_one(self) -> None:
        parameter = torch.nn.Parameter(torch.zeros(3, 2, 3))
        gradient = torch.tensor(
            [
                [[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]],
                [[2.0, 3.0, 5.0], [7.0, 11.0, 13.0]],
                [[-1.0, 4.0, 2.0], [3.0, -5.0, 6.0]],
            ]
        )
        parameter.grad = gradient.clone()
        optimizer = SelectedExpertAdaMuon(
            [parameter],
            expert_ids=(0, 2),
            lr=0.05,
            momentum=0.5,
            nesterov=False,
            eps=1e-8,
            reference_orthogonalization=True,
        )
        second = torch.zeros_like(gradient[[0, 2]])
        expected_direction = adamuon_matrix_direction(
            gradient[[0, 2]],
            second,
            beta=0.5,
            eps=1e-8,
            ns_steps=5,
            rms_target=0.2,
            reference=True,
        )
        optimizer.step()

        torch.testing.assert_close(
            parameter[[0, 2]],
            -0.05 * expected_direction,
        )
        torch.testing.assert_close(parameter[1], torch.zeros(2, 3))
        state = optimizer.state[parameter]
        torch.testing.assert_close(state["second_moment"], second)
        rms = expected_direction.square().mean(dim=(-2, -1)).sqrt()
        torch.testing.assert_close(rms, torch.full_like(rms, 0.2))

    def test_selected_expert_muon_plan_and_algorithm_are_checkpoint_bound(
        self,
    ) -> None:
        parameter = torch.nn.Parameter(torch.zeros(4, 2, 2))
        parameter.grad = torch.ones_like(parameter)
        optimizer = SelectedExpertMuon(
            [parameter],
            expert_ids=(0, 2),
            lr=0.01,
            reference_orthogonalization=True,
        )
        optimizer.step()
        payload = optimizer.state_dict()

        incompatible_parameter = torch.nn.Parameter(parameter.detach().clone())
        incompatible = SelectedExpertMuon(
            [incompatible_parameter],
            expert_ids=(0,),
            lr=0.01,
            reference_orthogonalization=True,
        )
        with self.assertRaisesRegex(ValueError, "selection mismatch"):
            incompatible.load_state_dict(payload)

        different_algorithm_parameter = torch.nn.Parameter(
            parameter.detach().clone()
        )
        different_algorithm = SelectedExpertAdaMuon(
            [different_algorithm_parameter],
            expert_ids=(0, 2),
            lr=0.01,
        )
        with self.assertRaisesRegex(ValueError, "algorithm mismatch"):
            different_algorithm.load_state_dict(payload)

    def test_selected_expert_muon_factory_and_matrix_contract(self) -> None:
        parameter = torch.nn.Parameter(torch.zeros(3, 2, 4))
        result = build_optimizer(
            params=[parameter],
            named_params=[("experts.w1", parameter)],
            optimizer_type="selected_expert_adamuon",
            lr=0.01,
            weight_decay=0.1,
            allow_fallback=False,
            selected_expert_plan={"experts.w1": (1,)},
            muon_momentum=0.9,
            muon_nesterov=False,
            muon_ns_steps=4,
            muon_eps=1e-7,
            muon_rms_target=0.15,
        )
        self.assertIsInstance(result.optimizer, SelectedExpertAdaMuon)
        self.assertEqual(result.resolved_type, "selected_expert_adamuon")
        self.assertEqual(result.optimizer.param_groups[0]["ns_steps"], 4)

        non_matrix = torch.nn.Parameter(torch.zeros(3, 4))
        with self.assertRaisesRegex(ValueError, "ndim=3"):
            SelectedExpertMuon([non_matrix], expert_ids=(0,))

    def test_exact_polar_reference_is_semi_orthogonal(self) -> None:
        matrix = torch.tensor(
            [
                [[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]],
                [[2.0, -1.0], [4.0, 3.0], [1.0, 6.0]],
            ]
        )
        polar = orthogonalize_matrix_reference(matrix)
        identity = torch.eye(2).expand(2, 2, 2)
        torch.testing.assert_close(
            polar.mT @ polar,
            identity,
            atol=1e-5,
            rtol=1e-5,
        )

    def test_newton_schulz_preserves_reference_polar_orientation(self) -> None:
        torch.manual_seed(41)
        matrix = torch.randn(4, 5, 3)
        reference = orthogonalize_matrix_reference(matrix)
        optimized = orthogonalize_matrix_newton_schulz(matrix, steps=5)
        cosine = torch.nn.functional.cosine_similarity(
            reference.flatten(1),
            optimized.flatten(1),
            dim=1,
        )
        self.assertTrue(bool((cosine > 0.98).all()), cosine)

    def test_optional_8bit_backend_has_explicit_fallback_policy(self) -> None:
        params = [torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))]
        with patch("importlib.import_module", side_effect=ModuleNotFoundError("no bnb")):
            result = build_optimizer(
                params=params,
                optimizer_type="adamw_8bit",
                lr=1e-3,
                weight_decay=0.0,
                allow_fallback=True,
            )
        self.assertEqual(result.resolved_type, "adamw")
        self.assertTrue(result.used_fallback)

        with patch("importlib.import_module", side_effect=ModuleNotFoundError("no bnb")):
            with self.assertRaises(RuntimeError):
                build_optimizer(
                    params=params,
                    optimizer_type="adamw_8bit",
                    lr=1e-3,
                    weight_decay=0.0,
                    allow_fallback=False,
                )

    def test_removed_schedule_free_alias_fails_explicitly(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        with self.assertRaisesRegex(ValueError, "Unknown optimizer"):
            build_optimizer(
                params=[parameter],
                optimizer_type="schedule_free_adamw",
                lr=1e-2,
                weight_decay=0.0,
                allow_fallback=True,
            )

    def test_adamw_constructor_failure_is_not_silently_reimplemented(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        with patch(
            "mirai.core.training.optim.optimizer._TORCH_ADAMW",
            side_effect=RuntimeError("constructor failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "constructor failed"):
                build_optimizer(
                    params=[parameter],
                    optimizer_type="adamw",
                    lr=1e-2,
                    weight_decay=0.0,
                    allow_fallback=True,
                )


@unittest.skipIf(torch is None, "torch is required")
class LoRAProContractTests(unittest.TestCase):
    @staticmethod
    def _pair(
        *,
        grouped: bool = False,
        dtype=None,
    ) -> LoRAFactorPair:
        resolved_dtype = dtype or torch.float32
        prefix = (2,) if grouped else ()
        generator = torch.Generator().manual_seed(31)
        lora_a = torch.nn.Parameter(
            torch.randn(
                *prefix,
                2,
                4,
                generator=generator,
                dtype=resolved_dtype,
            )
        )
        lora_b = torch.nn.Parameter(
            torch.zeros(*prefix, 5, 2, dtype=resolved_dtype)
        )
        return LoRAFactorPair(
            name="target",
            lora_a=lora_a,
            lora_b=lora_b,
            scale=2.0,
        )

    def test_gradient_correction_matches_full_weight_tangent_projection(
        self,
    ) -> None:
        generator = torch.Generator().manual_seed(13)
        lora_a = torch.randn(2, 4, generator=generator)
        lora_b = torch.randn(5, 2, generator=generator)
        full_gradient = torch.randn(5, 4, generator=generator)
        scale = 1.7
        raw_a = scale * lora_b.transpose(0, 1) @ full_gradient
        raw_b = scale * full_gradient @ lora_a.transpose(0, 1)

        corrected_a, corrected_b = lora_pro_correct_gradients(
            lora_a=lora_a,
            lora_b=lora_b,
            grad_a=raw_a,
            grad_b=raw_b,
            scale=scale,
            damping=1e-8,
            solve_gauge=False,
        )
        equivalent = lora_pro_equivalent_gradient(
            lora_a=lora_a,
            lora_b=lora_b,
            grad_a=corrected_a,
            grad_b=corrected_b,
            scale=scale,
        )
        projection_b = lora_b @ torch.linalg.pinv(
            lora_b.transpose(0, 1) @ lora_b,
            hermitian=True,
        ) @ lora_b.transpose(0, 1)
        projection_a = lora_a.transpose(0, 1) @ torch.linalg.pinv(
            lora_a @ lora_a.transpose(0, 1),
            hermitian=True,
        ) @ lora_a
        identity_b = torch.eye(lora_b.shape[0])
        expected = (
            projection_b @ full_gradient
            + (identity_b - projection_b) @ full_gradient @ projection_a
        )
        torch.testing.assert_close(equivalent, expected, rtol=2e-5, atol=2e-5)

    def test_positive_sylvester_solver_satisfies_matrix_equation(self) -> None:
        left_base = torch.tensor([[2.0, -0.5], [0.25, 1.5]])
        right_base = torch.tensor([[1.0, 0.5], [-0.25, 2.0]])
        left = left_base.transpose(0, 1) @ left_base
        right = right_base.transpose(0, 1) @ right_base
        value = torch.tensor([[0.5, -1.0], [2.0, 0.25]])
        solution = solve_positive_sylvester(
            left,
            right,
            value,
            damping=1e-8,
        )
        torch.testing.assert_close(
            left @ solution + solution @ right,
            value,
            rtol=2e-5,
            atol=2e-5,
        )

    def test_adamw_step_matches_algorithm_two_reference(self) -> None:
        generator = torch.Generator().manual_seed(73)
        lora_a = torch.nn.Parameter(torch.randn(2, 4, generator=generator))
        lora_b = torch.nn.Parameter(torch.randn(5, 2, generator=generator))
        pair = LoRAFactorPair(
            name="reference",
            lora_a=lora_a,
            lora_b=lora_b,
            scale=1.5,
        )
        raw_a = torch.randn(lora_a.shape, generator=generator)
        raw_b = torch.randn(lora_b.shape, generator=generator)
        lora_a.grad = raw_a.clone()
        lora_b.grad = raw_b.clone()
        before_a = lora_a.detach().clone()
        before_b = lora_b.detach().clone()
        damping = 1e-6
        epsilon = 1e-6
        learning_rate = 0.02

        gram_a = before_a @ before_a.transpose(0, 1)
        gram_b = before_b.transpose(0, 1) @ before_b
        identity = torch.eye(pair.rank)
        inverse_a = torch.linalg.solve(
            gram_a + damping * identity,
            identity,
        )
        inverse_b = torch.linalg.solve(
            gram_b + damping * identity,
            identity,
        )
        scale_squared = pair.scale**2
        preliminary_a = inverse_b @ raw_a / scale_squared
        preliminary_b = (
            raw_b
            - before_b @ inverse_b @ before_b.transpose(0, 1) @ raw_b
        ) @ inverse_a / scale_squared
        equivalent = pair.scale * (
            preliminary_b @ before_a + before_b @ preliminary_a
        )
        adam_gradient = equivalent / (equivalent.abs() + epsilon)
        pseudo_a = pair.scale * before_b.transpose(0, 1) @ adam_gradient
        pseudo_b = pair.scale * adam_gradient @ before_a.transpose(0, 1)
        base_a = inverse_b @ pseudo_a / scale_squared
        base_b = (
            pseudo_b
            - before_b @ inverse_b @ before_b.transpose(0, 1) @ pseudo_b
        ) @ inverse_a / scale_squared
        right_hand_side = (
            -inverse_b @ pseudo_a @ before_a.transpose(0, 1)
            / scale_squared
        )
        operator_columns = []
        for row in range(pair.rank):
            for column in range(pair.rank):
                basis = torch.zeros(pair.rank, pair.rank)
                basis[row, column] = 1.0
                operator_columns.append(
                    (gram_b @ basis + basis @ gram_a).reshape(-1)
                )
        gauge = torch.linalg.solve(
            torch.stack(operator_columns, dim=1),
            right_hand_side.reshape(-1),
        ).reshape(pair.rank, pair.rank)
        expected_a = before_a - learning_rate * (
            base_a + gauge @ before_a
        )
        expected_b = before_b - learning_rate * (
            base_b - before_b @ gauge
        )

        optimizer = LoRAProAdamW(
            [lora_a, lora_b],
            pairs=[pair],
            lr=learning_rate,
            betas=(0.0, 0.0),
            eps=epsilon,
            damping=damping,
        )
        optimizer.step()
        torch.testing.assert_close(lora_a, expected_a, rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(lora_b, expected_b, rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(
            optimizer.state[lora_a]["exp_avg"],
            equivalent.unsqueeze(0),
            rtol=3e-5,
            atol=3e-5,
        )

    def test_grouped_zero_b_step_uses_full_fp32_moments_and_roundtrips(
        self,
    ) -> None:
        pair = self._pair(grouped=True, dtype=torch.bfloat16)
        pair.lora_a.grad = torch.ones_like(pair.lora_a)
        pair.lora_b.grad = torch.full_like(pair.lora_b, 0.25)
        optimizer = LoRAProAdamW(
            [pair.lora_a, pair.lora_b],
            pairs=[pair],
            lr=0.01,
        )
        optimizer.step()

        state = optimizer.state[pair.lora_a]
        self.assertEqual(state["exp_avg"].dtype, torch.float32)
        self.assertEqual(tuple(state["exp_avg"].shape), (2, 5, 4))
        self.assertEqual(
            optimizer.estimated_state_bytes,
            estimate_lora_pro_state_bytes([pair]),
        )
        self.assertTrue(bool(torch.isfinite(pair.lora_b).all()))
        self.assertTrue(bool((pair.lora_b != 0).any()))

        payload = optimizer.state_dict()
        restored_pair = self._pair(grouped=True, dtype=torch.bfloat16)
        restored = LoRAProAdamW(
            [restored_pair.lora_a, restored_pair.lora_b],
            pairs=[restored_pair],
            lr=0.01,
        )
        restored.load_state_dict(payload)
        restored_state = restored.state[restored_pair.lora_a]
        self.assertEqual(restored_state["exp_avg"].dtype, torch.float32)
        self.assertEqual(restored_state["exp_avg_sq"].dtype, torch.float32)
        torch.testing.assert_close(
            restored_state["exp_avg"],
            state["exp_avg"],
        )

    def test_factory_rejects_topology_mismatch(self) -> None:
        pair = self._pair()
        result = build_optimizer(
            params=[pair.lora_a, pair.lora_b],
            optimizer_type="lora_pro_adamw",
            lr=1e-3,
            weight_decay=0.0,
            allow_fallback=False,
            lora_pairs=(pair,),
        )
        self.assertIsInstance(result.optimizer, LoRAProAdamW)

        incompatible = LoRAFactorPair(
            name="other",
            lora_a=torch.nn.Parameter(pair.lora_a.detach().clone()),
            lora_b=torch.nn.Parameter(pair.lora_b.detach().clone()),
            scale=pair.scale,
        )
        restored = LoRAProAdamW(
            [incompatible.lora_a, incompatible.lora_b],
            pairs=[incompatible],
        )
        with self.assertRaisesRegex(ValueError, "topology"):
            restored.load_state_dict(result.optimizer.state_dict())


@unittest.skipIf(torch is None, "torch is required")
class LoRAMuonContractTests(unittest.TestCase):
    @staticmethod
    def _pair(*, grouped: bool = False, dtype=None) -> LoRAFactorPair:
        resolved_dtype = dtype or torch.float32
        prefix = (2,) if grouped else ()
        generator = torch.Generator().manual_seed(101)
        lora_a = torch.nn.Parameter(
            torch.randn(
                *prefix,
                3,
                5,
                generator=generator,
                dtype=resolved_dtype,
            )
        )
        lora_b = torch.nn.Parameter(
            torch.randn(
                *prefix,
                7,
                3,
                generator=generator,
                dtype=resolved_dtype,
            )
        )
        return LoRAFactorPair(
            name="target",
            lora_a=lora_a,
            lora_b=lora_b,
            scale=2.0,
        )

    def test_newton_schulz_primitives_match_svd_and_eigh_oracles(self) -> None:
        generator = torch.Generator().manual_seed(113)
        matrix = torch.randn(9, 3, generator=generator)
        gram_source = torch.randn(6, 3, generator=generator)
        psd = gram_source.transpose(0, 1) @ gram_source
        torch.testing.assert_close(
            matrix_sign_newton_schulz(matrix),
            matrix_sign_reference(matrix),
            rtol=2e-2,
            atol=2e-2,
        )
        torch.testing.assert_close(
            psd_inverse_sqrt_newton_schulz(psd),
            psd_inverse_sqrt_reference(psd),
            rtol=3e-2,
            atol=3e-2,
        )

    def test_factor_directions_match_independent_algorithm_one_oracle(
        self,
    ) -> None:
        pair = self._pair()
        generator = torch.Generator().manual_seed(127)
        moment_a = torch.randn(pair.lora_a.shape, generator=generator)
        moment_b = torch.randn(pair.lora_b.shape, generator=generator)

        def inverse_root(value):
            norm = torch.linalg.matrix_norm(value, ord="fro")
            normalized = value / norm + 1e-5 * torch.eye(value.shape[-1])
            eigenvalues, eigenvectors = torch.linalg.eigh(normalized)
            return (
                norm.rsqrt()
                * eigenvectors
                @ torch.diag(eigenvalues.rsqrt())
                @ eigenvectors.transpose(0, 1)
            )

        def matrix_sign(value):
            u, _, vh = torch.linalg.svd(value, full_matrices=False)
            return u @ vh

        root_for_a = inverse_root(
            pair.lora_b.detach().transpose(0, 1) @ pair.lora_b.detach()
        )
        root_for_b = inverse_root(
            pair.lora_a.detach() @ pair.lora_a.detach().transpose(0, 1)
        )
        expected_b = (
            -0.5
            / pair.scale
            * matrix_sign(moment_b @ root_for_b)
            @ root_for_b
        )
        expected_a = (
            -0.5
            / pair.scale
            * matrix_sign(moment_a.transpose(0, 1) @ root_for_a)
            @ root_for_a
        ).transpose(0, 1)
        actual_a, actual_b = lora_muon_factor_directions(
            lora_a=pair.lora_a,
            lora_b=pair.lora_b,
            moment_a=moment_a,
            moment_b=moment_b,
            scale=pair.scale,
            numerical="reference",
        )
        torch.testing.assert_close(actual_a, expected_a, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(actual_b, expected_b, rtol=2e-5, atol=2e-5)

    def test_scalar_gauge_rebalancing_preserves_product_and_direction(
        self,
    ) -> None:
        pair = self._pair()
        generator = torch.Generator().manual_seed(131)
        moment_a = torch.randn(pair.lora_a.shape, generator=generator)
        moment_b = torch.randn(pair.lora_b.shape, generator=generator)
        before_product = pair.lora_b.detach() @ pair.lora_a.detach()
        before_a, before_b = lora_muon_factor_directions(
            lora_a=pair.lora_a,
            lora_b=pair.lora_b,
            moment_a=moment_a,
            moment_b=moment_b,
            scale=pair.scale,
            numerical="reference",
        )
        before_direction = (
            pair.lora_b.detach() @ before_a
            + before_b @ pair.lora_a.detach()
        )
        rebalance_lora_muon_gauge(
            lora_a=pair.lora_a,
            lora_b=pair.lora_b,
            moment_a=moment_a,
            moment_b=moment_b,
            alpha=1.0,
        )
        after_a, after_b = lora_muon_factor_directions(
            lora_a=pair.lora_a,
            lora_b=pair.lora_b,
            moment_a=moment_a,
            moment_b=moment_b,
            scale=pair.scale,
            numerical="reference",
        )
        after_direction = (
            pair.lora_b.detach() @ after_a
            + after_b @ pair.lora_a.detach()
        )
        torch.testing.assert_close(
            pair.lora_b.detach() @ pair.lora_a.detach(),
            before_product,
            rtol=2e-5,
            atol=2e-5,
        )
        torch.testing.assert_close(
            after_direction,
            before_direction,
            rtol=3e-4,
            atol=3e-4,
        )

    def test_zero_b_boundary_and_grouped_bf16_state_roundtrip(self) -> None:
        pair = self._pair(grouped=True, dtype=torch.bfloat16)
        pair.lora_b.data.zero_()
        pair.lora_a.grad = torch.zeros_like(pair.lora_a)
        pair.lora_b.grad = torch.full_like(pair.lora_b, 0.25)
        optimizer = LoRAMuon(
            [pair.lora_a, pair.lora_b],
            pairs=[pair],
            lr=0.01,
            momentum=0.0,
            stochastic_rounding=True,
        )
        before_a = pair.lora_a.detach().clone()
        optimizer.step()
        self.assertTrue(bool(torch.isfinite(pair.lora_b).all()))
        self.assertTrue(bool((pair.lora_b != 0).any()))
        torch.testing.assert_close(pair.lora_a, before_a)
        state = optimizer.state[pair.lora_a]
        self.assertEqual(state["moment_a"].dtype, torch.float32)
        self.assertEqual(state["moment_b"].dtype, torch.float32)
        self.assertEqual(
            optimizer.estimated_state_bytes,
            estimate_lora_muon_state_bytes([pair]),
        )

        payload = optimizer.state_dict()
        restored_pair = self._pair(grouped=True, dtype=torch.bfloat16)
        restored = LoRAMuon(
            [restored_pair.lora_a, restored_pair.lora_b],
            pairs=[restored_pair],
            lr=0.01,
            momentum=0.0,
            stochastic_rounding=True,
        )
        restored.load_state_dict(payload)
        restored_state = restored.state[restored_pair.lora_a]
        torch.testing.assert_close(
            restored_state["moment_a"],
            state["moment_a"],
        )
        torch.testing.assert_close(
            restored_state["moment_b"],
            state["moment_b"],
        )

    def test_factory_and_topology_contract(self) -> None:
        pair = self._pair()
        result = build_optimizer(
            params=[pair.lora_a, pair.lora_b],
            optimizer_type="lora_muon",
            lr=0.01,
            weight_decay=0.01,
            allow_fallback=False,
            lora_pairs=(pair,),
            muon_momentum=0.9,
            lora_muon_gauge_rebalance_interval=4,
        )
        self.assertIsInstance(result.optimizer, LoRAMuon)
        incompatible = self._pair()
        incompatible = LoRAFactorPair(
            name="other",
            lora_a=incompatible.lora_a,
            lora_b=incompatible.lora_b,
            scale=incompatible.scale,
        )
        restored = LoRAMuon(
            [incompatible.lora_a, incompatible.lora_b],
            pairs=[incompatible],
            lr=0.01,
            momentum=0.9,
            weight_decay=0.01,
            gauge_rebalance_interval=4,
        )
        with self.assertRaisesRegex(ValueError, "topology"):
            restored.load_state_dict(result.optimizer.state_dict())


@unittest.skipIf(torch is None, "torch is required")
class RouterParameterGroupTests(unittest.TestCase):
    """Router parameters are addressable independently of the ffn group.

    The router weight lives at ``blocks.<i>.ffn.router.weight``, so a group
    resolver that matches ``ffn`` first makes the router unreachable.
    """

    def _named(self):
        return [
            ("blocks.0.ffn.router.weight", torch.nn.Parameter(torch.zeros(2))),
            ("blocks.0.ffn.experts.w1.weight", torch.nn.Parameter(torch.zeros(2))),
        ]

    def _lr_of(self, groups, param):
        for group in groups:
            if any(entry is param for entry in group["params"]):
                return float(group["lr"])
        raise AssertionError("parameter missing from every group")

    def _decay_of(self, groups, param):
        for group in groups:
            if any(entry is param for entry in group["params"]):
                return float(group["weight_decay"])
        raise AssertionError("parameter missing from every group")

    def test_router_multiplier_is_independent_of_ffn(self) -> None:
        named = self._named()
        groups = build_param_groups(
            named_params=named,
            base_lr=1.0,
            weight_decay=0.0,
            weight_decay_filter="none",
            loraplus_lr_ratio=1.0,
            module_lr_multipliers={"router": 0.1, "ffn": 2.0},
        )
        self.assertAlmostEqual(self._lr_of(groups, named[0][1]), 0.1)
        self.assertAlmostEqual(self._lr_of(groups, named[1][1]), 2.0)

    def test_router_inherits_ffn_multiplier_when_unset(self) -> None:
        named = self._named()
        groups = build_param_groups(
            named_params=named,
            base_lr=1.0,
            weight_decay=0.0,
            weight_decay_filter="none",
            loraplus_lr_ratio=1.0,
            module_lr_multipliers={"ffn": 2.0},
        )
        self.assertAlmostEqual(self._lr_of(groups, named[0][1]), 2.0)

    def test_router_aware_filter_exempts_router_from_decay(self) -> None:
        named = self._named()
        groups = build_param_groups(
            named_params=named,
            base_lr=1.0,
            weight_decay=0.05,
            weight_decay_filter="router_aware",
            loraplus_lr_ratio=1.0,
        )
        self.assertEqual(self._decay_of(groups, named[0][1]), 0.0)
        self.assertAlmostEqual(self._decay_of(groups, named[1][1]), 0.05)

    def test_default_filter_still_decays_the_router(self) -> None:
        named = self._named()
        groups = build_param_groups(
            named_params=named,
            base_lr=1.0,
            weight_decay=0.05,
            weight_decay_filter="lora_b_bias",
            loraplus_lr_ratio=1.0,
        )
        self.assertAlmostEqual(self._decay_of(groups, named[0][1]), 0.05)


@unittest.skipIf(torch is None, "torch is required")
class ESFTContractTests(unittest.TestCase):
    class _FakeRouter(torch.nn.Module):
        def forward(self, value):
            self.last_top_indices = torch.tensor([[0, 1]])
            self.last_top_scores = torch.tensor([[0.8, 0.2]])
            self.last_route_active_mask = None
            return value

    @staticmethod
    def _tiny_config(*, selection: str = "esft_gate") -> TrainingConfig:
        return TrainingConfig.from_dict(
            {
                "model": {
                    "params": {
                        "variant": "tiny-video",
                        "hidden_size": 16,
                        "attention_heads": 2,
                        "num_layers": 2,
                        "num_experts": 4,
                        "experts_per_token": 2,
                        "shared_experts": 0,
                        "latent_channels": 1,
                        "patch_size": 1,
                    }
                },
                "adapter": {
                    "type": "selected_expert",
                    "expert_selection": selection,
                    "esft_selection_mass": 0.2,
                    "esft_calibration_samples": 4,
                },
                "optimizer": {
                    "type": "selected_expert_adamw",
                    "weight_decay_filter": "none",
                },
            }
        )

    def test_gate_and_token_affinity_match_esft_equations_6_and_7(self) -> None:
        accumulator = ESFTAffinityAccumulator(num_experts=3)
        accumulator.observe(
            torch.tensor([[0, 1], [1, 2]]),
            torch.tensor([[0.75, 0.25], [0.60, 0.40]]),
        )
        torch.testing.assert_close(
            accumulator.normalized_scores("gate"),
            torch.tensor([0.375, 0.425, 0.200], dtype=torch.float64),
        )
        torch.testing.assert_close(
            accumulator.normalized_scores("token"),
            torch.tensor([0.25, 0.50, 0.25], dtype=torch.float64),
        )

    def test_selection_is_minimum_stable_equation_8_prefix(self) -> None:
        scores = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)
        self.assertEqual(
            select_esft_experts(scores, selection_mass=0.6),
            (0, 1),
        )
        tied = torch.tensor([0.4, 0.3, 0.3], dtype=torch.float64)
        self.assertEqual(
            select_esft_experts(tied, selection_mass=0.65),
            (0, 1),
        )

        first = ESFTAffinityAccumulator(num_experts=3)
        second = ESFTAffinityAccumulator(num_experts=3)
        first.observe(torch.tensor([[0, 1]]), torch.tensor([[0.9, 0.1]]))
        second.observe(torch.tensor([[1, 2]]), torch.tensor([[0.2, 0.8]]))
        plan = build_esft_selection_plan(
            {"blocks.0.experts": first, "blocks.1.experts": second},
            score_mode="gate",
            selection_mass=0.75,
            calibration_samples=1,
        )
        self.assertEqual(
            plan.selected_experts,
            {
                "blocks.0.experts": (0,),
                "blocks.1.experts": (2,),
            },
        )
        self.assertEqual(len(plan.fingerprint), 64)

    def test_capture_is_temporary_and_rejects_variable_cardinality(self) -> None:
        router = self._FakeRouter()
        target = ESFTCalibrationTarget(
            name="layer.experts",
            router=router,
            num_experts=2,
        )
        with ESFTCalibrationCapture({"layer.experts": target}) as capture:
            router(torch.ones(1))
        self.assertFalse(router._forward_hooks)
        accumulator = capture.accumulators["layer.experts"]
        self.assertEqual(accumulator.token_count, 1)
        self.assertEqual(accumulator.gate_mass.device.type, "cpu")

        with self.assertRaisesRegex(ValueError, "fixed-cardinality"):
            accumulator.observe(
                torch.tensor([[0, 1]]),
                torch.tensor([[0.8, 0.2]]),
                active_mask=torch.tensor([[True, False]]),
            )

    def test_preoptimizer_driver_binds_plan_and_restores_rng(self) -> None:
        routers = {"layer.experts": self._FakeRouter()}

        class Provider:
            @staticmethod
            def supports_esft_expert_selection(_config):
                return True

            @staticmethod
            def build_esft_calibration_targets(_pipeline):
                return {
                    name: ESFTCalibrationTarget(
                        name=name,
                        router=router,
                        num_experts=2,
                    )
                    for name, router in routers.items()
                }

        class Pipeline:
            def __init__(self):
                self.plan = None

            def set_selected_expert_plan(self, plan):
                self.plan = dict(plan)

        class Trainer:
            def __init__(self):
                self.pipeline = Pipeline()
                self.calls = 0

            @staticmethod
            def begin_validation():
                return {}

            @staticmethod
            def end_validation(_state):
                return None

            def compute_loss(self, _batch, *, training):
                self.assert_not_training(training)
                self.calls += 1
                for router in routers.values():
                    router(torch.ones(1))
                return torch.tensor(0.0), {}

            @staticmethod
            def assert_not_training(training):
                if training is not False:
                    raise AssertionError("ESFT calibration must use evaluation mode.")

        config = SimpleNamespace(
            adapter=SimpleNamespace(
                expert_selection="esft_gate",
                esft_calibration_samples=3,
                esft_selection_mass=0.5,
            ),
            training=SimpleNamespace(batch_size=2),
            model=SimpleNamespace(type="fake"),
        )
        prepared = SimpleNamespace(
            train_records=[],
            temporal_base_ids=[],
            temporal_groups={},
        )
        rng = random.Random(17)
        rng_state = rng.getstate()
        trainer = Trainer()
        with (
            patch.object(
                esft_runtime,
                "get_model_family_provider",
                return_value=Provider(),
            ),
            patch.object(
                esft_runtime,
                "resolve_step_sampling_context",
                return_value=object(),
            ),
            patch.object(
                esft_runtime,
                "_build_training_batch_factory",
                return_value=lambda _step: {},
            ),
        ):
            report = esft_runtime.maybe_initialize_esft(
                trainer=trainer,
                config=config,
                prepared_data=prepared,
                compute_device=torch.device("cpu"),
                compute_dtype=torch.float32,
                curriculum=object(),
                rng=rng,
                run_state=SimpleNamespace(global_step=0),
                grad_accum=1,
            )

        self.assertIsNotNone(report)
        assert report is not None
        self.assertEqual(trainer.calls, 2)
        self.assertEqual(report.requested_samples, 3)
        self.assertEqual(report.observed_samples, 4)
        self.assertEqual(trainer.pipeline.plan, {"layer.experts": (0,)})
        self.assertEqual(rng.getstate(), rng_state)

    def test_lingbot_plan_roundtrip_requires_complete_state(self) -> None:
        config = self._tiny_config()
        pipeline = LingBotVideoPipeline.from_training_config(config)
        pipeline.set_adapter_config(config.adapter)
        modules = {
            name: module
            for name, module in pipeline.transformer.named_modules()
            if bool(getattr(module, "mirai_expert_tensor_host", False))
        }
        names = sorted(modules)
        self.assertEqual(len(names), 2)
        plan = {names[0]: (0, 2), names[1]: (1,)}
        pipeline.set_selected_expert_plan(plan)
        parameter_plan = pipeline.get_selected_expert_parameter_plan()
        self.assertEqual(parameter_plan[f"{names[0]}.w1"], (0, 2))
        self.assertEqual(parameter_plan[f"{names[1]}.w1"], (1,))

        with torch.no_grad():
            modules[names[0]].w1[0].add_(1.0)
            modules[names[1]].w1[1].sub_(1.0)
        state = pipeline.state_dict()
        restored = LingBotVideoPipeline.from_training_config(config)
        restored.set_adapter_config(config.adapter)
        restored.set_selected_expert_plan(plan)
        restored.load_state_dict(state)
        restored_modules = dict(restored.transformer.named_modules())
        torch.testing.assert_close(
            restored_modules[names[0]].w1[0],
            modules[names[0]].w1[0],
        )
        torch.testing.assert_close(
            restored_modules[names[1]].w1[1],
            modules[names[1]].w1[1],
        )

        incomplete = dict(state)
        del incomplete[f"selected_expert.{names[0]}.w1"]
        with self.assertRaisesRegex(ValueError, "every selected expert tensor"):
            restored.load_state_dict(incomplete)

    def test_runtime_accepts_esft_without_manual_ids_and_rejects_expert_choice(
        self,
    ) -> None:
        config = self._tiny_config()
        validate_training_runtime_config(config)
        self.assertEqual(config.optimizer.selected_expert_ids, [])

        config.model.params.moe_routing_mode = "expert_choice"
        with self.assertRaisesRegex(ValueError, "fixed-cardinality token-choice"):
            validate_training_runtime_config(config)


class SkewMeshContractTests(unittest.TestCase):
    @staticmethod
    def _skew_reference(gradient, state, role, beta1, beta2, eps):
        # Independent reconstruction of the paper's row/column outer product.
        state["t"] = state.get("t", 0) + 1
        squared = gradient.square()
        if gradient.ndim >= 2 and role != "router":
            row = state.get("row", torch.zeros_like(squared.mean(-1, keepdim=True)))
            col = state.get("col", torch.zeros_like(squared.mean(-2, keepdim=True)))
            row = beta2 * row + (1 - beta2) * squared.mean(-1, keepdim=True)
            col = beta2 * col + (1 - beta2) * squared.mean(-2, keepdim=True)
            state["row"], state["col"] = row, col
            row_factor = (row / row.mean(-2, keepdim=True).clamp_min(1e-15)).clamp_min(eps)
            denominator = (row_factor * col.clamp_min(eps)).sqrt()
        else:
            previous = state.get("v", torch.zeros_like(gradient))
            state["v"] = beta2 * previous + (1 - beta2) * squared
            denominator = state["v"].clamp_min(eps).sqrt()
        if role == "backbone":
            previous = state.get("m", torch.zeros_like(gradient))
            state["m"] = beta1 * previous + (1 - beta1) * gradient
            numerator = state["m"] / (1 - beta1 ** state["t"])
        else:
            numerator = gradient
        direction = numerator * (1 - beta2 ** state["t"]) ** 0.5 / denominator
        return direction / direction.square().mean().sqrt().clamp_min(1.0)

    @staticmethod
    def _previous_skew_direction(gradient, state, role, betas, eps):
        # Checkpoint continuation depends on this operation and rounding order.
        beta1, beta2 = betas
        state["step"] = int(state.get("step", 0)) + 1
        step = state["step"]
        if gradient.ndim >= 2 and role != OptimizerParameterRole.ROUTER:
            if "v_row" not in state:
                state["v_row"] = torch.zeros_like(gradient.mean(dim=-1, keepdim=True))
                state["v_col"] = torch.zeros_like(gradient.mean(dim=-2, keepdim=True))
            row, col = state["v_row"], state["v_col"]
            squared = gradient.square()
            row.mul_(beta2).add_(squared.mean(dim=-1, keepdim=True), alpha=1 - beta2)
            col.mul_(beta2).add_(squared.mean(dim=-2, keepdim=True), alpha=1 - beta2)
            row_mean = row.mean(dim=-2, keepdim=True).clamp_min(1e-15)
            denominator = (row / row_mean).clamp_min(eps).sqrt() * col.clamp_min(eps).sqrt()
        else:
            if "v" not in state:
                state["v"] = torch.zeros_like(gradient)
            second = state["v"]
            second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
            denominator = second.clamp_min(eps).sqrt()
        if role == OptimizerParameterRole.BACKBONE:
            if "m" not in state:
                state["m"] = torch.zeros_like(gradient)
            momentum = state["m"]
            momentum.mul_(beta1).add_(gradient, alpha=1 - beta1)
            numerator = momentum / (1 - beta1 ** step)
        else:
            numerator = gradient
        direction = numerator * math.sqrt(1 - beta2 ** step) / denominator
        rms = torch.linalg.vector_norm(direction) / math.sqrt(direction.numel())
        return direction / rms.clamp_min(1.0)

    @staticmethod
    def _sinkhorn_reference(value, rounds, eps):
        result = value.float().clone()
        if result.ndim < 2:
            result = result.reshape(1, -1)
        for _ in range(rounds):
            result = result / (result.square().sum(-1, keepdim=True).sqrt() + eps)
            result = result / (result.square().sum(-2, keepdim=True).sqrt() + eps)
        return result.reshape(value.shape)

    def test_skew_previous_formula_and_gradient_views_are_exact(self):
        layouts = (
            ("matrix", lambda value: value.reshape(10, 12)),
            ("transpose", lambda value: value.reshape(10, 12).t()),
            ("permuted", lambda value: value.reshape(4, 5, 6).permute(2, 0, 1)),
            ("slice", lambda value: value.reshape(10, 12)[1::2, ::2]),
            ("expanded", lambda value: value[:12].reshape(1, 12).expand(4, 12)),
            (
                "channels_last",
                lambda value: value.reshape(2, 3, 4, 5).contiguous(memory_format=torch.channels_last),
            ),
            ("one_row", lambda value: value[:12].reshape(1, 12)),
            ("one_column", lambda value: value[:12].reshape(12, 1)),
            ("zero", lambda value: value[:20].reshape(4, 5) * 0),
            ("tiny", lambda value: value[:20].reshape(4, 5) * 1e-11),
            ("strided_vector", lambda value: value[1::5]),
            ("scalar", lambda value: value[1]),
        )
        noncontiguous = {"transpose", "permuted", "slice", "expanded", "channels_last", "strided_vector"}
        betas, eps = (0.61, 0.83), 1e-7
        for layout, view in layouts:
            for dtype in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
                for role in OptimizerParameterRole:
                    with self.subTest(layout=layout, dtype=dtype, role=role):
                        reference_state, actual_state = {}, {}
                        for step in range(3):
                            values = torch.linspace(-2.5, 3.0, 120).roll(17 * step) * (step + 1)
                            values[::13] = 0
                            values[::11] = 1e-11
                            storage = values.to(dtype=dtype)
                            storage_before = storage.clone()
                            source = view(storage)
                            if layout in noncontiguous:
                                self.assertFalse(source.is_contiguous())
                            source_before = source.clone()
                            gradient = source.float()
                            gradient_before = gradient.clone()
                            expected = self._previous_skew_direction(
                                gradient, reference_state, role, betas, eps
                            )
                            actual = _skew_direction(
                                gradient, actual_state, role=role, betas=betas, eps=eps
                            )
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                            torch.testing.assert_close(gradient, gradient_before, rtol=0, atol=0)
                            torch.testing.assert_close(source, source_before, rtol=0, atol=0)
                            torch.testing.assert_close(storage, storage_before, rtol=0, atol=0)
                            self.assertEqual(actual_state.keys(), reference_state.keys())
                            for key, expected_value in reference_state.items():
                                if torch.is_tensor(expected_value):
                                    torch.testing.assert_close(
                                        actual_state[key], expected_value, rtol=0, atol=0
                                    )
                                else:
                                    self.assertEqual(actual_state[key], expected_value)

    def test_skew_legacy_checkpoint_resume_preserves_gradient_view(self):
        betas, eps, lr, weight_decay = (0.61, 0.83), 1e-7, 0.03, 0.2
        parameter = torch.nn.Parameter(
            torch.linspace(0.2, 1.4, 60).reshape(3, 4, 5).transpose(-2, -1)
        )
        optimizer = SelectedExpertSkewAdam(
            [parameter], expert_ids=(1,), lr=lr, weight_decay=weight_decay,
            betas=betas, eps=eps,
        )
        legacy_state = {}
        legacy_gradient = torch.linspace(-1.25, 0.9, 20).reshape(4, 5).t()
        self._previous_skew_direction(
            legacy_gradient, legacy_state, OptimizerParameterRole.EXPERT, betas, eps
        )
        checkpoint = optimizer.state_dict()
        parameter_id = checkpoint["param_groups"][0]["params"][0]
        checkpoint["state"][parameter_id] = {"expert_rows": {1: legacy_state}}
        optimizer.load_state_dict(checkpoint)

        storage = torch.linspace(-2, 3, 60).reshape(3, 4, 5)
        parameter.grad = storage.transpose(-2, -1)
        self.assertFalse(parameter.is_contiguous())
        self.assertFalse(parameter.grad.is_contiguous())
        storage_before = storage.clone()
        gradient_before = parameter.grad.clone()
        before = parameter.detach().clone()
        direction = self._previous_skew_direction(
            parameter.grad[1], legacy_state, OptimizerParameterRole.EXPERT, betas, eps
        )
        expected = before.clone()
        expected[1] = before[1].float().mul(1 - lr * weight_decay).add_(direction, alpha=-lr)
        optimizer.step()

        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
        torch.testing.assert_close(parameter.grad, gradient_before, rtol=0, atol=0)
        torch.testing.assert_close(storage, storage_before, rtol=0, atol=0)
        restored_state = optimizer.state[parameter]["expert_rows"][1]
        self.assertEqual(restored_state.keys(), legacy_state.keys())
        for key, expected_value in legacy_state.items():
            if torch.is_tensor(expected_value):
                torch.testing.assert_close(restored_state[key], expected_value, rtol=0, atol=0)
            else:
                self.assertEqual(restored_state[key], expected_value)

    def test_skew_roles_axes_and_bias_correction(self):
        expert = torch.nn.Parameter(torch.ones(3, 2, 3, 4))
        backbone = torch.nn.Parameter(torch.ones(2, 3, 4))
        router = torch.nn.Parameter(torch.ones(2, 4))
        vector = torch.nn.Parameter(torch.ones(3))
        untouched = torch.nn.Parameter(torch.ones(()))
        named = [("expert", expert), ("backbone", backbone), ("router", router),
                 ("vector", vector), ("untouched", untouched)]
        roles = {"expert": "expert", "backbone": "backbone", "router": "router",
                 "vector": "backbone", "untouched": "router"}
        optimizer = SelectedExpertSkewAdam(
            [p for _, p in named], named_params=named,
            expert_ids_by_name={"expert": (0, 2)}, parameter_roles=roles,
            lr=0.03, weight_decay=0.2, betas=(0.6, 0.8), eps=1e-7,
        )
        states = {name: {} for name in ("expert0", "expert2", "backbone", "router", "vector")}
        expected = {name: p.detach().clone() for name, p in named}
        for iteration in range(3):
            for name, parameter in named[:-1]:
                parameter.grad = (torch.arange(parameter.numel()).reshape(parameter.shape).float() + 1) * (iteration + 1) / 17
                if name == "expert":
                    for row in (0, 2):
                        direction = self._skew_reference(parameter.grad[row], states[f"expert{row}"], "expert", 0.6, 0.8, 1e-7)
                        expected[name][row] = expected[name][row] * (1 - 0.03 * 0.2) - 0.03 * direction
                else:
                    direction = self._skew_reference(parameter.grad, states[name], roles[name], 0.6, 0.8, 1e-7)
                    decay = 0 if name == "router" else 0.2
                    expected[name] = expected[name] * (1 - 0.03 * decay) - 0.03 * direction
            optimizer.step()
        for name, parameter in named:
            torch.testing.assert_close(parameter, expected[name], rtol=2e-6, atol=2e-6)
        self.assertNotIn(untouched, optimizer.state)
        self.assertEqual(tuple(optimizer.state[expert]["expert_rows"][0]["v_row"].shape), (2, 3, 1))
        self.assertEqual(tuple(optimizer.state[expert]["expert_rows"][0]["v_col"].shape), (2, 1, 4))
        self.assertEqual(set(optimizer.state[router]), {"step", "v"})
        self.assertEqual(set(optimizer.state[vector]), {"step", "m", "v"})

    def test_mesh_full_accumulation_zero_grad_and_checkpoint(self):
        parameter = torch.nn.Parameter(torch.zeros(3, 2, 2))
        optimizer = SelectedExpertMESHFull([parameter], expert_ids=(0, 2), lr=0.01,
                                           betas=(0.5, 0.99), sinkhorn_rounds=3,
                                           sinkhorn_scale=2.0)
        first = torch.tensor([[1., 2.], [3., 4.]])
        second = torch.tensor([[2., -1.], [1., 3.]])
        ((parameter[0] * first).sum()).backward()
        ((parameter[0] * second).sum()).backward()
        optimizer.step()
        hidden = first + second
        expected = -0.02 * self._sinkhorn_reference(hidden, 3, 1e-8)
        torch.testing.assert_close(parameter[0], expected)
        self.assertEqual(set(optimizer.state[parameter]["expert_rows"]), {0})
        optimizer.zero_grad(set_to_none=True)
        self.assertIsNone(parameter.grad)
        payload = copy.deepcopy(optimizer.state_dict())
        restored_parameter = torch.nn.Parameter(parameter.detach().clone())
        restored = SelectedExpertMESHFull([restored_parameter], expert_ids=(0, 2), lr=0.01,
                                         betas=(0.5, 0.99), sinkhorn_rounds=3,
                                         sinkhorn_scale=2.0)
        restored.load_state_dict(payload)
        for candidate, owner in ((parameter, optimizer), (restored_parameter, restored)):
            ((candidate[2] * first).sum()).backward()
            owner.step()
            owner.zero_grad(set_to_none=True)
            ((candidate[0] * second).sum()).backward()
            owner.step()
        hidden = 0.5 * hidden + second
        expected = expected - 0.02 * self._sinkhorn_reference(hidden, 3, 1e-8)
        torch.testing.assert_close(parameter[0], expected)
        torch.testing.assert_close(parameter, restored_parameter, rtol=0, atol=0)
        self.assertEqual(optimizer.state[parameter]["expert_rows"][0]["step"], 2)
        self.assertEqual(optimizer.state[parameter]["expert_rows"][2]["step"], 1)

    def test_selection_checkpoint_closure_zeros_and_memory(self):
        for cls in (SelectedExpertSkewAdam, SelectedExpertMESHFull):
            parameter = torch.nn.Parameter(torch.ones(4, 16, 16))
            optimizer = cls([parameter], expert_ids=(1, 3), lr=0.01)
            calls = []
            def closure(calls=calls, parameter=parameter):
                calls.append(torch.is_grad_enabled())
                return parameter.sum()
            parameter.grad = torch.zeros_like(parameter)
            self.assertIsNotNone(optimizer.step(closure))
            self.assertEqual(calls, [True])
            self.assertEqual(len(optimizer.state), 0)
            parameter.grad[1].fill_(1)
            parameter.grad[3].fill_(2)
            optimizer.step()
            payload = copy.deepcopy(optimizer.state_dict())
            wrong = cls([torch.nn.Parameter(parameter.detach().clone())], expert_ids=(0, 3))
            with self.assertRaisesRegex(ValueError, "selection"):
                wrong.load_state_dict(payload)
            reference_parameter = torch.nn.Parameter(torch.ones(4, 16, 16))
            reference_parameter.grad = torch.ones_like(reference_parameter)
            reference = SelectedExpertAdamW([reference_parameter], expert_ids=(1, 3))
            reference.step()
            self.assertLess(optimizer_owned_tensor_bytes(optimizer), optimizer_owned_tensor_bytes(reference))
            self.assertTrue(bool(torch.isfinite(parameter).all()))

    def test_invalid_hyperparameters_and_registration(self):
        for cls in (SelectedExpertSkewAdam, SelectedExpertMESHFull):
            for kwargs in ({"lr": float("nan")}, {"eps": 0}, {"betas": (1, 0.9)},
                           {"weight_decay": float("inf")}, {"sinkhorn_rounds": 0}):
                with self.assertRaises(ValueError):
                    cls([torch.nn.Parameter(torch.ones(2, 2))], expert_ids=(0,), **kwargs)
        for name in ("selected_expert_skew_adam", "selected_expert_mesh_full"):
            p = torch.nn.Parameter(torch.ones(2, 2, 2))
            result = build_optimizer(params=[p], optimizer_type=name, lr=1e-3,
                                     weight_decay=0, allow_fallback=False,
                                     selected_expert_ids=(0,))
            self.assertEqual(result.resolved_type, name)

    def test_scalar_vector_fallback_and_invalid_checkpoint_are_safe(self):
        for cls in (SelectedExpertSkewAdam, SelectedExpertMESHFull):
            for shape in ((3,), (3, 5)):
                parameter = torch.nn.Parameter(torch.ones(shape, dtype=torch.bfloat16))
                optimizer = cls([parameter], expert_ids=(1,), lr=0.01)
                parameter.grad = torch.zeros_like(parameter)
                parameter.grad[1] = 0.375
                optimizer.step()
                self.assertTrue(bool(torch.isfinite(parameter).all()))
                saved = copy.deepcopy(optimizer.state_dict())
                restored_parameter = torch.nn.Parameter(parameter.detach().clone())
                restored = cls([restored_parameter], expert_ids=(1,), lr=0.01)
                restored.load_state_dict(saved)
                original_state = optimizer.state[parameter]["expert_rows"][1]
                restored_state = restored.state[restored_parameter]["expert_rows"][1]
                self.assertEqual(original_state["step"], restored_state["step"])
                for key in set(original_state) - {"step"}:
                    self.assertEqual(restored_state[key].dtype, torch.float32)
                    torch.testing.assert_close(original_state[key], restored_state[key], rtol=0, atol=0)
                bad = copy.deepcopy(saved)
                bad["param_groups"][0]["lr"] = float("nan")
                before = copy.deepcopy(restored.state_dict())
                with self.assertRaisesRegex(ValueError, "hyperparameters"):
                    restored.load_state_dict(bad)
                self.assertEqual(restored.param_groups[0]["lr"], before["param_groups"][0]["lr"])
                self.assertEqual(restored.state[restored_parameter]["expert_rows"][1]["step"], original_state["step"])

    def test_synthetic_moe_residual_attention_fit_200_steps(self):
        # A fixed attention residual and deterministic token-to-expert routing
        # exercise selected matrices in a small diffusion-transformer-like block.
        positions = torch.linspace(-1, 1, 16)
        tokens = torch.stack((positions, positions.square() - 0.3,
                              torch.sin(positions * 3.14159265),
                              torch.cos(positions * 3.14159265)), dim=1)
        hidden = tokens + torch.softmax(tokens @ tokens.T * 0.5, dim=-1) @ tokens
        expert_ids = torch.where(positions < 0, 0, 2)
        generator = torch.Generator().manual_seed(918)
        target_weights = torch.randn(4, 4, 4, generator=generator) * 0.2
        target = hidden + torch.bmm(hidden.unsqueeze(1), target_weights[expert_ids]).squeeze(1)
        for cls, learning_rate in ((SelectedExpertSkewAdam, 0.003),
                                   (SelectedExpertMESHFull, 0.0005)):
            weights = torch.nn.Parameter(torch.zeros(4, 4, 4))
            optimizer = cls([weights], expert_ids=(0, 2), lr=learning_rate)
            initial_loss = None
            for step in range(200):
                optimizer.zero_grad(set_to_none=True)
                predicted = hidden + torch.bmm(hidden.unsqueeze(1), weights[expert_ids]).squeeze(1)
                loss = (predicted - target).square().mean()
                if step == 0:
                    initial_loss = float(loss.detach())
                loss.backward()
                optimizer.step()
            predicted = hidden + torch.bmm(hidden.unsqueeze(1), weights[expert_ids]).squeeze(1)
            self.assertLess(float((predicted - target).square().mean()), initial_loss * 0.5)
            torch.testing.assert_close(weights[[1, 3]], torch.zeros(2, 4, 4), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()


def test_lora_ga_opposite_gradients():
    from mirai.core.models.adapters.lora import LoRALinear
    from mirai.core.training.calibration import lora_ga

    layer = LoRALinear(torch.nn.Linear(4, 4), rank=1, alpha=1, init="lora_ga")
    weight = layer.base.weight.requires_grad_(False)
    trainer = SimpleNamespace(
        pipeline=torch.nn.Sequential(layer),
        begin_validation=lambda: None, end_validation=lambda state: None,
        compute_loss=lambda sign, training: (weight.sum() * sign, {}),
    )
    adapter = SimpleNamespace(lora_init="lora_ga", lora_ga_calibration_steps=2, lora_ga_stable_gamma=1)
    session = SimpleNamespace(trainer=trainer, config=SimpleNamespace(adapter=adapter),
                              optimizer=torch.optim.SGD([layer.lora_a, layer.lora_b], lr=0.1))
    with patch.object(lora_ga, "resolve_step_sampling_context"), patch.object(
        lora_ga, "_build_training_batch_factory", return_value=lambda step: 1 - 2 * step
    ), patch.object(layer, "initialize_from_full_gradient") as initialize:
        lora_ga.maybe_initialize_lora_ga(session)
    assert weight.grad is None and not weight.requires_grad
    assert torch.equal(initialize.call_args.args[0], torch.zeros_like(weight))


def test_eva_refreshes_cpu_masters_and_ema():
    from unittest.mock import Mock

    from mirai.core.training.lifecycle import training_loop as loop
    from mirai.core.training.optim.ema import init_ema_state
    from mirai.core.training.optim.optimizer import CPUOffloadOptimizer

    params = [torch.nn.Parameter(torch.zeros(2, 2)) for _ in range(2)]
    optimizer = CPUOffloadOptimizer(torch.optim.SGD(params, lr=0.1))
    live = {"m.lora_a": params[0], "m.lora_b": params[1], "m.topology": torch.tensor([2])}
    state = SimpleNamespace(global_step=0, ema_state=init_ema_state(live), posthoc_ema_state=None)
    session = SimpleNamespace(
        trainer=SimpleNamespace(pipeline=SimpleNamespace(state_dict=lambda: live)),
        optimizer=optimizer, resumed=False, run_state=state, live_control=None, callbacks=[],
        max_steps=0, close_callbacks=Mock(),
    )

    def calibrate(session):
        with torch.no_grad():
            for i, param in enumerate(params, 1):
                param.fill_(i)
        return object()

    with patch.multiple(loop, emit_run_started=Mock(), maybe_calibrate_expert_selection=Mock(),
                        maybe_initialize_lora_ga=Mock(return_value=None), maybe_initialize_lora_eva=calibrate,
                        finalize_run_artifacts=Mock(), emit_run_completed=Mock()):
        loop.run_training_loop(session)
    for param in params:
        param.grad = torch.zeros_like(param)
    optimizer.step()
    for i, (key, master) in enumerate(zip(live, optimizer.state_dict()["cpu_masters"]["weights"]), 1):
        assert torch.all(live[key] == i)
        assert torch.equal(master, live[key])
        assert torch.equal(state.ema_state[key], live[key])
    assert torch.equal(state.ema_state["m.topology"], live["m.topology"])


def test_packed_moments_lazy_resume_and_device_levels():
    from mirai.core.training.optim import low_bit_state as low

    params = [torch.nn.Parameter(torch.ones(2, 4, 4)) for _ in range(2)]

    def create():
        return SelectedExpertAdamW(params, expert_ids=[1], betas=SOLO_4_2_BETAS,
                                   state_format=SOLO_4_2_STATE_FORMAT)

    opt = create()
    opt.load_state_dict(create().state_dict())
    params[0].grad = torch.ones_like(params[0])
    opt.step()
    restored = create()
    restored.load_state_dict(opt.state_dict())
    assert not restored.state.get(params[1])
    with patch.object(low.PackedMomentState, "validate", side_effect=AssertionError):
        restored.step()
    device = params[0].device
    assert low._de4_levels(device, torch.float32) is low._de4_levels(device, torch.float32)
    assert low._de4_levels(device, torch.float64).dtype == torch.float64
    second = encode_unsigned_qema_2bit(torch.tensor([0.] * 128 + [1.e-40, 1.]))
    assert torch.isfinite(second.bases).all() and second.bases[1] > 0
    restored.state[params[0]]["exp_avg"]["scales"].fill_(float("nan"))
    with unittest.TestCase().assertRaises(ValueError):
        restored.state_dict()


def test_dense_stochastic_optimizer_keeps_global_decay():
    from unittest.mock import MagicMock
    from mirai.core.training.lifecycle.session_components import build_training_runtime_components

    cfg = TrainingConfig()
    cfg.training.optimizer_cpu_offload = False
    cfg.optimizer.type = "adamw_8bit_sr"
    cfg.optimizer.weight_decay = 0.1
    cfg.model.params.num_experts = 0
    param = torch.nn.Parameter(torch.ones(8, 8))
    trainer = MagicMock()
    trainer.get_trainable_parameters.return_value = [param]
    trainer.get_named_trainable_parameters.return_value = [("attention.weight", param)]
    opt = build_training_runtime_components(trainer=trainer, config=cfg).optimizer_result.optimizer
    assert opt.param_groups[0]["weight_decay"] == 0.1


def test_stochastic_optimizer_regroups_moments_by_name():
    import pytest
    from mirai.core.training.optim.adamw_8bit_sr import AdamW8BitSR

    a, b = [torch.nn.Parameter(torch.ones(8)) for _ in range(2)]
    named = [("attention", a), ("expert", b)]
    old = AdamW8BitSR([a, b], named_params=named, lr=.04, eps=1e-6, betas=(.8, .95))
    a.grad, b.grad = torch.ones_like(a), -2 * torch.ones_like(b)
    old.step()
    a.grad = None
    old.step()
    saved = old.state_dict()
    new = AdamW8BitSR([{"params": [b], "weight_decay": .025}, {"params": [a], "weight_decay": .1}],
                      named_params=named)
    new.load_state_dict(saved)
    assert [g["weight_decay"] for g in new.param_groups] == [.025, .1]
    for group in new.param_groups:
        assert (group["lr"], group["eps"], group["betas"]) == (.04, 1e-6, (.8, .95))
    for param in (a, b):
        assert new.state[param]["step"] == old.state[param]["step"]
        for key in ("m_codes", "v_codes", "m_absmax", "v_absmax"):
            torch.testing.assert_close(new.state[param][key], old.state[param][key], rtol=0, atol=0)
    for field, value in (("names", [["attention", "attention"]]), ("names", [["attention", "other"]]),
                         ("version", 2), ("block_size", old.block_size * 2)):
        broken = copy.deepcopy(saved)
        broken["mirai_adamw_8bit_sr"][field] = value
        with pytest.raises(ValueError):
            new.load_state_dict(broken)
    broken = copy.deepcopy(saved)
    broken["state"][0]["m_codes"] = torch.zeros(7, dtype=torch.uint8)
    with pytest.raises(ValueError, match="moment shapes"):
        new.load_state_dict(broken)


def test_stochastic_optimizer_seed_decay_and_version(monkeypatch):
    from unittest.mock import MagicMock
    from mirai.core.training.lifecycle.session_components import build_training_runtime_components
    from mirai.core.training.optim import adamw_8bit_sr as sr

    cfg = TrainingConfig()
    cfg.training.seed = 89
    cfg.training.optimizer_cpu_offload = False
    cfg.optimizer.type = "adamw_8bit_sr"
    cfg.optimizer.weight_decay = 0.1
    cfg.model.params.num_experts = 8
    cfg.model.params.experts_per_token = 2
    param = torch.nn.Parameter(torch.ones(32))
    trainer = MagicMock()
    trainer.get_trainable_parameters.return_value = [param]
    name = "blocks.0.moe.experts.0.w1.lora_a"
    trainer.get_named_trainable_parameters.return_value = [(name, param)]
    opt = build_training_runtime_components(trainer=trainer, config=cfg).optimizer_result.optimizer
    assert opt.seed == 89
    assert opt.param_groups[0]["weight_decay"] == 0.025
    param.grad = torch.ones_like(param)
    version = param._version
    with patch.object(sr, "_seed_name_key", wraps=sr._seed_name_key) as key:
        opt.step()
        opt.step()
        assert param._version > version
        key.assert_called_once_with(89, name)
        saved = copy.deepcopy(opt.state_dict())
        saved["mirai_adamw_8bit_sr"]["seed"] = 91
        opt.load_state_dict(saved)
        opt.step()
        assert key.call_count == 2
        key.assert_called_with(91, name)
    monkeypatch.setattr(sr, "triton", SimpleNamespace(cdiv=lambda *_: 1))
    kernel = MagicMock()
    monkeypatch.setattr(sr, "_adamw_8bit_sr_kernel", kernel, raising=False)
    monkeypatch.setattr(torch.nn.Parameter, "is_cuda", property(lambda _: True))
    opt.use_triton = True
    version = param._version
    with patch.object(torch.autograd.graph, "increment_version",
                      wraps=torch.autograd.graph.increment_version) as increment:
        opt.step()
        kernel.__getitem__.return_value.assert_called_once()
        increment.assert_called_once_with(param)
    assert param._version == version + 1


def test_mixed_role_decay_roundtrip():
    for kind in ("selected_expert_skew_adam", "selected_expert_mesh_full", "selected_expert_mesh"):
        named = [(role, torch.nn.Parameter(torch.ones(shape))) for role, shape in
                 (("expert", (2, 3, 3)), ("router", (2, 3)), ("backbone", (3, 3)))]
        params = [p for _, p in named]

        def build(params=params, named=named, kind=kind):
            return build_optimizer(
                params=params, named_params=named, optimizer_type=kind,
                selected_expert_parameter_roles={role: role for role, _ in named},
                selected_expert_ids=[0], lr=0.1, weight_decay=0.1,
                moe_weight_decay=0.0, allow_fallback=False,
            ).optimizer

        opt = build()
        buffer = getattr(opt, "gradient_buffer", None)
        if buffer is not None:
            buffer.prepare_backward()
        sum(p.sum() * 0 for p in params).backward()
        if buffer is not None:
            buffer.finish_backward()
        opt.step()
        for p, expected in zip(params, (1., 1., 0.99)):
            torch.testing.assert_close(p, torch.full_like(p, expected))
        restored = build()
        restored.load_state_dict(opt.state_dict())
        assert restored.param_groups[0]["weight_decay"] == 0.1
        assert restored.param_groups[0]["moe_weight_decay"] == 0.
        legacy = copy.deepcopy(opt.state_dict())
        group = legacy["param_groups"][0]
        group["weight_decay"] = group.pop("moe_weight_decay")
        restored.load_state_dict(legacy)
        assert restored.param_groups[0]["weight_decay"] == 0.1
        assert restored.param_groups[0]["moe_weight_decay"] == 0.


def test_lora_pro_grouped_state_budget():
    import pytest

    pair = LoRAFactorPair("experts", torch.nn.Parameter(torch.empty(64, 2, 1024, device="meta")),
                          torch.nn.Parameter(torch.empty(64, 2048, 2, device="meta")), scale=1.0)
    with pytest.raises(ValueError, match="LoRA-Pro.*1073741824.*budget"):
        LoRAProAdamW([pair.lora_a, pair.lora_b], pairs=[pair], state_budget_bytes=2**30 - 1)
    LoRAProAdamW([pair.lora_a, pair.lora_b], pairs=[pair], state_budget_bytes=2**30)


def test_prodigy_batched_statistics():
    from torch.utils._python_dispatch import TorchDispatchMode
    from mirai.core.training.optim.prodigy import Prodigy

    class Reads(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                self.count += 1
            return func(*args, **(kwargs or {}))

    torch.manual_seed(47)
    params = [torch.nn.Parameter(torch.randn(i + 3)) for i in range(19)]
    opt = Prodigy(params, d0=0.01, beta3=0.8, betas=(0.5, 0.9), slice_p=2)
    initial = [p.detach().clone() for p in params]
    ref = [p.clone() for p in initial]
    moments = [[torch.zeros_like(p) for p in params] for _ in range(3)]
    d, numerator = 0.01, 0.0
    for _ in range(4):
        delta = denom = 0.0
        for i, p in enumerate(params):
            g = p.grad = torch.randn_like(p)
            delta += (d / 0.01) * d * torch.dot(g[::2], (initial[i] - ref[i])[::2]).item()
            moments[0][i].mul_(0.5).add_(g, alpha=d * 0.5)
            moments[1][i].mul_(0.9).addcmul_(g, g, value=d * d * (1 - 0.9))
            s = moments[2][i][::2]
            s.mul_(0.8).add_(g[::2], alpha=(d / 0.01) * d)
            denom += s.abs().sum().item()
        numerator = numerator * 0.8 + delta
        old_d, d = d, max(d, numerator / denom)
        for i, value in enumerate(ref):
            value.addcdiv_(moments[0][i], moments[1][i].sqrt().add_(d * 1e-8), value=-old_d)
        with Reads() as reads:
            opt.step()
        assert reads.count <= 2
        group = opt.param_groups[0]
        assert (group["d_numerator"], group["d_denom"], group["d"]) == (numerator, denom, d)
        torch.testing.assert_close(params, ref, rtol=0, atol=0)


def test_router_master_matches_optimizer_gate_names():
    from mirai.core.training.optim.router_fp32_master import RouterFp32Master

    names = ["blocks.0.moe_mlp.gate.weight", "mlp.gate_proj.weight", "mlp.gate.weight",
             "blocks.0.moe.gate_proj.weight", "router.frozen"]
    params = [(name, torch.nn.Parameter(torch.ones(2), requires_grad=i != 4))
              for i, name in enumerate(names)]
    assert RouterFp32Master(params).mastered_names == {names[0]}


def test_normalized_optimizer_lookup():
    from mirai.core.training.optim.optimizer import OptimizerRegistry

    with patch.object(OptimizerRegistry, "get", wraps=OptimizerRegistry.get) as lookup:
        result = build_optimizer(params=[torch.nn.Parameter(torch.ones(2))],
                                 optimizer_type=" AdamW ", lr=0.01,
                                 weight_decay=0.0, allow_fallback=False)
        assert isinstance(result.optimizer, torch.optim.AdamW)
        lookup.assert_called_once_with("adamw")


def test_optimizer_capability_coverage():
    from mirai.core.training.optim.optimizer import (
        OPTIMIZER_CAPABILITIES, OptimizerRegistry, get_optimizer_capabilities,
    )
    from mirai.core.training.runtime.contract import ALLOWED_OPTIMIZERS

    assert set(OPTIMIZER_CAPABILITIES) == set(OptimizerRegistry.names()) == ALLOWED_OPTIMIZERS
    assert get_optimizer_capabilities(" AdamW ").supports_stochastic_rounding
    assert not get_optimizer_capabilities("selected_expert_adamw").supports_cpu_offload
    assert not get_optimizer_capabilities("lora_muon_hybrid").paired_lora
    assert get_optimizer_capabilities("selected_expert_mesh").hidden_momentum
    assert not get_optimizer_capabilities("selected_expert_mesh_full").hidden_momentum

def test_foam_state_and_resume(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('preset="sparse_moe_test"\n[model]\ntype="sparse_moe_test"\n[optimizer]\ntype="foam"')
    validate_training_runtime_config(load_config(path))
    for shape in [(8, 64), (4, 8, 64), (8,), ()]:
        p = torch.nn.Parameter(torch.ones(shape, dtype=torch.bfloat16))
        opt = build_optimizer(params=[p], optimizer_type="foam", lr=.01, weight_decay=.1,
                              allow_fallback=False).optimizer
        p.grad = torch.full_like(p, .123)
        opt.step()
        state = opt.state[p]
        assert state["v_row"].dtype == torch.float32
        if len(shape) >= 2:
            # Baseline is two full FP32 Adam moments.
            assert 8 * p.numel() >= 3.5 * (state["m"].nbytes + state["v_row"].nbytes)
        q = torch.nn.Parameter(p.detach().clone())
        restored = type(opt)([q])
        restored.load_state_dict(copy.deepcopy(opt.state_dict()))
        q.grad = p.grad.clone()
        opt.step()
        restored.step()
        assert torch.equal(p, q)
        assert torch.equal(state["v_row"], restored.state[q]["v_row"])


def test_foam_noisy_flow():
    from mirai.core.training.optim.foam import FOAM

    gen = torch.Generator().manual_seed(7)
    noise = torch.randn(96, 16, generator=gen)
    data = noise + noise[:, :3] @ torch.randn(3, 16, generator=gen) * .2
    x = noise.lerp(data, torch.rand(96, 1, generator=gen))
    target = data - noise
    a = torch.randn(16, 3, generator=gen) * .1
    errors = []
    for cls in (torch.optim.AdamW, FOAM):
        factors = [torch.nn.Parameter(a.clone()), torch.nn.Parameter(torch.zeros(3, 16))]
        opt = cls(factors, lr=.03, weight_decay=.01)
        rng = torch.Generator().manual_seed(42)
        for _ in range(120):
            opt.zero_grad()
            residual = x @ factors[0] @ factors[1] - target
            (residual + .05 * torch.randn(target.shape, generator=rng)).square().mean().backward()
            opt.step()
        errors.append(residual.detach().square().mean())
    assert errors[1] < .05 * target.square().mean()
    assert errors[1] <= 1.15 * errors[0] + 1e-5
