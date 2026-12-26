"""Contracts for TapeSAC MoE-activation recompute and timestep-aware loss-spike guards."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from mirai.config.schema import ConfigError, MemoryConfig, TrainingConfig, TrainingSection
from mirai.core.training.lifecycle.training_step_pre import (
    StepSamplingContext,
    run_pre_postprocessed_training_step,
)
from mirai.core.training.objectives.engine import TrainingLossResult
from mirai.core.training.residency.selective_checkpoint import make_tape_sac_policy
from mirai.core.training.residency.tape_sac import TapeSACController
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.runtime.loss_spike import (
    LossSpikeConfig,
    TimestepLossSpikeDetector,
    capture_step_rollback_state,
    restore_step_rollback_state,
)


class _LayerNormSwiGLU(nn.Module):
    def __init__(self, dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        g = F.silu(self.gate(h))
        u = self.up(h).clamp(-4.0, 4.0)
        return self.down(g * u)


def _clone_module_state(mod: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in mod.state_dict().items()}


class TapeSACMoEActTests(unittest.TestCase):
    def test_schema_and_runtime_contract_validation(self) -> None:
        default_mem = MemoryConfig()
        self.assertFalse(default_mem.tape_sac_recompute_moe_act)
        default_tr = TrainingSection()
        self.assertEqual(default_tr.loss_spike_detection, "off")
        self.assertEqual(default_tr.loss_spike_zscore_threshold, 6.0)
        self.assertEqual(default_tr.loss_spike_grad_norm_multiplier, 5.0)
        self.assertEqual(default_tr.loss_spike_warmup_steps, 20)
        self.assertEqual(default_tr.loss_spike_timestep_buckets, 8)

        with self.assertRaises(ConfigError):
            MemoryConfig(tape_sac_recompute_moe_act=1)  # type: ignore[arg-type]
        with self.assertRaises(ConfigError):
            TrainingSection(loss_spike_detection="invalid")
        with self.assertRaises(ConfigError):
            TrainingSection(loss_spike_zscore_threshold=0.0)
        with self.assertRaises(ConfigError):
            TrainingSection(loss_spike_grad_norm_multiplier=float("nan"))
        with self.assertRaises(ConfigError):
            TrainingSection(loss_spike_warmup_steps=True)  # type: ignore[arg-type]
        with self.assertRaises(ConfigError):
            TrainingSection(loss_spike_timestep_buckets=0)

        with self.assertRaises(ConfigError):
            TrainingConfig.from_dict(
                {
                    "memory": {
                        "activation_checkpointing_policy": "none",
                        "tape_sac_recompute_moe_act": True,
                    }
                }
            )

        cfg = TrainingConfig()
        cfg.memory.activation_checkpointing_policy = "none"
        cfg.memory.tape_sac_recompute_moe_act = True
        with self.assertRaisesRegex(ValueError, "tape_sac_recompute_moe_act"):
            validate_training_runtime_config(cfg)

    def test_recompute_moe_act_gradient_parity_and_checkpoint_contract(self) -> None:
        torch.manual_seed(7)
        ref_mod = _LayerNormSwiGLU()
        off_mod = _LayerNormSwiGLU()
        on_mod = _LayerNormSwiGLU()
        state = _clone_module_state(ref_mod)
        off_mod.load_state_dict(state)
        on_mod.load_state_dict(state)

        x_base = torch.randn(4, 8, 16)
        x_ref = x_base.clone().requires_grad_(True)
        out_ref = ref_mod(x_ref)
        out_ref.pow(2).mean().backward()

        ctrl_off = make_tape_sac_policy(0.01, recompute_moe_act=False)
        ctrl_on = make_tape_sac_policy(0.01, recompute_moe_act=True)
        self.assertFalse(ctrl_off.recompute_moe_act)
        self.assertTrue(ctrl_on.recompute_moe_act)

        def _run_twice(ctrl: TapeSACController, mod: nn.Module) -> tuple[torch.Tensor, torch.Tensor, object]:
            last_tape = None
            last_out = None
            last_x = None
            for _ in range(2):
                mod.zero_grad(set_to_none=True)
                xi = x_base.clone().requires_grad_(True)
                with ctrl.context((xi,), mod) as tape:
                    out = mod(xi)
                    tape.set_output(out)
                out.pow(2).mean().backward()
                last_tape, last_out, last_x = tape, out, xi
            return last_out, last_x.grad, last_tape  # type: ignore[return-value]

        out_off, grad_off, tape_off = _run_twice(ctrl_off, off_mod)
        out_on, grad_on, tape_on = _run_twice(ctrl_on, on_mod)

        torch.testing.assert_close(out_off, out_ref)
        torch.testing.assert_close(out_on, out_ref)
        torch.testing.assert_close(grad_off, x_ref.grad)
        torch.testing.assert_close(grad_on, x_ref.grad)
        for (_, p_ref), (_, p_on) in zip(ref_mod.named_parameters(), on_mod.named_parameters(), strict=True):
            torch.testing.assert_close(p_on.grad, p_ref.grad)

        safe_off = sum(1 for n in tape_off.nodes if n.safe)  # type: ignore[attr-defined]
        safe_on = sum(1 for n in tape_on.nodes if n.safe)  # type: ignore[attr-defined]
        self.assertGreater(safe_on, safe_off)

        # Default-off checkpoint preserves exact v1 keys; opt-in records flag and rejects mismatch.
        sd_off = ctrl_off.state_dict()
        self.assertEqual(set(sd_off), {"version", "budget_bytes", "plans"})
        sd_on = ctrl_on.state_dict()
        self.assertTrue(sd_on.get("recompute_moe_act"))
        restored_on = TapeSACController(ctrl_on.budget_bytes, recompute_moe_act=True)
        restored_on.load_state_dict(sd_on)
        self.assertEqual(restored_on.state_dict(), sd_on)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            TapeSACController(ctrl_on.budget_bytes, recompute_moe_act=False).load_state_dict(sd_on)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            TapeSACController(ctrl_off.budget_bytes, recompute_moe_act=True).load_state_dict(sd_off)


class _DummyPipeline:
    def __init__(self, *, unrestorable: bool = False) -> None:
        self.counter = 0
        self.unrestorable = unrestorable
        self.restores = 0

    def supports_rank_schedule_progress(self) -> bool:
        return False

    def supports_balance_loss_schedule_progress(self) -> bool:
        return False

    def finish_backward_offloads(self) -> None:
        return None

    def prepare_optimizer_step(self) -> None:
        return None

    def finish_optimizer_step(self) -> None:
        return None

    def discard_optimizer_step(self) -> None:
        return None

    def supports_runtime_offload_flush(self) -> bool:
        return False

    def flush_runtime_offloads(self) -> None:
        return None

    def capture_loss_spike_rollback_state(self) -> int:
        return int(self.counter)

    def restore_loss_spike_rollback_state(self, state: int) -> None:
        self.counter = int(state)
        self.restores += 1


class _CountingAdam(torch.optim.SGD):
    def __init__(self, params, lr: float = 0.01) -> None:
        super().__init__(params, lr=lr)
        self.step_calls = 0

    def step(self, closure=None):  # type: ignore[override]
        self.step_calls += 1
        return super().step(closure)


class _PolicyRecorder:
    active_names = ("recorder",)

    def __init__(self) -> None:
        self.seen_pre_clip_grad_norms: list[float] = []

    def before_optimizer_step(self, optimizer) -> None:
        norms = [
            p.grad.detach().float().norm(2)
            for group in optimizer.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        self.seen_pre_clip_grad_norms.append(
            float(torch.stack(norms).norm(2).item()) if norms else 0.0
        )

    def after_optimizer_step(self, optimizer, *, applied: bool) -> None:
        del optimizer, applied

    def state_dict(self) -> dict[str, int]:
        return {"seen": len(self.seen_pre_clip_grad_norms)}

    def load_state_dict(self, state: dict[str, int]) -> None:
        del state


class LossSpikeGuardTests(unittest.TestCase):
    def test_detector_per_bucket_warmup_and_spike_isolation(self) -> None:
        det = TimestepLossSpikeDetector(
            LossSpikeConfig(
                mode="warn_snapshot",
                zscore_threshold=4.0,
                grad_norm_multiplier=3.0,
                warmup_steps=3,
                timestep_buckets=4,
            ),
            auto_record=True,
        )
        for step, val in enumerate((1.0, 1.05, 0.95)):
            dec = det.evaluate(step, loss=val, grad_norm=1.0, timesteps=[0.1])
            self.assertFalse(dec.is_spike)
            self.assertEqual(dec.bucket, 0)
        # Different bucket has its own warmup and does not trigger loss_zscore early.
        dec_b3 = det.evaluate(3, loss=50.0, grad_norm=1.0, timesteps=[0.95])
        self.assertFalse(dec_b3.is_spike)
        self.assertEqual(dec_b3.bucket, 3)

        before_mean = det._loss_buckets[0].ema_mean
        before_grad = det._grad_mean
        spike = det.evaluate(4, loss=10.0, grad_norm=8.0, timesteps=[0.1])
        self.assertTrue(spike.is_spike)
        self.assertEqual(spike.reason, "both")
        # Spike must not poison EMA baselines.
        self.assertEqual(det._loss_buckets[0].ema_mean, before_mean)
        self.assertEqual(det._grad_mean, before_grad)

    def _make_session(
        self,
        *,
        out_dir: Path,
        mode: str,
        grad_accum: int = 2,
        spike_on_attempt_zero: bool = False,
        blocks_to_swap: int = 0,
        policy: _PolicyRecorder | None = None,
    ):
        cfg = TrainingConfig()
        cfg.logging.output_dir = str(out_dir)
        cfg.training.batch_size = 1
        cfg.training.grad_accum = grad_accum
        cfg.training.max_grad_norm = 0.5
        cfg.training.loss_spike_detection = mode
        cfg.training.loss_spike_zscore_threshold = 4.0
        cfg.training.loss_spike_grad_norm_multiplier = 3.0
        cfg.training.loss_spike_warmup_steps = 2
        cfg.training.loss_spike_timestep_buckets = 4
        cfg.training.blocks_to_swap = blocks_to_swap

        weight = nn.Parameter(torch.tensor([2.0, -1.0], dtype=torch.float32))
        optimizer = _CountingAdam([weight], lr=0.01)
        pipeline = _DummyPipeline()
        events: list[tuple[str, dict]] = []
        sampling_counter = [0]
        micro_calls: list[tuple[int, float, int]] = []
        spike_armed = [spike_on_attempt_zero]

        class _Trainer:
            def __init__(self) -> None:
                self.pipeline = pipeline
                self.training_policies = policy
                self.loss_spike_detector = None
                self.weight_residency_strategy = "disabled"

            def _sampling_state_dict(self) -> dict[str, int]:
                return {"counter": sampling_counter[0]}

            def _load_sampling_state_dict(self, state: dict[str, int]) -> None:
                sampling_counter[0] = int(state["counter"])

            def compute_loss_result(self, batch: dict) -> TrainingLossResult:
                sampling_counter[0] += 1
                pipeline.counter += 1
                noise = float(torch.rand(1).item())
                micro_calls.append((int(batch["idx"]), noise, sampling_counter[0]))
                scale = 20.0 if (spike_armed[0] and len(micro_calls) <= grad_accum) else 1.0
                loss_pre = (weight.pow(2).sum() * scale) + batch["val"]
                loss = loss_pre / float(grad_accum)
                return TrainingLossResult(
                    loss=loss,
                    loss_pre_accum=loss_pre.detach(),
                    per_sample_loss=torch.tensor([float(loss_pre.detach().item())]),
                    per_sample_loss_normalized=torch.tensor([1.0]),
                    loss_weights=torch.tensor([1.0]),
                    weighted_loss=loss_pre.detach(),
                    timesteps=torch.tensor([0.2]),
                )

        class _EventBus:
            def emit(self, event_type: str, *, step: int, payload: dict) -> None:
                del step
                events.append((event_type, dict(payload)))

        run_state = SimpleNamespace(
            global_step=0,
            skipped_steps=0,
            consecutive_skipped_steps=0,
            gradient_offload_ops=0,
            optimizer_offload_ops=0,
            last_metrics={},
        )
        session = SimpleNamespace(
            config=cfg,
            trainer=_Trainer(),
            optimizer=optimizer,
            scheduler=SimpleNamespace(step=lambda: None),
            run_state=run_state,
            params=[weight],
            grad_accum=grad_accum,
            event_bus=_EventBus(),
            callbacks=[],
            curriculum=None,
            compute_device=torch.device("cpu"),
            compute_dtype=torch.float32,
            rng=random.Random(123),
            live_control=None,
        )
        sampling_ctx = StepSamplingContext(
            curriculum_profile=None,
            eligible_records=[],
            temporal_base_ids_step=[],
            temporal_groups_step={},
            epoch_index=0,
        )
        return session, sampling_ctx, events, micro_calls, weight, optimizer, pipeline

    def test_warn_snapshot_and_pre_clip_policy_ordering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = _PolicyRecorder()
            session, ctx, events, _, _, opt, _ = self._make_session(
                out_dir=Path(tmp),
                mode="warn_snapshot",
                grad_accum=1,
                spike_on_attempt_zero=False,
                policy=policy,
            )
            batch_iter = iter([{"idx": i, "val": 0.01 * i} for i in range(10)])

            def _factory(*, session, sampling_context):
                del session, sampling_context
                return lambda idx: next(batch_iter)

            with patch(
                "mirai.core.training.lifecycle.training_step_pre._build_cpu_batch_factory",
                side_effect=_factory,
            ):
                # 2 warmup steps -> accepted into EMA.
                for step in range(2):
                    session.run_state.global_step = step
                    res = run_pre_postprocessed_training_step(session, sampling_context=ctx)
                    self.assertTrue(res.advanced)
                # Policy saw unclipped norm > max_grad_norm (0.5).
                self.assertTrue(all(n > 0.5 for n in policy.seen_pre_clip_grad_norms))

                # Step 2: inject high-loss spike via monkeypatched compute_loss_result.
                orig = session.trainer.compute_loss_result

                def _spike_loss(batch):
                    r = orig(batch)
                    big = r.loss * 50.0
                    return TrainingLossResult(
                        loss=big,
                        loss_pre_accum=big.detach(),
                        per_sample_loss=r.per_sample_loss * 50.0,
                        per_sample_loss_normalized=r.per_sample_loss_normalized,
                        loss_weights=r.loss_weights,
                        weighted_loss=big.detach(),
                        timesteps=r.timesteps,
                    )

                session.trainer.compute_loss_result = _spike_loss
                session.run_state.global_step = 2
                res = run_pre_postprocessed_training_step(session, sampling_context=ctx)
                self.assertTrue(res.advanced)
                self.assertEqual(opt.step_calls, 3)

            spike_events = [p for name, p in events if name == "step.loss_spike_detected"]
            self.assertEqual(len(spike_events), 1)
            snap_path = Path(spike_events[0]["snapshot"])
            self.assertTrue(snap_path.is_file())
            snap = json.loads(snap_path.read_text(encoding="utf-8"))
            self.assertEqual(snap["step"], 2)
            self.assertIn("torch_cpu", snap["rng_digests"])
            self.assertIn("mean_timestep", snap)

    def test_rerun_once_rolls_back_grad_accum_rng_and_steps_optimizer_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session, ctx, events, micro_calls, weight, opt, pipeline = self._make_session(
                out_dir=Path(tmp),
                mode="rerun_once",
                grad_accum=2,
                spike_on_attempt_zero=False,
            )
            placements = []

            def place(batch, **kwargs):
                tensor = batch["nested"]["tensor"]
                self.assertEqual(tensor.device.type, "cpu")
                placements.append(tensor.item())
                return dict(batch, nested={"tensor": tensor.to("meta")})

            factory_calls = [0]

            def _factory(*, session, sampling_context):
                del session, sampling_context

                def _build(idx: int):
                    factory_calls[0] += 1
                    return {"idx": idx, "val": 0.05 * idx, "nested": {"tensor": torch.tensor(idx)}}

                return _build

            with patch(
                "mirai.core.training.lifecycle.training_step_pre._build_cpu_batch_factory",
                side_effect=_factory,
            ), patch("mirai.core.training.lifecycle.training_step_pre.move_batch_to_device", place):
                for step in range(2):
                    session.run_state.global_step = step
                    run_pre_postprocessed_training_step(session, sampling_context=ctx)
                placements.clear()

                # Step 2: first attempt (2 microbatches) spikes, replay attempt (2 microbatches) is normal.
                micro_calls.clear()
                factory_calls[0] = 0
                opt_before = opt.step_calls
                w_before = weight.detach().clone()
                session_rng_before = session.rng.getstate()
                session.rng.random()
                session_rng_after_advance = session.rng.getstate()
                attempt = [0]
                orig = session.trainer.compute_loss_result

                from mirai.core.training.optim.router_fp32_master import RouterFp32Master
                from mirai.core.training.objectives.flow_matching import FlowMatchingObjective

                working = nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
                manager = RouterFp32Master([("router", working)])
                pipeline.clear_working_gradients = manager.clear_working_grads
                objective = session.trainer.objective = FlowMatchingObjective()
                objective.bucket_ema = {"wide": 1.0}

                def _first_attempt_spike(batch):
                    attempt[0] += 1
                    if attempt[0] == 2:
                        working.grad = torch.full_like(working, 100)
                        objective.bucket_ema["wide"] = 20.0
                    if attempt[0] == 3:
                        self.assertIsNone(working.grad)
                        self.assertEqual(objective.bucket_ema, {"wide": 1.0})
                    r = orig(batch)
                    if attempt[0] <= 2:
                        big = r.loss * 30.0
                        return TrainingLossResult(
                            loss=big,
                            loss_pre_accum=big.detach(),
                            per_sample_loss=r.per_sample_loss * 30.0,
                            per_sample_loss_normalized=r.per_sample_loss_normalized,
                            loss_weights=r.loss_weights,
                            weighted_loss=big.detach(),
                            timesteps=r.timesteps,
                        )
                    return r

                session.trainer.compute_loss_result = _first_attempt_spike
                session.run_state.global_step = 2
                res = run_pre_postprocessed_training_step(session, sampling_context=ctx)
                self.assertTrue(res.advanced)
                # Optimizer stepped EXACTLY once for step 2.
                self.assertEqual(opt.step_calls, opt_before + 1)
                # Factory called only for the initial 2 microbatches; replay used cached microbatches.
                self.assertEqual(factory_calls[0], 2)
                self.assertEqual(placements, [0, 1, 0, 1])
                self.assertEqual(len(micro_calls), 4)
                # RNG noise and sampling counter rolled back identically between attempt 1 and replay.
                self.assertEqual(micro_calls[0], micro_calls[2])
                self.assertEqual(micro_calls[1], micro_calls[3])
                self.assertEqual(pipeline.restores, 1)
                # session.rng was NOT rewound behind the cached batch draw.
                self.assertEqual(session.rng.getstate(), session_rng_after_advance)
                self.assertNotEqual(session.rng.getstate(), session_rng_before)
                self.assertFalse(torch.equal(weight.detach(), w_before))

            rerun_events = [p for name, p in events if name == "step.loss_spike_rerun"]
            self.assertEqual(len(rerun_events), 1)
            self.assertEqual(rerun_events[0]["rerun_count"], 1)

    def test_rerun_once_fails_closed_when_unrestorable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session, ctx, events, micro_calls, _, opt, _ = self._make_session(
                out_dir=Path(tmp),
                mode="rerun_once",
                grad_accum=2,
                blocks_to_swap=1,
            )

            def _factory(*, session, sampling_context):
                del session, sampling_context
                return lambda idx: {"idx": idx, "val": 0.02 * idx}

            with patch(
                "mirai.core.training.lifecycle.training_step_pre._build_cpu_batch_factory",
                side_effect=_factory,
            ):
                for step in range(2):
                    session.run_state.global_step = step
                    run_pre_postprocessed_training_step(session, sampling_context=ctx)

                micro_calls.clear()
                opt_before = opt.step_calls
                orig = session.trainer.compute_loss_result

                def _always_spike(batch):
                    r = orig(batch)
                    big = r.loss * 30.0
                    return TrainingLossResult(
                        loss=big,
                        loss_pre_accum=big.detach(),
                        per_sample_loss=r.per_sample_loss * 30.0,
                        per_sample_loss_normalized=r.per_sample_loss_normalized,
                        loss_weights=r.loss_weights,
                        weighted_loss=big.detach(),
                        timesteps=r.timesteps,
                    )

                session.trainer.compute_loss_result = _always_spike
                session.run_state.global_step = 2
                res = run_pre_postprocessed_training_step(session, sampling_context=ctx)
                self.assertTrue(res.advanced)
                self.assertEqual(opt.step_calls, opt_before + 1)
                self.assertEqual(len(micro_calls), 2)  # No replay occurred.

            unavail = [p for name, p in events if name == "step.spike_rerun_unavailable"]
            self.assertEqual(len(unavail), 1)
            self.assertIn("residency", unavail[0]["reason"])
            self.assertFalse(any(name == "step.loss_spike_rerun" for name, _ in events))

        # Direct rollback API also rejects a hook without a restore callable.
        p = nn.Parameter(torch.ones(2))
        state = capture_step_rollback_state(
            params=[p],
            extra_state_hooks={"bad": (lambda: 1, None)},
        )
        self.assertFalse(state.can_restore)
        self.assertFalse(restore_step_rollback_state(state))

    def test_detector_state_dict_roundtrip_and_mismatch_fail_closed(self) -> None:
        cfg = LossSpikeConfig(mode="warn_snapshot", warmup_steps=2, timestep_buckets=4)
        det = TimestepLossSpikeDetector(cfg, auto_record=True)
        for step, val in enumerate((1.0, 1.1, 0.9)):
            det.evaluate(step, loss=val, grad_norm=2.0, timesteps=[0.2])
        snap = det.state_dict()
        restored = TimestepLossSpikeDetector(cfg, auto_record=True)
        restored.load_state_dict(snap)
        self.assertEqual(restored.state_dict(), snap)
        # Immediate spike check succeeds without repeating warmup.
        self.assertTrue(restored.evaluate(3, loss=20.0, grad_norm=2.0, timesteps=[0.2]).is_spike)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            TimestepLossSpikeDetector(
                LossSpikeConfig(mode="rerun_once", warmup_steps=2, timestep_buckets=4)
            ).load_state_dict(snap)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            TimestepLossSpikeDetector(
                LossSpikeConfig(mode="warn_snapshot", warmup_steps=2, timestep_buckets=8)
            ).load_state_dict(snap)

    def test_magi2_audio_generator_rollback_restores_identical_draws(self) -> None:
        from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

        pipe = object.__new__(Magi2PreviewPipeline)
        pipe._audio_noise_generator = Magi2PreviewPipeline._build_audio_noise_generator(42)
        pipe.discard_optimizer_step = lambda: None  # type: ignore[method-assign]
        saved = pipe.capture_loss_spike_rollback_state()
        draw_1 = torch.randn(4, generator=pipe._audio_noise_generator)
        pipe.restore_loss_spike_rollback_state(saved)
        draw_2 = torch.randn(4, generator=pipe._audio_noise_generator)
        torch.testing.assert_close(draw_1, draw_2)

    def test_non_finite_canary_does_not_raise_in_forward(self) -> None:
        from mirai.core.moe.monitoring.health import ExpertOutputNormCanary

        canary = ExpertOutputNormCanary(num_experts=4)
        canary.bind_routes(torch.tensor([0, 1]))
        canary.begin_routes(num_tokens=2, top_k=1, device="cpu")
        canary.capture_routes(
            torch.tensor([[1.0, 2.0], [float("nan"), 1.0]]),
            torch.tensor([0, 1]),
        )
        canary.end_routes()
        summary = canary.summary()
        self.assertIn("moe_expert_output_norm_max_over_median", summary)
        self.assertEqual(summary["moe_expert_output_norm_coverage"], 0.25)

    def test_decoupled_route_respects_custom_norm_eps(self) -> None:
        from mirai.vendors.magi2_preview.flash_mh_moe.route import (
            _compute_topk_probs_and_indices_torch_impl,
        )

        logits = torch.full((1, 2, 4), -40.0, dtype=torch.float32)
        probs_default, _ = _compute_topk_probs_and_indices_torch_impl(
            logits, top_k=1, score_func="sigmoid", norm_topk=2, norm_eps=1e-12
        )
        probs_large_eps, _ = _compute_topk_probs_and_indices_torch_impl(
            logits, top_k=1, score_func="sigmoid", norm_topk=2, norm_eps=1.0
        )
        self.assertLess(float(probs_large_eps.max().item()), float(probs_default.min().item()))


if __name__ == "__main__":
    unittest.main()
