"""Contract tests for stratified/adaptive timestep sampling and progress curriculum."""

from __future__ import annotations

import math
import unittest

import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.training.data.curriculum import (
    CurriculumSchedule,
    progress_fraction_to_step,
)
from mirai.core.training.objectives.sampling import (
    LogitNormalTimestepSampler,
    ModeShiftTimestepSampler,
    StratifiedScheduledTimestepSampler,
    UniformTimestepSampler,
    build_timestep_sampler,
    resolve_training_progress,
)
from mirai.core.training.runtime.contract import validate_training_runtime_config


class StratifiedAdaptiveTimestepCurriculumTests(unittest.TestCase):
    def test_default_off_preserves_exact_original_samplers(self) -> None:
        cfg = TrainingConfig.from_dict({})
        self.assertFalse(cfg.training.timestep_stratified)
        self.assertEqual(cfg.training.timestep_schedule, "")
        self.assertEqual(cfg.training.curriculum, {})

        u = build_timestep_sampler(mode="uniform", seed=42, eps=1e-5)
        self.assertIsInstance(u, UniformTimestepSampler)
        self.assertNotIsInstance(u, StratifiedScheduledTimestepSampler)

        ln = build_timestep_sampler(mode="logit_normal", seed=42, eps=1e-5)
        self.assertIsInstance(ln, LogitNormalTimestepSampler)

        ms = build_timestep_sampler(mode="mode", seed=42, eps=1e-5)
        self.assertIsInstance(ms, ModeShiftTimestepSampler)

    def test_stratified_sampling_covers_all_strata_for_batch_and_single(self) -> None:
        sampler = build_timestep_sampler(
            mode="uniform",
            seed=19,
            eps=1e-5,
            stratified=True,
            schedule="",
        )
        self.assertIsInstance(sampler, StratifiedScheduledTimestepSampler)

        # Batch size 8 covers each of the 8 strata [i/8, (i+1)/8) exactly once.
        like = torch.empty(8, dtype=torch.float64)
        for _ in range(10):
            batch = sampler.sample(8, like=like)
            bins = sorted(int(float(v) * 8.0) for v in batch.tolist())
            self.assertEqual(bins, list(range(8)))

        # Batch size 1 rotates through all 8 virtual strata per cycle without repeats.
        single = build_timestep_sampler(
            mode="uniform",
            seed=23,
            eps=1e-5,
            stratified=True,
        )
        seen_bins = sorted(int(single.sample(1)[0] * 8.0) for _ in range(8))
        self.assertEqual(seen_bins, list(range(8)))

    def test_progress_schedules_shift_mean_monotonically(self) -> None:
        self.assertEqual(resolve_training_progress(0, 100), 0.0)
        self.assertEqual(resolve_training_progress(50, 100), 0.5)
        self.assertEqual(resolve_training_progress(100, 100), 1.0)
        self.assertEqual(resolve_training_progress(1, 1), 1.0)

        h2l = build_timestep_sampler(
            mode="uniform",
            seed=7,
            eps=1e-5,
            stratified=True,
            schedule="high_to_low",
        )
        early_h2l = sum(h2l.sample(64, progress=0.0)) / 64.0
        late_h2l = sum(h2l.sample(64, progress=1.0)) / 64.0
        self.assertGreater(early_h2l, late_h2l + 0.25)

        l2h = build_timestep_sampler(
            mode="uniform",
            seed=7,
            eps=1e-5,
            stratified=True,
            schedule="low_to_high",
        )
        early_l2h = sum(l2h.sample(64, progress=0.0)) / 64.0
        late_l2h = sum(l2h.sample(64, progress=1.0)) / 64.0
        self.assertLess(early_l2h, late_l2h - 0.25)

    def test_adaptive_sampler_shifts_mass_and_resumes_exact_state(self) -> None:
        sampler = build_timestep_sampler(
            mode="uniform",
            seed=31,
            eps=1e-5,
            stratified=True,
            schedule="adaptive",
        )
        self.assertIsInstance(sampler, StratifiedScheduledTimestepSampler)

        # Record much higher loss in high-noise bins [0.75, 1.0) than low-noise bins.
        for _ in range(10):
            sampler.update_loss([0.1, 0.3, 0.85, 0.95], [0.1, 0.1, 5.0, 5.0])
        # Non-finite or negative observations must be ignored safely.
        sampler.update_loss([0.5, 0.6], [math.nan, -1.0])

        probs = sampler.adaptive_bin_probabilities()
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertTrue(all(p > 0.0 for p in probs))
        self.assertGreater(probs[-1], probs[0] * 3.0)

        # Exact RNG + adaptive stats checkpoint resume.
        ckpt = sampler.state_dict()
        expected_next = sampler.sample(16)
        expected_next_2 = sampler.sample(1)

        restored = build_timestep_sampler(
            mode="uniform",
            seed=999,
            eps=1e-5,
            stratified=True,
            schedule="adaptive",
        )
        restored.load_state_dict(ckpt)
        self.assertEqual(restored.adaptive_bin_probabilities(), probs)
        self.assertEqual(restored.sample(16), expected_next)
        self.assertEqual(restored.sample(1), expected_next_2)

    def test_progress_curriculum_rounding_boundaries_conflicts_and_empty_bucket(self) -> None:
        self.assertEqual(progress_fraction_to_step(0.0, max_steps=100), 0)
        self.assertEqual(progress_fraction_to_step(0.3, max_steps=100), 30)
        self.assertEqual(progress_fraction_to_step(0.5, max_steps=100), 50)
        self.assertEqual(progress_fraction_to_step(1.0, max_steps=100), 100)

        schedule = CurriculumSchedule.from_config(
            {
                "enabled": True,
                "progress_resolution_schedule": {0.0: "256x256", 0.5: "512x512"},
                "progress_frame_schedule": {0.0: 17, 0.75: 33},
            },
            max_steps=100,
        )
        p0 = schedule.profile_for_step(0)
        self.assertEqual(p0.resolution, "256x256")
        self.assertEqual(p0.frame_count, 17)
        p49 = schedule.profile_for_step(49)
        self.assertEqual(p49.resolution, "256x256")
        self.assertEqual(p49.frame_count, 17)
        p50 = schedule.profile_for_step(50)
        self.assertEqual(p50.resolution, "512x512")
        self.assertEqual(p50.frame_count, 17)
        p75 = schedule.profile_for_step(75)
        self.assertEqual(p75.resolution, "512x512")
        self.assertEqual(p75.frame_count, 33)

        records = [
            {"bucket_resolution": "256x256", "bucket_frames": 17},
            {"bucket_resolution": "512x512", "bucket_frames": 17},
            {"bucket_resolution": "512x512", "bucket_frames": 33},
        ]
        schedule.validate_records(records)
        self.assertEqual(len(schedule.filter_records(records, step=75)), 1)

        # Missing bucket at 0.75 stage must fail closed.
        missing_records = records[:2]
        with self.assertRaises(ValueError):
            schedule.validate_records(missing_records)

        # Conflict between absolute and progress schedules must fail closed.
        with self.assertRaises(ValueError):
            CurriculumSchedule.from_config(
                {
                    "enabled": True,
                    "resolution_schedule": {0: "256x256"},
                    "progress_resolution_schedule": {0.0: "256x256"},
                },
                max_steps=100,
            )
        with self.assertRaises(ValueError):
            CurriculumSchedule.from_config(
                {
                    "enabled": True,
                    "frame_schedule": {0: 17},
                    "progress_frame_schedule": {0.0: 17},
                },
                max_steps=100,
            )

        # Out-of-range progress keys must fail closed.
        for bad_frac in (-0.01, 1.01, "nan", True):
            with self.assertRaises(ValueError):
                CurriculumSchedule.from_config(
                    {
                        "enabled": True,
                        "progress_resolution_schedule": {bad_frac: "256x256"},
                    },
                    max_steps=100,
                )

    def test_schema_and_runtime_contract_validation(self) -> None:
        valid = TrainingConfig.from_dict(
            {
                "training": {
                    "max_steps": 100,
                    "timestep_stratified": True,
                    "timestep_schedule": "adaptive",
                    "curriculum": {
                        "enabled": True,
                        "progress_resolution_schedule": {"0.0": "256x256", "0.5": "512x512"},
                    },
                }
            }
        )
        validate_training_runtime_config(valid)

        with self.assertRaises(ConfigError):
            TrainingConfig.from_dict({"training": {"timestep_stratified": "yes"}})
        with self.assertRaises(ConfigError):
            TrainingConfig.from_dict({"training": {"timestep_schedule": "bogus"}})

        conflict_cfg = TrainingConfig.from_dict(
            {
                "training": {
                    "max_steps": 100,
                    "curriculum": {
                        "enabled": True,
                        "resolution_schedule": {"0": "256x256"},
                        "progress_resolution_schedule": {"0.0": "256x256"},
                    },
                }
            }
        )
        with self.assertRaises(ValueError):
            validate_training_runtime_config(conflict_cfg)

    def test_compute_training_loss_updates_adaptive_sampler_directly(self) -> None:
        from types import SimpleNamespace

        from mirai.core.training.objectives.base import ObjectiveLossTerms
        from mirai.core.training.objectives.engine import compute_training_loss

        sampler = build_timestep_sampler(
            mode="uniform",
            seed=11,
            eps=1e-5,
            stratified=True,
            schedule="adaptive",
        )
        self.assertIsInstance(sampler, StratifiedScheduledTimestepSampler)
        cfg = TrainingConfig.from_dict(
            {
                "training": {
                    "timestep_schedule": "adaptive",
                    "timestep_stratified": True,
                }
            }
        )

        class _StubStrategy:
            def prepare_inputs(self, **kwargs):
                latents = kwargs["batch"]["latents"]
                t = torch.tensor([0.1, 0.3, 0.85, 0.95], dtype=torch.float32)
                return SimpleNamespace(
                    clean_latents=latents,
                    noise=torch.zeros_like(latents),
                    noisy_latents=latents,
                    timestep=t,
                    objective_timestep=t,
                    text_embeds=None,
                    loss_mask=None,
                )

        class _StubObjective:
            def predict(self, *, inputs, predict, pipeline, config, training):
                return predict(inputs)

            def resolve_objective_timesteps(self, *, inputs, pipeline, config):
                return inputs.timestep

            def resolve_loss_timesteps(self, *, prediction, default_timesteps):
                return default_timesteps

            def compute_target(self, *, pipeline, prediction, clean_latents, noise, timesteps):
                return torch.zeros_like(prediction)

            def compute_per_sample_loss(self, *, prediction, target, inputs, loss_fn, strategy, config):
                per_sample = torch.tensor([0.1, 0.1, 5.0, 5.0], dtype=torch.float32)
                return ObjectiveLossTerms(per_sample_loss=per_sample, diagnostics={})

            def reduce(self, *, per_sample_loss, timesteps, gradient_accumulation, config, bucket_ids):
                mean = per_sample_loss.mean()
                return SimpleNamespace(
                    loss=mean / max(int(gradient_accumulation), 1),
                    loss_pre_accum=mean,
                    per_sample_loss=per_sample_loss,
                    per_sample_loss_normalized=per_sample_loss,
                    loss_weights=torch.ones_like(per_sample_loss),
                    weighted_loss=per_sample_loss,
                    diagnostics={},
                )

        class _StubPipeline:
            def get_training_auxiliary_losses(self):
                return {}

            def get_training_diagnostics(self):
                return {}

        before_probs = sampler.adaptive_bin_probabilities()
        for _ in range(5):
            compute_training_loss(
                config=cfg,
                batch={"latents": torch.ones(4, 2, 2)},
                pipeline=_StubPipeline(),
                strategy=_StubStrategy(),
                objective=_StubObjective(),
                loss_fn=lambda p, y: (p - y).square(),
                timestep_sampler=sampler,
                noise_generator=torch.Generator().manual_seed(11),
                predict=lambda inputs: inputs.noisy_latents,
                strategy_prepare_accepts_training=False,
                strategy_prepare_accepts_objective=False,
                training=True,
                gradient_accumulation=1,
            )
        after_probs = sampler.adaptive_bin_probabilities()
        self.assertNotEqual(before_probs, after_probs)
        self.assertGreater(after_probs[-1], after_probs[0] * 2.0)


if __name__ == "__main__":
    unittest.main()
