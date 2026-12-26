from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.config.loader import load_config
from mirai.core.inference.cfg_batching import (
    build_batched_cfg_inputs,
    split_batched_cfg_output,
)


class CfgBatchingContractTests(unittest.TestCase):
    def test_adaptive_prediction_config_and_trajectory(self) -> None:
        from mirai.core.inference.diffusion_cache import AdaptivePredictionCache

        base = {"diffusion_cache_threshold": 0.05, "diffusion_cache_stable_threshold": 0.21,
                "diffusion_cache_stability_delta": 0.01}
        cfg = TrainingConfig.from_dict({"inference": base}).inference
        self.assertEqual(cfg.diffusion_cache_stable_threshold, 0.21)
        for invalid in (
            {"diffusion_cache_stable_threshold": 0.2},
            {"diffusion_cache_linear_forecast": True},
            {"diffusion_cache_stability_delta": 0.1},
            {**base, "diffusion_cache_stable_threshold": 0.03},
            {**base, "diffusion_cache_stability_delta": float("nan")},
            {**base, "diffusion_cache_linear_forecast": 1},
        ):
            with self.assertRaises((ConfigError, ValueError)):
                TrainingConfig.from_dict({"inference": invalid})
        cache = AdaptivePredictionCache(threshold=.05, stable_threshold=.21, stability_delta=.01,
                                        steps=6, max_reuse=4)
        hits = []
        for i in range(6):
            inputs = (torch.full((2,), .9**i), torch.tensor([.9**i]))
            prediction = cache.lookup(inputs)
            hits.append(prediction is not None)
            if prediction is None:
                cache.store(inputs, (torch.tensor([i]),))
            else:
                self.assertEqual(prediction[0].item(), 1)
                prediction[0].zero_()
        self.assertEqual(hits, [False, False, True, True, False, False])
        self.assertEqual(cache.snapshot()["stable_steps"], 3)

    def test_linear_forecast_uses_only_real_anchors_and_solver_intervals(self) -> None:
        from mirai.core.inference.diffusion_cache import AdaptivePredictionCache

        cache = AdaptivePredictionCache(threshold=10., max_reuse=3, steps=8, linear_forecast=True)
        def inputs(t):
            return (torch.ones(2), torch.empty(0), torch.tensor([t]))

        for t in (10., 6.):
            self.assertIsNone(cache.lookup(inputs(t)))
            cache.store(inputs(t), (torch.tensor([2*t+1]), torch.empty(0)))
        for t in (5., 3.):
            video, audio = cache.lookup(inputs(t))
            self.assertEqual(video.item(), 2*t+1)
            self.assertEqual(audio.numel(), 0)
            video.zero_()
        self.assertIsNone(cache.lookup(inputs(1.)))
        cache.store(inputs(1.), (torch.tensor([3.]), torch.empty(0)))
        self.assertIsNone(cache.lookup(inputs(2.)))
        cache.invalidate()
        self.assertIsNone(cache.lookup(inputs(.9)))
        self.assertEqual(cache.snapshot()["forecasted"], 2)

    def test_variable_length_contexts_are_padded_with_prefix_masks(self) -> None:
        sample = torch.randn(1, 2, 3)
        timestep = torch.tensor([500.0])
        cond = torch.randn(1, 3, 4)
        uncond = torch.randn(1, 1, 4)
        batch = build_batched_cfg_inputs(
            sample=sample,
            timestep=timestep,
            conditional=cond,
            unconditional=uncond,
        )
        self.assertEqual(tuple(batch.sample.shape), (2, 2, 3))
        self.assertEqual(tuple(batch.timestep.shape), (2,))
        self.assertEqual(tuple(batch.text_embeds["t5"].shape), (2, 3, 4))
        self.assertEqual(
            batch.text_embeds["text_mask"].tolist(),
            [[True, False, False], [True, True, True]],
        )
        self.assertTrue(torch.equal(batch.text_embeds["t5"][1:2], cond))
        self.assertTrue(torch.equal(batch.text_embeds["t5"][0:1, :1], uncond))

    def test_output_split_is_unconditional_then_conditional(self) -> None:
        output = torch.tensor([[1.0], [3.0]])
        uncond, cond = split_batched_cfg_output(output)
        self.assertEqual(uncond.tolist(), [[1.0]])
        self.assertEqual(cond.tolist(), [[3.0]])
        with self.assertRaisesRegex(RuntimeError, "batch size 2"):
            split_batched_cfg_output(torch.ones(1, 2))

    def test_config_defaults_sequential_and_rejects_unknown(self) -> None:
        self.assertEqual(TrainingConfig.from_dict({}).inference.cfg_mode, "sequential")
        self.assertEqual(
            TrainingConfig.from_dict({"inference": {"cfg_mode": "batched"}})
            .inference.cfg_mode,
            "batched",
        )
        with self.assertRaises(ConfigError):
            TrainingConfig.from_dict({"inference": {"cfg_mode": "parallelish"}})

    def test_vae_tiling_is_explicit_and_validated(self) -> None:
        default = TrainingConfig.from_dict({}).inference
        self.assertFalse(default.vae_tiling)
        configured = TrainingConfig.from_dict(
            {
                "inference": {
                    "vae_tiling": True,
                    "vae_tile_size": 480,
                    "vae_tile_stride": 384,
                }
            }
        ).inference
        self.assertTrue(configured.vae_tiling)
        self.assertEqual(configured.vae_tile_size, 480)
        self.assertEqual(configured.vae_tile_stride, 384)
        with self.assertRaisesRegex(ConfigError, "no greater"):
            TrainingConfig.from_dict(
                {"inference": {"vae_tile_size": 256, "vae_tile_stride": 384}}
            )

    def test_refiner_weight_format_and_residency_are_independent_overrides(self) -> None:
        default = TrainingConfig.from_dict({})
        self.assertEqual(default.memory.refiner_frozen_weight_quantization, "")
        self.assertEqual(default.inference.refiner_blocks_to_swap, 0)
        configured = TrainingConfig.from_dict(
            {
                "inference": {
                    "refiner_blocks_to_swap": 20,
                    "refiner_block_swap_mode": "async",
                },
                "memory": {
                    "weight_residency_strategy": "block_swap",
                    "refiner_frozen_weight_quantization": "fp8",
                },
            }
        )
        self.assertEqual(
            configured.memory.refiner_frozen_weight_quantization, "fp8"
        )
        self.assertEqual(configured.inference.blocks_to_swap, 0)
        self.assertEqual(configured.inference.refiner_blocks_to_swap, 20)
        self.assertEqual(configured.inference.refiner_block_swap_mode, "async")
        with self.assertRaisesRegex(ConfigError, "refiner_blocks_to_swap"):
            TrainingConfig.from_dict(
                {"inference": {"refiner_blocks_to_swap": -1}}
            )

    def test_bf16_resident_inference_preset_is_explicit(self) -> None:
        cfg = load_config("mirai/config/presets/lingbot_video_inference_bf16.toml")
        self.assertEqual(cfg.model.dtype, "bf16")
        self.assertEqual(cfg.memory.frozen_weight_quantization, "none")
        self.assertEqual(cfg.memory.weight_residency_strategy, "disabled")
        self.assertEqual(cfg.inference.cfg_mode, "batched")
        self.assertTrue(cfg.inference.keep_text_encoder_resident)
        self.assertTrue(cfg.inference.keep_vae_resident)

    def test_variable_length_masked_forward_matches_sequential_cfg(self) -> None:
        from mirai.core.training.preview.preview import run_native_denoise_loop
        from mirai.core.inference.cfg_schedule import CfgSchedule
        from mirai.core.inference.diffusion_cache import DiffusionPredictionCache

        batch_sizes = []

        class MaskAwarePipeline:
            def __init__(self) -> None:
                self.anchor = torch.nn.Linear(1, 1, bias=False)
                self.model_config = SimpleNamespace(
                    params=SimpleNamespace(flow_shift=1.0)
                )

            def get_training_model(self):
                return self.anchor

            def load_text_encoder(self, *, device: str) -> None:
                _ = device

            def offload_text_encoder(self) -> None:
                return None

            def encode_prompt(self, prompt: str, *, device: str):
                length = 3 if prompt == "conditional" else 1
                return torch.arange(1, length + 1, dtype=torch.float32).reshape(
                    1, length, 1
                ).to(device)

            def preview_latent_geometry(self, **_kwargs):
                return (1, 1, 1, 1)

            def resolve_flow_shift_for_latent_shape(self, _latent_shape):
                return self.model_config.params.flow_shift

            def forward(self, sample, timestep, text_embeds):
                _ = timestep
                batch_sizes.append(sample.shape[0])
                context = text_embeds["t5"]
                mask = text_embeds.get("text_mask")
                if mask is None:
                    value = context.mean(dim=(1, 2))
                else:
                    weighted = context * mask.unsqueeze(-1)
                    value = weighted.sum(dim=(1, 2)) / mask.sum(dim=1)
                return sample * 0.1 + value.reshape(-1, 1, 1, 1, 1)

        kwargs = dict(
            pipeline=MaskAwarePipeline(),
            prompt="conditional",
            negative_prompt="unconditional",
            cfg_scale=3.0,
            seed=5,
            step=0,
            denoise_steps=2,
            scheduler="euler",
            frame_count=1,
            height=8,
            width=8,
        )
        sequential, _ = run_native_denoise_loop(cfg_mode="sequential", **kwargs)
        batched, _ = run_native_denoise_loop(cfg_mode="batched", **kwargs)
        self.assertTrue(torch.allclose(sequential, batched, atol=1e-6, rtol=1e-6))
        batch_sizes.clear()
        defaults, _ = run_native_denoise_loop(cfg_mode="batched", cfg_schedule=CfgSchedule(), **kwargs)
        torch.testing.assert_close(defaults, batched, rtol=0, atol=0)
        self.assertEqual(batch_sizes, [2, 2])
        batch_sizes.clear()
        kwargs["denoise_steps"] = 5
        policy = CfgSchedule((0.25, 0.75), 2)
        run_native_denoise_loop(cfg_mode="batched", cfg_schedule=policy, **kwargs)
        self.assertEqual(batch_sizes, [1, 2, 1, 2, 1])

        batch_sizes.clear()
        reference, _ = run_native_denoise_loop(cfg_mode="batched", **kwargs)
        cache = DiffusionPredictionCache(threshold=1e-10, max_reuse=1)
        candidate, _ = run_native_denoise_loop(cfg_mode="batched", diffusion_cache=cache, **kwargs)
        torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
        self.assertEqual(cache.snapshot(), {"reused": 0, "computed": 5, "invalidated": 4})
        batch_sizes.clear()
        cache = DiffusionPredictionCache(threshold=10.0, max_reuse=1)
        run_native_denoise_loop(cfg_mode="batched", diffusion_cache=cache, **kwargs)
        self.assertEqual(cache.snapshot(), {"reused": 2, "computed": 3, "invalidated": 2})
        self.assertEqual(batch_sizes, [2, 2, 2])
        from mirai.core.inference.diffusion_cache import AdaptivePredictionCache
        batch_sizes.clear()
        adaptive = AdaptivePredictionCache(threshold=10., stable_threshold=11., steps=5, max_reuse=3)
        run_native_denoise_loop(cfg_mode="batched", diffusion_cache=adaptive, **kwargs)
        self.assertEqual(batch_sizes, [2, 2])
        self.assertEqual(adaptive.snapshot()["reused"], 3)
        batch_sizes.clear()
        run_native_denoise_loop(cfg_mode="batched", cfg_schedule=policy, **kwargs)
        self.assertEqual(batch_sizes, [1, 2, 1, 2, 1])


if __name__ == "__main__":
    unittest.main()


def test_classic_cache_trajectories():
    from mirai.core.inference.diffusion_cache import MagCachePredictionCache, TeaCachePredictionCache

    def trace(cache, values):
        hits = []
        for i, v in enumerate(values):
            inputs = (torch.tensor([float(v)]),)
            result = cache.lookup(inputs)
            if result is None:
                cache.store(inputs, (torch.ones(2),))
                assert cache.accumulated == 0.
            else:
                hits.append(i)
                assert result[0].sum() == 2
                result[0].zero_()
        return hits

    tea = TeaCachePredictionCache(steps=6, max_reuse=3, threshold=.05, coefficients=(0., 0., 2., 0., .01))
    assert trace(tea, [100, 110, 121, 121, 121, 121]) == [1, 3, 4]
    report = tea.snapshot()
    assert abs(report["rescaled_drift_sum"] - .08) < 1e-6
    assert (report["hits"], report["misses"], report["accumulated_resets"], report["max_consecutive_skips"]) == (3, 3, 3, 2)
    mag = MagCachePredictionCache(steps=8, max_reuse=2, threshold=.125, retention_steps=2,
                                  mag_ratios=(1., .9375, 1.0625, 1., 1., 1., 1.))
    assert trace(mag, range(8)) == [2, 4, 5]
    assert mag.snapshot()["magnitude_error_sum"] == .125
    online = MagCachePredictionCache(steps=6, max_reuse=1, threshold=.1)
    assert trace(online, range(6)) == [2, 4]
    online.invalidate()
    assert online.snapshot()["max_consecutive_skips"] == 1


def test_cache_mode_schema():
    import pytest
    from mirai.core.inference.diffusion_cache import AdaptivePredictionCache, build_prediction_cache

    def config(mode, **kwargs):
        return TrainingConfig.from_dict({"inference": {"diffusion_cache_mode": mode,
            "diffusion_cache_threshold": .1, **kwargs}}).inference

    assert isinstance(build_prediction_cache(config("taylorseer", diffusion_cache_forecast_order=2), 5),
                      AdaptivePredictionCache)
    assert config("teacache", diffusion_cache_teacache_coefficients=[1, 0]).diffusion_cache_teacache_coefficients == (1., 0.)
    for mode, kwargs in [
        ("other", {}), ("teacache", {"diffusion_cache_teacache_coefficients": []}),
        ("teacache", {"diffusion_cache_teacache_coefficients": [float("nan")]}),
        ("teacache", {"diffusion_cache_linear_forecast": True}),
        ("magcache", {"diffusion_cache_magcache_ratios": [-1]}),
        ("magcache", {"diffusion_cache_retention_steps": True}),
        ("drift", {"diffusion_cache_threshold": 0.}),
    ]:
        with pytest.raises(ConfigError):
            config(mode, **kwargs)
    with pytest.raises(ValueError, match="ratio"):
        build_prediction_cache(config("magcache", diffusion_cache_magcache_ratios=[1]), 5)
