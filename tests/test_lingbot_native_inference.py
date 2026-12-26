"""Behavioral tests for LingBot-Video native inference hooks.

Covers the deliverable contract: embedding parity between the cache-encoding
training path and inference-time `encode_prompt` (bit-exact through the shared
code object), chunked-vs-whole VAE decode equivalence against the vendored
reference, latent geometry sourced from VAE compression ratios, fail-fast asset
remediation, and infer.py native-mode resolution.
"""

from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mirai.config.schema import ModelConfig, ModelParams
from mirai.core.models.providers import NativeCacheEncoderConfig

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None


def _model_config(path: str, *, vae_chunk_size: int = 16) -> ModelConfig:
    return ModelConfig(
        type="lingbot-video",
        path=path,
        dtype="fp32",
        params=ModelParams(
            variant="tiny-video",
            flow_shift=3.0,
            strict_native_assets=False,
            latent_channels=1,
            num_experts=4,
            experts_per_token=2,
            shared_experts=1,
            hidden_size=16,
            num_layers=1,
            attention_heads=2,
            patch_size=1,
            vae_chunk_size=vae_chunk_size,
        ),
    )


class DmdInferenceRecipeTests(unittest.TestCase):
    def _pipeline(self, *, variant: str, flow_shift: float = 3.0):
        from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline

        pipeline = object.__new__(LingBotVideoPipeline)
        pipeline.model_config = SimpleNamespace(
            params=SimpleNamespace(variant=variant, flow_shift=flow_shift)
        )
        return pipeline

    def test_dmd_checkpoint_accepts_only_released_recipe(self) -> None:
        pipeline = self._pipeline(variant="lingbot-video-moe-dmd-30b-a3b")
        pipeline.validate_inference_recipe(
            scheduler="dmd_student",
            steps=8,
            cfg_scale=1.0,
            task="text_to_video",
        )
        for override in (
            {"scheduler": "euler"},
            {"steps": 7},
            {"cfg_scale": 3.0},
            {"task": "video_to_video"},
        ):
            recipe = {
                "scheduler": "dmd_student",
                "steps": 8,
                "cfg_scale": 1.0,
                "task": "text_to_video",
                **override,
            }
            with self.subTest(override=override), self.assertRaisesRegex(
                ValueError, "dmd-8step"
            ):
                pipeline.validate_inference_recipe(**recipe)

    def test_base_checkpoint_keeps_configurable_recipe(self) -> None:
        pipeline = self._pipeline(variant="lingbot-video-moe-30b-a3b")
        pipeline.validate_inference_recipe(
            scheduler="euler", steps=40, cfg_scale=3.0, task="video_to_video"
        )
        with self.assertRaisesRegex(ValueError, "(?i)requires the.*dmd"):
            pipeline.validate_inference_recipe(
                scheduler="dmd_student",
                steps=8,
                cfg_scale=1.0,
                task="text_to_video",
            )


class Distilled4StepInferenceRecipeTests(unittest.TestCase):
    @staticmethod
    def _load_generate_module():
        import importlib.util

        repo_root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "lingbot_generate_distilled_test",
            repo_root / "inference" / "lingbot_video" / "generate.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_distilled_4step_profile_defaults_and_guards(self) -> None:
        generate = self._load_generate_module()
        args = generate.parse_args(
            [
                "--prompt",
                '{"scene":"test"}',
                "--adapter",
                "lightlingbot-v2.safetensors",
                "--inference-profile",
                "distilled-4step",
            ]
        )
        self.assertEqual(args.scheduler, "euler")
        self.assertEqual(args.steps, 4)
        self.assertEqual(args.cfg_scale, 1.0)
        self.assertEqual(generate.DISTILLED_4STEP_PROFILE.flow_shift, 3.0)
        self.assertEqual(args.adapter_rank, 128)
        self.assertEqual(args.adapter_alpha, 128.0)
        self.assertEqual(args.adapter_preset, "attn_shared_mlp")

        # Missing adapter fails closed.
        with self.assertRaises(SystemExit):
            generate.parse_args(
                ["--prompt", '{"scene":"test"}', "--inference-profile", "distilled-4step"]
            )

        # DMD scheduler is rejected under distilled-4step.
        with self.assertRaises(SystemExit):
            generate.parse_args(
                [
                    "--prompt",
                    '{"scene":"test"}',
                    "--adapter",
                    "lightlingbot-v2.safetensors",
                    "--inference-profile",
                    "distilled-4step",
                    "--scheduler",
                    "dmd_student",
                ]
            )

        # DMD checkpoint config is rejected under distilled-4step.
        with tempfile.TemporaryDirectory() as tmp:
            dmd_cfg = Path(tmp) / "dmd.toml"
            dmd_cfg.write_text(
                'preset = "lingbot_video_inference_bf16"\n'
                "[model]\n"
                'path = "./models/lingbot-video-moe-dmd-30b-a3b"\n'
                "[model.params]\n"
                'variant = "lingbot-video-moe-dmd-30b-a3b"\n'
                "flow_shift = 3.0\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit):
                generate.parse_args(
                    [
                        "--prompt",
                        '{"scene":"test"}',
                        "--adapter",
                        "lightlingbot-v2.safetensors",
                        "--inference-profile",
                        "distilled-4step",
                        "--config",
                        str(dmd_cfg),
                    ]
                )

    def test_public_distilled_4step_config_loads_and_matches_recipe(self) -> None:
        from mirai.config.loader import load_config

        repo_root = Path(__file__).resolve().parents[1]
        cfg_path = (
            repo_root
            / "configs"
            / "lingbot_video"
            / "inference_distilled_4step_nf4_32gb_96gb_ram.toml"
        )
        cfg = load_config(str(cfg_path))
        self.assertEqual(cfg.model.type, "lingbot-video")
        self.assertEqual(cfg.model.params.variant, "lingbot-video-moe-30b-a3b")
        self.assertEqual(float(cfg.model.params.flow_shift), 3.0)
        self.assertEqual(cfg.adapter.type, "lora")
        self.assertEqual(cfg.adapter.target_preset, "attn_shared_mlp")
        self.assertEqual(int(cfg.adapter.rank), 128)
        self.assertEqual(float(cfg.adapter.alpha), 128.0)

        generate = self._load_generate_module()
        args = generate.parse_args(
            [
                "--config",
                str(cfg_path),
                "--adapter",
                "lightlingbot-v2.safetensors",
                "--inference-profile",
                "distilled-4step",
                "--prompt",
                '{"scene":"test"}',
            ]
        )
        self.assertEqual((args.scheduler, args.steps, args.cfg_scale), ("euler", 4, 1.0))

    @unittest.skipIf(torch is None, "torch not installed")
    def test_distilled_4step_denoise_skips_uncond_and_negative_encoding(self) -> None:
        from mirai.core.models.base import BasePipeline
        from mirai.core.training.preview.preview import (
            pipeline_needs_uncond_context,
            run_native_denoise_loop,
        )
        from mirai.core.training.preview.preview_solvers import (
            PreviewSolverSpec,
            resolve_preview_solver,
        )

        class _StubLingBotPipeline(BasePipeline):
            def __init__(self) -> None:
                self.transformer = torch.nn.Linear(2, 2)
                self.encoded_prompts: list[str] = []
                self.forward_timesteps: list[float] = []
                self.forward_batch_sizes: list[int] = []
                self.flush_calls = 0

            def apply_noise(self, clean_latents, noise, timesteps):
                _ = clean_latents, timesteps
                return noise

            def compute_target(self, noise, clean_latents, timesteps):
                _ = clean_latents, timesteps
                return noise

            def predict_velocity(self, noisy_latents, timesteps, text_embeds):
                return self.forward(noisy_latents, timesteps, text_embeds)

            def get_training_model(self):
                return self.transformer

            def get_text_embedding_dim(self) -> int:
                return 4

            def load_model(self) -> None:
                pass

            def get_trainable_parameters(self):
                return []

            def state_dict(self):
                return {}

            def load_state_dict(self, state):
                _ = state

            def validate_config(self) -> None:
                pass

            def preview_latent_geometry(self, *, frame_count: int, height: int, width: int):
                _ = frame_count, height, width
                return (2, 1, 2, 2)

            def resolve_flow_shift_for_latent_shape(self, shape):
                _ = shape
                return 3.0

            def load_text_encoder(self, *, device: str) -> None:
                _ = device

            def offload_text_encoder(self) -> None:
                pass

            def encode_prompt(self, text: str, *, device: str):
                self.encoded_prompts.append(text)
                return torch.ones((1, 4), dtype=torch.float32, device=device)

            def flush_runtime_offloads(self) -> None:
                self.flush_calls += 1

            def forward(self, sample, timestep, text_embeds, **kwargs):
                _ = text_embeds, kwargs
                self.forward_batch_sizes.append(int(sample.shape[0]))
                self.forward_timesteps.append(float(timestep[0].item()))
                return torch.zeros_like(sample)

        class _OverrideSamplerPipeline(_StubLingBotPipeline):
            def sample_native_conditioned_media(self, **kwargs):
                _ = kwargs
                return None

        # BasePipeline.sample_native_conditioned_media is a no-op stub and must not force uncond.
        base_stub = _StubLingBotPipeline()
        self.assertFalse(
            pipeline_needs_uncond_context(
                base_stub, cfg_scale=1.0, rhymeflow_enabled=False, task="text_to_video"
            )
        )
        self.assertTrue(
            pipeline_needs_uncond_context(
                _OverrideSamplerPipeline(),
                cfg_scale=1.0,
                rhymeflow_enabled=False,
                task="text_to_video",
            )
        )

        # Real LingBotVideoPipeline also skips uncond encoding at CFG <= 1.0.
        from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline

        real_lingbot = LingBotVideoPipeline.__new__(LingBotVideoPipeline)
        self.assertFalse(
            pipeline_needs_uncond_context(
                real_lingbot, cfg_scale=1.0, rhymeflow_enabled=False, task="text_to_video"
            )
        )
        self.assertTrue(
            pipeline_needs_uncond_context(
                real_lingbot, cfg_scale=5.0, rhymeflow_enabled=False, task="text_to_video"
            )
        )

        # Failed forward flushes runtime offloads on exit.
        class _FailingStubPipeline(_StubLingBotPipeline):
            def forward(self, sample, timestep, text_embeds, **kwargs):
                _ = sample, timestep, text_embeds, kwargs
                raise RuntimeError("simulated forward error")

        failing = _FailingStubPipeline()
        with self.assertRaisesRegex(RuntimeError, "simulated forward error"):
            run_native_denoise_loop(
                pipeline=failing,
                prompt="test",
                negative_prompt="neg",
                cfg_scale=1.0,
                seed=1,
                step=0,
                denoise_steps=2,
                scheduler="euler",
                solver_name="euler",
                frame_count=17,
                height=480,
                width=832,
            )
        self.assertEqual(failing.flush_calls, 1)

        expected_solver = resolve_preview_solver(
            "euler",
            PreviewSolverSpec(
                num_inference_steps=4,
                flow_shift=3.0,
                device="cpu",
                num_train_timesteps=1000,
            ),
        )
        expected_timesteps = [float(t.item()) for t in expected_solver.timesteps]

        for cfg_mode in ("sequential", "batched"):
            with self.subTest(cfg_mode=cfg_mode):
                pipeline = _StubLingBotPipeline()
                latent, stats = run_native_denoise_loop(
                    pipeline=pipeline,
                    prompt="a red fox running through snow",
                    negative_prompt="blurry, low quality",
                    cfg_scale=1.0,
                    seed=7,
                    step=0,
                    denoise_steps=4,
                    scheduler="euler",
                    solver_name="euler",
                    cfg_mode=cfg_mode,
                    frame_count=17,
                    height=480,
                    width=832,
                )
                self.assertEqual(tuple(latent.shape), (2, 1, 2, 2))
                self.assertEqual(len(stats), 4)
                # Unguided CFG=1 skips negative-prompt encoding and runs exactly 4 cond passes.
                self.assertEqual(pipeline.encoded_prompts, ["a red fox running through snow"])
                self.assertEqual(pipeline.forward_batch_sizes, [1, 1, 1, 1])
                self.assertEqual(len(pipeline.forward_timesteps), 4)
                for actual, expected in zip(
                    pipeline.forward_timesteps, expected_timesteps, strict=True
                ):
                    self.assertAlmostEqual(actual, expected, places=5)

    def test_lingbot_refiner_residency_translates_split_block_to_per_tensor(self) -> None:
        from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline

        pipe = LingBotVideoPipeline.__new__(LingBotVideoPipeline)
        pipe._refiner_residency_request = None
        pipe.set_refiner_weight_residency_strategy(
            strategy="block_swap",
            blocks_to_swap=4,
            mode="async",
            offload_dir=None,
            block_swap_prefetch_depth=1,
            block_residency_priority="index",
            block_swap_transfer_strategy="split_block",
        )
        resolved = pipe.refiner_residency_request()
        self.assertIsNotNone(resolved)
        assert resolved is not None
        self.assertEqual(resolved.block_swap_transfer_strategy, "per_tensor")


# --- fake Qwen3-VL processor/encoder for deterministic parity testing --------
class _FakeBatch(dict):
    def to(self, *args, **kwargs):  # BatchEncoding-like: device move is a no-op
        return self


class _FakeProcessor:
    def __call__(self, text=None, images=None, videos=None, return_tensors=None, **kwargs):
        source = text[0] if isinstance(text, list) else text
        ids = [(ord(char) % 250) + 1 for char in source] or [1]
        input_ids = torch.tensor([ids], dtype=torch.long)
        return _FakeBatch(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))


class _FakeTextEncoder(torch.nn.Module if torch is not None else object):
    def __init__(self, vocab: int = 260, dim: int = 8) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, dim)
        self.proj = torch.nn.Linear(dim, dim)

    def forward(self, input_ids=None, attention_mask=None, output_hidden_states=False, **kwargs):
        hidden = self.proj(self.embed(input_ids))
        return SimpleNamespace(hidden_states=(hidden * 0.5, hidden), last_hidden_state=hidden)


def _build_fake_assets(**kwargs):
    # Fixed seed => two independent loads produce numerically identical weights,
    # emulating both paths loading the same on-disk checkpoint.
    torch.manual_seed(12345)
    return _FakeProcessor(), _FakeTextEncoder().eval()


def _tiny_vae():
    torch.manual_seed(7)
    from mirai.vendors.lingbot_video.autoencoder_kl_wan import AutoencoderKLWan

    vae = AutoencoderKLWan(
        base_dim=4,
        z_dim=4,
        dim_mult=[1, 2],
        num_res_blocks=1,
        temperal_downsample=[True],
        latents_mean=[0.1, -0.2, 0.3, -0.4],
        latents_std=[1.0, 1.1, 1.2, 1.3],
        in_channels=3,
        out_channels=3,
        scale_factor_temporal=4,
        scale_factor_spatial=2,
    )
    return vae.eval()


@unittest.skipIf(torch is None, "torch not installed")
class LingBotNativeEmbeddingParityTests(unittest.TestCase):
    def test_encode_prompt_matches_cache_path_bit_exact(self) -> None:
        from mirai.core.models.lingbot_video.cache import LingBotVideoNativeCacheEncoder
        from mirai.core.models.lingbot_video.inference import LingBotVideoNativeInference

        caption = "a red fox runs across a snowy field at dawn"
        with tempfile.TemporaryDirectory() as tmp, patch(
            "torch.cuda.is_available", return_value=False
        ), patch(
            "mirai.core.models.lingbot_video.text_encoder.load_qwen3vl_text_assets",
            side_effect=_build_fake_assets,
        ):
            cache_encoder = LingBotVideoNativeCacheEncoder(
                NativeCacheEncoderConfig(
                    enabled=True,
                    model_type="lingbot-video",
                    variant="tiny-video",
                    model_path=tmp,
                    dtype_name="fp32",
                    max_frames=9,
                )
            )
            embed_cache = cache_encoder.encode_text(caption)

            inference = LingBotVideoNativeInference(_model_config(tmp))
            embed_infer = inference.encode_prompt(caption, device="cpu")

        # Same shape/dtype/layout and bit-identical values: the inference path
        # produces exactly what the cached-latent training path stored.
        self.assertEqual(tuple(embed_cache.shape), tuple(embed_infer.shape))
        self.assertEqual(embed_cache.dtype, torch.float32)
        self.assertEqual(embed_infer.dtype, torch.float32)
        self.assertTrue(torch.equal(embed_cache, embed_infer))

    def test_both_paths_route_through_shared_embedding_code_object(self) -> None:
        from mirai.core.models.lingbot_video import text_encoder as te
        from mirai.core.models.lingbot_video.cache import LingBotVideoNativeCacheEncoder
        from mirai.core.models.lingbot_video.inference import LingBotVideoNativeInference

        # The single owner of the embedding math is encode_prompt_embedding, called
        # by LingBotVideoTextEncoder.encode, which both paths hold.
        self.assertIn(
            "encode_prompt_embedding",
            te.LingBotVideoTextEncoder.encode.__code__.co_names,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache_encoder = LingBotVideoNativeCacheEncoder(
                NativeCacheEncoderConfig(
                    enabled=True,
                    model_type="lingbot-video",
                    variant="tiny-video",
                    model_path=tmp,
                    dtype_name="fp32",
                    max_frames=9,
                )
            )
            inference = LingBotVideoNativeInference(_model_config(tmp))
        self.assertIsInstance(cache_encoder._text_backend, te.LingBotVideoTextEncoder)
        self.assertIsInstance(inference.text_backend, te.LingBotVideoTextEncoder)

    def test_multimodal_prompt_keeps_vision_tokens_in_the_embedding(self) -> None:
        from PIL import Image

        from mirai.core.models.lingbot_video.inference import LingBotVideoNativeInference

        with tempfile.TemporaryDirectory() as tmp, patch(
            "mirai.core.models.lingbot_video.text_encoder.load_qwen3vl_text_assets",
            side_effect=_build_fake_assets,
        ):
            inference = LingBotVideoNativeInference(_model_config(tmp))
            text_only = inference.encode_prompt("move forward", device="cpu")
            multimodal = inference.encode_prompt(
                "move forward",
                device="cpu",
                image=Image.new("RGB", (32, 24), "red"),
            )
        self.assertGreater(int(multimodal.shape[0]), int(text_only.shape[0]))


@unittest.skipIf(torch is None, "torch not installed")
class LingBotNativeVaeDecodeTests(unittest.TestCase):
    def _inference_with_vae(self, tmp: str, vae, *, vae_chunk_size: int):
        from mirai.core.models.lingbot_video.inference import LingBotVideoNativeInference

        inference = LingBotVideoNativeInference(_model_config(tmp, vae_chunk_size=vae_chunk_size))
        with patch(
            "mirai.core.models.lingbot_video.inference.load_lingbot_native_vae",
            return_value=vae,
        ):
            inference.load_vae(device="cpu")
        return inference

    def test_chunked_decode_matches_whole_and_vendored_reference(self) -> None:
        from mirai.core.models.lingbot_video.vae import dit_latent_to_vae_latent

        vae = _tiny_vae()
        torch.manual_seed(3)
        dit_latent = torch.randn(4, 3, 8, 8)  # [C, T_lat, H, W] in DiT space

        with tempfile.TemporaryDirectory() as tmp:
            whole = self._inference_with_vae(tmp, vae, vae_chunk_size=64)
            chunked = self._inference_with_vae(tmp, vae, vae_chunk_size=1)
            frames_whole = whole.decode_latents_native([dit_latent])
            frames_chunked = chunked.decode_latents_native([dit_latent])

        # chunk_size only bounds host-offload grouping, never the values.
        self.assertTrue(torch.equal(frames_whole, frames_chunked))

        # Reference oracle: vendored AutoencoderKLWan.decode on the same VAE latent.
        vae_latent = dit_latent_to_vae_latent(dit_latent.unsqueeze(0), vae.config)
        with torch.no_grad():
            reference = vae.decode(vae_latent).sample
        reference_frames = reference[0].permute(1, 0, 2, 3).add(1.0).mul(0.5).clamp(0.0, 1.0)
        self.assertTrue(torch.allclose(frames_whole, reference_frames, atol=1e-6, rtol=0.0))

    def test_tiled_decode_uses_the_configured_native_vae_path(self) -> None:
        vae = _tiny_vae()
        torch.manual_seed(13)
        dit_latent = torch.randn(4, 3, 8, 8)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            vae, "enable_tiling", wraps=vae.enable_tiling
        ) as enable_tiling, patch(
            "mirai.core.models.lingbot_video.inference.causal_chunked_decode",
            side_effect=AssertionError("tiled decode must not bypass VAE tiling"),
        ):
            inference = self._inference_with_vae(tmp, vae, vae_chunk_size=1)
            inference.configure_vae_tiling(
                enabled=True,
                tile_size=8,
                tile_stride=6,
            )
            frames = inference.decode_latents_native([dit_latent])

        enable_tiling.assert_called_once_with(
            tile_sample_min_height=8,
            tile_sample_min_width=8,
            tile_sample_stride_height=6,
            tile_sample_stride_width=6,
        )
        self.assertEqual(int(frames.shape[0]), 5)
        self.assertEqual(int(frames.shape[1]), 3)

    def test_decode_output_shape_and_range_contract(self) -> None:
        vae = _tiny_vae()
        torch.manual_seed(11)
        dit_latent = torch.randn(4, 3, 8, 8)
        with tempfile.TemporaryDirectory() as tmp:
            inference = self._inference_with_vae(tmp, vae, vae_chunk_size=2)
            frames = inference.decode_latents_native([dit_latent])
        # [T, 3, H*, W*] with pixels in [0, 1]; T_lat=3 -> 1 + 2*2 = 5 frames.
        self.assertEqual(frames.ndim, 4)
        self.assertEqual(int(frames.shape[1]), 3)
        self.assertEqual(int(frames.shape[0]), 5)
        self.assertGreaterEqual(float(frames.min()), 0.0)
        self.assertLessEqual(float(frames.max()), 1.0)

    def test_single_frame_image_decode(self) -> None:
        vae = _tiny_vae()
        torch.manual_seed(5)
        dit_latent = torch.randn(4, 1, 8, 8)  # single latent frame (image)
        with tempfile.TemporaryDirectory() as tmp:
            inference = self._inference_with_vae(tmp, vae, vae_chunk_size=16)
            frames = inference.decode_latents_native([dit_latent])
        self.assertEqual(int(frames.shape[0]), 1)
        self.assertEqual(int(frames.shape[1]), 3)

    def test_decode_before_load_vae_fails(self) -> None:
        from mirai.core.models.lingbot_video.inference import LingBotVideoNativeInference

        with tempfile.TemporaryDirectory() as tmp:
            inference = LingBotVideoNativeInference(_model_config(tmp))
            with self.assertRaisesRegex(RuntimeError, "VAE is not loaded"):
                inference.decode_latents_native([torch.randn(4, 1, 4, 4)])


@unittest.skipIf(torch is None, "torch not installed")
class LingBotConditioningTests(unittest.TestCase):
    def test_ti2v_prepares_first_frame_latent_and_prompt_image(self) -> None:
        from PIL import Image

        from mirai.core.inference.conditioning import (
            IMAGE_TO_VIDEO,
            InferenceConditioningRequest,
        )
        from mirai.core.models.lingbot_video.inference import LingBotVideoNativeInference

        vae = _tiny_vae()
        with tempfile.TemporaryDirectory() as tmp:
            inference = LingBotVideoNativeInference(_model_config(tmp))
            with patch(
                "mirai.core.models.lingbot_video.inference.load_lingbot_native_vae",
                return_value=vae,
            ):
                prepared = inference.prepare_conditioning(
                    InferenceConditioningRequest(
                        task=IMAGE_TO_VIDEO,
                        input_image=Image.new("RGB", (40, 20), "blue"),
                        frame_count=5,
                        height=16,
                        width=16,
                    ),
                    device="cpu",
                    generator=torch.Generator(device="cpu").manual_seed(9),
                )
        self.assertEqual(prepared.task, IMAGE_TO_VIDEO)
        self.assertEqual(prepared.prompt_media.size, (16, 16))
        self.assertEqual(tuple(prepared.condition_latent.shape[:3]), (1, 4, 1))

    def test_v2v_uses_deterministic_posterior_mode(self) -> None:
        from mirai.core.inference.conditioning import (
            VIDEO_TO_VIDEO,
            InferenceConditioningRequest,
        )
        from mirai.core.models.lingbot_video.inference import LingBotVideoNativeInference

        vae = _tiny_vae()
        video = torch.rand(3, 5, 16, 16)
        request = InferenceConditioningRequest(
            task=VIDEO_TO_VIDEO,
            input_video=video,
            denoising_strength=0.5,
            frame_count=5,
            height=16,
            width=16,
        )
        with tempfile.TemporaryDirectory() as tmp:
            inference = LingBotVideoNativeInference(_model_config(tmp))
            with patch(
                "mirai.core.models.lingbot_video.inference.load_lingbot_native_vae",
                return_value=vae,
            ):
                first = inference.prepare_conditioning(
                    request,
                    device="cpu",
                    generator=torch.Generator(device="cpu").manual_seed(1),
                )
                second = inference.prepare_conditioning(
                    request,
                    device="cpu",
                    generator=torch.Generator(device="cpu").manual_seed(2),
                )
        self.assertTrue(torch.equal(first.source_latent, second.source_latent))


@unittest.skipIf(torch is None, "torch not installed")
class LingBotPreviewGeometryTests(unittest.TestCase):
    def test_geometry_follows_vae_compression_ratios(self) -> None:
        from mirai.core.models.native_video import VideoLatentLayout
        from mirai.vendors.lingbot_video.autoencoder_kl_wan import AutoencoderKLWan

        vae = AutoencoderKLWan(
            z_dim=16,
            dim_mult=[1, 2, 4, 4],
            temperal_downsample=[False, True, True],
            latents_mean=[0.0] * 16,
            latents_std=[1.0] * 16,
            scale_factor_temporal=4,
            scale_factor_spatial=8,
        )
        cfg = vae.config
        # Source the ratios from config, not hardcoded literals in the assertion.
        temporal = int(cfg.scale_factor_temporal)
        spatial = int(cfg.scale_factor_spatial)
        channels = int(cfg.z_dim)
        layout = VideoLatentLayout(
            latent_channels=channels,
            temporal_downsample=temporal,
            spatial_downsample=spatial,
            frame_count_modulus=4,
            frame_count_remainder=1,
            request_spatial_multiple=16,
        )
        # 33 -> (33-1)/4+1 = 9 latent frames; 512/8 = 64 latent pixels.
        self.assertEqual(
            layout.preview_geometry(frame_count=33, height=512, width=512),
            (channels, 9, 64, 64),
        )
        # single image: 1 -> 1 latent frame.
        self.assertEqual(
            layout.preview_geometry(frame_count=1, height=512, width=512),
            (channels, 1, 64, 64),
        )

    def test_pipeline_layout_matches_vendored_vae_ratios(self) -> None:
        from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
        from mirai.vendors.lingbot_video.autoencoder_kl_wan import AutoencoderKLWan

        vae_defaults = AutoencoderKLWan(latents_mean=[0.0] * 16, latents_std=[1.0] * 16)
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = LingBotVideoPipeline(_model_config(tmp))
        layout = pipeline.get_video_latent_layout()
        # The pipeline's compression ratios are the vendored Wan VAE's declared
        # scale factors, not arbitrary constants.
        self.assertEqual(
            int(layout.temporal_downsample),
            int(vae_defaults.config.scale_factor_temporal),
        )
        self.assertEqual(
            int(layout.spatial_downsample),
            int(vae_defaults.config.scale_factor_spatial),
        )


@unittest.skipIf(torch is None, "torch not installed")
class LingBotNativeFailFastTests(unittest.TestCase):
    def test_missing_text_encoder_fails_with_hf_remediation(self) -> None:
        from mirai.core.models.lingbot_video.inference import LingBotVideoNativeInference

        with tempfile.TemporaryDirectory() as tmp:
            inference = LingBotVideoNativeInference(_model_config(tmp))
            with self.assertRaises(FileNotFoundError) as ctx:
                inference.load_text_encoder(device="cpu")
        message = str(ctx.exception)
        self.assertIn("text_encoder", message)
        self.assertIn("hf download", message)

    def test_missing_vae_fails_with_hf_remediation(self) -> None:
        from mirai.core.models.lingbot_video.inference import LingBotVideoNativeInference

        with tempfile.TemporaryDirectory() as tmp:
            inference = LingBotVideoNativeInference(_model_config(tmp))
            with self.assertRaises(FileNotFoundError) as ctx:
                inference.load_vae(device="cpu")
        message = str(ctx.exception)
        self.assertIn("vae", message.lower())
        self.assertIn("hf download", message)

    def test_missing_packed_state_names_export_script(self) -> None:
        from mirai.core.models.compressed_weights import read_compressed_weights_packed_state_manifest

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "transformer-compressed_weights.safetensors.index.json"
            with self.assertRaises(FileNotFoundError) as ctx:
                read_compressed_weights_packed_state_manifest(missing)
        self.assertIn("export_compressed_weights_packed_state.py", str(ctx.exception))


@unittest.skipIf(torch is None, "torch not installed")
class LingBotInferModeResolutionTests(unittest.TestCase):
    def test_resolve_inference_mode_native_for_pipeline_with_hooks(self) -> None:
        from mirai.core.inference.session import resolve_inference_mode

        class _StubNative:
            def has_native_inference(self) -> bool:
                return True

        class _StubUnsupported:
            def has_native_inference(self) -> bool:
                return False

            def supports_validation_inference(self) -> bool:
                return False

        self.assertEqual(resolve_inference_mode(_StubNative()), "native")
        with self.assertRaisesRegex(RuntimeError, "does not expose native inference"):
            resolve_inference_mode(_StubUnsupported())

    def test_real_lingbot_pipeline_resolves_native(self) -> None:
        from mirai.core.inference.session import resolve_inference_mode
        from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = LingBotVideoPipeline(_model_config(tmp))
        self.assertTrue(pipeline.has_native_inference())
        self.assertEqual(resolve_inference_mode(pipeline), "native")

    def test_lingbot_stream_disk_snapshot_preserves_offload_dir_and_planner_fields(self) -> None:
        from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
        from mirai.core.training.preview.preview_runtime import (
            begin_preview_runtime,
            restore_preview_runtime,
        )

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = LingBotVideoPipeline(_model_config(tmp))
            pipeline.transformer = torch.nn.Module()
            pipeline.transformer.blocks = torch.nn.ModuleList(
                [torch.nn.Linear(4, 4, bias=False) for _ in range(3)]
            )
            # stream_disk must reject missing or blank offload_dir instead of
            # silently falling back to RAM backing.
            for invalid_dir in (None, "", "   "):
                with self.assertRaisesRegex(ValueError, "non-empty offload_dir"):
                    pipeline.set_weight_residency_strategy(
                        strategy="stream_disk",
                        blocks_to_swap=2,
                        mode="sync",
                        block_swap_backward=True,
                        offload_dir=invalid_dir,
                        block_residency_planner="phase_aware",
                        block_swap_prefetch_depth=2,
                        block_residency_priority="routing_hot",
                        execution_mode="inference",
                    )

            # Explicit offload_dir survives preview override and restoration.
            disk_dir = str(Path(tmp) / "lingbot_disk")
            pipeline.set_weight_residency_strategy(
                strategy="stream_disk",
                blocks_to_swap=2,
                mode="sync",
                block_swap_backward=True,
                offload_dir=disk_dir,
                block_residency_planner="phase_aware",
                block_swap_prefetch_depth=2,
                block_residency_priority="routing_hot",
                execution_mode="inference",
            )
            ctx = begin_preview_runtime(
                pipeline=pipeline,
                sample_blocks_to_swap=1,
                training_blocks_to_swap=2,
                block_swap_mode="sync",
                block_swap_backward=True,
            )
            self.assertTrue(ctx.block_swap_overridden)
            preview_snap = pipeline.get_block_swap_state()
            self.assertEqual(preview_snap["blocks_to_swap"], 1)
            self.assertEqual(preview_snap["disk_offload_dir"], disk_dir)
            self.assertEqual(preview_snap["block_residency_planner"], "phase_aware")
            self.assertEqual(preview_snap["block_swap_prefetch_depth"], 2)
            self.assertEqual(preview_snap["block_residency_priority"], "routing_hot")

            restore_preview_runtime(ctx)
            restored_snap = pipeline.get_block_swap_state()
            self.assertEqual(restored_snap["blocks_to_swap"], 2)
            self.assertEqual(restored_snap["disk_offload_dir"], disk_dir)
            self.assertEqual(restored_snap["block_residency_planner"], "phase_aware")
            self.assertEqual(restored_snap["block_swap_prefetch_depth"], 2)
            self.assertEqual(restored_snap["block_residency_priority"], "routing_hot")


class LingBotCaptionContractTests(unittest.TestCase):
    """The caption text handed to the encoder must match the reference token
    stream: no runner-only keys, no envelope, and a vendored unconditional that
    is byte-exact."""

    @staticmethod
    def _schema_valid_caption() -> dict:
        """A caption carrying every block the release schema declares.

        Shaped after ``rewriter/system_prompts.py`` (``VIDEO_STEP2_MAP``) and
        the shipped ``assets/cases/`` examples: human-only descriptors stay
        present and blank for a non-human element.
        """
        return {
            "comprehensive_description": {
                "scene_content_description": "a wooden boat drifts across a harbour at dawn",
                "camera_movement_description": "slow dolly in",
            },
            "prominent_elements": [
                {
                    "name": "wooden boat",
                    "description": "a small weathered fishing boat",
                    "actions": [{"timestamp": "0-2s", "action": "drifts to the left"}],
                    "location": "left third of the frame",
                    "relative_size": "medium",
                    "shape_and_color": "brown hull with a white stripe",
                    "texture": "weathered painted wood",
                    "pose": "",
                    "expression": "",
                    "clothing": "",
                    "is_cluster": False,
                    "number_of_objects": 1,
                }
            ],
            "camera_info": {
                "color": "natural color",
                "frame_size": "wide shot",
                "shot_type_angle": "eye level",
                "lens_size": "35mm",
                "composition": "centered",
                "lighting": "soft",
                "lighting_type": "natural light",
            },
        }

    def test_schema_valid_caption_passes_and_is_emitted_byte_exact(self) -> None:
        from mirai.core.models.lingbot_video.prompting import (
            LingBotCaptionWarning,
            resolve_lingbot_prompt,
            validate_lingbot_caption,
        )

        body = self._schema_valid_caption()
        verdict = validate_lingbot_caption(body)
        self.assertEqual(verdict.defects, ())
        self.assertEqual(verdict.missing, ())
        self.assertFalse(verdict.is_malformed)
        self.assertFalse(verdict.is_underspecified)

        expected = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved = resolve_lingbot_prompt({"caption": body, "duration": 3})
        # A complete caption is conditioning the model was trained on: it is
        # emitted unchanged and says nothing on the way through.
        self.assertEqual(resolved, expected)
        self.assertEqual(
            [w for w in caught if issubclass(w.category, LingBotCaptionWarning)], []
        )
        # The envelope contract still holds for a full caption.
        self.assertNotIn('"caption"', resolved)
        self.assertNotIn("duration", resolved)

    def test_wrong_field_types_are_rejected_naming_the_field(self) -> None:
        from mirai.core.models.lingbot_video.prompting import (
            LingBotCaptionError,
            resolve_lingbot_prompt,
        )

        # Right field names, wrong types -- the failure mode that renders
        # posterized video. Each case must be rejected before a model is built,
        # and must name the field that is wrong.
        cases = {
            "comprehensive_description": "a wooden boat drifts across a harbour",
            "prominent_elements": ["a wooden boat", "a gull"],
            "camera_info": "wide shot, natural light, 35mm",
        }
        for field, wrong_value in cases.items():
            body = self._schema_valid_caption()
            body[field] = wrong_value
            for prompt in (body, json.dumps({"caption": body, "duration": 3})):
                with self.subTest(field=field, form=type(prompt).__name__):
                    with self.assertRaises(LingBotCaptionError) as ctx:
                        resolve_lingbot_prompt(prompt)
                    message = str(ctx.exception)
                    self.assertIn(field, message)
                    # The message states the schema type and the type found,
                    # and points at the only supported caption producer.
                    self.assertIn("expected", message)
                    self.assertIn("found", message)
                    self.assertIn("rewriter", message)
        # A nested wrong type is caught with its full path, not just the block.
        body = self._schema_valid_caption()
        body["prominent_elements"][0]["actions"] = "drifts to the left"
        with self.assertRaises(LingBotCaptionError) as ctx:
            resolve_lingbot_prompt(body)
        self.assertIn("prominent_elements[0].actions", str(ctx.exception))

    def test_bare_sentence_warns_and_still_produces_the_minimal_body(self) -> None:
        from mirai.core.models.lingbot_video.prompting import (
            LingBotCaptionWarning,
            resolve_lingbot_prompt,
        )

        sentence = "a red cube spinning on a table"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved = resolve_lingbot_prompt(sentence)
        messages = [
            str(w.message)
            for w in caught
            if issubclass(w.category, LingBotCaptionWarning)
        ]
        # A sentence is an underspecified caption, not a malformed one: the
        # caller may want it, so the run proceeds and is told what is absent.
        self.assertEqual(len(messages), 1)
        self.assertIn("prominent_elements", messages[0])
        self.assertIn("camera_info", messages[0])
        self.assertIn("rewriter", messages[0])
        # ... and the emitted body is exactly what it was before the check.
        self.assertEqual(
            json.loads(resolved),
            {
                "comprehensive_description": {
                    "scene_content_description": sentence,
                    "camera_movement_description": "",
                }
            },
        )

    def test_plain_text_emits_no_envelope_or_runtime_keys(self) -> None:
        from mirai.core.models.lingbot_video.prompting import resolve_lingbot_prompt

        resolved = resolve_lingbot_prompt("a red cube spinning on a table")
        self.assertNotIn('"caption"', resolved)
        self.assertNotIn("duration", resolved)
        body = json.loads(resolved)
        # Exactly the block the schema defines for a sentence; nothing about
        # prominent elements or camera info is synthesized from one.
        self.assertEqual(list(body), ["comprehensive_description"])
        self.assertEqual(
            body["comprehensive_description"],
            {
                "scene_content_description": "a red cube spinning on a table",
                "camera_movement_description": "",
            },
        )

    def test_structured_prompt_is_normalized_not_rewrapped(self) -> None:
        from mirai.core.models.lingbot_video.prompting import resolve_lingbot_prompt

        caption_body = {
            "comprehensive_description": {
                "scene_content_description": "a harbour at dawn",
                "camera_movement_description": "slow dolly in",
            },
            "prominent_elements": [],
        }
        prompt_file = {"caption": caption_body, "duration": 3}
        expected = json.dumps(
            caption_body, ensure_ascii=False, separators=(",", ":")
        )

        # A mapping, and the same object supplied as a JSON string, resolve
        # identically -- the envelope and the runtime key are gone in both.
        self.assertEqual(resolve_lingbot_prompt(prompt_file), expected)
        self.assertEqual(resolve_lingbot_prompt(json.dumps(prompt_file)), expected)
        # A body given without the envelope keeps its content and loses only
        # the runtime keys.
        bare = dict(caption_body, fps=24, height=480, width=832)
        self.assertEqual(resolve_lingbot_prompt(bare), expected)
        # Not double-wrapped: the result is not a caption of a caption.
        self.assertNotIn('"caption"', resolve_lingbot_prompt(prompt_file))

    def test_vendored_negative_prompt_is_byte_exact_and_passes_through(self) -> None:
        from mirai.core.inference.prompt_rewriter import PromptRewriteRequest
        from mirai.core.models.lingbot_video.prompting import (
            rewrite_lingbot_inference_prompts,
        )
        from mirai.core.models.providers import resolve_family_generation_defaults

        negative = resolve_family_generation_defaults("lingbot-video").negative_prompt
        assert negative is not None
        # The released unconditional is the spaced serialization, not a
        # re-compacted one: whitespace changes its tokenization.
        self.assertEqual(len(negative), 896)
        self.assertEqual(
            negative,
            json.dumps(json.loads(negative), ensure_ascii=False),
        )
        # The rewriter treats it as conditioning, not as a caption to
        # normalize, so it reaches the encoder unchanged.
        result = rewrite_lingbot_inference_prompts(
            PromptRewriteRequest(prompt="a cat", negative_prompt=negative)
        )
        self.assertEqual(result.negative_prompt, negative)

    def test_training_and_inference_paths_resolve_identically(self) -> None:
        from mirai.core.models.lingbot_video.prompting import (
            resolve_lingbot_prompt,
            resolve_training_caption,
        )

        for caption in (
            "a red cube spinning",
            '{"caption":{"comprehensive_description":{"scene_content_description":"x"}},"duration":2}',
        ):
            self.assertEqual(
                resolve_training_caption(caption, caption_format="lingbot_json"),
                resolve_lingbot_prompt(caption),
            )
            # raw is still a byte-identical passthrough.
            self.assertEqual(
                resolve_training_caption(caption, caption_format="raw"), caption
            )
        # An empty caption acquires no fabricated structure.
        self.assertEqual(
            resolve_training_caption("", caption_format="lingbot_json"), ""
        )

    def test_training_and_inference_apply_the_same_caption_contract(self) -> None:
        from mirai.core.models.lingbot_video.prompting import (
            LingBotCaptionError,
            resolve_lingbot_prompt,
            resolve_training_caption,
        )

        body = self._schema_valid_caption()
        body["camera_info"] = "wide shot, natural light"
        malformed = json.dumps(body, ensure_ascii=False)

        # A caption that is off-distribution for inference is off-distribution
        # for the cache too: one owner, so neither path can accept what the
        # other rejects.
        with self.assertRaises(LingBotCaptionError):
            resolve_lingbot_prompt(malformed)
        with self.assertRaises(LingBotCaptionError):
            resolve_training_caption(malformed, caption_format="lingbot_json")
        # ``raw`` is an explicit byte-for-byte passthrough and stays outside
        # the caption contract.
        self.assertEqual(
            resolve_training_caption(malformed, caption_format="raw"), malformed
        )


if __name__ == "__main__":
    unittest.main()


def test_routed_projection_empty_probe(monkeypatch):
    from mirai.core.models.lingbot_video import routed_moe as routed

    tokens = torch.ones(3, 4, dtype=torch.bfloat16)
    experts = SimpleNamespace(w1=torch.ones(2, 8, 4), w3=torch.ones(2, 8, 4), w2=torch.ones(2, 4, 8))
    probes = []

    def verdict(mode, rows, *args, **kwargs):
        probes.append(rows)
        return SimpleNamespace(selected="fallback", supported=False)

    monkeypatch.setattr(routed, "routed_gemm_verdict", verdict)

    def forbid(*args, **kwargs):
        raise AssertionError("unexpected bincount call")

    monkeypatch.setattr(torch, "bincount", forbid)
    routed.LingBotRoutedTritonBackend("auto").execute_direct(
        experts, tokens, torch.ones(3, 1), torch.tensor([[0], [1], [1]]))
    assert probes[-1].shape == (0, 8) and probes[-1].untyped_storage().nbytes() == 0
    assert probes[-1].device == tokens.device and probes[-1].dtype == tokens.dtype


def test_routing_bucket_host_transfers(monkeypatch):
    from mirai.core.moe.monitoring.summary import summarize_routing_by_diffusion_timestep

    times = torch.tensor([0.1, 0.6])
    layers = [(torch.tensor([[0], [1]]), 2, 1, size) for size in (2, 3) * 4]
    expected = summarize_routing_by_diffusion_timestep(
        [(ids, b, t, 3) for ids, b, t, _ in layers], times)
    calls = []
    original = torch.Tensor.cpu

    def track(value, *args, **kwargs):
        calls.append(value.shape)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", track)
    assert summarize_routing_by_diffusion_timestep(layers, times) == expected
    assert len(calls) <= 2


def test_lingbot_training_diagnostics_host_calls(monkeypatch):
    from mirai.config.schema import TrainingConfig
    from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline

    torch.manual_seed(7)
    inputs = (torch.randn(1, 1, 2, 2, 2), torch.tensor([0.4]), {"t5": torch.randn(1, 1, 12)})
    transfers = []
    for depth in (1, 8):
        cfg = TrainingConfig.from_dict({"model": {"params": {
            "variant": "tiny-video", "hidden_size": 12, "attention_heads": 2, "num_layers": depth,
            "num_experts": 2, "experts_per_token": 2, "shared_experts": 0,
            "latent_channels": 1, "patch_size": 1,
        }}})
        model = LingBotVideoPipeline.from_training_config(cfg)
        model.set_adapter_config(cfg.adapter)
        model(*inputs)
        expected = model._last_diagnostics
        model._routing_step0_snapshot = None
        calls = []
        with monkeypatch.context() as spy:
            for name in ("cpu", "item"):
                original = getattr(torch.Tensor, name)

                def track(value, *args, fn=original, op=name, log=calls, **kwargs):
                    log.append(op)
                    return fn(value, *args, **kwargs)

                spy.setattr(torch.Tensor, name, track)
            model(*inputs)
        assert model._last_diagnostics == expected
        assert expected["moe_routing"]["diffusion_timestep_buckets"]
        transfers.append((calls.count("cpu"), calls.count("item")))
    assert transfers[1] == transfers[0]
