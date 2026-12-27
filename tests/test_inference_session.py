"""Behavioral invariants of the load-once InferenceSession.

The session must be a pure amortization of ``scripts/infer.py``: building the
model once and calling ``generate()`` many times changes *when* the fixed build
cost is paid, never the numerics. These tests pin that equivalence on the tiny
``sparse_moe_test`` validation fixture (CPU, no real assets):

- session.generate() x2 (same seed) == two independent scripts/infer.py
  runs: byte-identical latents (.pt) and payloads (modulo output paths);
- --batch-prompts builds the model ONCE and emits N outputs;
- the resident-weight flags default OFF match the standard path byte-for-byte,
  and switching them ON does not change numerics (only offload timing).
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relpath)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_config(path: Path) -> None:
    path.write_text(
        'preset = "sparse_moe_test"\n\n[model]\ntype = "sparse_moe_test"\n',
        encoding="utf-8",
    )


def _write_checkpoint(path: Path, cfg_path: Path) -> None:
    from mirai.config.loader import load_config
    from mirai.core.builtins import register_builtin_components
    from mirai.core.persistence.checkpoints import save_checkpoint
    from mirai.core.training.trainer import Trainer

    register_builtin_components()
    trainer = Trainer(load_config(cfg_path))
    save_checkpoint(path, {"global_step": 0, "trainer_state": trainer.state_dict()})


_RUN_KW = dict(seed=7, frames=5, height=64, width=64, steps=2, cfg_scale=1.0)


@unittest.skipIf(torch is None, "torch not installed")
class InferenceSessionEquivalenceTests(unittest.TestCase):
    @staticmethod
    def _refiner_failure_pipeline(*, fail_prompt: bool = False):
        class _Pipeline:
            text_offloaded = False

            @staticmethod
            def release_base_transformer():
                return None

            @staticmethod
            def load_vae(*, device):
                _ = device

            @staticmethod
            def decode_latents_native(_latents):
                return torch.zeros(1, 3, 2, 2)

            @staticmethod
            def encode_video_native(_video, *, generator):
                _ = generator
                return torch.zeros(1, 2, 1, 4, 4)

            @staticmethod
            def offload_vae():
                return None

            @staticmethod
            def load_text_encoder(*, device):
                _ = device

            def encode_prompt(self, prompt, *, device):
                _ = (prompt, device)
                if fail_prompt:
                    raise RuntimeError("prompt failed")
                return torch.zeros(1, 1, 4)

            def offload_text_encoder(self):
                self.text_offloaded = True

            @staticmethod
            def refiner_residency_request():
                return None

            @staticmethod
            def load_refiner_transformer(config, *, subfolder, dtype=None):
                _ = config, subfolder, dtype
                raise AssertionError("failure tests use their supplied refiner")

        return _Pipeline()

    def test_feature_cache_lifetime(self):
        import gc
        import weakref
        from mirai.core.inference import session as runtime
        from mirai.core.moe.runtime.expert_feature_cache import ExpertFeatureCache, ExpertFeatureCachePolicy
        from mirai.core.training.preview import preview

        cache = ExpertFeatureCache(ExpertFeatureCachePolicy(mode="branch"))
        refs, stages = [], []

        def populate():
            pool = cache._entries.setdefault(1, [])
            cache._store(pool, (), torch.ones(3), torch.arange(3), torch.ones(2), reuse_run=0)
            entry = pool[0]
            refs.extend(weakref.ref(t) for t in (entry.features, entry.expert_ids, entry.anchor))
            cache.telemetry.layer("layer").visits += 1
            self.assertEqual(cache.resident_entries, 1)

        def denoise(**kwargs):
            populate()
            if kwargs["prompt"] == "fail":
                raise RuntimeError("denoise interrupted")
            return torch.ones(1, 2, 1, 2, 2), {}

        def check(stage, result):
            gc.collect()
            self.assertEqual(cache.resident_entries, 0)
            self.assertTrue(refs and all(ref() is None for ref in refs))
            stages.append(stage)
            return result

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            _write_config(path)
            session = runtime.InferenceSession.from_config(str(path), place_on_device=False)
            session.use_native = True
            session._expert_feature_cache = cache
            output = path.with_suffix(".mp4")
            with (
                mock.patch.object(session, "_ensure_base_placement"),
                mock.patch.object(session, "_validate_refine_request", return_value={"steps": 1}),
                mock.patch.object(preview, "run_native_denoise_loop", side_effect=denoise),
                mock.patch.object(session.pipeline, "refine_inference_latent", create=True,
                                  side_effect=lambda **kw: check("refine", kw["base_latent"])),
                mock.patch.object(runtime, "decode_pipeline_media", side_effect=lambda **kw: check("vae", output)),
            ):
                with self.subTest("exception"):
                    with self.assertRaisesRegex(RuntimeError, "denoise interrupted"):
                        session.generate(prompt="fail", out_path=output, **_RUN_KW)
                    check("exception", None)
                for _ in range(2):
                    payload = session.generate(prompt="ok", out_path=output, refine={"steps": 1}, **_RUN_KW)
                    snapshot = payload["expert_feature_cache"]
                    self.assertEqual(snapshot["visits"], 1)
                    self.assertEqual(snapshot["layers"]["layer"]["visits"], 1)
                    self.assertEqual(snapshot["mode"], "branch")
            self.assertEqual(stages, ["exception", "refine", "vae", "refine", "vae"])

    def test_refiner_partial_load_is_released(self) -> None:
        from mirai.core.models.lingbot_video.refiner import run_refine

        class _Refiner:
            released = False

            @staticmethod
            def has_weights():
                return True

            @staticmethod
            def load(
                *, device, dtype, residency=None, transformer_loader=None
            ):
                _ = (device, dtype, residency, transformer_loader)
                raise RuntimeError("load failed")

            def release(self):
                self.released = True

        refiner = _Refiner()
        with self.assertRaisesRegex(RuntimeError, "load failed"):
            run_refine(
                pipeline=self._refiner_failure_pipeline(),
                refiner=refiner,
                base_latent=torch.zeros(2, 1, 2, 2),
                prompt="prompt", negative_prompt="", seed=7,
                height=4, width=4, steps=2, cfg_scale=1.0,
                shift=3.0, t_thresh=0.5, sigma_tail_steps=1,
                scheduler="flow_match_euler", device="cpu",
            )
        self.assertTrue(refiner.released)

    def test_inference_moe_token_chunking_is_default_off_and_typed_when_on(self) -> None:
        from mirai.core.inference.session import InferenceSession
        from mirai.core.moe.runtime.token_chunking import MoETokenChunkPolicy

        class _Pipeline:
            policy = None

            def configure_moe_token_chunking(self, policy):
                self.policy = policy

        session = object.__new__(InferenceSession)
        session.pipeline = _Pipeline()
        session.cfg = SimpleNamespace(
            inference=SimpleNamespace(moe_token_chunk_size=0)
        )
        session._arm_moe_token_chunking()
        self.assertIsNone(session.pipeline.policy)

        session.cfg.inference.moe_token_chunk_size = 4096
        session._arm_moe_token_chunking()
        self.assertIsInstance(session.pipeline.policy, MoETokenChunkPolicy)
        self.assertEqual(session.pipeline.policy.token_chunk_size, 4096)

    def test_saved_preview_latent_can_enter_refiner_without_base_denoise(self) -> None:
        import mirai.core.inference.session as session_module
        from mirai.core.inference.session import InferenceSession
        from mirai.core.models.providers import FamilyGenerationDefaults

        source = torch.randn(2, 3, 4)

        class _Provider:
            model_type = "resume_test"
            inference_tasks = ("text_to_video",)

            @staticmethod
            def generation_defaults():
                return FamilyGenerationDefaults()

            @staticmethod
            def validate_inference_prompt_rewriter(_name):
                return None

            @staticmethod
            def supports_inference_task(task):
                return task == "text_to_video"

            @staticmethod
            def supports_batched_cfg_inference():
                return False

        class _Pipeline:
            def __init__(self) -> None:
                self.refine_inputs = []
                self.discarded = 0

            def discard_refiner_context(self) -> None:
                self.discarded += 1

            @staticmethod
            def validate_refinement_request(request, *, frames, height, width):
                _ = (frames, height, width)
                return {**request, "resolved": True}

            def refine_inference_latent(self, *, base_latent, **kwargs):
                self.refine_inputs.append((base_latent.detach().clone(), kwargs))
                return base_latent + 1

        pipeline = _Pipeline()
        session = object.__new__(InferenceSession)
        session.pipeline = pipeline
        session.cfg = SimpleNamespace(
            model=SimpleNamespace(type="resume_test"),
            inference=SimpleNamespace(
                task="text_to_video",
                denoising_strength=1.0,
                prompt_rewriter="none",
                cfg_mode="sequential",
            ),
        )
        session.use_native = True
        session._expert_feature_cache = None
        session._compute_device = torch.device("cpu")
        session._compute_dtype = torch.float32
        session._base_placement_dirty = False
        session._residency_strategy = ""
        session.checkpoint = ""
        session.adapter = ""
        session.lora_scale = 1.0
        session.effective_scale = 1.0
        session.lora_format = ""
        session.merge = False
        session.inference_mode = "native"
        session.runtime_policy_notes = []

        with tempfile.TemporaryDirectory() as tmp:
            latent_path = Path(tmp) / "preview.pt"
            output_path = Path(tmp) / "refined.mp4"
            torch.save(source, latent_path)
            with (
                mock.patch.object(
                    session_module, "get_model_family_provider", return_value=_Provider()
                ),
                mock.patch.object(session_module, "runtime_policy_summary", return_value={}),
                mock.patch.object(
                    session_module,
                    "decode_pipeline_media",
                    return_value=output_path,
                ),
            ):
                payload = session.generate(
                    prompt="warm room",
                    negative_prompt="negative",
                    out_path=output_path,
                    decode_latent=str(latent_path),
                    refine={"steps": 1},
                    frames=9,
                    height=64,
                    width=64,
                )

            restored = torch.load(
                output_path.with_suffix(".pt"), map_location="cpu", weights_only=True
            )

        self.assertEqual(pipeline.discarded, 1)
        self.assertEqual(len(pipeline.refine_inputs), 1)
        torch.testing.assert_close(pipeline.refine_inputs[0][0], source)
        torch.testing.assert_close(restored, source + 1)
        self.assertTrue(payload["refined"])
        self.assertEqual(payload["decode_latent"], str(latent_path))
        self.assertTrue(payload["refiner"]["resolved"])

    def test_refiner_prompt_failure_offloads_text_encoder(self) -> None:
        from mirai.core.models.lingbot_video.refiner import run_refine

        class _Refiner:
            released = False

            @staticmethod
            def has_weights():
                return True

            @staticmethod
            def load(
                *, device, dtype, residency=None, transformer_loader=None
            ):
                _ = (device, dtype, residency, transformer_loader)

            def release(self):
                self.released = True

        pipeline = self._refiner_failure_pipeline(fail_prompt=True)
        refiner = _Refiner()
        with self.assertRaisesRegex(RuntimeError, "prompt failed"):
            run_refine(
                pipeline=pipeline, refiner=refiner,
                base_latent=torch.zeros(2, 1, 2, 2),
                prompt="prompt", negative_prompt="", seed=7,
                height=4, width=4, steps=2, cfg_scale=1.0,
                shift=3.0, t_thresh=0.5, sigma_tail_steps=1,
                scheduler="flow_match_euler", device="cpu",
            )
        self.assertTrue(pipeline.text_offloaded)
        self.assertTrue(refiner.released)

    def test_refiner_offloads_vae_when_reencoding_fails(self) -> None:
        from mirai.core.models.lingbot_video.refiner import run_refine

        class _Pipeline:
            def __init__(self) -> None:
                self.base_released = False
                self.vae_loaded = False
                self.vae_offloaded = False

            def release_base_transformer(self):
                self.base_released = True

            def load_vae(self, *, device):
                self.vae_loaded = device == "cpu"

            def decode_latents_native(self, _latents):
                return torch.zeros(1, 3, 2, 2)

            def encode_video_native(self, _video, *, generator):
                _ = generator
                raise RuntimeError("encode failed")

            def offload_vae(self):
                self.vae_offloaded = True

        class _Refiner:
            @staticmethod
            def has_weights():
                return True

        pipeline = _Pipeline()
        with self.assertRaisesRegex(RuntimeError, "encode failed"):
            run_refine(
                pipeline=pipeline,
                refiner=_Refiner(),
                base_latent=torch.zeros(2, 1, 2, 2),
                prompt="prompt",
                negative_prompt="",
                seed=7,
                height=4,
                width=4,
                steps=2,
                cfg_scale=1.0,
                shift=3.0,
                t_thresh=0.5,
                sigma_tail_steps=1,
                scheduler="flow_match_euler",
                device="cpu",
            )
        self.assertTrue(pipeline.base_released)
        self.assertTrue(pipeline.vae_loaded)
        self.assertTrue(pipeline.vae_offloaded)

    def _infer_cli(self, *, cfg_path, checkpoint, out_path) -> dict:
        result = subprocess.run(
            [
                sys.executable, "scripts/infer.py",
                "--config", str(cfg_path),
                "--checkpoint", str(checkpoint),
                "--prompt", "a red cube spinning",
                "--seed", str(_RUN_KW["seed"]),
                "--frames", str(_RUN_KW["frames"]),
                "--height", str(_RUN_KW["height"]),
                "--width", str(_RUN_KW["width"]),
                "--steps", str(_RUN_KW["steps"]),
                "--cfg-scale", str(_RUN_KW["cfg_scale"]),
                "--out", str(out_path),
            ],
            cwd=REPO_ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        return json.loads(result.stdout)

    def test_session_generate_twice_matches_two_infer_runs(self) -> None:
        """(a) Two generate() calls (same seed) on one session are byte-identical
        to each other and to two independent scripts/infer.py subprocess runs."""
        from mirai.core.inference.session import InferenceSession

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cfg_path = tmpdir / "config.toml"
            _write_config(cfg_path)
            checkpoint = tmpdir / "ckpt.pt"
            _write_checkpoint(checkpoint, cfg_path)

            # Two independent CLI runs (fresh process each).
            cli_a = self._infer_cli(
                cfg_path=cfg_path, checkpoint=checkpoint, out_path=tmpdir / "cli_a.mp4"
            )
            cli_b = self._infer_cli(
                cfg_path=cfg_path, checkpoint=checkpoint, out_path=tmpdir / "cli_b.mp4"
            )

            # One session, two generate() calls.
            session = InferenceSession.from_config(
                str(cfg_path), checkpoint=str(checkpoint)
            )
            sess_a = session.generate(
                prompt="a red cube spinning", out_path=tmpdir / "sess_a.mp4", **_RUN_KW
            )
            sess_b = session.generate(
                prompt="a red cube spinning", out_path=tmpdir / "sess_b.mp4", **_RUN_KW
            )

            def _latent(stem: str):
                return torch.load(
                    tmpdir / f"{stem}.pt", map_location="cpu", weights_only=True
                )

            lat_cli_a = _latent("cli_a")
            lat_cli_b = _latent("cli_b")
            lat_sess_a = _latent("sess_a")
            lat_sess_b = _latent("sess_b")

            # Byte-identical latents across all four runs.
            self.assertTrue(torch.equal(lat_cli_a, lat_cli_b))
            self.assertTrue(torch.equal(lat_sess_a, lat_sess_b))
            self.assertTrue(torch.equal(lat_cli_a, lat_sess_a))

            # Payloads identical modulo the run-specific output path.
            def _strip(p: dict) -> dict:
                q = dict(p)
                q.pop("output_path")
                return q

            self.assertEqual(_strip(cli_a), _strip(sess_a))
            self.assertEqual(_strip(cli_a), _strip(cli_b))
            self.assertEqual(_strip(sess_a), _strip(sess_b))

    def test_resident_flags_default_off_are_byte_identical(self) -> None:
        """The resident flags default OFF leave the pipeline offload hooks
        untouched and produce the same latent; turning them ON keeps the latent
        byte-identical (amortization must not change numerics)."""
        from mirai.core.inference.session import InferenceSession

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cfg_path = tmpdir / "config.toml"
            _write_config(cfg_path)
            checkpoint = tmpdir / "ckpt.pt"
            _write_checkpoint(checkpoint, cfg_path)

            off = InferenceSession.from_config(str(cfg_path), checkpoint=str(checkpoint))
            # Default off: no instance-level offload override installed.
            self.assertNotIn("offload_text_encoder", off.pipeline.__dict__)
            self.assertNotIn("offload_vae", off.pipeline.__dict__)
            off.generate(prompt="p", out_path=tmpdir / "off.mp4", **_RUN_KW)

            on = InferenceSession.from_config(
                str(cfg_path),
                checkpoint=str(checkpoint),
                keep_text_encoder_resident=True,
                keep_vae_resident=True,
            )
            # On: offload hooks replaced by no-ops so weights stay resident.
            self.assertIn("load_text_encoder", on.pipeline.__dict__)
            self.assertIn("offload_text_encoder", on.pipeline.__dict__)
            self.assertIn("offload_vae", on.pipeline.__dict__)
            on.generate(prompt="p", out_path=tmpdir / "on.mp4", **_RUN_KW)
            on.close()
            # close() restores the original hooks.
            self.assertNotIn("load_text_encoder", on.pipeline.__dict__)
            self.assertNotIn("offload_text_encoder", on.pipeline.__dict__)
            self.assertNotIn("offload_vae", on.pipeline.__dict__)

            lat_off = torch.load(tmpdir / "off.pt", map_location="cpu", weights_only=True)
            lat_on = torch.load(tmpdir / "on.pt", map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(lat_off, lat_on))

    def test_sequential_text_staging_preserves_latent(self) -> None:
        from mirai.core.inference.session import InferenceSession

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            baseline_cfg = tmpdir / "baseline.toml"
            _write_config(baseline_cfg)
            staged_cfg = tmpdir / "staged.toml"
            staged_cfg.write_text(
                baseline_cfg.read_text(encoding="utf-8")
                + "\n[inference]\nstage_text_encoder_before_denoiser = true\n",
                encoding="utf-8",
            )
            baseline = InferenceSession.from_config(str(baseline_cfg))
            baseline.generate(prompt="p", out_path=tmpdir / "baseline.mp4", **_RUN_KW)
            baseline._stage_text_encoder_before_denoiser = True
            baseline._base_placement_dirty = True
            baseline.pipeline.release_base_transformer()
            baseline.generate(prompt="p", out_path=tmpdir / "staged.mp4", **_RUN_KW)
            lat_baseline = torch.load(
                tmpdir / "baseline.pt", map_location="cpu", weights_only=True
            )
            lat_staged = torch.load(
                tmpdir / "staged.pt", map_location="cpu", weights_only=True
            )
            self.assertTrue(torch.equal(lat_baseline, lat_staged))

    def test_staged_text_encoding_skips_negative_prompt_at_cfg_one(self) -> None:
        from mirai.core.inference.session import InferenceSession
        from mirai.core.models.base import BasePipeline
        from mirai.core.models.native_video import DecodedMedia

        class _NativeBaseStub(BasePipeline):
            def __init__(self) -> None:
                self.transformer = torch.nn.Linear(2, 2)
                self.encoded: list[str] = []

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

            def load_text_encoder(self, *, device: str) -> None:
                _ = device

            def offload_text_encoder(self) -> None:
                pass

            def encode_prompt(self, text: str, *, device: str):
                self.encoded.append(text)
                return torch.ones((1, 4), dtype=torch.float32, device=device)

            def forward(self, sample, timestep, text_embeds, **kwargs):
                _ = timestep, text_embeds, kwargs
                return torch.zeros_like(sample)

            def load_vae(self, *, device: str) -> None:
                _ = device

            def offload_vae(self) -> None:
                pass

            def decode_media_native(self, latents):
                _ = latents
                return DecodedMedia(frames=torch.zeros(1, 3, 4, 4))

            def release_base_transformer(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cfg_path = tmpdir / "staged_cfg1.toml"
            _write_config(cfg_path)
            session = InferenceSession.from_config(str(cfg_path), place_on_device=False)
            stub = _NativeBaseStub()
            session.pipeline = stub
            session.use_native = True
            session._stage_text_encoder_before_denoiser = True
            session._ensure_base_placement = lambda: None  # type: ignore[method-assign]
            session.generate(
                prompt="positive only",
                negative_prompt="blurry, distorted",
                out_path=tmpdir / "out_cfg1.mp4",
                seed=7,
                frames=5,
                height=64,
                width=64,
                steps=2,
                cfg_scale=1.0,
            )
            self.assertEqual(stub.encoded, ["positive only"])
            stub.encoded.clear()
            session.generate(
                prompt="positive guided",
                negative_prompt="blurry, distorted",
                out_path=tmpdir / "out_cfg2.mp4",
                seed=7,
                frames=5,
                height=64,
                width=64,
                steps=2,
                cfg_scale=2.0,
            )
            self.assertEqual(stub.encoded, ["positive guided", "blurry, distorted"])
            for mode in ("teacache", "magcache"):
                session.cfg.inference.diffusion_cache_mode = mode
                session.cfg.inference.diffusion_cache_threshold = 10.
                session.cfg.inference.diffusion_cache_magcache_ratios = (1., 1.) if mode == "magcache" else ()
                result = session.generate(prompt="test", out_path=tmpdir / f"{mode}.mp4", seed=7,
                                          frames=5, height=64, width=64, steps=3, cfg_scale=1.)
                self.assertEqual(result["diffusion_cache"]["hits"], 1)
                self.assertEqual(result["diffusion_cache"]["misses"], 2)

    def test_session_close_releases_active_block_swap_residency(self) -> None:
        from mirai.core.inference.session import InferenceSession

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            _write_config(cfg_path)
            session = InferenceSession.from_config(str(cfg_path), place_on_device=False)
            session._residency_strategy = "block_swap"
            session._base_placement_dirty = False
            released: list[bool] = []
            orig_release = session.pipeline.release_base_transformer

            def _record_release() -> None:
                released.append(True)
                orig_release()

            session.pipeline.release_base_transformer = _record_release  # type: ignore[method-assign]
            session.close()
            self.assertEqual(released, [True])
            self.assertTrue(session._base_placement_dirty)

    def test_merge_request_is_applied_before_reporting_success(self) -> None:
        from mirai.core.inference.session import InferenceSession

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            _write_config(cfg_path)
            session = InferenceSession.from_config(
                str(cfg_path), merge=True, place_on_device=False
            )
            self.assertTrue(session.merge)
            self.assertTrue(session.pipeline.is_adapter_merged())

    def test_dirty_base_placement_is_restored_once(self) -> None:
        from mirai.core.inference.session import InferenceSession

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            _write_config(cfg_path)
            placements: list[dict] = []

            def _place(pipeline, **kwargs):
                placements.append(dict(kwargs))

            class _CudaDevice:
                type = "cuda"

                def __str__(self):
                    return "cuda"

            session = InferenceSession.from_config(
                str(cfg_path),
                place_fn=_place,
                device_fn=_CudaDevice,
                dtype_fn=lambda cfg: torch.bfloat16,
            )
            self.assertEqual(len(placements), 1)
            session._base_placement_dirty = True
            session._ensure_base_placement()
            session._ensure_base_placement()
            self.assertEqual(len(placements), 2)

    def test_native_runtime_preparation_runs_once_after_load_and_before_placement(self):
        import mirai.core.inference.session as session_module
        from mirai.core.models.native_video import NativeVideoPipeline

        events = []
        original_trainer = session_module.Trainer

        def trainer_factory(config):
            trainer = original_trainer(config)
            base_type = type(trainer.pipeline)

            class NativeFixture(base_type, NativeVideoPipeline):
                def prepare_inference_runtime(self):
                    events.append("prepare")

            trainer.pipeline.__class__ = NativeFixture
            original_load = trainer.load_state_dict

            def load(state):
                events.append("load")
                return original_load(state)

            trainer.load_state_dict = load
            return trainer

        class CudaDevice:
            type = "cuda"

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            checkpoint = Path(tmp) / "checkpoint.pt"
            _write_config(cfg_path)
            _write_checkpoint(checkpoint, cfg_path)
            with mock.patch.object(session_module, "Trainer", trainer_factory):
                session = session_module.InferenceSession.from_config(
                    str(cfg_path), checkpoint=str(checkpoint), device_fn=CudaDevice,
                    place_fn=lambda pipeline, **kwargs: events.append("place"),
                )
                session._base_placement_dirty = True
                session._ensure_base_placement()
            self.assertEqual(events, ["load", "prepare", "place", "place"])


@unittest.skipIf(torch is None, "torch not installed")
class BatchPromptsTests(unittest.TestCase):
    def test_distilled_profile_applies_four_step_adapter_defaults(self) -> None:
        generate = _load_module(
            "lingbot_generate_distilled_profile",
            "inference/lingbot_video/generate.py",
        )

        args = generate.parse_args(
            [
                "--prompt",
                '{"scene":"test"}',
                "--adapter",
                "distilled.safetensors",
                "--inference-profile",
                "distilled-4step",
            ]
        )

        self.assertEqual(args.steps, 4)
        self.assertEqual(args.scheduler, "euler")
        self.assertEqual(args.cfg_scale, 1.0)
        self.assertEqual(args.adapter_rank, 128)
        self.assertEqual(args.adapter_alpha, 128.0)
        self.assertEqual(args.adapter_preset, "attn_shared_mlp")

    def test_dmd_profile_applies_released_checkpoint_recipe(self) -> None:
        generate = _load_module(
            "lingbot_generate_dmd_profile",
            "inference/lingbot_video/generate.py",
        )

        args = generate.parse_args(
            ["--prompt", '{"scene":"test"}', "--inference-profile", "dmd-8step"]
        )

        self.assertEqual(args.scheduler, "dmd_student")
        self.assertEqual(args.steps, 8)
        self.assertEqual(args.cfg_scale, 1.0)
        self.assertEqual(args.frames, 121)
        self.assertEqual((args.height, args.width, args.fps), (480, 832, 24))
        self.assertEqual(
            args.model_root, "./models/lingbot-video-moe-dmd-30b-a3b"
        )

    def test_dmd_profile_rejects_recipe_and_task_overrides(self) -> None:
        generate = _load_module(
            "lingbot_generate_dmd_rejections",
            "inference/lingbot_video/generate.py",
        )

        for extra in (
            ["--scheduler", "euler"],
            ["--steps", "7"],
            ["--cfg-scale", "3"],
            ["--task", "v2v", "--input-video", "input.mp4"],
        ):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                generate.parse_args(
                    [
                        "--prompt",
                        '{"scene":"test"}',
                        "--inference-profile",
                        "dmd-8step",
                        *extra,
                    ]
                )

    def test_dmd_profile_rejects_base_checkpoint_config(self) -> None:
        generate = _load_module(
            "lingbot_generate_dmd_config_rejection",
            "inference/lingbot_video/generate.py",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            _write_config(cfg_path)
            with self.assertRaises(SystemExit):
                generate.parse_args(
                    [
                        "--prompt",
                        '{"scene":"test"}',
                        "--inference-profile",
                        "dmd-8step",
                        "--config",
                        str(cfg_path),
                    ]
                )

    def test_batch_builds_model_once_and_emits_n_outputs(self) -> None:
        """(c) --batch-prompts builds ONE session (Trainer constructed exactly
        once) and produces one output per prompt line."""
        generate = _load_module(
            "lingbot_generate_batch", "inference/lingbot_video/generate.py"
        )
        import mirai.core.inference.session as sess_mod

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cfg_path = tmpdir / "config.toml"
            _write_config(cfg_path)

            outs = [tmpdir / f"clip_{i}.mp4" for i in range(3)]
            batch_file = tmpdir / "prompts.jsonl"
            batch_file.write_text(
                "\n".join(
                    json.dumps({"prompt": f"prompt {i}", "out": str(outs[i])})
                    for i in range(3)
                ),
                encoding="utf-8",
            )

            build_count = {"n": 0}
            original_trainer = sess_mod.Trainer

            def _counting_trainer(cfg):
                build_count["n"] += 1
                return original_trainer(cfg)

            sess_mod.Trainer = _counting_trainer
            try:
                rc = generate.main(
                    [
                        "--batch-prompts", str(batch_file),
                        "--config", str(cfg_path),
                        "--seed", "7",
                        "--frames", "5",
                        "--height", "64",
                        "--width", "64",
                        "--steps", "2",
                        "--cfg-scale", "1.0",
                    ]
                )
            finally:
                sess_mod.Trainer = original_trainer

            self.assertEqual(rc, 0)
            # Model built exactly once for the whole batch.
            self.assertEqual(build_count["n"], 1)
            # One latent dump per prompt line.
            for out in outs:
                self.assertTrue(out.with_suffix(".pt").exists(), msg=str(out))


@unittest.skipIf(torch is None, "torch not installed")
class FamilyGenerationDefaultsTests(unittest.TestCase):
    """A family's released sampling values reach the generic CLI through the
    provider capability, and an empty negative prompt never arrives silently."""

    def _defaults(self, model_type: str):
        from mirai.core.models.providers import resolve_family_generation_defaults

        return resolve_family_generation_defaults(model_type)

    def test_declaring_family_supplies_defaults_when_request_is_omitted(self) -> None:
        declared = self._defaults("lingbot-video")
        self.assertIsNotNone(declared.negative_prompt)
        # The declared text is the family's released asset, not a placeholder.
        parsed = json.loads(declared.resolve_negative_prompt(None))
        self.assertIn("universal_negative", parsed)
        self.assertEqual(declared.resolve_steps(None, fallback=20), declared.steps)
        self.assertEqual(
            declared.resolve_cfg_scale(None, fallback=5.0), declared.cfg_scale
        )
        self.assertEqual(
            declared.resolve_scheduler(None, fallback="euler"), declared.scheduler
        )
        # An ordinary correct run -- omitted flag, family default applied --
        # produces no degradation warning.
        self.assertIsNone(
            declared.empty_negative_prompt_warning(
                declared.resolve_negative_prompt(None), model_type="lingbot-video"
            )
        )

    def test_magi2_declares_the_released_preview_profile(self) -> None:
        declared = self._defaults("magi2-preview")
        self.assertEqual(declared.steps, 100)
        self.assertEqual(declared.cfg_scale, 5.0)
        self.assertEqual(declared.scheduler, "unipc")
        self.assertEqual(
            (declared.width, declared.height, declared.frames), (896, 512, 249)
        )
        negative = declared.resolve_negative_prompt(None)
        self.assertIn("blurred details", negative)
        self.assertIn("digital clipping", negative)

    def test_explicit_request_always_wins_and_empty_is_reported(self) -> None:
        declared = self._defaults("lingbot-video")
        self.assertEqual(declared.resolve_negative_prompt("blurry"), "blurry")
        self.assertEqual(declared.resolve_steps(3, fallback=20), 3)
        self.assertEqual(declared.resolve_cfg_scale(1.0, fallback=5.0), 1.0)
        self.assertEqual(declared.resolve_scheduler("euler", fallback="euler"), "euler")
        # Explicitly empty is honored, not overridden -- and made visible.
        self.assertEqual(declared.resolve_negative_prompt(""), "")
        warning = declared.empty_negative_prompt_warning(
            "", model_type="lingbot-video"
        )
        self.assertIsNotNone(warning)
        self.assertIn("empty", warning)

    def test_family_declaring_none_acquires_no_empty_string_default(self) -> None:
        none_declared = self._defaults("sparse_moe_test")
        self.assertIsNone(none_declared.negative_prompt)
        self.assertIsNone(none_declared.steps)
        self.assertIsNone(none_declared.cfg_scale)
        self.assertIsNone(none_declared.scheduler)
        self.assertIsNone(none_declared.width)
        self.assertIsNone(none_declared.height)
        self.assertIsNone(none_declared.frames)
        self.assertFalse(none_declared.declares_negative_prompt())
        # Caller fallbacks survive untouched.
        self.assertEqual(none_declared.resolve_steps(None, fallback=20), 20)
        self.assertEqual(none_declared.resolve_cfg_scale(None, fallback=5.0), 5.0)
        self.assertEqual(
            none_declared.resolve_scheduler(None, fallback="euler"), "euler"
        )
        self.assertEqual(none_declared.resolve_width(None, fallback=832), 832)
        self.assertEqual(none_declared.resolve_height(None, fallback=480), 480)
        self.assertEqual(none_declared.resolve_frames(None, fallback=17), 17)
        self.assertEqual(none_declared.resolve_negative_prompt(None), "")
        # A family that declares nothing cannot be degraded by an empty one.
        self.assertIsNone(
            none_declared.empty_negative_prompt_warning("", model_type="sparse_moe_test")
        )

    def test_cli_applies_declared_defaults_and_honors_explicit_request(self) -> None:
        """The generic CLI reads the capability, never a family name."""
        from mirai.core.models.providers import FamilyGenerationDefaults

        infer = _load_module("mirai_infer_defaults", "scripts/infer.py")
        source = (REPO_ROOT / "scripts" / "infer.py").read_text(encoding="utf-8")
        self.assertNotIn("lingbot", source.lower())
        self.assertNotIn("magi", source.lower())

        declared = FamilyGenerationDefaults(
            negative_prompt="declared negative",
            steps=3,
            cfg_scale=2.0,
            scheduler="euler",
            width=64,
            height=64,
            frames=5,
        )
        infer.resolve_family_generation_defaults = lambda _model_type: declared

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            cfg_path = tmpdir / "config.toml"
            _write_config(cfg_path)

            def _run(extra: list[str], out_name: str) -> dict:
                argv = [
                    "infer.py",
                    "--config", str(cfg_path),
                    "--prompt", "a red cube spinning",
                    "--seed", "7",
                    "--out", str(tmpdir / out_name),
                ] + extra
                old_argv = sys.argv
                buffer = io.StringIO()
                try:
                    sys.argv = argv
                    with contextlib.redirect_stdout(buffer):
                        self.assertEqual(infer.main(), 0)
                finally:
                    sys.argv = old_argv
                return json.loads(buffer.getvalue())

            omitted = _run([], "omitted.mp4")
            self.assertEqual(omitted["negative_prompt"], "declared negative")

            explicit = _run(["--negative-prompt", "hazy"], "explicit.mp4")
            self.assertEqual(explicit["negative_prompt"], "hazy")

            emptied = _run(["--negative-prompt", ""], "empty.mp4")
            self.assertEqual(emptied["negative_prompt"], "")

    def test_session_warns_when_a_declared_negative_prompt_is_discarded(self) -> None:
        """The session is the backstop: every caller that reaches an empty
        negative prompt for a declaring family sees it."""
        from mirai.core.inference.session import InferenceSession
        from mirai.core.models.providers import (
            FamilyGenerationDefaults,
            get_model_family_provider,
        )

        provider = get_model_family_provider("sparse_moe_test")
        assert provider is not None
        original = type(provider).generation_defaults
        type(provider).generation_defaults = lambda _self: FamilyGenerationDefaults(
            negative_prompt="declared negative"
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmpdir = Path(tmp)
                cfg_path = tmpdir / "config.toml"
                _write_config(cfg_path)
                session = InferenceSession.from_config(str(cfg_path))
                try:
                    errors = io.StringIO()
                    with contextlib.redirect_stderr(errors):
                        session.generate(
                            prompt="a red cube spinning",
                            out_path=tmpdir / "empty.mp4",
                            negative_prompt="",
                            **_RUN_KW,
                        )
                    self.assertIn("declares a default negative prompt", errors.getvalue())

                    quiet = io.StringIO()
                    with contextlib.redirect_stderr(quiet):
                        session.generate(
                            prompt="a red cube spinning",
                            out_path=tmpdir / "declared.mp4",
                            negative_prompt="declared negative",
                            **_RUN_KW,
                        )
                    self.assertNotIn("declares a default negative prompt", quiet.getvalue())
                finally:
                    session.close()
        finally:
            type(provider).generation_defaults = original

    def test_session_resolves_omitted_negative_prompt_before_generation(self) -> None:
        """The programmatic API preserves omitted, explicit, and empty requests."""
        from mirai.core.inference.session import InferenceSession
        from mirai.core.models.agnes_video.pipeline import (
            agnes_default_negative_prompt,
        )
        from mirai.core.models.providers import (
            FamilyGenerationDefaults,
            get_model_family_provider,
        )

        provider = get_model_family_provider("sparse_moe_test")
        assert provider is not None
        released = agnes_default_negative_prompt()
        original = type(provider).generation_defaults
        type(provider).generation_defaults = lambda _self: FamilyGenerationDefaults(
            negative_prompt=released
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmpdir = Path(tmp)
                cfg_path = tmpdir / "config.toml"
                _write_config(cfg_path)
                session = InferenceSession.from_config(str(cfg_path))
                try:
                    omitted = session.generate(
                        prompt="a red cube spinning",
                        out_path=tmpdir / "omitted.mp4",
                        **_RUN_KW,
                    )
                    explicit = session.generate(
                        prompt="a red cube spinning",
                        negative_prompt="custom negative",
                        out_path=tmpdir / "explicit.mp4",
                        **_RUN_KW,
                    )
                    errors = io.StringIO()
                    with contextlib.redirect_stderr(errors):
                        emptied = session.generate(
                            prompt="a red cube spinning",
                            negative_prompt="",
                            out_path=tmpdir / "empty.mp4",
                            **_RUN_KW,
                        )
                    self.assertEqual(omitted["negative_prompt"], released)
                    self.assertEqual(explicit["negative_prompt"], "custom negative")
                    self.assertEqual(emptied["negative_prompt"], "")
                    self.assertIn(
                        "declares a default negative prompt", errors.getvalue()
                    )
                finally:
                    session.close()
        finally:
            type(provider).generation_defaults = original

    def test_family_entrypoint_consumes_the_same_capability(self) -> None:
        """inference/lingbot_video/generate.py keeps no private copy."""
        from mirai.core.models.providers import resolve_family_generation_defaults

        generate = _load_module(
            "lingbot_generate_defaults", "inference/lingbot_video/generate.py"
        )
        declared = resolve_family_generation_defaults("lingbot-video")
        self.assertEqual(generate.default_negative_prompt(), declared.negative_prompt)
        profile = generate.DEFAULT_INFERENCE_PROFILE
        self.assertEqual(profile.steps, declared.steps)
        self.assertEqual(profile.cfg_scale, declared.cfg_scale)
        self.assertEqual(profile.scheduler, declared.scheduler)
        # Omitting the flag omits it downstream, so the generic CLI resolves it
        # through the same capability instead of receiving a second copy.
        args = generate.parse_args(["--prompt", '{"scene":"test"}'])
        self.assertNotIn(
            "--negative-prompt", generate.build_infer_argv(args, config_path="c.toml")
        )


@unittest.skipIf(torch is None, "torch not installed")
class InferenceSessionWeightResidencyTests(unittest.TestCase):
    """``inference.blocks_to_swap`` reaches the residency owner from the CLI path.

    Block swapping was reachable only from the training entrypoint; these pin
    that the shipped inference session arms the same owner, and that a config
    without the opt-in still resolves the fully resident path.
    """

    _BLOCK_SWAP_CONFIG = (
        'preset = "sparse_moe_test"\n\n'
        '[model]\ntype = "sparse_moe_test"\n\n'
        "[inference]\nblocks_to_swap = 2\nblock_swap_mode = \"async\"\n\n"
        '[memory]\nweight_residency_strategy = "block_swap"\n'
    )

    def test_default_inference_config_keeps_the_resident_path(self) -> None:
        from mirai.core.inference.session import InferenceSession

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            _write_config(cfg_path)
            session = InferenceSession.from_config(str(cfg_path))
            self.assertEqual(session._residency_strategy, "disabled")
            self.assertIsNone(session.pipeline._block_swap_manager)

    def test_block_swap_config_arms_the_session_residency_owner(self) -> None:
        from mirai.core.inference.session import InferenceSession
        from mirai.core.training.residency.block_swap import BlockSwapManager

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(self._BLOCK_SWAP_CONFIG, encoding="utf-8")
            session = InferenceSession.from_config(str(cfg_path))
            self.assertEqual(session._residency_strategy, "block_swap")
            self.assertIsInstance(
                session.pipeline._block_swap_manager, BlockSwapManager
            )
            state = session.pipeline.get_block_swap_state()
            self.assertEqual(state["blocks_to_swap"], 2)
            self.assertEqual(state["mode"], "async")
            self.assertEqual(state["weight_residency_execution_mode"], "inference")

    def test_block_swap_without_a_transport_fails_explicitly(self) -> None:
        from mirai.config.loader import load_config

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.toml"
            cfg_path.write_text(
                'preset = "sparse_moe_test"\n\n'
                '[model]\ntype = "sparse_moe_test"\n\n'
                "[inference]\nblocks_to_swap = 2\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(Exception, "weight_residency_strategy"):
                load_config(cfg_path)

    def test_refiner_only_swap_does_not_arm_the_base_residency_owner(self) -> None:
        from mirai.core.training.residency.device_placement import (
            configure_inference_refiner_weight_residency,
            configure_inference_weight_residency,
        )

        calls = []

        class _Pipeline:
            def set_refiner_weight_residency_strategy(self, **kwargs):
                calls.append(dict(kwargs))

        config = SimpleNamespace(
            model=SimpleNamespace(type="test"),
            inference=SimpleNamespace(
                blocks_to_swap=0,
                block_swap_mode="sync",
                refiner_blocks_to_swap=20,
                refiner_block_swap_mode="async",
            ),
            memory=SimpleNamespace(
                weight_residency_strategy="block_swap",
                block_swap_prefetch_depth=1,
                block_residency_priority="index",
                block_swap_transfer_strategy="flat_ring",
            ),
            logging=SimpleNamespace(output_dir="out"),
        )
        self.assertIsNone(
            configure_inference_weight_residency(_Pipeline(), config=config)
        )
        self.assertTrue(
            configure_inference_refiner_weight_residency(_Pipeline(), config=config)
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["blocks_to_swap"], 20)
        self.assertEqual(calls[0]["mode"], "async")
        self.assertEqual(calls[0]["block_swap_transfer_strategy"], "flat_ring")


@unittest.skipIf(torch is None, "torch not installed")
class PagedInferenceLifecycleTests(unittest.TestCase):
    def _build(self, *, staged=False, fail_after_placement=False, configure_cfg=None,
               real_refiner_residency=False):
        from mirai.config.schema import MemoryConfig, TrainingConfig
        import mirai.core.inference.session as module

        cfg = TrainingConfig()
        cfg.memory = MemoryConfig(unified_paged_vram_pool=True, unified_paged_vram_pool_gib=1)
        cfg.inference.stage_text_encoder_before_denoiser = staged
        if configure_cfg is not None:
            configure_cfg(cfg)
        events = []
        pipeline = mock.Mock()
        pipeline.prepare_inference_paged_experts.side_effect = lambda **_: events.append("prepare")
        pipeline.release_inference_paged_experts.side_effect = lambda: events.append("release")
        if fail_after_placement:
            pipeline.set_text_encoder_weight_quantization.side_effect = RuntimeError("setup failed")
        trainer = SimpleNamespace(pipeline=pipeline, weight_residency_strategy="disabled")

        def make_trainer(config):
            self.assertFalse(config.memory.unified_paged_vram_pool)
            self.assertTrue(cfg.memory.unified_paged_vram_pool)
            return trainer

        patches = [
            mock.patch.object(module, "register_builtin_components"),
            mock.patch.object(module, "load_runtime_config", return_value=(cfg, [])),
            mock.patch.object(module, "emit_runtime_policy_notes"),
            mock.patch.object(module, "Trainer", side_effect=make_trainer),
            mock.patch.object(module, "resolve_inference_mode", return_value="native"),
            mock.patch.object(module, "configure_inference_weight_residency", return_value=None),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)),
        ]
        if not real_refiner_residency:
            patches.append(mock.patch.object(
                module, "configure_inference_refiner_weight_residency", return_value=False
            ))
        with contextlib.ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            if fail_after_placement:
                with self.assertRaisesRegex(RuntimeError, "setup failed"):
                    module.InferenceSession.from_config(
                        "unused", device_fn=lambda: torch.device("cuda:0"),
                        dtype_fn=lambda _: torch.bfloat16,
                        place_fn=lambda *_args, **_kwargs: events.append("place"),
                    )
                return events
            session = module.InferenceSession.from_config(
                "unused", device_fn=lambda: torch.device("cuda:0"),
                dtype_fn=lambda _: torch.bfloat16,
                place_fn=lambda *_args, **_kwargs: events.append("place"),
            )
        return session, events

    def test_staged_and_refiner_placement_rebinds_and_uses_injected_placement(self):
        session, events = self._build(staged=True)
        self.assertEqual(events, ["prepare"])
        session._ensure_base_placement()
        self.assertEqual(events, ["prepare", "prepare", "place"])
        session.pipeline.release_inference_paged_experts()
        session._base_placement_dirty = True
        session._ensure_base_placement()
        self.assertEqual(events[-3:], ["release", "prepare", "place"])
        session.close()
        self.assertEqual(events[-1], "release")

    def test_refiner_only_block_swap_transport_can_follow_paged_preview(self):
        def configure(cfg):
            cfg.memory.weight_residency_strategy = "block_swap"
            cfg.inference.refiner_blocks_to_swap = 2
            cfg.inference.refiner_block_swap_mode = "async"

        session, events = self._build(
            staged=True, configure_cfg=configure, real_refiner_residency=True,
        )
        self.assertEqual(events, ["prepare"])
        configure = session.pipeline.set_refiner_weight_residency_strategy
        configure.assert_called_once()
        kwargs = configure.call_args.kwargs
        self.assertEqual(kwargs["strategy"], "block_swap")
        self.assertEqual(kwargs["blocks_to_swap"], 2)
        self.assertEqual(kwargs["mode"], "async")
        session.close()

    def test_failed_construction_and_generation_release_binding(self):
        import mirai.core.inference.session as module

        self.assertEqual(self._build(fail_after_placement=True), ["prepare", "place", "release"])
        session, events = self._build()
        with mock.patch.object(module, "resolve_output_fps", side_effect=RuntimeError("generation failed")):
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                session.generate(prompt="p", out_path="unused")
        self.assertEqual(events, ["prepare", "place", "release"])
        self.assertTrue(session._base_placement_dirty)
        session._ensure_base_placement()
        self.assertEqual(events[-2:], ["prepare", "place"])

    def test_unsupported_modes_fail_before_trainer_or_device_placement(self):
        from mirai.config.schema import MemoryConfig, TrainingConfig
        import mirai.core.inference.session as module

        for configure in (
            lambda cfg: setattr(cfg.inference, "expert_folding_mode", "video_warmup_pruning"),
            lambda cfg: setattr(cfg.inference, "rhymeflow_keyframe_density", 0.5),
            lambda cfg: setattr(cfg.inference, "blocks_to_swap", 1),
        ):
            cfg = TrainingConfig()
            cfg.memory = MemoryConfig(unified_paged_vram_pool=True, unified_paged_vram_pool_gib=1)
            configure(cfg)
            with mock.patch.object(module, "register_builtin_components"), \
                    mock.patch.object(module, "load_runtime_config", return_value=(cfg, [])), \
                    mock.patch.object(module, "emit_runtime_policy_notes"), \
                    mock.patch.object(module, "Trainer") as trainer:
                with self.assertRaises(ValueError):
                    module.InferenceSession.from_config("unused")
                trainer.assert_not_called()

    def test_failed_replacement_releases_binding_and_stays_dirty(self):
        session, events = self._build(staged=True)
        session._place_fn = mock.Mock(side_effect=RuntimeError("placement failed"))
        with self.assertRaisesRegex(RuntimeError, "placement failed"):
            session._ensure_base_placement()
        self.assertEqual(events, ["prepare", "prepare", "release"])
        self.assertTrue(session._base_placement_dirty)

    def test_cross_clip_expert_union_deduplicates_loads_and_matches_sequential(self) -> None:
        from mirai.core.inference.session import (
            ClipExpertRequest,
            execute_cross_clip_expert_union,
        )

        torch.manual_seed(17)
        num_experts = 6
        dim = 8
        weights = [torch.randn(dim, dim) for _ in range(num_experts)]

        # Two independent clips with different timesteps, token counts, and conditioning scales.
        req_a = ClipExpertRequest(
            clip_id="clip_a",
            timestep=0.85,
            tokens=torch.randn(5, dim),
            expert_indices=torch.tensor([[0, 2], [1, 3], [2, 0], [4, 1], [3, 2]], dtype=torch.long),
            expert_weights=torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2], [0.9, 0.1]]),
            conditioning=1.25,
        )
        req_b = ClipExpertRequest(
            clip_id="clip_b",
            timestep=0.20,
            tokens=torch.randn(4, dim),
            expert_indices=torch.tensor([[2, 4], [0, 1], [3, 5], [1, 0]], dtype=torch.long),
            expert_weights=torch.tensor([[0.55, 0.45], [0.65, 0.35], [0.75, 0.25], [0.4, 0.6]]),
            conditioning=0.75,
        )

        # Sequential per-clip baseline reference using per-clip expert batch shapes.
        seq_outputs = {}
        for req in (req_a, req_b):
            slot_outs = torch.zeros((req.tokens.shape[0], 2, dim), dtype=req.tokens.dtype)
            scale = float(req.conditioning) + 0.1 * float(req.timestep)
            for eid in sorted(set(int(v) for v in req.expert_indices.reshape(-1).tolist())):
                pos = (req.expert_indices == eid).nonzero(as_tuple=False)
                tok_pos = pos[:, 0]
                slot_pos = pos[:, 1]
                out = (req.tokens.index_select(0, tok_pos) @ weights[eid]) * scale
                slot_outs[tok_pos, slot_pos] = out * req.expert_weights[tok_pos, slot_pos].unsqueeze(-1)
            seq_outputs[req.clip_id] = slot_outs[:, 0] + slot_outs[:, 1]

        loaded_experts: list[int] = []

        def _run_expert(expert_id, stacked_tokens, clip_ids, timesteps, conds):
            loaded_experts.append(expert_id)
            scales = torch.tensor(
                [float(c) + 0.1 * float(t) for c, t in zip(conds, timesteps, strict=True)],
                dtype=stacked_tokens.dtype,
                device=stacked_tokens.device,
            ).unsqueeze(-1)
            return (stacked_tokens @ weights[expert_id]) * scales

        union_outputs, plan = execute_cross_clip_expert_union((req_a, req_b), _run_expert)
        # Clip A uses 5 experts {0,1,2,3,4}, Clip B uses 6 experts {0,1,2,3,4,5} -> 11 sequential vs 6 union!
        self.assertEqual(plan.sequential_expert_loads, 11)
        self.assertEqual(plan.union_expert_loads, 6)
        self.assertEqual(plan.saved_expert_loads, 5)
        self.assertEqual(loaded_experts, [0, 1, 2, 3, 4, 5])
        for cid in ("clip_a", "clip_b"):
            torch.testing.assert_close(union_outputs[cid], seq_outputs[cid], rtol=1e-6, atol=1e-6)

        # With preserve_per_clip_batch=True, per-clip matmul shapes are identical -> bit-exact torch.equal.
        exact_outputs, exact_plan = execute_cross_clip_expert_union(
            (req_a, req_b), _run_expert, preserve_per_clip_batch=True
        )
        self.assertEqual(exact_plan.union_expert_loads, 6)
        for cid in ("clip_a", "clip_b"):
            self.assertTrue(torch.equal(exact_outputs[cid], seq_outputs[cid]))

        # Row-wise exact op is bit-exact even in batched union mode.
        row_scales = [torch.randn(dim) for _ in range(num_experts)]

        def _run_rowwise(expert_id, stacked_tokens, _clip_ids, timesteps, conds):
            scales = torch.tensor(
                [float(c) + 0.1 * float(t) for c, t in zip(conds, timesteps, strict=True)],
                dtype=stacked_tokens.dtype,
            ).unsqueeze(-1)
            return stacked_tokens * row_scales[expert_id] * scales

        row_union, _ = execute_cross_clip_expert_union((req_a, req_b), _run_rowwise)
        row_exact, _ = execute_cross_clip_expert_union(
            (req_a, req_b), _run_rowwise, preserve_per_clip_batch=True
        )
        for cid in ("clip_a", "clip_b"):
            self.assertTrue(torch.equal(row_union[cid], row_exact[cid]))


if __name__ == "__main__":
    unittest.main()


def test_cli_decode_same_stem(tmp_path, monkeypatch):
    import pytest
    from scripts import infer
    from mirai.core.inference import session

    config = tmp_path / "config.toml"
    _write_config(config)
    latent = tmp_path / "sample.pt"
    trainer = mock.Mock(side_effect=RuntimeError("trainer reached"))
    monkeypatch.setattr(session, "Trainer", trainer)
    for output in (latent.with_suffix(".mp4"), latent):
        argv = ["infer", "--config", str(config), "--prompt", "test",
                "--decode-latent", str(latent), "--out", str(output)]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(RuntimeError, match="trainer reached"):
            infer.main()
        monkeypatch.setattr(sys, "argv", [*argv, "--refine"])
        with pytest.raises(ValueError, match="Inference path conflict"):
            infer.main()
    assert trainer.call_count == 2


def test_cli_path_conflict(tmp_path, monkeypatch):
    import pytest
    from scripts import infer

    load = mock.Mock(side_effect=AssertionError("model load reached"))
    monkeypatch.setattr(infer.InferenceSession, "from_config", load)
    source = tmp_path / "source.mp4"
    source.touch()
    output = tmp_path / "result.mp4"
    alias = tmp_path / "alias.mp4"
    try:
        alias.symlink_to(source)
    except OSError:
        alias.hardlink_to(source)
    for timings, trace in [
        (source, None), (output.with_suffix(".pt"), None), (alias, None),
        (output, None), (None, source), (alias, alias), (tmp_path / "same", tmp_path / "same"),
    ]:
        argv = ["infer", "--config", "config.toml", "--prompt", "test",
                "--input-video", str(source), "--out", str(output)]
        if timings:
            argv.extend(["--timings-out", str(timings)])
        if trace:
            argv.extend(["--routing-trace-out", str(trace)])
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(ValueError, match="conflict"):
            infer.main()
    load.assert_not_called()


def test_cli_config_paths_before_trainer(tmp_path, monkeypatch):
    import pytest
    from scripts import infer
    from mirai.core.inference import session

    config = tmp_path / "config.toml"
    _write_config(config)
    weights = tmp_path / "weights.pt"
    with config.open("a", encoding="utf-8") as file:
        file.write(f'path = "{weights.as_posix()}"\n')
    trainer = mock.Mock(side_effect=AssertionError("trainer reached"))
    monkeypatch.setattr(session, "Trainer", trainer)
    for conflict in (weights, tmp_path / "result.mp4"):
        monkeypatch.setattr(sys, "argv", [
            "infer", "--config", str(config), "--prompt", "test",
            "--out", str(tmp_path / "result.pt"), "--timings-out", str(conflict),
        ])
        with pytest.raises(ValueError, match="conflict"):
            infer.main()
    trainer.assert_not_called()


def test_v2v_cache_schedule():
    from mirai.core.inference.conditioning import InferenceConditioningRequest, PreparedInferenceConditioning
    from mirai.core.inference.diffusion_cache import MagCachePredictionCache, TeaCachePredictionCache
    from mirai.core.training.preview.preview import run_native_denoise_loop

    shape = (1, 1, 1, 2)
    calls = []

    def forward(sample, timestep, text_embeds):
        calls.append(float(timestep))
        return torch.zeros_like(sample)

    pipe = SimpleNamespace(
        get_training_model=lambda: torch.nn.Linear(1, 1),
        load_text_encoder=lambda **kw: None, offload_text_encoder=lambda: None,
        encode_prompt=lambda *a, **kw: torch.ones(1, 1, 1),
        preview_latent_geometry=lambda **kw: shape, resolve_flow_shift_for_latent_shape=lambda s: 1.,
        forward=forward,
        prepare_inference_conditioning=lambda req, **kw: PreparedInferenceConditioning(
            req.task, source_latent=torch.ones(shape), denoising_strength=req.denoising_strength),
    )
    for strength in (.75, .5):
        for ratios in (None, (2., 1., 1.), (0., 2., 1., 1.)):
            calls.clear()
            opts = dict(steps=4, max_reuse=3, threshold=.1)
            cache = (TeaCachePredictionCache(**opts, coefficients=(0.,)) if ratios is None
                     else MagCachePredictionCache(**opts, mag_ratios=ratios))
            run_native_denoise_loop(
                pipeline=pipe, prompt="test", negative_prompt="", cfg_scale=1., seed=1, step=0,
                denoise_steps=4, scheduler="euler", frame_count=1, height=8, width=16,
                diffusion_cache=cache, conditioning=InferenceConditioningRequest(
                    task="v2v", input_video="clip", denoising_strength=strength,
                    frame_count=1, height=8, width=16))
            assert len(calls) == 2 and calls[-1] == .25
            assert cache.reused == int(strength == .75)


def test_prediction_rejects_nonfinite_scalar_time():
    from mirai.core.inference.diffusion_cache import DiffusionPredictionCache

    x = torch.ones(4)
    for bad in (torch.tensor(float("nan")), torch.tensor([float("inf")])):
        good = torch.ones_like(bad)
        for anchor, current in ((good, bad), (bad, good)):
            cache = DiffusionPredictionCache(threshold=.01, max_reuse=2)
            cache.store((x, anchor), (x,))
            assert cache.lookup((x, current)) is None
            assert cache.invalidated == 1
            assert cache.lookup((x, good)) is None


def test_block_replay_checks_time_with_one_scalar_read(monkeypatch):
    from mirai.core.inference.diffusion_cache import BlockResidualReplay, DiffusionPredictionCache

    cache = DiffusionPredictionCache(threshold=.01, max_reuse=2)
    replay = BlockResidualReplay(cache, (0, 1, 1), layers=1, steps=4)
    x = torch.ones(4)
    reads = []
    original = torch.Tensor.__bool__

    def read(tensor):
        reads.append(tensor.shape)
        return original(tensor)

    with torch.inference_mode(), replay:
        replay.begin_step(torch.tensor(.5))
        assert replay.lookup(x) is None
        replay.finish(x + 1)
        monkeypatch.setattr(torch.Tensor, "__bool__", read)
        monkeypatch.setattr(torch.Tensor, "item", mock.Mock(side_effect=AssertionError("extra scalar read")))
        replay.begin_step(torch.tensor(.25))
        assert replay.lookup(x) is not None
        replay.begin_step(torch.tensor(float("nan")))
        assert replay.lookup(x) is None
        assert reads == [(), ()]


def test_prediction_drift_and_norm_gap():
    from mirai.core.inference.diffusion_cache import DiffusionPredictionCache, MagCachePredictionCache

    cache = DiffusionPredictionCache(threshold=.01, max_reuse=2)
    x = torch.ones(4)
    cache.store((x, torch.tensor(.02)), (x,))
    assert cache.lookup((x, torch.tensor(.01))) is not None
    mag = MagCachePredictionCache(threshold=.1, max_reuse=1, steps=6)
    for norm in (1., 1., None, 1.16):
        if norm is None:
            assert mag.lookup((x,)) is not None
        else:
            assert mag.lookup((x,)) is None
            mag.store((x,), (torch.tensor(norm),))
    assert mag.lookup((x,)) is not None


def test_component_residency_overrides(tmp_path, monkeypatch):
    from itertools import product
    import pytest
    from mirai.core.inference import session as runtime

    cfg = tmp_path / "policy.toml"
    from mirai.core.training.preview import preview
    monkeypatch.setattr(runtime, "resolve_inference_mode", lambda pipeline: "native")
    monkeypatch.setattr(preview, "run_native_denoise_loop", lambda **kw: (torch.zeros(1), []))
    monkeypatch.setattr(runtime, "decode_pipeline_media", lambda **kw: None)
    for name, stage in (("text_encoder", "stage_text_encoder_before_denoiser"), ("vae", "stage_vae_after_denoiser")):
        key = f"keep_{name}_resident"
        for staged, keep, override in product((False, True), repeat=3):
            _write_config(cfg)
            with cfg.open("a") as f:
                print("[inference]", f"{stage} = {str(staged).lower()}", f"{key} = {str(keep).lower()}", sep="\n", file=f)
            if staged and override:
                with pytest.raises(ValueError, match=key):
                    runtime.InferenceSession.from_config(str(cfg), **{key: override})
                continue
            session = runtime.InferenceSession.from_config(str(cfg), **{key: override})
            try:
                assert getattr(session, f"_resident_{name}") == override
                args = dict(prompt="test", out_path=tmp_path / "test.mp4", **_RUN_KW)
                session.generate(**args)
                if staged:
                    with pytest.raises(ValueError, match=key):
                        session.generate(**args, **{key: True})
                else:
                    session.generate(**args, **{key: not override})
                    assert getattr(session, f"_resident_{name}") != override
            finally:
                session.close()


def test_refiner_release_order(monkeypatch):
    import gc
    from mirai.core.models.lingbot_video.refiner import LingBotRefiner
    from mirai.core.models.magi2_preview.refiner import Magi2Refiner

    for cls in (LingBotRefiner, Magi2Refiner):
        refiner = object.__new__(cls)
        refiner._block_hook_handles = []
        refiner._block_swap_manager = None
        refiner._transformer = transformer = mock.Mock()
        calls = []
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(gc, "collect", lambda calls=calls, refiner=refiner: calls.append(("gc", refiner._transformer)))
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda calls=calls: calls.append(("empty", None)))
        refiner.release()
        transformer.to.assert_not_called()
        assert calls == [("gc", None), ("empty", None)]


def test_session_configures_magi_vae_tiles(tmp_path, monkeypatch):
    from mirai.core.inference.session import InferenceSession
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline, Magi2RuntimeOptions
    from mirai.core.models.testbed.sparse_moe import SparseMoETestPipeline

    pipe = object.__new__(Magi2PreviewPipeline)
    pipe.options = Magi2RuntimeOptions(config_path="")
    pipe._refine_settings = None
    monkeypatch.setattr(SparseMoETestPipeline, "configure_vae_tiling", pipe.configure_vae_tiling, raising=False)
    path = tmp_path / "tiling.toml"
    _write_config(path)
    with path.open("a") as f:
        print("[inference]\nvae_tiling = true\nvae_tile_size = 128\nvae_tile_stride = 96", file=f)
    session = InferenceSession.from_config(str(path), place_on_device=False)
    try:
        assert (pipe.options.vae_decode_tile_size, pipe.options.vae_decode_tile_overlap) == (8, 2)
    finally:
        session.close()


def test_dry_run_uses_residency_overrides(tmp_path, monkeypatch):
    import pytest

    infer = _load_module("mirai_infer_residency", "scripts/infer.py")
    cfg = tmp_path / "policy.toml"
    _write_config(cfg)
    with cfg.open("a") as f:
        print("[inference]\nstage_vae_after_denoiser = true\nkeep_vae_resident = true", file=f)
    argv = ["infer.py", "--config", str(cfg), "--dry-run"]
    monkeypatch.setattr(sys, "argv", [*argv, "--no-keep-vae-resident"])
    assert infer.main() == 0
    monkeypatch.setattr(sys, "argv", [*argv, "--keep-vae-resident"])
    with pytest.raises(ValueError, match="keep_vae_resident"):
        infer.main()


def test_cache_miss_does_not_clone_probe_and_final_step_is_dense(monkeypatch):
    from mirai.core.inference.diffusion_cache import TeaCachePredictionCache, build_prediction_cache

    x = torch.ones(4)
    cache = TeaCachePredictionCache(threshold=.1, max_reuse=3, steps=4)
    assert cache.lookup((x,)) is None
    cache.store((x,), (x,))
    with monkeypatch.context() as patch:
        clone = mock.Mock(side_effect=AssertionError("unexpected clone on miss"))
        patch.setattr(torch.Tensor, "clone", clone)
        assert cache.lookup((x * 2,)) is None
        clone.assert_not_called()

    config = SimpleNamespace(diffusion_cache_threshold=.1, diffusion_cache_max_reuse=3)
    cache = build_prediction_cache(config, steps=2)
    assert cache.lookup((x,)) is None
    cache.store((x,), (x,))
    assert cache.lookup((x,)) is None


def test_flow_step_host_schedule(monkeypatch):
    from mirai.core.inference.solvers.flow import EulerFlowSolver
    from mirai.core.inference.solvers.dmd import DMDStudentSolver, _ddim_ancestral_std

    for steps, start in ((4, 0), (20, 0), (50, 0), (20, 7), (8, 0)):
        student = steps == 8
        solver = DMDStudentSolver() if student else EulerFlowSolver(shift=3)
        solver.set_timesteps(steps)
        if start:
            solver.set_begin_index(start)
        sigmas = solver.timesteps.tolist() + [0.0]
        expected = actual = torch.linspace(-1, 1, 7)
        rng = torch.Generator().manual_seed(7)
        reference = torch.Generator().manual_seed(7)
        for t, s, end in zip(solver.timesteps, sigmas, sigmas[1:]):
            velocity = expected.sin()
            if student and s >= solver.HIGH_NOISE_THRESHOLD:
                u = torch.tensor(end)
                std = _ddim_ancestral_std(t, u, eta=solver.DDIM_ETA)
                expected = ((expected - t * velocity) * (1 - u)
                            + (expected + (1 - t) * velocity) * (u**2 - std**2).sqrt()
                            + std * torch.randn(7, generator=reference))
            else:
                expected = expected - velocity * (s - end)
            with monkeypatch.context() as spy:
                def forbid(*args):
                    raise AssertionError("scalar read during step")
                spy.setattr(torch.Tensor, "item", forbid)
                spy.setattr(torch.Tensor, "__float__", forbid)
                actual = solver.step(velocity, t, actual, generator=rng).prev_sample
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_session_rejects_unsupported_ring_flags(tmp_path):
    import pytest
    from mirai.core.inference.session import InferenceSession

    path = tmp_path / "config.toml"
    _write_config(path)
    session = InferenceSession.from_config(str(path), place_on_device=False)
    try:
        session.cfg.memory.packed_stream_backend = "io_uring"
        for flag in ("packed_stream_readv_slot_bank", "packed_stream_native_victim_select"):
            setattr(session.cfg.memory, flag, True)
            with pytest.raises(NotImplementedError, match=flag):
                session.generate(prompt="a cube", out_path=tmp_path / "sample.mp4", **_RUN_KW)
            setattr(session.cfg.memory, flag, False)
    finally:
        session.close()


def test_native_session_rejects_standalone_options():
    import pytest
    from mirai.config.schema import TrainingConfig
    from mirai.core.inference.session import _validate_native_inference_policies

    _validate_native_inference_policies(TrainingConfig().inference)
    for name, value in {
        "resident_first_enabled": True, "resident_first_max_dropped_mass": 0.1,
        "resident_first_min_score_ratio": 0.1, "picard_k2_enabled": True,
        "picard_k2_tol": 0.01, "picard_k2_max_iters": 4,
        "multi_seed_layer_reuse": True, "hybrid_relay_enabled": True,
        "hybrid_relay_sigma_switch": 0.3, "hybrid_relay_draft_provider": "draft",
        "lookahead_residual_mlp": True, "lookahead_residual_max_active_ratio": 0.2,
        "lookahead_residual_refresh_interval": 3,
    }.items():
        options = {name: value}
        if name == "hybrid_relay_enabled":
            options["hybrid_relay_draft_provider"] = "draft"
        cfg = TrainingConfig.from_dict({"inference": options})
        with pytest.raises(NotImplementedError, match=name):
            _validate_native_inference_policies(cfg.inference)
