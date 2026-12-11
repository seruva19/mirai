from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mirai.config.runtime_policy import (
    has_available_sparse_moe_backend,
    is_supported_sparse_moe_model_type,
    runtime_policy_summary,
    shared_inference_model_constructor,
    validate_cli_model_contract,
    validate_native_backend_availability,
    validate_runtime_compatibility,
)
from mirai.config.schema import (
    ModelConfig,
    ModelParams,
    StrategyConfig,
    TrainingConfig,
    TrainingSection,
)
from mirai.core.models.providers import (
    ModelFamilyProvider,
    ModelFamilyProviderRegistry,
    register_model_family_provider,
)


class RuntimePolicyTests(unittest.TestCase):
    def _cfg(self, model_type: str, *, variant: str = "scratch") -> TrainingConfig:
        return TrainingConfig(
            preset=None,
            model=ModelConfig(
                type=model_type,
                path="./models/moe",
                dtype="bf16",
                attention_backend="auto",
                params=ModelParams(
                    variant=variant,
                    flow_shift=3.0,
                    strict_native_assets=False,
                    latent_channels=1,
                    num_experts=4,
                    experts_per_token=2,
                    shared_experts=1,
                    hidden_size=16,
                    num_layers=1,
                    attention_heads=4,
                ),
            ),
            strategy=StrategyConfig(type="text_to_video", params={}),
            training=TrainingSection(seed=1, batch_size=1),
        )

    @staticmethod
    def _inference_only_model_type() -> str:
        key = "inference-only-runtime-policy-test"
        if not ModelFamilyProviderRegistry.has(key):
            register_model_family_provider(
                key,
                ModelFamilyProvider(
                    model_type=key,
                    native=True,
                    sparse_moe=True,
                    supports_training=False,
                ),
            )
        return key

    def test_sparse_moe_models_are_supported(self) -> None:
        self.assertTrue(is_supported_sparse_moe_model_type("lingbot-video"))
        self.assertTrue(is_supported_sparse_moe_model_type("sparse_moe_test"))

    def test_only_integrated_backends_are_available(self) -> None:
        self.assertTrue(has_available_sparse_moe_backend("lingbot-video"))
        self.assertTrue(has_available_sparse_moe_backend("sparse_moe_test"))

    def test_runtime_policy_summary_marks_lingbot_video_as_sparse_moe(self) -> None:
        cfg = self._cfg("lingbot-video", variant="tiny-video")
        cfg.model.params.denoiser_subfolder = "refiner"
        summary = runtime_policy_summary(cfg)

        self.assertEqual(summary["model_type"], "lingbot-video")
        self.assertEqual(summary["model_variant"], "tiny-video")
        self.assertEqual(summary["denoiser_subfolder"], "refiner")
        self.assertTrue(summary["registered_provider"])
        self.assertTrue(summary["native_model"])
        self.assertTrue(summary["sparse_moe_model"])
        self.assertTrue(summary["runtime_backend_available"])

    def test_runtime_compatibility_accepts_sparse_moe_models(self) -> None:
        validate_runtime_compatibility(
            self._cfg("lingbot-video", variant="tiny-video"),
            entrypoint="unit",
        )
        validate_runtime_compatibility(
            self._cfg("sparse_moe_test", variant="tiny-video"),
            entrypoint="unit",
        )

    def test_caption_formats_are_owned_by_the_model_provider(self) -> None:
        lingbot = self._cfg("lingbot-video", variant="tiny-video")
        lingbot.dataset.caption_format = "lingbot_json"
        validate_runtime_compatibility(lingbot, entrypoint="unit")

        testbed = self._cfg("sparse_moe_test", variant="tiny-video")
        testbed.dataset.caption_format = "lingbot_json"
        with self.assertRaisesRegex(ValueError, "does not support dataset caption format"):
            validate_runtime_compatibility(testbed, entrypoint="unit")

    def test_non_video_moe_name_is_not_supported(self) -> None:
        self.assertFalse(is_supported_sparse_moe_model_type("image-moe-model"))
        self.assertFalse(is_supported_sparse_moe_model_type("toy_moe_dit"))

    def test_cli_contract_rejects_unknown_model(self) -> None:
        cfg = self._cfg("unknown-model")
        with self.assertRaisesRegex(ValueError, "not a registered sparse-MoE"):
            validate_cli_model_contract(
                cfg,
                entrypoint="unit",
            )

    def test_cli_contract_rejects_registered_native_non_sparse_model(self) -> None:
        register_model_family_provider(
            "plain-native-test",
            ModelFamilyProvider(model_type="plain-native-test", native=True, sparse_moe=False),
        )
        with self.assertRaisesRegex(ValueError, "not a sparse-MoE diffusion model"):
            validate_cli_model_contract(
                self._cfg("plain-native-test"),
                entrypoint="unit",
            )

    def test_inference_only_provider_uses_an_inference_operation_allowlist(self) -> None:
        cfg = self._cfg(self._inference_only_model_type())
        for entrypoint in ("infer", "inference", "eval-generate", "EVAL_GENERATE", " inference "):
            with self.subTest(entrypoint=entrypoint):
                validate_runtime_compatibility(cfg, entrypoint=entrypoint)

        for entrypoint in (
            "train",
            "train-lora",
            "train_lora",
            "trainer",
            "training",
            "dry-run",
            "dryrun",
            "dry-run-check",
            "cache",
            "calibrate",
            "calibrate-router",
            "eval",
            "",
            "unknown",
        ):
            with self.subTest(entrypoint=entrypoint):
                with self.assertRaisesRegex(ValueError, "inference-only"):
                    validate_runtime_compatibility(cfg, entrypoint=entrypoint)

    def test_inference_only_training_contract_fails_before_runtime_setup(self) -> None:
        import mirai.core.training.runtime.contract as contract_module

        cfg = self._cfg(self._inference_only_model_type())
        with mock.patch.object(
            contract_module.CompilationPolicy,
            "from_training_config",
        ) as runtime_setup:
            with self.assertRaisesRegex(ValueError, "does not support training"):
                contract_module.validate_training_runtime_config(cfg)
        runtime_setup.assert_not_called()

    def test_inference_only_training_session_fails_before_dataset_caching(self) -> None:
        from mirai.core.training.lifecycle.training_session import create_training_session

        cfg = self._cfg(self._inference_only_model_type())
        with mock.patch(
            "mirai.core.training.lifecycle.training_session.ensure_cache_artifacts_for_training"
        ) as ensure_cache:
            with self.assertRaisesRegex(ValueError, "does not support training"):
                create_training_session(
                    config=cfg,
                    config_path="config.toml",
                    runtime_policy_notes=[],
                    output_dir="unused",
                )
        ensure_cache.assert_not_called()

    def test_scoped_inference_constructor_does_not_open_training_entrypoints(self) -> None:
        cfg = self._cfg(self._inference_only_model_type())
        with self.assertRaisesRegex(ValueError, "inference-only"):
            validate_runtime_compatibility(cfg, entrypoint="trainer")
        with shared_inference_model_constructor(entrypoint="infer"):
            validate_runtime_compatibility(cfg, entrypoint="trainer")
        with self.assertRaisesRegex(ValueError, "inference-only"):
            validate_runtime_compatibility(cfg, entrypoint="trainer")

    def test_inference_session_scopes_shared_constructor_for_inference_only_family(self) -> None:
        import mirai.core.inference.session as session_module

        class _Pipeline:
            def eval(self) -> None:
                return None

            def set_lora_scale(self, scale: float) -> None:
                _ = scale

            def has_native_inference(self) -> bool:
                return True

            def set_text_encoder_weight_quantization(self, mode: str) -> None:
                _ = mode

        class _Trainer:
            def __init__(self, cfg: TrainingConfig) -> None:
                validate_runtime_compatibility(cfg, entrypoint="trainer")
                self.pipeline = _Pipeline()

        key = self._inference_only_model_type()
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.toml"
            config_path.write_text(
                f'[model]\ntype = "{key}"\npath = "./models/inference-only"\n',
                encoding="utf-8",
            )
            with mock.patch.object(session_module, "Trainer", _Trainer):
                session = session_module.InferenceSession.from_config(
                    str(config_path),
                    place_on_device=False,
                )
            session.close()
        self.assertEqual(session.cfg.model.type, key)

    def test_backend_availability_rejects_unknown_models(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a registered sparse-MoE"):
            validate_native_backend_availability(
                self._cfg("unknown-model"),
                entrypoint="unit",
            )

    def test_hardware_tiers_match_sm120_le_and_gt_32_gib(self) -> None:
        from mirai.config.hardware_tiers import (
            resolve_hardware_memory_plan,
            resolve_tier,
        )
        from mirai.config.schema import MemoryConfig

        tier_32 = resolve_tier(profile=((12, 0), 32.0))
        self.assertIsNotNone(tier_32)
        assert tier_32 is not None
        self.assertEqual(tier_32["name"], "sm120_vram_le_32_gib")
        self.assertEqual(tier_32["expert_dequant_chunk_size"], 16)

        tier_24 = resolve_tier(profile=((12, 9), 24.0))
        self.assertIsNotNone(tier_24)
        assert tier_24 is not None
        self.assertEqual(tier_24["name"], "sm120_vram_le_32_gib")

        tier_96 = resolve_tier(profile=((12, 0), 96.0))
        self.assertIsNotNone(tier_96)
        assert tier_96 is not None
        self.assertEqual(tier_96["name"], "sm120_vram_gt_32_gib")
        self.assertEqual(tier_96["expert_dequant_chunk_size"], 16)

        self.assertIsNone(resolve_tier(profile=((7, 5), 24.0)))

        plan_32 = resolve_hardware_memory_plan(
            MemoryConfig(hardware_policy="tiered", frozen_weight_quantization="int8"),
            profile=((12, 0), 31.8),
        )
        self.assertIsNotNone(plan_32)
        assert plan_32 is not None
        self.assertEqual(plan_32.tier_name, "sm120_vram_le_32_gib")
        self.assertAlmostEqual(plan_32.device_residency_budget_gib, 31.8 * 0.75, places=4)
        self.assertAlmostEqual(plan_32.expert_device_cache_gib, 2.0, places=4)

        plan_96 = resolve_hardware_memory_plan(
            MemoryConfig(hardware_policy="tiered", frozen_weight_quantization="int8"),
            profile=((12, 0), 96.0),
        )
        self.assertIsNotNone(plan_96)
        assert plan_96 is not None
        self.assertEqual(plan_96.tier_name, "sm120_vram_gt_32_gib")
        self.assertAlmostEqual(plan_96.device_residency_budget_gib, 96.0 * 0.80, places=4)
        self.assertAlmostEqual(plan_96.expert_device_cache_gib, 8.0, places=4)


if __name__ == "__main__":
    unittest.main()
