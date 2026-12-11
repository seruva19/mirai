"""The 32 GiB hardware-profile configs state a runnable, self-consistent profile.

The assertions below are the profiles' requirements, not restatements of the
files: every example must survive the real loader and runtime validators, and
both training profiles must keep their bounded host-residency plans inside a
128 GiB machine.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from mirai.config.hardware_tiers import (
    resolve_tier,
)
from mirai.config.loader import load_config
from mirai.config.runtime_policy import (
    apply_runtime_policy,
    validate_cli_model_contract,
    validate_runtime_compatibility,
)
from mirai.core.builtins import register_builtin_components
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.vendors.magi2_preview.common.magi2_config import ModelConfig as Magi2ModelConfig

_ROOT = Path(__file__).resolve().parents[1]
_CONFIGS = _ROOT / "configs"

MAGI2_TRAIN = _CONFIGS / "magi2_preview" / "train_offload_32gb.toml"
MAGI2_INFER = _CONFIGS / "magi2_preview" / "inference_offload_32gb.toml"
MAGI2_TRAIN_EXPERIMENTAL = MAGI2_TRAIN.with_stem("train_offload_32gb_experimental")
MAGI2_INFER_EXPERIMENTAL = MAGI2_INFER.with_stem("inference_offload_32gb_experimental")
LINGBOT_TRAIN = _CONFIGS / "lingbot_video" / "train_nf4_32gb.toml"
LINGBOT_INFER = _CONFIGS / "lingbot_video" / "inference_nf4_32gb.toml"
LINGBOT_REFINER = _CONFIGS / "lingbot_video" / "inference_nf4_refiner_32gb.toml"

_TRAIN_CONFIGS = (MAGI2_TRAIN, MAGI2_TRAIN_EXPERIMENTAL, LINGBOT_TRAIN)
_INFER_CONFIGS = (MAGI2_INFER, MAGI2_INFER_EXPERIMENTAL, LINGBOT_INFER, LINGBOT_REFINER)
_ALL_CONFIGS = _TRAIN_CONFIGS + _INFER_CONFIGS

PROFILE_HOST_MEMORY_GIB = 128.0
MAGI2_PACKED_LOAD_PEAK_GIB = 68.0
# The profile's declared device: 32 GiB of VRAM.
PROFILE_DEVICE_MEMORY_GIB = 32.0


def _resolved(path: Path, *, entrypoint: str):
    register_builtin_components()
    config = load_config(path)
    validate_cli_model_contract(config, entrypoint=entrypoint)
    apply_runtime_policy(config, entrypoint=entrypoint)
    validate_runtime_compatibility(config, entrypoint=entrypoint)
    return config


class ThirtyTwoGibProfileConfigTests(unittest.TestCase):
    def test_every_profile_config_loads_and_validates(self) -> None:
        for path in _ALL_CONFIGS:
            with self.subTest(config=path.name):
                self.assertTrue(path.exists(), f"{path} is missing.")
                entrypoint = "train" if path in _TRAIN_CONFIGS else "infer"
                config = _resolved(path, entrypoint=entrypoint)
                self.assertIn(
                    config.model.type, {"magi2-preview", "lingbot-video"}
                )

    def test_training_profiles_pass_the_training_runtime_contract(self) -> None:
        for path in _TRAIN_CONFIGS:
            with self.subTest(config=path.name):
                config = _resolved(path, entrypoint="train")
                validate_training_runtime_config(config)

    def test_magi2_training_profile_packs_experts_with_bounded_prefetch(self) -> None:
        config = _resolved(MAGI2_TRAIN, entrypoint="train")
        self.assertEqual(config.model.attention_backend, "flex")
        self.assertFalse(config.model.hash_snapshot_contents)
        self.assertEqual(config.memory.frozen_weight_quantization, "nf4")
        self.assertEqual(
            config.memory.frozen_weight_quantization_strategy,
            "compressed_weights",
        )
        self.assertTrue(config.memory.quantize_experts_on_load)
        self.assertEqual(config.memory.weight_residency_strategy, "block_swap")
        self.assertGreater(config.training.blocks_to_swap, 0)
        self.assertLess(
            config.training.blocks_to_swap,
            int(Magi2ModelConfig().num_layers),
        )
        self.assertEqual(config.training.block_swap_mode, "async")
        self.assertEqual(config.memory.block_swap_prefetch_depth, 1)
        self.assertEqual(config.training.blocks_to_swap, 31)
        self.assertFalse(config.training.activation_cpu_offload)
        self.assertEqual(config.memory.expert_dequant_chunk_size, 512)
        self.assertEqual(config.memory.moe_expert_autograd, "segmented_recompute")
        self.assertEqual(config.memory.moe_activation_backend, "triton")

    def test_magi2_inference_profile_streams_every_block_asynchronously(self) -> None:
        config = _resolved(MAGI2_INFER, entrypoint="infer")
        self.assertEqual(config.memory.weight_residency_strategy, "block_swap")
        self.assertGreaterEqual(
            config.inference.blocks_to_swap,
            int(Magi2ModelConfig().num_layers),
        )
        self.assertEqual(config.inference.block_swap_mode, "async")

    def test_magi2_training_host_memory_keys_fit_a_128_gib_machine(self) -> None:
        memory = _resolved(MAGI2_TRAIN, entrypoint="train").memory
        self.assertGreater(memory.minimum_system_memory_gib, 0.0)
        self.assertLessEqual(
            MAGI2_PACKED_LOAD_PEAK_GIB
            + memory.minimum_system_memory_gib
            + memory.max_pinned_host_gib,
            PROFILE_HOST_MEMORY_GIB,
        )

    def test_magi2_training_shape_stays_inside_the_profile_budget(self) -> None:
        config = _resolved(MAGI2_TRAIN, entrypoint="train")
        self.assertEqual(config.training.batch_size, 1)
        self.assertEqual(config.training.gradient_checkpointing, "standard")
        self.assertEqual(config.adapter.type, "lora")
        self.assertEqual(config.adapter.target_preset, "attn_router")
        for frames in config.dataset.frame_buckets:
            # The native cache path trims video to 8n + 1 frames.
            self.assertEqual((int(frames) - 1) % 8, 0)
            self.assertEqual(int(frames), 33)
        self.assertEqual(config.dataset.bucket_resolutions, ["512x512"])

    def test_magi2_inference_never_co_resides_auxiliary_models(self) -> None:
        config = _resolved(MAGI2_INFER, entrypoint="infer")
        self.assertFalse(config.inference.keep_text_encoder_resident)
        self.assertFalse(config.inference.keep_vae_resident)
        self.assertEqual(config.inference.cfg_mode, "batched")
        self.assertTrue(config.inference.stage_text_encoder_before_denoiser)
        self.assertEqual(config.inference.text_encoder_weight_quantization, "int8")
        self.assertEqual(
            config.inference.blocks_to_swap,
            int(Magi2ModelConfig().num_layers),
        )
        self.assertEqual(config.inference.block_swap_mode, "async")
        self.assertEqual(config.memory.frozen_weight_quantization, "nf4")
        self.assertEqual(config.memory.moe_activation_backend, "triton")
        self.assertEqual(config.memory.cuda_memory_fraction, 1.0)

    def test_magi2_experimental_profiles_select_grouped_routed_execution(self) -> None:
        from mirai.core.models.magi2_preview.grouped_moe import resolve_magi2_moe_execution
        from mirai.core.moe.runtime.specs import MoEOptimizationPolicy

        for path, entrypoint in (
            (MAGI2_TRAIN_EXPERIMENTAL, "train"),
            (MAGI2_INFER_EXPERIMENTAL, "infer"),
        ):
            with self.subTest(entrypoint=entrypoint):
                cfg = _resolved(path, entrypoint=entrypoint)
                policy = MoEOptimizationPolicy.from_memory_config(cfg.memory)
                plan = resolve_magi2_moe_execution(policy, quantized_experts=True)
                self.assertEqual(plan.routed_gemm, "triton")
                self.assertEqual(cfg.memory.block_swap_transfer_strategy, "flat_ring")
                self.assertEqual(cfg.memory.block_swap_prefetch_depth, 1)
        cfg = _resolved(MAGI2_INFER_EXPERIMENTAL, entrypoint="infer")
        self.assertEqual(int(Magi2ModelConfig().num_layers) - cfg.inference.blocks_to_swap, 3)
        self.assertEqual(cfg.inference.cfg_mode, "batched")
        self.assertEqual(cfg.inference.expert_feature_cache, "branch")
        self.assertEqual(cfg.inference.expert_feature_cache_max_reuse_span, 1)
        self.assertEqual(cfg.inference.expert_feature_cache_slots, 1)

    def test_lingbot_training_profile_uses_bounded_async_residency(self) -> None:
        config = _resolved(LINGBOT_TRAIN, entrypoint="train")
        self.assertEqual(config.memory.frozen_weight_quantization, "nf4")
        self.assertEqual(
            config.memory.frozen_weight_quantization_strategy,
            "compressed_weights",
        )
        self.assertTrue(config.memory.quantize_experts_on_load)
        self.assertEqual(config.optimizer.type, "paged_adamw_8bit")
        self.assertFalse(config.optimizer.allow_fallback)
        self.assertEqual(config.training.gradient_checkpointing, "aggressive")
        self.assertEqual(config.memory.weight_residency_strategy, "block_swap")
        self.assertEqual(config.training.blocks_to_swap, 20)
        self.assertEqual(config.training.block_swap_mode, "async")
        self.assertEqual(config.memory.block_swap_prefetch_depth, 1)
        self.assertEqual(config.memory.block_residency_planner, "phase_aware")
        self.assertEqual(config.memory.block_swap_transfer_strategy, "flat_ring")
        self.assertEqual(config.memory.expert_dequant_chunk_size, 32)
        self.assertLessEqual(
            config.memory.max_pinned_host_gib
            + config.memory.minimum_system_memory_gib,
            PROFILE_HOST_MEMORY_GIB,
        )
        self.assertLessEqual(config.memory.cuda_memory_fraction, 0.95)

    def test_lingbot_inference_profile_is_compressed_and_resident(self) -> None:
        config = _resolved(LINGBOT_INFER, entrypoint="infer")
        self.assertEqual(config.memory.frozen_weight_quantization, "nf4")
        self.assertEqual(
            config.memory.frozen_weight_quantization_strategy,
            "compressed_weights",
        )
        self.assertTrue(config.memory.quantize_experts_on_load)
        self.assertEqual(config.memory.weight_residency_strategy, "disabled")
        self.assertEqual(config.training.blocks_to_swap, 0)
        self.assertEqual(config.training.block_swap_mode, "sync")

    def test_lingbot_inference_releases_auxiliary_models_between_phases(self) -> None:
        config = _resolved(LINGBOT_INFER, entrypoint="infer")
        self.assertFalse(config.inference.keep_text_encoder_resident)
        self.assertFalse(config.inference.keep_vae_resident)

    def test_lingbot_refiner_profile_bounds_1080p_vae_and_refiner_weights(self) -> None:
        config = _resolved(LINGBOT_REFINER, entrypoint="infer")
        self.assertTrue(config.inference.vae_tiling)
        self.assertEqual(config.inference.vae_tile_size, 480)
        self.assertEqual(config.inference.vae_tile_stride, 384)
        self.assertEqual(config.memory.frozen_weight_quantization, "nf4")
        self.assertEqual(config.memory.refiner_frozen_weight_quantization, "nf4")
        self.assertEqual(config.memory.expert_dequant_chunk_size, 16)
        self.assertEqual(config.model.params.moe_reorder_backend, "triton_pack")
        self.assertEqual(config.model.params.moe_restore_backend, "triton")

    def test_lingbot_inference_uses_the_measured_chunk_and_kernel_profile(self) -> None:
        config = _resolved(LINGBOT_INFER, entrypoint="infer")
        self.assertEqual(config.memory.expert_dequant_chunk_size, 16)
        self.assertEqual(config.model.params.moe_pad_backend, "vectorized")
        self.assertEqual(config.model.params.moe_reorder_backend, "triton_pack")
        self.assertEqual(config.model.params.moe_restore_backend, "triton")

    def test_profiles_do_not_delegate_to_the_tier_table(self) -> None:
        """A named hardware profile states its own keys explicitly.

        Even when a matching tier exists in hardware_tiers.toml (including
        SM120 32 GiB devices), the shipped hardware profile configs leave
        `hardware_policy = "disabled"` and state explicit values.
        """

        tier = resolve_tier(profile=((12, 0), PROFILE_DEVICE_MEMORY_GIB))
        self.assertIsNotNone(tier)
        assert tier is not None
        self.assertEqual(tier["name"], "sm120_vram_le_32_gib")
        for path in _ALL_CONFIGS:
            with self.subTest(config=path.name):
                entrypoint = "train" if path in _TRAIN_CONFIGS else "infer"
                config = _resolved(path, entrypoint=entrypoint)
                self.assertEqual(config.memory.hardware_policy, "disabled")


if __name__ == "__main__":
    unittest.main()
