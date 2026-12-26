"""Release profile coverage, configured memory limits and device tier boundaries."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import torch

from mirai.config.hardware_tiers import resolve_tier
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

MAGI2_TRAIN = _CONFIGS / "magi2_preview" / "train_offload_32gb_96gb_ram.toml"
MAGI2_INFER = _CONFIGS / "magi2_preview" / "inference_offload_32gb_96gb_ram.toml"
MAGI2_NVFP4_32 = MAGI2_INFER.with_name("inference_nvfp4_disk_stream_32gb_96gb_ram.toml")
LINGBOT_TRAIN = _CONFIGS / "lingbot_video" / "train_nf4_32gb_96gb_ram.toml"
LINGBOT_INFER = _CONFIGS / "lingbot_video" / "inference_nf4_32gb_96gb_ram.toml"
LINGBOT_REFINER = _CONFIGS / "lingbot_video" / "inference_nf4_refiner_32gb_96gb_ram.toml"

_ALL_CONFIGS = sorted(_CONFIGS.glob("*/*.toml"))
_TRAIN_CONFIGS = [path for path in _ALL_CONFIGS if path.name.startswith("train")]


def _resolved(path: Path, *, entrypoint: str):
    register_builtin_components()
    config = load_config(path)
    validate_cli_model_contract(config, entrypoint=entrypoint)
    apply_runtime_policy(config, entrypoint=entrypoint)
    validate_runtime_compatibility(config, entrypoint=entrypoint)
    return config


class ReleaseProfileConfigTests(unittest.TestCase):
    def test_magi2_pingpong_inference_profiles(self):
        for vram, ram, resident, host in ((32, 96, 5, None), (24, 96, 0, None), (24, 64, 0, 12)):
            path = MAGI2_INFER.with_name(f"inference_nvfp4_pingpong_{vram}gb_{ram}gb_ram.toml")
            with self.subTest(path=path):
                config = _resolved(path, entrypoint="infer")
                memory = config.memory
                self.assertEqual(memory.weight_residency_strategy, "layer_pingpong")
                self.assertEqual(memory.packed_vram_resident_layers, resident)
                self.assertEqual(memory.packed_pinned_host_layers, host)
                self.assertEqual(memory.packed_host_ring_slots, 2)
                self.assertEqual(config.inference.blocks_to_swap, 0)
                self.assertTrue(config.model.params.family_params["expert_fused_fp4"])
                self.assertTrue(config.model.params.family_params["expert_nvfp4_native_layout"])

    def test_magi2_disk_training_chunk(self):
        path = MAGI2_TRAIN.with_name("train_nf4_disk_stream_24gb_64gb_ram.toml")
        self.assertEqual(_resolved(path, entrypoint="train").memory.expert_dequant_chunk_size, 512)

    def test_magi2_hybrid_session_residency(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from mirai.core.inference import session
        from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

        def build(pipeline):
            model = torch.nn.Module()
            model.block = torch.nn.Module()
            model.block.layers = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(36))
            model.requires_grad_(False)
            pipeline._resolved_packed_vram_resident_layers = pipeline._packed_vram_resident_layers
            arch = SimpleNamespace(moe_config=SimpleNamespace(num_experts=3, top_k=1))
            return SimpleNamespace(arch_config=arch), model, None

        for path in (MAGI2_NVFP4_32, MAGI2_INFER.with_name("inference_nvfp4_disk_stream_24gb_64gb_ram.toml")):
            with (
                self.subTest(path=path),
                patch("mirai.core.training.runtime.cli.validate_native_backend_availability"),
                patch("mirai.core.training.trainer.validate_native_backend_availability"),
                patch.object(Magi2PreviewPipeline, "_build_model", build),
                patch.object(Magi2PreviewPipeline, "set_adapter_config",
                             lambda pipe, cfg: setattr(pipe, "_adapter_configured", True)),
                patch.object(Magi2PreviewPipeline, "_attach_moe_execution"),
                patch.object(Magi2PreviewPipeline, "enable_quantized_frozen_weights"),
            ):
                result = session.InferenceSession.from_config(str(path), place_on_device=False)
                self.assertFalse(result.pipeline._residency_request.enabled)
                self.assertIsNone(result.pipeline._block_swap_manager)
                result.close()
                cfg = _resolved(path, entrypoint="infer")
                cfg.inference.blocks_to_swap = 36
                with patch.object(session, "load_runtime_config", return_value=(cfg, [])):
                    with self.assertRaisesRegex(ValueError, "Hybrid packed VRAM"):
                        session.InferenceSession.from_config(str(path), place_on_device=False)

    def test_magi2_packed_inference_profiles(self) -> None:
        for path, quant, swaps, layers, cache, chunk in (
            (MAGI2_INFER.with_name("inference_nvfp4_80gb_fast.toml"), "nvfp4", 0, 0, 0, 512),
            (MAGI2_NVFP4_32, "nvfp4", 0, 10, 44, 512),
            (MAGI2_INFER.with_name("inference_nvfp4_disk_stream_24gb_64gb_ram.toml"), "nvfp4", 0, 5, 32, 256),
            (MAGI2_INFER.with_name("inference_nf4_disk_stream_24gb_64gb_ram.toml"), "nf4", 24, 11, 30, 128),
        ):
            with self.subTest(config=path.name):
                config = _resolved(path, entrypoint="infer")
                memory = config.memory
                self.assertEqual(config.inference.blocks_to_swap, swaps)
                self.assertEqual(memory.frozen_weight_quantization, quant)
                self.assertEqual(memory.frozen_weight_quantization_strategy, "compressed_weights")
                self.assertEqual(memory.frozen_weight_packed_state_path, f"./models/magi2-preview-{quant}")
                self.assertEqual(memory.moe_kernel_backend, "grouped")
                self.assertEqual(memory.expert_weight_access, "chunked_dequant")
                self.assertEqual(memory.expert_dequant_chunk_size, chunk)
                self.assertEqual(memory.moe_activation_backend, "triton")
                self.assertEqual(memory.packed_vram_resident_layers, layers)
                self.assertEqual(memory.packed_stream_cache_gib, cache)
                if not cache:
                    self.assertEqual(memory.weight_residency_strategy, "disabled")
                    family = config.model.params.family_params
                    self.assertTrue(family["expert_nvfp4_native_layout"])
                    self.assertTrue(family["expert_fused_fp4"])
                    continue
                self.assertEqual(memory.weight_residency_strategy, "stream_disk")
                self.assertEqual(memory.stream_disk_keep_blocks_resident, swaps == 0)
                self.assertLessEqual(layers, 54 - swaps)
                self.assertEqual(memory.block_residency_priority, "index")
                self.assertFalse(memory.block_swap_adaptive_budget)
                self.assertEqual(memory.packed_stream_backend, "direct_io")
                self.assertEqual(memory.packed_stream_cache_eviction, "static_pin")
                self.assertTrue(memory.packed_stream_share_host_runs)
                self.assertTrue(memory.packed_stream_zero_copy_reads)
                self.assertTrue(memory.packed_stream_cuda_batch_copy)
                self.assertTrue(memory.packed_stream_write_combined_staging)

    def test_sm120_capacity_boundary(self) -> None:
        for minor in range(10):
            for gib in (24.0, 31.999, 32.0, 32.001, 96.0):
                with self.subTest(minor=minor, gib=gib):
                    tier = resolve_tier(profile=((12, minor), gib))
                    assert tier is not None
                    expected = "sm120_vram_le_32_gib" if gib <= 32 else "sm120_vram_gt_32_gib"
                    self.assertEqual(tier["name"], expected)
        for capability in ((11, 9), (12, 10)):
            self.assertIsNone(resolve_tier(profile=(capability, 32.0)))

    def test_release_profile_filename_tiers_configured_caps_and_reserve_bounds(self) -> None:
        coverage = set()
        for path in _ALL_CONFIGS:
            with self.subTest(config=path):
                entrypoint = "train" if path in _TRAIN_CONFIGS else "infer"
                config = _resolved(path, entrypoint=entrypoint)
                self.assertEqual(config.model.type, path.parent.name.replace("_", "-"))
                header = path.read_text(encoding="utf-8").splitlines()[0]
                self.assertTrue(header.startswith("# Training" if entrypoint == "train" else "# Inference"))
                self.assertRegex(header, r"measured|target")
                memory = config.memory
                if config.model.type == "magi2-preview":
                    self.assertEqual(config.model.params.family_params["audio_tokens"], -1)
                reserve = memory.minimum_system_memory_gib
                if path.parent.name == "magi2_preview" and path.name in (
                    "train_offload.toml", "inference_offload.toml"
                ):
                    self.assertEqual(reserve, 384.0)
                    self.assertIn("384 GiB free RAM reserve plus model and runtime allocations", header)
                    continue
                for tier, ram, hardware in (
                    (24, 96, "24 GiB VRAM / 96 GiB RAM"),
                    (24, 64, "24 GiB VRAM / 64 GiB RAM"),
                    (32, 96, "32 GiB VRAM / 96 GiB RAM"),
                    (80, 160, "80–96 GiB VRAM / 160+ GiB RAM"),
                ):
                    if hardware in header:
                        coverage.add((path.parent.name, entrypoint, tier))
                        break
                else:
                    self.fail(f"Unknown hardware tier in {header}")
                if "gb_" in path.stem:
                    suffix = "_80gb_fast" if tier == 80 else f"_{tier}gb_{ram}gb_ram"
                    self.assertTrue(path.stem.endswith(suffix), f"{path.name} conflicts with {header}")
                # Configured caps and free RAM reserves cannot establish peak host RSS or VRAM.
                self.assertGreaterEqual(reserve, 0.0)
                self.assertLess(reserve, ram)
                if tier == 80:
                    phase = config.training if entrypoint == "train" else config.inference
                    if config.model.type == "vidu-s3":
                        self.assertLess(phase.blocks_to_swap, 15)
                    else:
                        self.assertEqual(memory.weight_residency_strategy, "disabled")
                        self.assertEqual(phase.blocks_to_swap, 0)
                    continue
                configured_total = (
                    reserve
                    + memory.max_pinned_host_gib
                    + memory.packed_stream_cache_gib
                )
                limit = 60 if tier == 24 else 85
                if memory.weight_residency_strategy == "stream_disk":
                    if tier == 32:
                        # The resident-block NVFP4 profile budgets 44 GiB of cache
                        # plus 16 GiB pinned and an 8 GiB free RAM reserve.
                        limit = 68 if path == MAGI2_NVFP4_32 else 48
                    if config.model.type == "magi2-preview":
                        self.assertTrue(memory.frozen_weight_packed_state_path)
                        self.assertEqual(memory.packed_state_preload, "off")
                elif config.model.type == "magi2-preview":
                    self.assertEqual(reserve, 12.0)
                    self.assertEqual(memory.max_pinned_host_gib, 4.0)
                    limit = 17
                self.assertLessEqual(configured_total, limit)
        for family in ("agnes_video", "lingbot_video", "magi2_preview", "vidu_s3"):
            for mode in ("train", "infer"):
                for tier in (24, 32, 80):
                    self.assertIn((family, mode, tier), coverage)

    def test_training_profiles_pass_the_training_runtime_contract(self) -> None:
        for path in _TRAIN_CONFIGS:
            with self.subTest(config=path):
                config = _resolved(path, entrypoint="train")
                if config.memory.moe_kernel_backend == "w4a8_int8":
                    unavailable = []
                    if not torch.cuda.is_available():
                        unavailable.append("CUDA")
                    if importlib.util.find_spec("triton") is None:
                        unavailable.append("Triton")
                    if unavailable:
                        with self.assertRaises(ValueError) as error:
                            validate_training_runtime_config(config)
                        self.assertEqual(
                            str(error.exception).splitlines()[1:],
                            [f"- memory.moe_kernel_backend='w4a8_int8' requires {dep}."
                             for dep in unavailable],
                        )
                        continue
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

    def test_magi2_training_profile_shape_and_checkpointing(self) -> None:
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
            85.0,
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
        for path in _ALL_CONFIGS:
            with self.subTest(config=path.name):
                entrypoint = "train" if path in _TRAIN_CONFIGS else "infer"
                config = _resolved(path, entrypoint=entrypoint)
                self.assertEqual(config.memory.hardware_policy, "disabled")


if __name__ == "__main__":
    unittest.main()
