from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from mirai.config.loader import load_config
from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.training.runtime.contract import validate_training_runtime_config


_REPO_ROOT = Path(__file__).resolve().parents[1]
_BENCHMARK_MODULE = None


def _load_benchmark_module():
    global _BENCHMARK_MODULE
    if _BENCHMARK_MODULE is not None:
        return _BENCHMARK_MODULE
    benchmark_path = _REPO_ROOT / "scripts" / "tools" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("mirai_benchmark_tool", benchmark_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {benchmark_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _BENCHMARK_MODULE = module
    return module


class ConfigTests(unittest.TestCase):
    def test_typed_memory_compile_options_preserve_values_and_defaults(self) -> None:
        defaults = TrainingConfig.from_dict({})
        self.assertIs(defaults.memory.pytorch_grouped_mm_dw, False)
        self.assertIs(defaults.memory.pytorch_scaled_addmm, False)
        self.assertEqual(defaults.memory.cudagraph_partition_memory_budget, 0)

        cfg = TrainingConfig.from_dict(
            {
                "memory": {
                    "pytorch_grouped_mm_dw": True,
                    "pytorch_scaled_addmm": False,
                    "cudagraph_partition_memory_budget": 128,
                }
            }
        )
        self.assertIs(cfg.memory.pytorch_grouped_mm_dw, True)
        self.assertIs(cfg.memory.pytorch_scaled_addmm, False)
        self.assertEqual(cfg.memory.cudagraph_partition_memory_budget, 128)

    def test_typed_memory_compile_options_reject_coercions(self) -> None:
        invalid_values = (
            ("pytorch_grouped_mm_dw", "false"),
            ("pytorch_grouped_mm_dw", 1),
            ("pytorch_scaled_addmm", "false"),
            ("pytorch_scaled_addmm", 0),
            ("cudagraph_partition_memory_budget", 1.5),
            ("cudagraph_partition_memory_budget", True),
            ("cudagraph_partition_memory_budget", -1),
            ("cudagraph_partition_memory_budget", "128"),
        )
        for key, value in invalid_values:
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(ConfigError, key):
                    TrainingConfig.from_dict({"memory": {key: value}})

    def test_inference_audio_source_is_typed_and_task_scoped(self) -> None:
        cfg = TrainingConfig.from_dict(
            {"inference": {"task": "a2v", "input_audio": "voice.wav"}}
        )
        self.assertEqual(cfg.inference.task, "audio_to_video")
        self.assertEqual(cfg.inference.input_audio, "voice.wav")
        with self.assertRaisesRegex(ConfigError, "supported only"):
            TrainingConfig.from_dict(
                {"inference": {"task": "t2v", "input_audio": "voice.wav"}}
            )
        with self.assertRaisesRegex(ConfigError, "path string"):
            TrainingConfig.from_dict(
                {"inference": {"task": "a2v", "input_audio": 3}}
            )

    def test_spade_mass_target_is_explicit_and_scoped(self) -> None:
        self.assertEqual(TrainingConfig.from_dict({}).inference.spade_mass_target, 0)
        options = {"sparse_attention_mode": "spade", "spade_mass_target": 0.9}
        self.assertEqual(TrainingConfig.from_dict({"inference": options}).inference.spade_mass_target, 0.9)
        for change in ({"spade_mass_target": True}, {"spade_mass_target": 1.1},
                       {"sparse_attention_mode": "hva"}, {"sparse_attention_selector": "park"}):
            with self.assertRaisesRegex(ConfigError, "spade_mass_target"):
                TrainingConfig.from_dict({"inference": {**options, **change}})

    def test_hva_anchor_backend_is_explicit_and_hva_scoped(self) -> None:
        self.assertEqual(TrainingConfig.from_dict({}).inference.hva_anchor_backend, "torch")
        cfg = TrainingConfig.from_dict(
            {
                "inference": {
                    "sparse_attention_mode": "hva",
                    "hva_anchor_backend": "triton",
                }
            }
        )
        self.assertEqual(cfg.inference.hva_anchor_backend, "triton")

        for value in ("hva_triton", "TRITON", "torch ", None):
            with self.subTest(hva_anchor_backend=value):
                with self.assertRaisesRegex(ConfigError, "hva_anchor_backend"):
                    TrainingConfig.from_dict(
                        {"inference": {"hva_anchor_backend": value}}
                    )
        with self.assertRaisesRegex(ConfigError, "requires sparse_attention_mode='hva'"):
            TrainingConfig.from_dict(
                {"inference": {"hva_anchor_backend": "triton"}}
            )
        with self.assertRaisesRegex(ConfigError, "sparse_attention_selector='none'"):
            TrainingConfig.from_dict(
                {
                    "inference": {
                        "sparse_attention_mode": "hva",
                        "sparse_attention_selector": "park",
                        "hva_anchor_backend": "triton",
                    }
                }
            )
        with self.assertRaisesRegex(ConfigError, "Invalid inference sparse-attention mode"):
            TrainingConfig.from_dict(
                {"inference": {"sparse_attention_mode": "hva_triton"}}
            )

    def test_explicit_default_family_uses_provider_owned_defaults(self) -> None:
        cfg = load_config(self._write('[model]\ntype = "lingbot-video"\n'))
        self.assertEqual(cfg.model.path, "./models/lingbot_video")
        self.assertEqual(cfg.model.params.variant, "lingbot-video-moe-30b-a3b")
        self.assertTrue(cfg.model.params.strict_native_assets)
        self.assertEqual(cfg.model.params.latent_channels, 16)
        self.assertEqual(cfg.model.params.hidden_size, 2048)
        self.assertEqual(cfg.model.params.num_layers, 48)
        self.assertEqual(cfg.model.params.attention_heads, 16)
        self.assertEqual(cfg.model.params.patch_size, 2)
        self.assertEqual(cfg.model.params.num_experts, 128)
        self.assertEqual(cfg.model.params.experts_per_token, 8)
        self.assertEqual(cfg.model.params.shared_experts, 1)

    def test_custom_provider_params_are_preserved_without_lingbot_defaults(self) -> None:
        cfg = TrainingConfig.from_dict(
            {
                "model": {
                    "type": "external_family",
                    "params": {"family_params": {"width": 24, "activation": "gelu"}},
                }
            }
        )
        self.assertEqual(
            cfg.model.params.family_params,
            {"width": 24, "activation": "gelu"},
        )
        self.assertEqual(cfg.model.path, "")
        self.assertEqual(cfg.model.params.variant, "")
        self.assertFalse(cfg.model.params.strict_native_assets)

    def test_invalid_model_dtype_is_rejected_in_schema(self) -> None:
        with self.assertRaisesRegex(ConfigError, "model.dtype must be one of"):
            TrainingConfig.from_dict({"model": {"dtype": "bf61"}})

    def test_router_norm_precision_policy_is_explicit_and_paired(self) -> None:
        cfg = TrainingConfig.from_dict(
            {
                "model": {
                    "params": {
                        "expert_precision_calibration": "imatrix",
                        "expert_precision_router_norm_fraction": 0.25,
                        "expert_precision_router_norm_min_format": "int8",
                    }
                }
            }
        )
        self.assertEqual(
            cfg.model.params.expert_precision_router_norm_fraction,
            0.25,
        )
        self.assertEqual(
            cfg.model.params.expert_precision_router_norm_min_format,
            "int8",
        )
        with self.assertRaisesRegex(ConfigError, "requires both"):
            TrainingConfig.from_dict(
                {
                    "model": {
                        "params": {
                            "expert_precision_calibration": "imatrix",
                            "expert_precision_router_norm_fraction": 0.25,
                        }
                    }
                }
            )
        with self.assertRaisesRegex(ConfigError, "requires .*imatrix"):
            TrainingConfig.from_dict(
                {
                    "model": {
                        "params": {
                            "expert_precision_router_norm_fraction": 0.25,
                            "expert_precision_router_norm_min_format": "int8",
                        }
                    }
                }
            )

    def test_runtime_rejects_invalid_memory_policy_enums_early(self) -> None:
        cases = (
            ("weight_residency_strategy", "somewhere"),
            ("expert_weight_access", "somehow"),
            ("packed_state_preload", "sometimes"),
        )
        for key, value in cases:
            with self.subTest(key=key):
                cfg = TrainingConfig.from_dict({"memory": {key: value}})
                with self.assertRaisesRegex(ValueError, key):
                    validate_training_runtime_config(cfg)

    def test_runtime_rejects_dynamic_topk_with_expert_choice(self) -> None:
        cfg = TrainingConfig.from_dict(
            {
                "model": {
                    "params": {
                        "moe_routing_mode": "expert_choice",
                        "moe_dynamic_topk_min": 1,
                        "moe_dynamic_topk_average": 1.5,
                    }
                }
            }
        )
        with self.assertRaisesRegex(ValueError, "dynamic top-k"):
            validate_training_runtime_config(cfg)

    def _write(self, content: str) -> Path:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
        tmp.write(textwrap.dedent(content).strip() + "\n")
        tmp.close()
        return Path(tmp.name)

    def test_unknown_key_rejected_with_hint(self) -> None:
        path = self._write(
            """
            [training]
            gradient_accumlation = 4
            """
        )
        with self.assertRaises(ConfigError) as ctx:
            load_config(path)
        self.assertIn("Unknown config key 'training.gradient_accumlation'", str(ctx.exception))
        self.assertIn("gradient_accumulation", str(ctx.exception))

    def test_variant_must_be_model_params(self) -> None:
        path = self._write(
            """
            [model]
            type = "sparse_moe_test"
            variant = "tiny-video"
            """
        )
        with self.assertRaises(ConfigError) as ctx:
            load_config(path)
        self.assertIn("model.params.variant", str(ctx.exception))

    def test_preset_merge_and_override(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [model.params]
            variant = "tiny-video"
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.model.params.variant, "tiny-video")
        self.assertEqual(cfg.training.batch_size, 1)

    def test_sample_pack_arrays_parse(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [logging]
            sample_prompts = ["a cat", "a dog"]
            sample_seeds = [7, 11]
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.logging.sample_prompts, ["a cat", "a dog"])
        self.assertEqual(cfg.logging.sample_seeds, [7, 11])

    def test_contrastive_flow_weight_parses(self) -> None:
        path = self._write(
            """
            [training]
            batch_size = 2
            contrastive_flow_weight = 0.05
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.training.contrastive_flow_weight, 0.05)

    def test_regional_compile_policy_parses(self) -> None:
        path = self._write(
            """
            [training]
            compile = true
            compile_scope = "regional"
            compile_mode = "reduce-overhead"
            compile_dynamic = true
            compile_token_buckets = [4096, 8192, 16384]
            """
        )
        cfg = load_config(path)
        self.assertTrue(cfg.training.compile)
        self.assertEqual(cfg.training.compile_scope, "regional")
        self.assertEqual(cfg.training.compile_mode, "reduce-overhead")
        self.assertIs(cfg.training.compile_dynamic, True)
        self.assertEqual(
            cfg.training.compile_token_buckets,
            [4096, 8192, 16384],
        )
        validate_training_runtime_config(cfg)

    def test_compile_dynamic_rejects_non_boolean(self) -> None:
        path = self._write(
            """
            [training]
            compile_dynamic = "auto"
            """
        )
        with self.assertRaisesRegex(ConfigError, "compile_dynamic"):
            load_config(path)

    def test_compile_token_buckets_reject_invalid_policy(self) -> None:
        path = self._write(
            """
            [training]
            compile = true
            compile_dynamic = false
            compile_token_buckets = [8192, 4096]
            """
        )
        cfg = load_config(path)
        with self.assertRaisesRegex(ValueError, "compile_token_buckets"):
            validate_training_runtime_config(cfg)

    def test_layer_aware_activation_offload_parses_and_validates(self) -> None:
        path = self._write(
            """
            [training]
            activation_cpu_offload = true
            activation_cpu_offload_max_gib = 4.0
            activation_cpu_offload_pin_memory = true
            activation_cpu_offload_defer_layers = 1
            activation_cpu_offload_prefetch_layers = 2
            activation_cpu_offload_view_replay = true
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.training.activation_cpu_offload_defer_layers, 1)
        self.assertEqual(cfg.training.activation_cpu_offload_prefetch_layers, 2)
        self.assertTrue(cfg.training.activation_cpu_offload_view_replay)
        validate_training_runtime_config(cfg)

    def test_activation_prefetch_requires_pinned_memory(self) -> None:
        path = self._write(
            """
            [training]
            activation_cpu_offload = true
            activation_cpu_offload_max_gib = 4.0
            activation_cpu_offload_prefetch_layers = 1
            """
        )
        cfg = load_config(path)
        with self.assertRaisesRegex(ValueError, "pin_memory"):
            validate_training_runtime_config(cfg)

    def test_activation_schedule_is_not_inert_while_offload_is_disabled(self) -> None:
        path = self._write(
            """
            [training]
            activation_cpu_offload_defer_layers = 1
            """
        )
        cfg = load_config(path)
        with self.assertRaisesRegex(ValueError, "require"):
            validate_training_runtime_config(cfg)

    def test_moe_token_chunking_parses_and_validates(self) -> None:
        path = self._write(
            """
            [training]
            moe_token_chunk_size = 2048
            """
        )
        cfg = load_config(path)

        self.assertEqual(cfg.training.moe_token_chunk_size, 2048)
        validate_training_runtime_config(cfg)

    def test_inference_moe_token_chunking_parses_and_validates(self) -> None:
        path = self._write(
            """
            [inference]
            moe_token_chunk_size = 8192
            """
        )
        cfg = load_config(path)

        self.assertEqual(cfg.inference.moe_token_chunk_size, 8192)

    def test_inference_sequential_component_staging_parses_and_validates(self) -> None:
        path = self._write(
            """
            [inference]
            stage_text_encoder_before_denoiser = true
            """
        )
        cfg = load_config(path)
        self.assertTrue(cfg.inference.stage_text_encoder_before_denoiser)

        incompatible = self._write(
            """
            [inference]
            stage_text_encoder_before_denoiser = true
            keep_text_encoder_resident = true
            """
        )
        with self.assertRaisesRegex(ValueError, "incompatible"):
            load_config(incompatible)

        quantized = self._write(
            """
            [inference]
            stage_text_encoder_before_denoiser = true
            text_encoder_weight_quantization = "nf4"
            """
        )
        self.assertEqual(
            load_config(quantized).inference.text_encoder_weight_quantization,
            "nf4",
        )

        missing_staging = self._write(
            """
            [inference]
            text_encoder_weight_quantization = "nf4"
            """
        )
        with self.assertRaisesRegex(ValueError, "requires"):
            load_config(missing_staging)

    def test_inference_moe_token_chunking_rejects_negative_size(self) -> None:
        path = self._write(
            """
            [inference]
            moe_token_chunk_size = -1
            """
        )
        with self.assertRaisesRegex(ValueError, "must be >= 0"):
            load_config(path)

    def test_inference_moe_token_chunking_rejects_branch_cache(self) -> None:
        path = self._write(
            """
            [inference]
            expert_feature_cache = "branch"
            moe_token_chunk_size = 8

            [memory]
            moe_kernel_backend = "grouped"
            """
        )
        with self.assertRaisesRegex(ValueError, "incompatible"):
            load_config(path)

    def test_moe_token_chunking_rejects_parameter_dropout(self) -> None:
        path = self._write(
            """
            [training]
            moe_token_chunk_size = 64

            [adapter]
            lora_parameter_dropout = 0.2
            """
        )
        cfg = load_config(path)

        with self.assertRaisesRegex(ValueError, "masks must be shared"):
            validate_training_runtime_config(cfg)

    def test_routing_agreement_evidence_gate_parses(self) -> None:
        path = self._write(
            """
            [model.params]
            moe_routing_agreement_evidence = "report"
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.model.params.moe_routing_agreement_evidence, "report")

    def test_routing_agreement_evidence_gate_rejects_unknown_mode(self) -> None:
        path = self._write(
            """
            [model.params]
            moe_routing_agreement_evidence = "trace"
            """
        )
        with self.assertRaisesRegex(
            ConfigError,
            "moe_routing_agreement_evidence",
        ):
            load_config(path)

    def test_memory_feature_flags_parse(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [memory]
            frozen_weight_quantization = "fp8"
            frozen_weight_quantization_strategy = "auto"
            frozen_weight_packed_state_path = "./models/packed_int8.safetensors"
            weight_residency_strategy = "stream_disk"
            expert_weight_access = "chunked_dequant"
            expert_dequant_chunk_size = 4
            quantize_experts_on_load = true
            router_quantization = "disabled"
            moe_kernel_backend = "megablocks"
            moe_expert_autograd = "segmented_recompute"
            moe_activation_backend = "triton"
            cuda_memory_fraction = 0.85
            minimum_system_memory_gib = 12.0
            trainable_parameter_offload = true
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.memory.frozen_weight_quantization, "fp8")
        self.assertEqual(cfg.memory.frozen_weight_quantization_strategy, "auto")
        self.assertEqual(cfg.memory.frozen_weight_packed_state_path, "./models/packed_int8.safetensors")
        self.assertEqual(cfg.memory.weight_residency_strategy, "stream_disk")
        self.assertEqual(cfg.memory.expert_weight_access, "chunked_dequant")
        self.assertEqual(cfg.memory.expert_dequant_chunk_size, 4)
        self.assertTrue(cfg.memory.quantize_experts_on_load)
        self.assertEqual(cfg.memory.router_quantization, "disabled")
        self.assertEqual(cfg.memory.moe_kernel_backend, "megablocks")
        self.assertEqual(cfg.memory.moe_expert_autograd, "segmented_recompute")
        self.assertEqual(cfg.memory.moe_activation_backend, "triton")
        self.assertEqual(cfg.memory.cuda_memory_fraction, 0.85)
        self.assertEqual(cfg.memory.minimum_system_memory_gib, 12.0)
        self.assertTrue(cfg.memory.trainable_parameter_offload)

    def test_preview_cfg_fields_parse(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [logging]
            sample_cfg_scale = 6.5
            sample_negative_prompt = "blurry"
            sample_solver = "unipc"
            sample_resolution = "128x96"
            sample_frame_count = 33
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.logging.sample_cfg_scale, 6.5)
        self.assertEqual(cfg.logging.sample_negative_prompt, "blurry")
        self.assertEqual(cfg.logging.sample_solver, "unipc")
        self.assertEqual(cfg.logging.sample_resolution, "128x96")
        self.assertEqual(cfg.logging.sample_frame_count, 33)

    def test_wandb_fields_parse(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [logging]
            wandb = true
            wandb_project = "proj"
            wandb_run_name = "run-1"
            """
        )
        cfg = load_config(path)
        self.assertTrue(cfg.logging.wandb)
        self.assertEqual(cfg.logging.wandb_project, "proj")
        self.assertEqual(cfg.logging.wandb_run_name, "run-1")

    def test_adapter_dropout_and_schedule_parse(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [adapter]
            rank_dropout = 0.25
            lora_parameter_dropout = 0.15
            rank_schedule_start = 10
            rank_schedule_end = 100
            rank_schedule_min_scale = 0.4
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.adapter.rank_dropout, 0.25)
        self.assertEqual(cfg.adapter.lora_parameter_dropout, 0.15)
        self.assertEqual(cfg.adapter.rank_schedule_start, 10)
        self.assertEqual(cfg.adapter.rank_schedule_end, 100)
        self.assertEqual(cfg.adapter.rank_schedule_min_scale, 0.4)

    def test_esft_controls_parse_and_validate(self) -> None:
        cfg = load_config(
            self._write(
                """
                [adapter]
                type = "selected_expert"
                expert_selection = "esft_token"
                esft_selection_mass = 0.35
                esft_calibration_samples = 48

                [optimizer]
                type = "selected_expert_adamw"
                """
            )
        )
        self.assertEqual(cfg.adapter.expert_selection, "esft_token")
        self.assertEqual(cfg.adapter.esft_selection_mass, 0.35)
        self.assertEqual(cfg.adapter.esft_calibration_samples, 48)

        for value in ("0.0", "1.1", "nan"):
            with self.subTest(selection_mass=value):
                with self.assertRaisesRegex(ConfigError, "esft_selection_mass"):
                    load_config(
                        self._write(
                            "[adapter]\nesft_selection_mass = "
                            f"{value}\n"
                        )
                    )
        with self.assertRaisesRegex(ConfigError, "esft_calibration_samples"):
            load_config(
                self._write(
                    "[adapter]\nesft_calibration_samples = 0\n"
                )
            )
        with self.assertRaisesRegex(ConfigError, "expert_selection"):
            load_config(
                self._write(
                    '[adapter]\nexpert_selection = "esft_unknown"\n'
                )
            )

    def test_para_posthoc_transform_gate_parses_and_requires_lora(self) -> None:
        cfg = load_config(
            self._write(
                "[adapter]\nposthoc_rank_compression = \"para\"\n"
            )
        )
        self.assertEqual(cfg.adapter.posthoc_rank_compression, "para")

        with self.assertRaisesRegex(ConfigError, "posthoc_rank_compression"):
            load_config(
                self._write(
                    "[adapter]\nposthoc_rank_compression = \"unknown\"\n"
                )
            )
        with self.assertRaisesRegex(ConfigError, "requires.*lora"):
            load_config(
                self._write(
                    "[adapter]\ntype = \"sparse_delta\"\n"
                    "posthoc_rank_compression = \"para\"\n"
                )
            )

    def test_adapter_allocation_and_rslora_parse(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [adapter]
            rank_budget = 24
            adaptive_rank_plan_path = "./artifacts/rank-plan.json"
            use_rslora = true

            [adapter.rank_pattern]
            "blocks.0.*" = 4

            [adapter.alpha_pattern]
            "*.experts.w1" = 8.0
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.adapter.rank_pattern, {"blocks.0.*": 4})
        self.assertEqual(cfg.adapter.alpha_pattern, {"*.experts.w1": 8.0})
        self.assertEqual(cfg.adapter.rank_budget, 24)
        self.assertEqual(
            cfg.adapter.adaptive_rank_plan_path,
            "./artifacts/rank-plan.json",
        )
        self.assertTrue(cfg.adapter.use_rslora)

    def test_lora_fa_parses_and_rejects_dynamic_a_masks(self) -> None:
        cfg = load_config(self._write("[adapter]\nuse_lora_fa = true\n"))
        self.assertTrue(cfg.adapter.use_lora_fa)

        with self.assertRaisesRegex(ConfigError, "fixed A projection"):
            load_config(
                self._write(
                    "[adapter]\nuse_lora_fa = true\nrank_dropout = 0.1\n"
                )
            )
        with self.assertRaisesRegex(ConfigError, "fixed A projection"):
            load_config(
                self._write(
                    "[adapter]\nuse_lora_fa = true\n"
                    "lora_parameter_dropout = 0.1\n"
                )
            )

        for value in ("-0.1", "1.0", "nan"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ConfigError, "lora_parameter_dropout"
                ):
                    load_config(
                        self._write(
                            "[adapter]\nlora_parameter_dropout = "
                            f"{value}\n"
                        )
                    )

    def test_dora_parses_and_runtime_contract_rejects_unsupported_hosts(
        self,
    ) -> None:
        cfg = load_config(
            self._write(
                """
                [model]
                type = "lingbot-video"
                [adapter]
                use_dora = true
                """
            )
        )
        self.assertTrue(cfg.adapter.use_dora)
        validate_training_runtime_config(cfg)

        activation = load_config(
            self._write(
                """
                [model]
                type = "lingbot-video"
                [adapter]
                use_dora = true
                expert_tensor_lora_backend = "activation"
                """
            )
        )
        with self.assertRaisesRegex(ValueError, "weight_space"):
            validate_training_runtime_config(activation)

        packed = load_config(
            self._write(
                """
                [model]
                type = "lingbot-video"
                [adapter]
                use_dora = true
                [memory]
                frozen_weight_quantization = "nf4"
                """
            )
        )
        with self.assertRaisesRegex(ValueError, "unpacked frozen weights"):
            validate_training_runtime_config(packed)

        unsupported = load_config(
            self._write(
                """
                [model]
                type = "sparse_moe_test"
                [adapter]
                use_dora = true
                """
            )
        )
        with self.assertRaisesRegex(ValueError, "does not expose"):
            validate_training_runtime_config(unsupported)

    def test_eva_calibration_controls_parse_and_validate(self) -> None:
        cfg = load_config(
            self._write(
                "[adapter]\nlora_init = \"eva\"\n"
                "eva_calibration_steps = 12\n"
                "eva_samples_per_target = 64\n"
                "eva_convergence_threshold = 0.995\n"
            )
        )
        self.assertEqual(cfg.adapter.lora_init, "eva")
        self.assertEqual(cfg.adapter.eva_calibration_steps, 12)
        self.assertEqual(cfg.adapter.eva_samples_per_target, 64)
        self.assertEqual(cfg.adapter.eva_convergence_threshold, 0.995)

        with self.assertRaisesRegex(ConfigError, "eva_calibration_steps"):
            load_config(self._write("[adapter]\neva_calibration_steps = 1\n"))
        with self.assertRaisesRegex(ConfigError, "eva_samples_per_target"):
            load_config(self._write("[adapter]\neva_samples_per_target = 0\n"))
        with self.assertRaisesRegex(ConfigError, "eva_convergence_threshold"):
            load_config(
                self._write("[adapter]\neva_convergence_threshold = 1.1\n")
            )

    def test_gora_controls_parse_and_runtime_contract(self) -> None:
        cfg = load_config(
            self._write(
                """
                preset = "sparse_moe_test"
                [model]
                type = "sparse_moe_test"
                [adapter]
                lora_init = "gora"
                use_rslora = true
                gora_calibration_steps = 12
                gora_min_rank = 2
                gora_max_rank = 24
                gora_stable_gamma = 0.08
                """
            )
        )
        self.assertEqual(cfg.adapter.lora_init, "gora")
        self.assertTrue(cfg.adapter.use_rslora)
        self.assertEqual(cfg.adapter.gora_calibration_steps, 12)
        self.assertEqual(cfg.adapter.gora_min_rank, 2)
        self.assertEqual(cfg.adapter.gora_max_rank, 24)
        self.assertEqual(cfg.adapter.gora_stable_gamma, 0.08)
        validate_training_runtime_config(cfg)

        with self.assertRaisesRegex(ConfigError, "gora_calibration_steps"):
            load_config(
                self._write("[adapter]\ngora_calibration_steps = 0\n")
            )
        with self.assertRaisesRegex(ConfigError, "gora_max_rank"):
            load_config(
                self._write(
                    "[adapter]\ngora_min_rank = 8\ngora_max_rank = 4\n"
                )
            )
        without_rslora = load_config(
            self._write(
                '[adapter]\nlora_init = "gora"\nuse_rslora = false\n'
            )
        )
        with self.assertRaisesRegex(ValueError, "use_rslora=true"):
            validate_training_runtime_config(without_rslora)
        with_rank_pattern = load_config(
            self._write(
                """
                [adapter]
                lora_init = "gora"
                use_rslora = true
                [adapter.rank_pattern]
                "*.to_q" = 4
                """
            )
        )
        with self.assertRaisesRegex(ValueError, "owns rank allocation"):
            validate_training_runtime_config(with_rank_pattern)

    def test_adapter_allocation_rejects_boolean_rank_and_nonfinite_alpha(self) -> None:
        boolean_rank = self._write(
            """
            preset = "sparse_moe_test"
            [model]
            type = "sparse_moe_test"
            [adapter.rank_pattern]
            "blocks.*" = true
            """
        )
        with self.assertRaisesRegex(ConfigError, "rank_pattern"):
            load_config(boolean_rank)

        nonfinite_alpha = self._write(
            """
            preset = "sparse_moe_test"
            [model]
            type = "sparse_moe_test"
            [adapter.alpha_pattern]
            "blocks.*" = nan
            """
        )
        with self.assertRaisesRegex(ConfigError, "finite"):
            load_config(nonfinite_alpha)

    def test_adapter_lr_multipliers_parse(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [adapter.lr_multipliers]
            cross_attn = 1.0
            self_attn = 0.5
            ffn = 0.3
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.adapter.lr_multipliers["cross_attn"], 1.0)
        self.assertEqual(cfg.adapter.lr_multipliers["self_attn"], 0.5)
        self.assertEqual(cfg.adapter.lr_multipliers["ffn"], 0.3)

    def test_unsupported_adapter_type_is_rejected_by_runtime_contract(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [adapter]
            type = "lokr"
            """
        )
        cfg = load_config(path)
        with self.assertRaisesRegex(ValueError, "adapter.type must be 'lora'"):
            validate_training_runtime_config(cfg)

    def test_curriculum_parse(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [training.curriculum]
            enabled = true
            resolution_schedule = { "0" = "512x512", "100" = "768x768" }
            frame_schedule = { "0" = 16, "200" = 33 }
            """
        )
        cfg = load_config(path)
        self.assertTrue(bool(cfg.training.curriculum.get("enabled")))
        self.assertEqual(cfg.training.curriculum["resolution_schedule"]["100"], "768x768")

    def test_timestep_sampling_controls_parse(self) -> None:
        cfg = load_config(
            self._write(
                """
                [training]
                timestep_sampling = "logit_normal"
                timestep_sampling_mean = 0.25
                timestep_sampling_std = 1.5
                timestep_sampling_mode_scale = 1.1
                """
            )
        )
        self.assertEqual(cfg.training.timestep_sampling, "logit_normal")
        self.assertEqual(cfg.training.timestep_sampling_mean, 0.25)
        self.assertEqual(cfg.training.timestep_sampling_std, 1.5)
        self.assertEqual(cfg.training.timestep_sampling_mode_scale, 1.1)
        validate_training_runtime_config(cfg)

    def test_stochastic_rounding_control_parses(self) -> None:
        cfg = load_config(
            self._write(
                """
                [optimizer]
                type = "adamw"
                stochastic_rounding = true
                """
            )
        )
        self.assertTrue(cfg.optimizer.stochastic_rounding)
        validate_training_runtime_config(cfg)

    def test_lora_pro_contract_accepts_exact_path_and_rejects_masks(self) -> None:
        cfg = load_config(
            self._write(
                """
                [optimizer]
                type = "lora_pro_adamw"
                lora_pro_damping = 1e-7
                stochastic_rounding = true
                """
            )
        )
        self.assertEqual(cfg.optimizer.lora_pro_damping, 1e-7)
        validate_training_runtime_config(cfg)

        masked = load_config(
            self._write(
                """
                [optimizer]
                type = "lora_pro_adamw"
                [adapter]
                timestep_rank_schedule = "tlora"
                """
            )
        )
        with self.assertRaisesRegex(ValueError, "timestep rank masks"):
            validate_training_runtime_config(masked)

        decayed = load_config(
            self._write(
                """
                [optimizer]
                type = "lora_pro_adamw"
                weight_decay = 0.01
                """
            )
        )
        with self.assertRaisesRegex(ValueError, "weight_decay=0"):
            validate_training_runtime_config(decayed)

    def test_lora_muon_contract_and_split_weight_decay(self) -> None:
        cfg = load_config(
            self._write(
                """
                [optimizer]
                type = "lora_muon"
                weight_decay = 0.01
                weight_decay_filter = "none"
                muon_momentum = 0.9
                lora_muon_gauge_rebalance_interval = 8
                lora_muon_gauge_rebalance_alpha = 0.5
                stochastic_rounding = true
                """
            )
        )
        self.assertEqual(cfg.optimizer.muon_momentum, 0.9)
        self.assertEqual(cfg.optimizer.lora_muon_gauge_rebalance_interval, 8)
        self.assertEqual(cfg.optimizer.lora_muon_gauge_rebalance_alpha, 0.5)
        validate_training_runtime_config(cfg)

        filtered = load_config(
            self._write(
                """
                [optimizer]
                type = "lora_muon"
                weight_decay = 0.01
                """
            )
        )
        with self.assertRaisesRegex(ValueError, "split decay"):
            validate_training_runtime_config(filtered)

        masked = load_config(
            self._write(
                """
                [optimizer]
                type = "lora_muon"
                [adapter]
                lora_parameter_dropout = 0.1
                """
            )
        )
        with self.assertRaisesRegex(ValueError, "LoRA dropout"):
            validate_training_runtime_config(masked)

    def test_selected_expert_muon_config_and_runtime_contract(self) -> None:
        cfg = load_config(
            self._write(
                """
                [adapter]
                type = "selected_expert"

                [optimizer]
                type = "selected_expert_adamuon"
                selected_expert_ids = [0, 2]
                muon_momentum = 0.9
                muon_nesterov = false
                muon_ns_steps = 4
                muon_eps = 1e-7
                muon_rms_target = 0.15
                stochastic_rounding = true
                """
            )
        )
        self.assertEqual(cfg.optimizer.muon_momentum, 0.9)
        self.assertFalse(cfg.optimizer.muon_nesterov)
        self.assertEqual(cfg.optimizer.muon_ns_steps, 4)
        self.assertEqual(cfg.optimizer.muon_eps, 1e-7)
        self.assertEqual(cfg.optimizer.muon_rms_target, 0.15)
        validate_training_runtime_config(cfg)

        wrong_adapter = load_config(
            self._write(
                """
                [optimizer]
                type = "selected_expert_muon"
                selected_expert_ids = [0]
                """
            )
        )
        with self.assertRaisesRegex(ValueError, "adapter.type='selected_expert'"):
            validate_training_runtime_config(wrong_adapter)

    def test_online_dataset_flags_parse(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [dataset]
            online_tag_shuffle = true
            online_tag_shuffle_dropout = 0.3
            online_tag_shuffle_keep_first_n_tags = 2
            online_temporal_resampling = true
            """
        )
        cfg = load_config(path)
        self.assertTrue(cfg.dataset.online_tag_shuffle)
        self.assertEqual(cfg.dataset.online_tag_shuffle_dropout, 0.3)
        self.assertEqual(cfg.dataset.online_tag_shuffle_keep_first_n_tags, 2)
        self.assertTrue(cfg.dataset.online_temporal_resampling)

    def test_dataset_preprocess_flags_parse(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [model]
            type = "sparse_moe_test"

            [dataset]
            auto_preprocess_cache = true
            preprocess_raw_media_to_pt = true
            """
        )
        cfg = load_config(path)
        self.assertTrue(cfg.dataset.auto_preprocess_cache)
        self.assertTrue(cfg.dataset.preprocess_raw_media_to_pt)

    def test_moe_dataset_routing_policy_parses(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [dataset.moe_routing]
            specialization_mode = "soft_affinity"
            domain_metadata_key = "visual_domain"
            routing_prior_weight = 0.05
            router_warmup_steps = 100
            expert_affinity = { anime = [0, 1], realism = [2, 3] }
            """
        )
        cfg = load_config(path)
        policy = cfg.dataset.moe_routing
        self.assertEqual(policy.specialization_mode, "soft_affinity")
        self.assertEqual(policy.domain_metadata_key, "visual_domain")
        self.assertEqual(policy.expert_affinity["anime"], [0, 1])
        self.assertEqual(policy.routing_prior_weight, 0.05)
        self.assertEqual(policy.router_warmup_steps, 100)

    def test_lingbot_video_model_type_uses_moe_defaults(self) -> None:
        path = self._write(
            """
            preset = "lingbot_video"

            [model]
            type = "lingbot-video"
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.model.type, "lingbot-video")
        self.assertEqual(cfg.model.path, "./models/lingbot_video")
        self.assertEqual(cfg.model.params.variant, "lingbot-video-moe-30b-a3b")
        self.assertTrue(cfg.model.params.strict_native_assets)

    def test_lingbot_video_preset_targets_release_assets(self) -> None:
        cfg = load_config("mirai/config/presets/lingbot_video.toml")

        self.assertEqual(cfg.dataset.frame_buckets, [33])
        self.assertEqual(cfg.logging.sample_every_n_steps, 0)
        self.assertEqual(cfg.model.params.variant, "lingbot-video-moe-30b-a3b")
        self.assertTrue(cfg.model.params.strict_native_assets)

    def test_removed_moe_boundary_key_is_rejected(self) -> None:
        path = self._write(
            """
            preset = "lingbot_video"

            [model.params]
            moe_boundary = 0.5
            """
        )
        with self.assertRaisesRegex(ConfigError, "moe_boundary.*was removed"):
            load_config(path)

    def test_removed_allow_unassigned_domains_key_is_rejected(self) -> None:
        path = self._write(
            """
            preset = "sparse_moe_test"

            [dataset.moe_routing]
            allow_unassigned_domains = true
            """
        )
        with self.assertRaisesRegex(ConfigError, "allow_unassigned_domains.*was removed"):
            load_config(path)

    def test_native_moe_training_policy_parses_from_model_params(self) -> None:
        path = self._write(
            """
            preset = "lingbot_video"

            [model.params]
            moe_aux_loss_type = "sequence"
            moe_bias_update_rate = 0.001
            moe_bias_centering = false
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.model.params.moe_aux_loss_type, "sequence")
        self.assertEqual(cfg.model.params.moe_bias_update_rate, 0.001)
        self.assertFalse(cfg.model.params.moe_bias_centering)

    def test_expert_choice_routing_and_capacity_schedule_parse(self) -> None:
        path = self._write(
            """
            preset = "lingbot_video"

            [model.params]
            moe_routing_mode = "expert_choice"
            moe_expert_choice_capacity_factor = 1.25
            moe_expert_choice_coverage_alarm_threshold = 0.9
            moe_router_timestep_weight = 0.5

            [[model.params.moe_expert_choice_capacity_schedule]]
            start_step = 0
            end_step = 100
            first_layer = 0
            end_layer = 8
            capacity_factor = 1.5

            [[model.params.moe_expert_choice_capacity_schedule]]
            start_step = 100
            first_layer = 0
            end_layer = 8
            capacity_factor = 0.75
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.model.params.moe_routing_mode, "expert_choice")
        self.assertEqual(cfg.model.params.moe_expert_choice_capacity_factor, 1.25)
        self.assertEqual(
            cfg.model.params.moe_expert_choice_coverage_alarm_threshold,
            0.9,
        )
        self.assertEqual(cfg.model.params.moe_router_timestep_weight, 0.5)
        self.assertEqual(
            cfg.model.params.moe_expert_choice_capacity_schedule[1]["start_step"],
            100,
        )

    def test_decoupled_router_timestep_requires_expert_choice(self) -> None:
        path = self._write(
            """
            [model.params]
            moe_routing_mode = "token_choice"
            moe_router_timestep_weight = 0.5
            """
        )
        with self.assertRaisesRegex(ConfigError, "expert_choice"):
            load_config(path)

    def test_expert_choice_capacity_schedule_rejects_overlap(self) -> None:
        path = self._write(
            """
            preset = "lingbot_video"

            [model.params]
            moe_routing_mode = "expert_choice"

            [[model.params.moe_expert_choice_capacity_schedule]]
            start_step = 0
            end_step = 100
            first_layer = 0
            end_layer = 8
            capacity_factor = 1.5

            [[model.params.moe_expert_choice_capacity_schedule]]
            start_step = 50
            end_step = 150
            first_layer = 4
            end_layer = 12
            capacity_factor = 0.75
            """
        )
        with self.assertRaisesRegex(ConfigError, "must not overlap"):
            load_config(path)

    def test_expert_choice_capacity_schedule_rejects_later_increase(self) -> None:
        path = self._write(
            """
            preset = "lingbot_video"

            [model.params]
            moe_routing_mode = "expert_choice"

            [[model.params.moe_expert_choice_capacity_schedule]]
            start_step = 0
            end_step = 100
            first_layer = 0
            end_layer = 8
            capacity_factor = 1.0

            [[model.params.moe_expert_choice_capacity_schedule]]
            start_step = 100
            first_layer = 4
            end_layer = 12
            capacity_factor = 1.25
            """
        )
        with self.assertRaisesRegex(ConfigError, "monotone non-increasing"):
            load_config(path)

    def test_expert_choice_coverage_alarm_requires_expert_choice(self) -> None:
        path = self._write(
            """
            preset = "lingbot_video"

            [model.params]
            moe_expert_choice_coverage_alarm_threshold = 0.9
            """
        )
        with self.assertRaisesRegex(ConfigError, "requires moe_routing_mode"):
            load_config(path)

    def test_denoiser_subfolder_parses_from_model_params(self) -> None:
        path = self._write(
            """
            preset = "lingbot_video"

            [model.params]
            denoiser_subfolder = "refiner"
            """
        )
        cfg = load_config(path)
        self.assertEqual(cfg.model.params.denoiser_subfolder, "refiner")

    def test_training_policy_modules_parse_as_explicit_plugin_list(self) -> None:
        path = self._write(
            """
            [training]
            policy_modules = ["example.routing_policy", "example.loss_policy"]
            """
        )
        cfg = load_config(path)
        self.assertEqual(
            cfg.training.policy_modules,
            ["example.routing_policy", "example.loss_policy"],
        )

    def test_training_policy_modules_reject_non_list_value(self) -> None:
        path = self._write(
            """
            [training]
            policy_modules = "example.routing_policy"
            """
        )
        with self.assertRaisesRegex(ConfigError, "must be a list"):
            load_config(path)

    def test_training_policy_options_parse_as_namespaced_tables(self) -> None:
        path = self._write(
            """
            [training.policy_options.example_policy]
            enabled = true
            strength = 0.25
            """
        )
        cfg = load_config(path)
        self.assertEqual(
            cfg.training.policy_options,
            {"example_policy": {"enabled": True, "strength": 0.25}},
        )

    def test_training_policy_options_reject_scalar_namespace(self) -> None:
        path = self._write(
            """
            [training]
            policy_options = { example_policy = true }
            """
        )
        with self.assertRaisesRegex(ConfigError, "table of policy-name tables"):
            load_config(path)

    def test_control_characters_in_path_are_rejected(self) -> None:
        path = self._write(
            r"""
            [model]
            path = "model\nweights"
            """
        )
        with self.assertRaises(ConfigError) as ctx:
            load_config(path)
        self.assertIn("model.path contains control characters", str(ctx.exception))

    def test_lightweight_expert_pool_defaults_are_disabled(self) -> None:
        cfg = load_config(self._write(""))
        self.assertEqual(cfg.model.params.moe_zero_experts, 0)
        self.assertEqual(cfg.model.params.moe_copy_experts, 0)
        self.assertEqual(cfg.model.params.moe_constant_experts, 0)
        self.assertEqual(cfg.model.params.moe_lightweight_top_k, 0)

    def test_lightweight_expert_pool_parses_explicit_logical_topk(self) -> None:
        cfg = load_config(
            self._write(
                """
                [model.params]
                num_experts = 4
                moe_zero_experts = 2
                moe_copy_experts = 1
                moe_constant_experts = 2
                moe_lightweight_top_k = 5
                """
            )
        )
        self.assertEqual(cfg.model.params.moe_zero_experts, 2)
        self.assertEqual(cfg.model.params.moe_copy_experts, 1)
        self.assertEqual(cfg.model.params.moe_constant_experts, 2)
        self.assertEqual(cfg.model.params.moe_lightweight_top_k, 5)

    def test_zero_expert_pool_requires_an_explicit_valid_topk(self) -> None:
        for top_k in (0, 7):
            with self.subTest(top_k=top_k):
                path = self._write(
                    f"""
                    [model.params]
                    num_experts = 4
                    moe_zero_experts = 2
                    moe_lightweight_top_k = {top_k}
                    """
                )
                with self.assertRaisesRegex(
                    ConfigError, "moe_lightweight_top_k"
                ):
                    load_config(path)

    def test_disabled_lightweight_expert_pool_rejects_nonzero_topk(self) -> None:
        path = self._write(
            """
            [model.params]
            moe_zero_experts = 0
            moe_lightweight_top_k = 1
            """
        )
        with self.assertRaisesRegex(ConfigError, "must be 0"):
            load_config(path)

    def test_each_lightweight_expert_count_must_be_nonnegative(self) -> None:
        for key in (
            "moe_zero_experts",
            "moe_copy_experts",
            "moe_constant_experts",
        ):
            with self.subTest(key=key):
                path = self._write(
                    f"""
                    [model.params]
                    {key} = -1
                    """
                )
                with self.assertRaisesRegex(ConfigError, key):
                    load_config(path)

    def test_window_page_costs_require_staged_pages_and_valid_rates(self):
        memory = dict(weight_residency_strategy="stream_disk", packed_stream_cache_gib=1,
                      packed_state_preload="off", frozen_weight_packed_state_path="./weights")
        training = dict(gradient_accumulation=4, grad_accum_schedule="layerwise",
                        layerwise_window_prefetch_mib=1, layerwise_window_prefetch_policy="page_value",
                        layerwise_window_page_costs=[100, 500, 0, 0.1])
        with self.assertRaisesRegex(ConfigError, "lossless_pages"):
            TrainingConfig.from_dict(dict(training=training, memory=memory))
        memory["packed_stream_lossless_pages"] = True
        cfg = TrainingConfig.from_dict(dict(training=training, memory=memory))
        self.assertEqual(cfg.training.layerwise_window_page_costs, [100, 500, 0, 0.1])
        prefix = dict(training, layerwise_window_prefetch_policy="page_prefix", layerwise_window_page_costs=[])
        TrainingConfig.from_dict(dict(training=prefix, memory=memory))
        with self.assertRaisesRegex(ConfigError, "lossless_pages"):
            TrainingConfig.from_dict(dict(training=prefix, memory=dict(memory, packed_stream_lossless_pages=False)))
        for invalid in ([], [0, 1, 0, 0], [1, True, 0, 0], [1, 1, -1, 0], [1, 1, 0, float("nan")]):
            with self.assertRaisesRegex(ConfigError, "page_costs"):
                TrainingConfig.from_dict(dict(training=dict(training, layerwise_window_page_costs=invalid), memory=memory))

    def test_zero_expert_pool_rejects_expert_choice(self) -> None:
        path = self._write(
            """
            [model.params]
            num_experts = 4
            moe_zero_experts = 1
            moe_lightweight_top_k = 2
            moe_routing_mode = "expert_choice"
            """
        )
        with self.assertRaisesRegex(ConfigError, "token_choice"):
            load_config(path)

    def test_shipped_presets_do_not_offload_params_away_from_paged_optimizer(
        self,
    ) -> None:
        """Every shipped preset must be startable, not just parseable.

        PagedAdamW8bit requires the trainable parameters to be resident on CUDA
        (see _build_paged_adamw_8bit). memory.trainable_parameter_offload moves
        them off it, so the pair is mutually exclusive — and with
        optimizer.allow_fallback disabled the mismatch is a hard failure at
        optimizer-build time, on every GPU. lingbot_video_offload shipped with
        exactly that pair: it parsed fine and could never start.
        """
        preset_dir = Path("mirai/config/presets")
        presets = sorted(preset_dir.glob("*.toml"))
        self.assertTrue(presets, "no presets found to check")
        for preset in presets:
            with self.subTest(preset=preset.name):
                cfg = load_config(str(preset))
                if cfg.optimizer.type != "paged_adamw_8bit":
                    continue
                if cfg.optimizer.allow_fallback:
                    continue
                self.assertFalse(
                    cfg.memory.trainable_parameter_offload,
                    f"{preset.name} pairs optimizer.type='paged_adamw_8bit' "
                    "(allow_fallback=false) with "
                    "memory.trainable_parameter_offload=true; PagedAdamW8bit "
                    "needs those params on CUDA, so this preset cannot start.",
                )

    def test_compression_provider_gates_parse_and_invalid_provider_fails(self) -> None:
        path = self._write(
            """
            [model.params]
            expert_pruning = "prune"
            expert_consolidation = "hierarchical_output"
            expert_weight_compression = "stun_sparse24"
            """
        )
        cfg = load_config(path)
        self.assertEqual(
            cfg.model.params.expert_consolidation,
            "hierarchical_output",
        )
        self.assertEqual(cfg.model.params.expert_weight_compression, "stun_sparse24")

        mixture = load_config(
            self._write(
                """
                [model.params]
                expert_weight_compression = "mixture_basis"
                """
            )
        )
        self.assertEqual(
            mixture.model.params.expert_weight_compression,
            "mixture_basis",
        )

        flexmoe = load_config(
            self._write(
                """
                [model.params]
                flexmoe_calibration = "nested"
                """
            )
        )
        self.assertEqual(flexmoe.model.params.flexmoe_calibration, "nested")
        self.assertEqual(flexmoe.model.params.expert_weight_compression, "off")

        with self.assertRaisesRegex(ConfigError, "complete source"):
            load_config(
                self._write(
                    """
                    [model.params]
                    flexmoe_calibration = "nested"
                    expert_weight_compression = "flexmoe_nested"
                    """
                )
            )

        with self.assertRaisesRegex(ConfigError, "token_choice"):
            load_config(
                self._write(
                    """
                    [model.params]
                    flexmoe_calibration = "nested"
                    moe_routing_mode = "expert_choice"
                    """
                )
            )

        invalid = self._write(
            """
            [model.params]
            expert_weight_compression = "not_a_provider"
            """
        )
        with self.assertRaisesRegex(ConfigError, "expert_weight_compression"):
            load_config(invalid)

    def test_drop_upcycling_requires_trainable_router_and_expert_lora(self) -> None:
        cfg = load_config(
            self._write(
                """
                [model.params]
                expert_upcycling = "drop"
                expert_upcycling_copies = 1
                expert_upcycling_reinit_ratio = 0.5
                expert_upcycling_seed = 123

                [adapter]
                type = "lora"
                target_preset = "attn_router_routed_experts"
                train_router = true

                [memory]
                frozen_weight_packed_state_path = "upcycled-base.safetensors"
                """
            )
        )
        self.assertEqual(cfg.model.params.expert_upcycling, "drop")
        self.assertEqual(cfg.model.params.expert_upcycling_copies, 1)
        self.assertEqual(cfg.model.params.expert_upcycling_seed, 123)

        with self.assertRaisesRegex(ConfigError, "train_router=true"):
            load_config(
                self._write(
                    """
                    [model.params]
                    expert_upcycling = "drop"
                    expert_upcycling_copies = 1

                    [adapter]
                    type = "lora"
                    target_preset = "attn_routed_experts"
                    train_router = false

                    [memory]
                    frozen_weight_packed_state_path = "upcycled-base.safetensors"
                    """
                )
            )

    def test_aimer_pruning_criterion_parses_and_unknown_criterion_fails(self) -> None:
        cfg = load_config(
            self._write(
                """
                [model.params]
                expert_pruning = "prune"
                expert_pruning_criterion = "aimer"
                """
            )
        )
        self.assertEqual(cfg.model.params.expert_pruning_criterion, "aimer")
        with self.assertRaisesRegex(ConfigError, "expert_pruning_criterion"):
            load_config(
                self._write(
                    """
                    [model.params]
                    expert_pruning_criterion = "unknown"
                    """
                )
            )

    def test_learned_expert_rotation_gate_parses_and_rejects_unknown(self) -> None:
        cfg = load_config(
            self._write(
                """
                [model.params]
                expert_quantization_rotation = "learned"
                """
            )
        )
        self.assertEqual(
            cfg.model.params.expert_quantization_rotation,
            "learned",
        )
        with self.assertRaisesRegex(
            ConfigError,
            "expert_quantization_rotation",
        ):
            load_config(
                self._write(
                    """
                    [model.params]
                    expert_quantization_rotation = "random"
                    """
                )
            )

    def test_post_compression_router_repair_config_contract(self) -> None:
        cfg = load_config(
            self._write(
                """
                [model.params]
                post_compression_router_repair = "router_kd"
                router_repair_artifact_path = "router-repair.safetensors"

                [memory]
                frozen_weight_packed_state_path = "compressed-base.safetensors"
                """
            )
        )
        self.assertEqual(
            cfg.model.params.post_compression_router_repair,
            "router_kd",
        )
        self.assertEqual(
            cfg.model.params.router_repair_artifact_path,
            "router-repair.safetensors",
        )

        with self.assertRaisesRegex(
            ConfigError,
            "router_repair_artifact_path requires",
        ):
            load_config(
                self._write(
                    """
                    [model.params]
                    router_repair_artifact_path = "router-repair.safetensors"
                    """
                )
            )

        with self.assertRaisesRegex(
            ConfigError,
            "post_compression_router_repair",
        ):
            load_config(
                self._write(
                    """
                    [model.params]
                    post_compression_router_repair = "unknown"
                    """
                )
            )

    def test_expert_factorization_calibration_config_contract(self) -> None:
        cfg = load_config(
            self._write(
                """
                [model.params]
                expert_weight_compression = "shared_basis"
                expert_factorization_calibration = "whitened"
                """
            )
        )
        self.assertEqual(
            cfg.model.params.expert_factorization_calibration,
            "whitened",
        )

        collection_cfg = load_config(
            self._write(
                """
                [model.params]
                expert_factorization_calibration = "whitened"
                """
            )
        )
        self.assertEqual(collection_cfg.model.params.expert_weight_compression, "off")

        with self.assertRaisesRegex(ConfigError, "evidence collection"):
            load_config(
                self._write(
                    """
                    [model.params]
                    expert_pruning = "prune"
                    expert_weight_compression = "stun_sparse24"
                    expert_factorization_calibration = "whitened"
                    """
                )
            )

        with self.assertRaisesRegex(
            ConfigError,
            "requires moe_routing_mode='token_choice'",
        ):
            load_config(
                self._write(
                    """
                    [model.params]
                    moe_routing_mode = "expert_choice"
                    expert_weight_compression = "shared_basis"
                    expert_factorization_calibration = "whitened"
                    """
                )
            )

        with self.assertRaisesRegex(
            ConfigError,
            "expert_factorization_calibration",
        ):
            load_config(
                self._write(
                    """
                    [model.params]
                    expert_weight_compression = "shared_basis"
                    expert_factorization_calibration = "unknown"
                    """
                )
            )

    def test_router_quantization_calibration_config_contract(self) -> None:
        collection = load_config(
            self._write(
                """
                [model.params]
                router_quantization_calibration = "eaquant"
                """
            )
        )
        self.assertEqual(
            collection.model.params.router_quantization_calibration,
            "eaquant",
        )
        self.assertEqual(collection.memory.router_quantization, "disabled")

        runtime = load_config(
            self._write(
                """
                [memory]
                router_quantization = "int8_per_channel"
                router_quantization_calibration_path = "router-scale.safetensors"
                """
            )
        )
        self.assertEqual(
            runtime.memory.router_quantization_calibration_path,
            "router-scale.safetensors",
        )

        with self.assertRaisesRegex(
            ConfigError,
            "router_quantization_calibration_path requires",
        ):
            load_config(
                self._write(
                    """
                    [memory]
                    router_quantization_calibration_path = "router-scale.safetensors"
                    """
                )
            )
        with self.assertRaisesRegex(
            ConfigError,
            "EAQuant evidence collection requires",
        ):
            load_config(
                self._write(
                    """
                    [model.params]
                    router_quantization_calibration = "eaquant"

                    [memory]
                    router_quantization = "int8_per_channel"
                    """
                )
            )
        with self.assertRaisesRegex(
            ConfigError,
            "router_quantization_calibration",
        ):
            load_config(
                self._write(
                    """
                    [model.params]
                    router_quantization_calibration = "unknown"
                    """
                )
            )

    def test_expert_precision_calibration_config_contract(self) -> None:
        spectral = load_config(self._write("""
            [model.params]
            expert_precision_calibration = "alphaq"
            expert_precision_alphaq_gamma = 0.5
            """))
        self.assertEqual(spectral.model.params.expert_precision_alphaq_gamma, 0.5)
        collection = load_config(
            self._write(
                """
                [model.params]
                expert_precision_calibration = "imatrix"
                """
            )
        )
        self.assertEqual(
            collection.model.params.expert_precision_calibration,
            "imatrix",
        )
        runtime = load_config(
            self._write(
                """
                [memory]
                frozen_weight_quantization = "int8"
                expert_precision_plan_path = "expert-precision.json"
                """
            )
        )
        self.assertEqual(
            runtime.memory.expert_precision_plan_path,
            "expert-precision.json",
        )
        with self.assertRaisesRegex(
            ConfigError,
            "expert_precision_plan_path requires",
        ):
            load_config(
                self._write(
                    """
                    [memory]
                    expert_precision_plan_path = "expert-precision.json"
                    """
                )
            )
        with self.assertRaisesRegex(
            ConfigError,
            "Dataset precision calibration requires",
        ):
            load_config(
                self._write(
                    """
                    [model.params]
                    expert_precision_calibration = "imatrix"

                    [memory]
                    frozen_weight_quantization = "int8"
                    """
                )
            )
        with self.assertRaisesRegex(ConfigError, "expert_precision_calibration"):
            load_config(
                self._write(
                    """
                    [model.params]
                    expert_precision_calibration = "unknown"
                    """
                )
            )

    def test_sonic_dispatch_preprocess_config_contract(self) -> None:
        cfg = load_config(
            self._write(
                """
                [memory]
                moe_dispatch_preprocess = "sonic"
                """
            )
        )
        self.assertEqual(cfg.memory.moe_dispatch_preprocess, "sonic")
        validate_training_runtime_config(cfg)

    def test_deepgemm_fp8_forward_config_contract(self) -> None:
        cfg = load_config(
            self._write(
                """
                [memory]
                frozen_weight_quantization = "fp8"
                moe_gemm_backend_forward = "deepgemm_fp8"
                """
            )
        )
        validate_training_runtime_config(cfg)

    def test_flashinfer_rejects_competing_expert_execution_policies(self) -> None:
        memory = {
            "frozen_weight_quantization": "mxfp4",
            "expert_weight_access": "active_dequant",
            "moe_kernel_backend": "flashinfer",
        }
        validate_training_runtime_config(TrainingConfig.from_dict({"memory": memory}))
        for key, value in (
            ("moe_gemm_backend_forward", "bmm"),
            ("moe_gemm_backend_dx", "persistent"),
            ("moe_expert_autograd", "relay_per_expert"),
            ("moe_dispatch_preprocess", "device"),
        ):
            with self.subTest(key=key):
                cfg = TrainingConfig.from_dict({"memory": {**memory, key: value}})
                with self.assertRaisesRegex(ValueError, "flashinfer"):
                    validate_training_runtime_config(cfg)

    def test_deepgemm_fp8_rejects_inherited_all_role_selection(self) -> None:
        cfg = load_config(
            self._write(
                """
                [memory]
                frozen_weight_quantization = "fp8"
                moe_gemm_backend = "deepgemm_fp8"
                """
            )
        )
        with self.assertRaisesRegex(
            ValueError,
            "forward-only frozen-expert backend",
        ):
            validate_training_runtime_config(cfg)

    def test_deepgemm_fp8_rejects_gradient_roles(self) -> None:
        for role in ("dx", "dw"):
            with self.subTest(role=role):
                cfg = load_config(
                    self._write(
                        f"""
                        [memory]
                        frozen_weight_quantization = "fp8"
                        moe_gemm_backend_{role} = "deepgemm_fp8"
                        """
                    )
                )
                with self.assertRaisesRegex(ValueError, "may only be selected"):
                    validate_training_runtime_config(cfg)

    def test_counting_sort_config_default_and_requirement(self) -> None:
        default = TrainingConfig.from_dict({})
        self.assertFalse(default.memory.moe_dispatch_counting_sort)
        enabled = TrainingConfig.from_dict({"memory": {
            "moe_dispatch_preprocess": "device", "moe_dispatch_counting_sort": True,
        }})
        self.assertTrue(enabled.memory.moe_dispatch_counting_sort)
        from mirai.core.moe.runtime.specs import MoEOptimizationPolicy
        self.assertTrue(MoEOptimizationPolicy.from_memory_config(enabled.memory).moe_dispatch_counting_sort)
        invalid = TrainingConfig.from_dict({"memory": {"moe_dispatch_counting_sort": True}})
        with self.assertRaisesRegex(ValueError, "moe_dispatch_preprocess"):
            validate_training_runtime_config(invalid)

    def test_deepgemm_fp8_requires_fp8_quantization(self) -> None:
        cfg = load_config(
            self._write(
                """
                [memory]
                moe_gemm_backend_forward = "deepgemm_fp8"
                """
            )
        )
        with self.assertRaisesRegex(
            ValueError,
            "requires.*frozen_weight_quantization",
        ):
            validate_training_runtime_config(cfg)

    def test_packed_stream_optional_memory_keys_default_off(self) -> None:
        defaults = TrainingConfig.from_dict({})
        self.assertIs(defaults.memory.packed_stream_overlap_telemetry, False)
        self.assertIs(defaults.memory.moe_device_group_offsets, False)
        self.assertIs(defaults.memory.packed_stream_persistent_wave_arena, False)
        self.assertIs(defaults.memory.packed_stream_zero_copy_reads, False)
        self.assertEqual(defaults.memory.packed_stream_cache_eviction, "lru")
        self.assertEqual(defaults.memory.packed_stream_cache_pinned_fraction, 0.0)

    def test_packed_stream_optional_memory_keys_parse_valid_configuration(self) -> None:
        ring = TrainingConfig.from_dict({"memory": {
            "moe_capture_packed_compute_island": True, "moe_packed_graph_ring_depth": 2,
        }})
        self.assertEqual(ring.memory.moe_packed_graph_ring_depth, 2)
        cfg = TrainingConfig.from_dict(
            {
                "memory": {
                    "packed_stream_overlap_telemetry": True,
                    "moe_device_group_offsets": True,
                    "packed_stream_backend": "direct_io",
                    "packed_stream_persistent_wave_arena": True,
                    "packed_stream_zero_copy_reads": True,
                    "packed_stream_cache_gib": 2.0,
                    "packed_stream_cache_eviction": "PINNED_FRACTION",
                    "packed_stream_cache_pinned_fraction": 0.25,
                }
            }
        )
        self.assertIs(cfg.memory.packed_stream_overlap_telemetry, True)
        self.assertIs(cfg.memory.moe_device_group_offsets, True)
        self.assertIs(cfg.memory.packed_stream_persistent_wave_arena, True)
        self.assertIs(cfg.memory.packed_stream_zero_copy_reads, True)
        self.assertEqual(cfg.memory.packed_stream_cache_eviction, "pinned_fraction")
        self.assertEqual(cfg.memory.packed_stream_cache_pinned_fraction, 0.25)

        schedule_cfg = TrainingConfig.from_dict(
            {
                "memory": {
                    "packed_stream_cache_gib": 1.0,
                    "packed_stream_cache_eviction": "Schedule_Opt",
                }
            }
        )
        self.assertEqual(schedule_cfg.memory.packed_stream_cache_eviction, "schedule_opt")
        scan = TrainingConfig.from_dict({"memory": {
            "packed_stream_cache_gib": 1.0, "packed_stream_cache_eviction": "SCAN_RESISTANT",
        }})
        self.assertEqual(scan.memory.packed_stream_cache_eviction, "scan_resistant")
        hot = {"weight_residency_strategy": "stream_disk", "packed_stream_cache_gib": 1.0,
               "packed_stream_cache_eviction": "HOT_SCALES", "packed_stream_cache_pinned_fraction": 0.125}
        self.assertEqual(TrainingConfig.from_dict({"memory": hot}).memory.packed_stream_cache_eviction, "hot_scales")
        for override in ({"packed_stream_cache_gib": 0}, {"packed_stream_cache_pinned_fraction": 0},
                         {"packed_stream_backend": "gds"}):
            with self.assertRaises(ConfigError):
                TrainingConfig.from_dict({"memory": {**hot, **override}})

    def test_shared_runs_require_a_host_disk_cache(self):
        memory = {"weight_residency_strategy": "stream_disk", "packed_stream_cache_gib": 1.0,
                  "packed_stream_share_host_runs": True}
        self.assertFalse(TrainingConfig.from_dict({}).memory.packed_stream_share_host_runs)
        self.assertTrue(TrainingConfig.from_dict({"memory": memory}).memory.packed_stream_share_host_runs)
        for override in ({"packed_stream_backend": "gds"}, {"packed_stream_share_host_runs": 1},
                         {"weight_residency_strategy": "disabled"}, {"packed_stream_cache_gib": 0}):
            with self.assertRaisesRegex(ConfigError, "packed_stream_share_host_runs"):
                TrainingConfig.from_dict({"memory": {**memory, **override}})

    def test_lossless_pages_require_staged_stream(self):
        memory = {"weight_residency_strategy": "stream_disk", "packed_stream_lossless_pages": True}
        self.assertTrue(TrainingConfig.from_dict({"memory": memory}).memory.packed_stream_lossless_pages)
        for override in ({"packed_stream_backend": "direct_io"}, {"packed_stream_lossless_pages": 1},
                         {"weight_residency_strategy": "disabled"}):
            with self.assertRaisesRegex(ConfigError, "packed_stream_lossless_pages"):
                TrainingConfig.from_dict({"memory": {**memory, **override}})

    def test_backward_budget_requires_active_oracle(self):
        memory = {"weight_residency_strategy": "stream_disk", "packed_stream_cache_gib": 1.0,
                  "packed_stream_backward_oracle_depth": 2, "packed_stream_backward_budget_mib": 64}
        self.assertEqual(TrainingConfig.from_dict({"memory": memory}).memory.packed_stream_backward_budget_mib, 64)
        adaptive = {**memory, "packed_stream_adaptive_backward": True}
        self.assertTrue(TrainingConfig.from_dict({"memory": adaptive}).memory.packed_stream_adaptive_backward)
        for override in ({"packed_stream_backward_budget_mib": 0}, {"packed_stream_adaptive_backward": 1}):
            with self.assertRaisesRegex(ConfigError, "packed_stream_adaptive_backward"):
                TrainingConfig.from_dict({"memory": {**adaptive, **override}})
        for override in ({"packed_stream_backward_oracle_depth": 0}, {"packed_stream_backward_budget_mib": -1},
                         {"packed_stream_backward_budget_mib": True}):
            with self.assertRaisesRegex(ConfigError, "packed_stream_backward_budget_mib"):
                TrainingConfig.from_dict({"memory": {**memory, **override}})

    def test_packed_stream_optional_memory_keys_fail_closed(self) -> None:
        invalid_cases = (
            ({"packed_stream_overlap_telemetry": "true"}, "packed_stream_overlap_telemetry"),
            ({"moe_device_group_offsets": 1}, "moe_device_group_offsets"),
            ({"packed_stream_persistent_wave_arena": True}, "packed_stream_persistent_wave_arena"),
            ({"packed_stream_zero_copy_reads": True}, "packed_stream_zero_copy_reads"),
            ({"packed_stream_cache_eviction": "random"}, "packed_stream_cache_eviction"),
            (
                {
                    "packed_stream_cache_eviction": "pinned_fraction",
                    "packed_stream_cache_pinned_fraction": 0.5,
                },
                "packed_stream_cache_gib",
            ),
            (
                {
                    "packed_stream_backend": "gds",
                    "packed_stream_cache_gib": 1.0,
                    "packed_stream_cache_eviction": "pinned_fraction",
                    "packed_stream_cache_pinned_fraction": 0.5,
                },
                "packed_stream_backend",
            ),
            (
                {
                    "packed_stream_backend": "gds",
                    "packed_stream_cache_gib": 1.0,
                    "packed_stream_cache_eviction": "schedule_opt",
                },
                "packed_stream_backend",
            ),
            ({"packed_stream_cache_pinned_fraction": 0.5}, "packed_stream_cache_pinned_fraction"),
            ({"packed_stream_cache_pinned_fraction": 1.1}, "packed_stream_cache_pinned_fraction"),
            ({"packed_stream_cache_pinned_fraction": -0.1}, "packed_stream_cache_pinned_fraction"),
            ({"packed_stream_cache_pinned_fraction": True}, "packed_stream_cache_pinned_fraction"),
        )
        for memory, pattern in invalid_cases:
            with self.subTest(memory=memory):
                with self.assertRaisesRegex(ConfigError, pattern):
                    TrainingConfig.from_dict({"memory": memory})

        with self.assertRaises(ConfigError) as ctx:
            TrainingConfig.from_dict({"memory": {"packed_stream_cache_eviction": "pinned_fraction"}})
        self.assertEqual(
            str(ctx.exception),
            "memory.packed_stream_cache_pinned_fraction must be > 0 when "
            "memory.packed_stream_cache_eviction='pinned_fraction'.",
        )

    def test_cache_validation_isolated_and_sensitive_to_equal_mean_changes(self):
        from unittest.mock import patch
        import torch

        benchmark = _load_benchmark_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sample.jpg").write_bytes(b"media")
            caption = root / "sample.txt"
            cache = root / "live.cache"
            cache.write_bytes(b"live")
            cfg = TrainingConfig()
            cfg.dataset.path = str(root)
            cfg.dataset.cache_path = str(cache)
            for changed in (True, False):
                seen = []

                def build(local, seen=seen, changed=changed):
                    path = Path(local.dataset.path)
                    self.assertNotEqual(path, root)
                    self.assertEqual((path / "sample.jpg").read_bytes(), b"media")
                    self.assertNotEqual(local.dataset.cache_path, str(cache))
                    seen.append((path / "sample.txt").read_text())
                    values = [1, 0] if changed and len(seen) == 2 else [0, 1]
                    return {"records": [{"text_embed": torch.tensor(values)}]}, 0

                with patch.object(benchmark, "_ensure_cache", build):
                    report = benchmark._cmd_cache_validate(None, cfg)
                self.assertEqual(report["status"], "ok" if changed else "failed")
                self.assertNotEqual(*seen)
                self.assertFalse(caption.exists())
                self.assertEqual(cache.read_bytes(), b"live")
                self.assertEqual(cfg.dataset.path, str(root))

    def test_nvme_overlap_simulation_and_trace_replay_metrics(self) -> None:
        benchmark = _load_benchmark_module()
        synthetic = benchmark.simulate_nvme_overlap(
            microbatch_windows=(1, 2, 4, 8),
            layers=8,
            io_ms_per_layer=12.0,
            compute_ms_per_layer_per_mb=10.0,
        )
        trace = [{"io_ms": 12.0, "compute_ms": 10.0} for _ in range(8)]
        replayed = benchmark.replay_nvme_overlap_trace(
            trace,
            microbatch_windows=(1, 2, 4, 8),
        )
        self.assertEqual(synthetic["mode"], "synthetic")
        self.assertEqual(replayed["mode"], "trace_replay")

        for report in (synthetic, replayed):
            results = report["results"]
            self.assertEqual([row["microbatch_window"] for row in results], [1, 2, 4, 8])
            previous_ratio = None
            for row in results:
                self.assertEqual(len(row["per_block"]), 8)
                io_sum = math.fsum(block["t_wait_io_ms"] for block in row["per_block"])
                compute_sum = math.fsum(block["t_block_compute_ms"] for block in row["per_block"])
                exposed_sum = math.fsum(block["exposed_io_wait_ms"] for block in row["per_block"])
                self.assertAlmostEqual(row["t_wait_io_ms"], io_sum)
                self.assertAlmostEqual(row["t_block_compute_ms"], compute_sum)
                self.assertAlmostEqual(row["exposed_io_wait_ms"], exposed_sum)
                self.assertAlmostEqual(row["stall_ratio"], exposed_sum / (compute_sum + exposed_sum))
                self.assertAlmostEqual(row["overlap_efficiency"], 1.0 - (exposed_sum / io_sum))
                if previous_ratio is not None:
                    self.assertLess(row["stall_ratio"], previous_ratio)
                previous_ratio = row["stall_ratio"]

        synthetic_ratios = [row["stall_ratio"] for row in synthetic["results"]]
        replayed_ratios = [row["stall_ratio"] for row in replayed["results"]]
        for synthetic_ratio, replayed_ratio in zip(synthetic_ratios, replayed_ratios, strict=True):
            self.assertAlmostEqual(synthetic_ratio, replayed_ratio)

    def test_nvme_overlap_cli_writes_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out_path = Path(directory) / "nvme-overlap.json"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/tools/benchmark.py",
                    "--nvme-overlap",
                    "--microbatch-windows",
                    "1,2,4,8",
                    "--out",
                    str(out_path),
                ],
                cwd=_REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(out_path.is_file())
            disk_payload = json.loads(out_path.read_text(encoding="utf-8"))
            stdout_payload = json.loads(result.stdout)
            self.assertEqual(stdout_payload, disk_payload)
            self.assertEqual(disk_payload["status"], "ok")
            self.assertEqual(disk_payload["mode"], "synthetic")
            self.assertEqual(disk_payload["microbatch_windows"], [1, 2, 4, 8])
            self.assertEqual(
                [row["microbatch_window"] for row in disk_payload["results"]],
                [1, 2, 4, 8],
            )

            subcommand = subprocess.run(
                [
                    sys.executable,
                    "scripts/tools/benchmark.py",
                    "nvme-overlap",
                    "--microbatch-windows",
                    "1,2,4,8",
                    "--layers",
                    "2",
                ],
                cwd=_REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(subcommand.returncode, 0, subcommand.stderr)
            subcommand_payload = json.loads(subcommand.stdout)
            self.assertEqual(subcommand_payload["status"], "ok")
            self.assertEqual(subcommand_payload["layers"], 2)

    def test_lossy_boundary_codecs_require_dense_checkpoints(self):
        for codec in ("fp8_block256", "fp8_block256_outlier", "int8_block256_outlier"):
            options = {"layerwise_boundary_codec": codec.upper(), "grad_accum_schedule": "layerwise"}
            self.assertEqual(TrainingConfig.from_dict({"training": options}).training.layerwise_boundary_codec, codec)
            with self.assertRaises(ConfigError):
                TrainingConfig.from_dict({"training": {**options, "layerwise_checkpoint_interval": 2}})

    def test_layerwise_microbatch_config_defaults_and_normalization(self) -> None:
        defaults = TrainingConfig.from_dict({})
        self.assertEqual(defaults.training.grad_accum_schedule, "sequential")
        self.assertEqual(defaults.training.layerwise_microbatch_window, 0)
        self.assertEqual(defaults.training.layerwise_boundary_codec, "bf16")
        self.assertEqual(defaults.training.layerwise_boundary_budget_gib, 0.0)
        self.assertEqual(defaults.training.layerwise_joint_host_budget_gib, 0.0)
        self.assertFalse(defaults.training.layerwise_prefer_device_rows)
        self.assertEqual(defaults.training.layerwise_device_return_costs, [])
        self.assertEqual(defaults.training.layerwise_window_prefetch_mib, 0)
        self.assertFalse(defaults.training.layerwise_boundary_prefetch)
        self.assertFalse(defaults.training.layerwise_route_local_replay)
        self.assertTrue(TrainingConfig.from_dict({"training": {
            "grad_accum_schedule": "layerwise", "layerwise_route_local_replay": True,
        }}).training.layerwise_route_local_replay)
        with self.assertRaisesRegex(ConfigError, "layerwise_route_local_replay"):
            TrainingConfig.from_dict({"training": {"layerwise_route_local_replay": True}})
        self.assertEqual(defaults.training.layerwise_vram_tail_layers, 0)
        self.assertEqual(defaults.training.layerwise_host_head_layers, 0)
        head = TrainingConfig.from_dict({
            "training": {"grad_accum_schedule": "layerwise", "layerwise_host_head_layers": 2},
            "memory": {
                "weight_residency_strategy": "stream_disk", "packed_stream_cache_gib": 1,
                "packed_stream_cache_eviction": "scan_resistant", "packed_state_preload": "off",
                "frozen_weight_packed_state_path": "./weights",
            },
        })
        self.assertEqual(head.training.layerwise_host_head_layers, 2)
        self.assertEqual(defaults.training.layerwise_rng_mode, "strict_rng_free")

        cfg = TrainingConfig.from_dict(
            {
                "training": {
                    "gradient_accumulation": 4,
                    "grad_accum_schedule": " LayerWise ",
                    "layerwise_microbatch_window": 2,
                    "layerwise_boundary_codec": " INT8_BLOCK256 ",
                    "layerwise_boundary_budget_gib": 1,
                    "layerwise_joint_host_budget_gib": 2.5,
                    "layerwise_packed_reuse_mib": 16,
                    "layerwise_prefer_device_rows": True,
                    "layerwise_device_return_costs": [100, 500, 0, 0.01],
                    "layerwise_window_prefetch_mib": 8,
                    "layerwise_window_prefetch_policy": "physical",
                    "layerwise_boundary_prefetch": True,
                    "layerwise_vram_tail_layers": 1,
                    "layerwise_rng_mode": " PER_MICROBATCH_FORK ",
                },
                "memory": {
                    "weight_residency_strategy": "stream_disk",
                    "packed_stream_cache_gib": 1,
                    "packed_stream_cache_eviction": "schedule_opt",
                    "packed_state_preload": "off",
                    "frozen_weight_packed_state_path": "./weights",
                }
            }
        )
        self.assertEqual(cfg.training.grad_accum_schedule, "layerwise")
        self.assertEqual(cfg.training.layerwise_microbatch_window, 2)
        self.assertEqual(cfg.training.layerwise_boundary_codec, "int8_block256")
        self.assertEqual(cfg.training.layerwise_boundary_budget_gib, 1.0)
        self.assertEqual(cfg.training.layerwise_joint_host_budget_gib, 2.5)
        self.assertTrue(cfg.training.layerwise_prefer_device_rows)
        self.assertEqual(cfg.training.layerwise_device_return_costs, [100, 500, 0, 0.01])
        self.assertEqual(cfg.training.layerwise_window_prefetch_mib, 8)
        self.assertEqual(cfg.training.layerwise_window_prefetch_policy, "physical")
        self.assertTrue(cfg.training.layerwise_boundary_prefetch)
        self.assertEqual(cfg.training.layerwise_vram_tail_layers, 1)
        self.assertEqual(cfg.training.layerwise_rng_mode, "per_microbatch_fork")

    def test_pinned_checkpoint_requires_async_writer(self) -> None:
        for logging in ({"async_checkpoint_pinned": True},
                        {"async_checkpoint": True, "async_checkpoint_pinned": 1}):
            with self.assertRaisesRegex(ConfigError, "async_checkpoint_pinned"):
                TrainingConfig.from_dict({"logging": logging})
        config = TrainingConfig.from_dict({"logging": {
            "async_checkpoint": True, "async_checkpoint_pinned": True, "async_checkpoint_max_gib": 1,
        }})
        self.assertTrue(config.logging.async_checkpoint_pinned)

    def test_layerwise_replay_costs(self) -> None:
        cfg = TrainingConfig.from_dict({"training": {
            "grad_accum_schedule": "layerwise", "layerwise_checkpoint_interval": 2,
            "layerwise_replay_costs_ms": [2, 0.1],
        }})
        self.assertEqual(cfg.training.layerwise_checkpoint_interval, 2)
        self.assertEqual(cfg.training.layerwise_replay_costs_ms, [2.0, 0.1])
        self.assertEqual(cfg.training.layerwise_replay_read_ms_per_mib, 0)
        self.assertEqual(cfg.training.layerwise_replay_read_basis, "logical")
        self.assertEqual(cfg.training.layerwise_checkpoint_transfer_ms, [])
        for invalid in (1, [1], [1, 2, 3], [True, 1], [1, -1], [0, float("inf")]):
            with self.assertRaisesRegex(ConfigError, "layerwise_checkpoint_transfer_ms"):
                TrainingConfig.from_dict({"training": {
                    "grad_accum_schedule": "layerwise", "layerwise_checkpoint_interval": 2,
                    "layerwise_replay_costs_ms": [2, 0.1], "layerwise_checkpoint_transfer_ms": invalid,
                }})
        adaptive = TrainingConfig.from_dict({
            "training": {
                "grad_accum_schedule": "layerwise", "layerwise_checkpoint_interval": 2,
                "layerwise_replay_costs_ms": [2, 0.1], "layerwise_replay_read_ms_per_mib": 0.2,
                "layerwise_replay_read_basis": "storage",
                "layerwise_moe_reconstruction_mib": 32,
            },
            "memory": {
                "weight_residency_strategy": "stream_disk", "packed_state_preload": "off",
                "frozen_weight_packed_state_path": "./weights",
            },
        })
        self.assertEqual(adaptive.training.layerwise_replay_read_ms_per_mib, 0.2)
        self.assertEqual(adaptive.training.layerwise_replay_read_basis, "storage")
        self.assertEqual(adaptive.training.layerwise_moe_reconstruction_mib, 32)

    def test_layerwise_microbatch_config_rejects_invalid_values(self) -> None:
        invalid_cases = (
            ({"grad_accum_schedule": "parallel"}, "grad_accum_schedule"),
            ({"layerwise_checkpoint_transfer_ms": [1, 1]}, "layerwise_checkpoint_transfer_ms"),
            ({"layerwise_replay_read_ms_per_mib": True}, "layerwise_replay_read_ms_per_mib"),
            ({"layerwise_replay_read_basis": "storage"}, "layerwise_replay_read_basis"),
            ({"layerwise_replay_read_basis": "invalid"}, "layerwise_replay_read_basis"),
            ({"layerwise_moe_reconstruction_mib": 1}, "layerwise_moe_reconstruction_mib"),
            ({"layerwise_moe_reconstruction_mib": True}, "layerwise_moe_reconstruction_mib"),
            ({"layerwise_replay_read_ms_per_mib": -1}, "layerwise_replay_read_ms_per_mib"),
            ({"layerwise_replay_read_ms_per_mib": math.inf}, "layerwise_replay_read_ms_per_mib"),
            ({"layerwise_replay_read_ms_per_mib": 1}, "layerwise_replay_read_ms_per_mib"),
            ({"grad_accum_schedule": "layerwise", "layerwise_checkpoint_interval": 2,
              "layerwise_replay_costs_ms": [1], "layerwise_replay_read_ms_per_mib": 1}, "layerwise_replay_read_ms_per_mib"),
            ({"grad_accum_schedule": 1}, "grad_accum_schedule"),
            ({"layerwise_microbatch_window": -1}, "layerwise_microbatch_window"),
            ({"layerwise_microbatch_window": True}, "layerwise_microbatch_window"),
            ({"layerwise_microbatch_window": 1.0}, "layerwise_microbatch_window"),
            ({"layerwise_boundary_codec": "fp8"}, "layerwise_boundary_codec"),
            ({"layerwise_boundary_codec": 8}, "layerwise_boundary_codec"),
            ({"layerwise_boundary_budget_gib": -0.1}, "layerwise_boundary_budget_gib"),
            ({"layerwise_boundary_budget_gib": math.inf}, "layerwise_boundary_budget_gib"),
            ({"layerwise_boundary_budget_gib": math.nan}, "layerwise_boundary_budget_gib"),
            ({"layerwise_boundary_budget_gib": True}, "layerwise_boundary_budget_gib"),
            ({"layerwise_joint_host_budget_gib": True}, "layerwise_joint_host_budget_gib"),
            ({"layerwise_auto_window": 1}, "layerwise_auto_window"),
            ({"layerwise_checkpoint_interval": True}, "layerwise_checkpoint_interval"),
            ({"layerwise_replay_costs_ms": [1]}, "layerwise_replay_costs_ms"),
            ({"grad_accum_schedule": "layerwise", "layerwise_checkpoint_interval": 2,
              "layerwise_replay_costs_ms": [False]}, "layerwise_replay_costs_ms"),
            ({"grad_accum_schedule": "layerwise", "layerwise_checkpoint_interval": 2,
              "layerwise_replay_costs_ms": [-1]}, "layerwise_replay_costs_ms"),
            ({"layerwise_checkpoint_interval": 0}, "layerwise_checkpoint_interval"),
            ({"grad_accum_schedule": "layerwise", "layerwise_checkpoint_interval": 2,
              "layerwise_boundary_codec": "int8_block256"},
             "layerwise_checkpoint_interval"),
            ({"layerwise_pinned_boundary_layers": -2}, "layerwise_pinned_boundary_layers"),
            ({"layerwise_pinned_boundary_layers": True}, "layerwise_pinned_boundary_layers"),
            ({"layerwise_skip_frozen_prefix": 1}, "layerwise_skip_frozen_prefix"),
            ({"layerwise_packed_reuse_mib": True}, "layerwise_packed_reuse_mib"),
            ({"layerwise_prefer_device_rows": 1}, "layerwise_prefer_device_rows"),
            ({"layerwise_device_return_costs": [1, 2, 0, 0]}, "layerwise_device_return_costs"),
            *[({"grad_accum_schedule": "layerwise", "layerwise_prefer_device_rows": True,
                "layerwise_packed_reuse_mib": 1, "layerwise_device_return_costs": invalid},
               "layerwise_device_return_costs") for invalid in (False, [1], [1, 0, 0, 0], [1, 2, -1, 0], [1, 2, 0, math.nan])],
            ({"layerwise_window_prefetch_mib": 1}, "layerwise_window_prefetch_mib"),
            ({"layerwise_window_prefetch_policy": "mass"}, "layerwise_window_prefetch_policy"),
            ({"layerwise_window_prefetch_policy": []}, "layerwise_window_prefetch_policy"),
            ({"grad_accum_schedule": "layerwise", "layerwise_window_prefetch_mib": True},
             "layerwise_window_prefetch_mib"),
            ({"grad_accum_schedule": "layerwise", "layerwise_window_prefetch_mib": -1},
             "layerwise_window_prefetch_mib"),
            ({"grad_accum_schedule": "layerwise", "layerwise_window_prefetch_mib": 2},
             "layerwise_window_prefetch_mib"),
            ({"grad_accum_schedule": "layerwise", "layerwise_prefer_device_rows": True}, "layerwise_prefer_device_rows"),
            ({"layerwise_packed_reuse_mib": -1}, "layerwise_packed_reuse_mib"),
            ({"layerwise_backward_lookahead": 0}, "layerwise_backward_lookahead"),
            ({"layerwise_joint_host_budget_gib": math.inf}, "layerwise_joint_host_budget_gib"),
            ({"layerwise_joint_host_budget_gib": math.nan}, "layerwise_joint_host_budget_gib"),
            ({"layerwise_joint_host_budget_gib": -1}, "layerwise_joint_host_budget_gib"),
            ({"layerwise_boundary_prefetch": 1}, "layerwise_boundary_prefetch"),
            ({"layerwise_boundary_prefetch": True}, "layerwise_boundary_prefetch"),
            ({"layerwise_joint_host_budget_gib": 1}, "layerwise_joint_host_budget_gib"),
            ({"grad_accum_schedule": "layerwise", "layerwise_joint_host_budget_gib": 1}, "joint_host_budget"),
            ({"layerwise_vram_tail_layers": -1}, "layerwise_vram_tail_layers"),
            ({"layerwise_host_head_layers": -1}, "layerwise_host_head_layers"),
            ({"layerwise_host_head_layers": False}, "layerwise_host_head_layers"),
            ({"layerwise_host_head_layers": 1}, "layerwise_host_head_layers"),
            ({"grad_accum_schedule": "layerwise", "layerwise_host_head_layers": 1}, "layerwise_host_head_layers"),
            ({"layerwise_vram_tail_layers": False}, "layerwise_vram_tail_layers"),
            ({"layerwise_vram_tail_layers": 1.0}, "layerwise_vram_tail_layers"),
            ({"layerwise_rng_mode": "capture"}, "layerwise_rng_mode"),
            ({"layerwise_rng_mode": None}, "layerwise_rng_mode"),
        )
        for training, pattern in invalid_cases:
            with self.subTest(training=training):
                with self.assertRaisesRegex(ConfigError, pattern):
                    TrainingConfig.from_dict({"training": training})

    def test_layerwise_microbatch_window_requires_accumulation_when_enabled(self) -> None:
        base = {"grad_accum_schedule": "layerwise", "gradient_accumulation": 2}
        TrainingConfig.from_dict({"training": {**base, "layerwise_microbatch_window": 0}})
        TrainingConfig.from_dict({"training": {**base, "layerwise_microbatch_window": 2}})
        with self.assertRaisesRegex(ConfigError, "layerwise_microbatch_window"):
            TrainingConfig.from_dict({"training": {**base, "layerwise_microbatch_window": 3}})

    def test_layerwise_microbatch_cross_key_validation_fails_closed(self) -> None:
        layerwise = {
            "grad_accum_schedule": "layerwise",
            "gradient_accumulation": 2,
        }
        cases = (
            ({"adapter": {"type": "selected_expert"}}, "adapter.type"),
            ({"optimizer": {"in_backward_expert_step": True}}, "in_backward_expert_step"),
            ({"training": {"gradient_cpu_offload": True}}, "gradient_cpu_offload"),
            ({"training": {"fp4_training_recipe": "mxfp4_grad"}}, "fp4_training_recipe"),
            ({"training": {"backward_compaction_mode": "lrmoe"}}, "backward_compaction_mode"),
            ({"memory": {"microbatch_weight_cache": True}}, "microbatch_weight_cache"),
            ({"memory": {"unified_paged_vram_pool": True, "unified_paged_vram_pool_gib": 1.0}}, "unified_paged_vram_pool"),
            ({"memory": {"packed_stream_backend": "gds"}}, "GDS"),
        )
        for patch, pattern in cases:
            with self.subTest(patch=patch):
                payload = {"training": dict(layerwise)}
                for section, values in patch.items():
                    if section == "training":
                        payload["training"].update(values)
                    else:
                        payload[section] = values
                with self.assertRaisesRegex(ConfigError, pattern):
                    TrainingConfig.from_dict(payload)


if __name__ == "__main__":
    unittest.main()


def test_shipped_residency_profiles():
    root = _REPO_ROOT / "configs"
    configs = {path.stem + "/" + path.parent.name: load_config(path) for path in root.rglob("*.toml")}
    import torch

    from mirai.vendors.agnes_video.dit import AgnesDiT, AgnesDiTConfig

    with torch.device("meta"):
        blocks = AgnesDiT(AgnesDiTConfig()).block.layers
    slot_bytes = max(sum(2 * p.numel() for p in block.parameters()) for block in blocks)
    assert 4 * slot_bytes <= configs["train_24gb_64gb_ram/agnes_video"].memory.max_pinned_host_gib * 2**30
    assert len(configs) >= 40
    for mode in ("train", "inference"):
        for tier in ("24gb_64gb", "32gb_96gb"):
            cfg = configs[f"{mode}_{tier}_ram/agnes_video"]
            phase = cfg.training if mode == "train" else cfg.inference
            assert phase.block_swap_mode == "async"
            assert cfg.memory.block_swap_transfer_strategy == "flat_ring"
    assert configs["inference_32gb_96gb_ram/agnes_video"].inference.cfg_mode == "batched"
    fast = configs["inference_nf4_80gb_fast/magi2_preview"]
    assert fast.training.blocks_to_swap == fast.inference.blocks_to_swap == 0
    assert fast.inference.cfg_mode == "paired"
    assert fast.inference.stage_vae_after_denoiser is True
    assert configs["train_bf16/lingbot_video"].adapter.expert_tensor_lora_backend == "activation"
    for key, cfg in configs.items():
        if key.startswith(("inference_nvfp4_disk_stream_", "train_nvfp4_pingpong_")):
            assert cfg.model.params.family_params["expert_fused_fp4"]
            assert cfg.model.params.family_params["expert_nvfp4_native_layout"]
