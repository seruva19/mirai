from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

from mirai.core.moe.runtime.expert_transfer_profile import (
    ExpertTransferProfile, build_expert_transfer_profile, load_expert_transfer_profile,
    recommend_transfer_policy, save_expert_transfer_profile,
    validate_expert_transfer_profile_identity,
)


class ExpertTransferProfileTests(unittest.TestCase):
    def test_checked_profile_revalidates_before_use(self):
        from mirai.core.moe.runtime import expert_transfer_profile as runtime

        identity = dict(gpu_name="gpu", compute_capability="8.6", expert_format="nf4")
        options = dict(**identity, expert_bytes=512, working_set_experts=8, cache_budget_gib=1,
                       h2d_gib_per_second=10, routed_compute_gib_per_second=20, benchmark_protocol={})
        with patch.object(runtime, "_hardware_digest", return_value="a" * 64) as digest, \
                patch.object(runtime, "_probe_h2d", return_value=10) as probe:
            legacy = build_expert_transfer_profile(**options)
            validate_expert_transfer_profile_identity(legacy, **identity)
            probe.assert_not_called()
            digest.assert_not_called()
            self.assertNotIn("hardware_digest", legacy.to_dict())
            profile = build_expert_transfer_profile(
                **options, checked_device=0, volume_path="cache", minimum_probe_ratio=0.8,
            )
            self.assertEqual(ExpertTransferProfile.from_dict(profile.to_dict()), profile)
            for key, invalid in (("minimum_probe_ratio", True), ("minimum_probe_ratio", 1.1),
                                 ("bind_volume", 0), ("probe_gib_per_second", float("nan")),
                                 ("hardware_digest", "wrong"), ("schema", runtime.SCHEMA)):
                with self.assertRaises(ValueError):
                    ExpertTransferProfile.from_dict({**profile.to_dict(), key: invalid})
            probe.reset_mock()
            with self.assertRaisesRegex(ValueError, "bound packed volume"):
                validate_expert_transfer_profile_identity(profile, **identity, device=0)
            digest.return_value = "b" * 64
            with self.assertRaisesRegex(ValueError, "volume changed"):
                validate_expert_transfer_profile_identity(profile, **identity, device=0, volume_path="other")
            probe.assert_not_called()
            digest.return_value = "a" * 64
            probe.return_value = 8
            validate_expert_transfer_profile_identity(profile, **identity, device=0, volume_path="cache")
            digest.assert_called_with(0, "cache")
            probe.return_value = 7.99
            with self.assertRaisesRegex(ValueError, "H2D probe"):
                validate_expert_transfer_profile_identity(profile, **identity, device=0, volume_path="cache")

    def test_device_driver_and_filesystem_identity(self):
        from mirai.core.moe.runtime import expert_transfer_profile as runtime

        props = SimpleNamespace(uuid="first")
        with patch("torch.cuda.get_device_properties", return_value=props), \
                patch.object(runtime.subprocess, "check_output", return_value="123.4\n") as driver:
            with tempfile.TemporaryDirectory() as directory:
                manifest = Path(directory) / "manifest.json"
                manifest.write_bytes(b'{"version":1}')
                digest = runtime._hardware_digest(0, directory)
                self.assertEqual(digest, runtime._hardware_digest(0, manifest))
                manifest.write_bytes(b'{"version":2}')
                self.assertNotEqual(digest, runtime._hardware_digest(0, directory))
                packed = Path(directory) / "weights.safetensors"
                prefix = (2).to_bytes(8, "little")
                packed.write_bytes(prefix + b"{}data")
                layout = runtime._packed_layout(packed)
                packed.write_bytes(prefix + b"{}more")
                self.assertEqual(layout, runtime._packed_layout(packed))
                packed.write_bytes(prefix + b"[]more")
                self.assertNotEqual(layout, runtime._packed_layout(packed))
                packed.write_bytes(prefix + b"{")
                with self.assertRaisesRegex(ValueError, "header length"):
                    runtime._packed_layout(packed)
            self.assertNotEqual(digest, runtime._hardware_digest(0, None))
            digest = runtime._hardware_digest(0, None)
            props.uuid = "second"
            self.assertNotEqual(digest, runtime._hardware_digest(0, None))
            props.uuid = "first"
            driver.return_value = "124.1"
            self.assertNotEqual(digest, runtime._hardware_digest(0, None))
            driver.side_effect = OSError()
            with self.assertRaisesRegex(ValueError, "NVIDIA driver"):
                runtime._hardware_digest(0, ".")

    def test_fixed_probe_uses_cuda_events(self):
        import torch
        from mirai.core.moe.runtime import expert_transfer_profile as runtime

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.assertGreater(runtime._probe_h2d(torch.cuda.current_device()), 0)

    def test_recommendation_is_bounded_and_round_trips(self) -> None:
        cache, depth = recommend_transfer_policy(
            h2d_gib_per_second=16.0, routed_compute_gib_per_second=64.0,
            expert_bytes=64 * 1024 * 1024, working_set_experts=32,
            cache_budget_gib=1.25,
        )
        self.assertEqual((cache, depth), (1.25, 4))
        profile = ExpertTransferProfile(
            gpu_name="test-gpu", compute_capability="8.0", expert_format="int8",
            expert_bytes=64 * 1024 * 1024, h2d_gib_per_second=16.0,
            routed_compute_gib_per_second=64.0, recommended_device_cache_gib=cache,
            recommended_prefetch_depth=depth, benchmark_fingerprint="test-v1",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            save_expert_transfer_profile(path, profile)
            self.assertEqual(load_expert_transfer_profile(path), profile)

    def test_invalid_and_unknown_data_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "working_set_experts"):
            recommend_transfer_policy(h2d_gib_per_second=1, routed_compute_gib_per_second=1, expert_bytes=1, working_set_experts=0, cache_budget_gib=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text('{"schema":"mirai.expert_transfer_profile.v1","extra":1}')
            with self.assertRaisesRegex(ValueError, "Unknown"):
                load_expert_transfer_profile(path)
            path.write_text('{"schema":"mirai.expert_transfer_profile.v1"}')
            with self.assertRaisesRegex(ValueError, "Missing"):
                load_expert_transfer_profile(path)

    def test_profile_fills_only_unset_runtime_values(self) -> None:
        from mirai.core.moe.runtime.specs import MoEOptimizationPolicy

        profile = ExpertTransferProfile(
            gpu_name="test-gpu", compute_capability="8.0", expert_format="int8",
            expert_bytes=1024, h2d_gib_per_second=12.0,
            routed_compute_gib_per_second=24.0, recommended_device_cache_gib=2.0,
            recommended_prefetch_depth=2, benchmark_fingerprint="test-v1",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            save_expert_transfer_profile(path, profile)
            resolved = MoEOptimizationPolicy.from_memory_config(SimpleNamespace(
                expert_transfer_profile_path=str(path), expert_device_cache_gib=0.0,
                packed_stream_prefetch_depth=0,
            ))
            self.assertEqual(resolved.expert_device_cache_gib, 2.0)
            self.assertEqual(resolved.packed_stream_prefetch_depth, 2)
            explicit = MoEOptimizationPolicy.from_memory_config(SimpleNamespace(
                expert_transfer_profile_path=str(path), expert_device_cache_gib=0.5,
                packed_stream_prefetch_depth=3,
            ))
            self.assertEqual(explicit.expert_device_cache_gib, 0.5)
            self.assertEqual(explicit.packed_stream_prefetch_depth, 3)

    def test_builder_fingerprints_protocol_and_derives_policy(self) -> None:
        profile = build_expert_transfer_profile(
            gpu_name="gpu", compute_capability="9.0", expert_format="bf16",
            expert_bytes=1024, working_set_experts=8, cache_budget_gib=1.0,
            h2d_gib_per_second=20.0, routed_compute_gib_per_second=40.0,
            benchmark_protocol={"iterations": 10, "shape": [8, 16]},
        )
        self.assertEqual(len(profile.benchmark_fingerprint), 64)
        self.assertEqual(profile.recommended_prefetch_depth, 2)
        self.assertEqual(profile.recommended_device_cache_gib, 0.0)

        int8_profile = build_expert_transfer_profile(
            gpu_name="gpu", compute_capability="9.0", expert_format="int8",
            expert_bytes=1024, working_set_experts=8, cache_budget_gib=1.0,
            h2d_gib_per_second=20.0, routed_compute_gib_per_second=40.0,
            benchmark_protocol={"iterations": 10, "shape": [8, 16]},
        )
        self.assertGreater(int8_profile.recommended_device_cache_gib, 0.0)

    def test_runtime_identity_mismatch_fails_explicitly(self) -> None:
        profile = ExpertTransferProfile(
            gpu_name="gpu-a", compute_capability="9.0", expert_format="int8",
            expert_bytes=1024, h2d_gib_per_second=10,
            routed_compute_gib_per_second=20, recommended_device_cache_gib=1,
            recommended_prefetch_depth=2, benchmark_fingerprint="test",
        )
        validate_expert_transfer_profile_identity(
            profile, gpu_name="gpu-a", compute_capability="9.0",
            expert_format="INT8",
        )
        with self.assertRaisesRegex(ValueError, "gpu_name.*gpu-b"):
            validate_expert_transfer_profile_identity(
                profile, gpu_name="gpu-b", compute_capability="9.0",
                expert_format="int8",
            )
        with self.assertRaisesRegex(ValueError, "expert_format"):
            validate_expert_transfer_profile_identity(
                profile, gpu_name="gpu-a", compute_capability="9.0",
                expert_format="bf16",
            )


if __name__ == "__main__":
    unittest.main()
