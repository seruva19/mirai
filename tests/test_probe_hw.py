from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

from scripts.tools import probe_hw


def _write_pci_device(
    root: Path,
    bdf: str,
    *,
    dev_class: str,
    cur_speed: str,
    max_speed: str,
    cur_width: int,
    max_width: int,
    vendor: str = "0x10de",
    device: str = "0x2b85",
) -> Path:
    dev_dir = root / bdf
    dev_dir.mkdir(parents=True, exist_ok=True)
    (dev_dir / "class").write_text(f"{dev_class}\n", encoding="utf-8")
    (dev_dir / "vendor").write_text(f"{vendor}\n", encoding="utf-8")
    (dev_dir / "device").write_text(f"{device}\n", encoding="utf-8")
    (dev_dir / "current_link_speed").write_text(f"{cur_speed}\n", encoding="utf-8")
    (dev_dir / "max_link_speed").write_text(f"{max_speed}\n", encoding="utf-8")
    (dev_dir / "current_link_width").write_text(f"{cur_width}\n", encoding="utf-8")
    (dev_dir / "max_link_width").write_text(f"{max_width}\n", encoding="utf-8")
    (dev_dir / "numa_node").write_text("0\n", encoding="utf-8")
    return dev_dir


class ProbeHwTests(unittest.TestCase):
    def test_discover_pcie_topology_detects_degraded_gpu_and_nvme(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sysfs = Path(tmp) / "devices"
            _write_pci_device(
                sysfs,
                "pci_gpu_0",
                dev_class="0x030000",
                cur_speed="16.0 GT/s PCIe",
                max_speed="32.0 GT/s PCIe",
                cur_width=8,
                max_width=16,
            )
            _write_pci_device(
                sysfs,
                "pci_nvme_0",
                dev_class="0x010802",
                cur_speed="32.0 GT/s PCIe",
                max_speed="32.0 GT/s PCIe",
                cur_width=4,
                max_width=4,
                vendor="0x144d",
                device="0xa80d",
            )

            topo = probe_hw.discover_pcie_topology(sysfs_root=sysfs)
            self.assertTrue(topo.sysfs_available)
            self.assertEqual(len(topo.gpus), 1)
            self.assertTrue(topo.gpus[0].degraded_link)
            self.assertIn("width x8 < max x16", topo.gpus[0].degradation_reason or "")
            self.assertIn("16 GT/s < max 32 GT/s", topo.gpus[0].degradation_reason or "")
            self.assertEqual(len(topo.nvme_controllers), 1)
            self.assertFalse(topo.nvme_controllers[0].degraded_link)
            self.assertTrue(any("GPU pci_gpu_0" in w for w in topo.warnings))

    def test_extract_upstream_bridges_identifies_shared_root_port(self) -> None:
        from pathlib import PurePosixPath

        class _FakePath:
            def __init__(self, raw: str) -> None:
                self._p = PurePosixPath(raw)

            def resolve(self) -> PurePosixPath:
                return self._p

        bridges = probe_hw._extract_upstream_bridges(
            _FakePath("/sys/devices/pci0000:00/0000:00:02.1/0000:03:00.0/0000:04:00.0"),  # type: ignore[arg-type]
            "0000:04:00.0",
        )
        self.assertEqual(bridges, ("0000:00:02.1", "0000:03:00.0"))

    def test_asymmetric_multi_root_weights_and_valid_toml_snippet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_fast = Path(tmp) / "fast"
            root_slow = Path(tmp) / "slow"
            root_fast.mkdir()
            root_slow.mkdir()
            shard_fast = root_fast / "layer0.safetensors"
            shard_slow = root_slow / "layer1.safetensors"
            payload = bytes(range(256)) * 128  # 32 KiB
            shard_fast.write_bytes(payload)
            shard_slow.write_bytes(payload)

            def fake_dio(path: Path | str) -> probe_hw.DioAlignInfo:
                return probe_hw.DioAlignInfo(
                    path=str(path),
                    mem_align=4096,
                    offset_align=4096,
                    supported=True,
                    source="statx",
                )

            def fake_read(
                file_path: Path,
                *,
                start_offset: int,
                target_bytes: int,
                chunk_bytes: int,
                align_bytes: int,
                use_direct: bool,
            ) -> tuple[int, float, bool]:
                _ = (start_offset, target_bytes, chunk_bytes, align_bytes, use_direct)
                # 13.5 GB/s on fast root, 6.75 GB/s on slow root -> exact 2:1 ratio
                bytes_read = 13_500_000 if "fast" in str(file_path) else 6_750_000
                return bytes_read, 0.001, True

            def fake_cuda(**_kwargs: object) -> probe_hw.CudaProbeResult:
                return probe_hw.CudaProbeResult(
                    available=True,
                    device_name="Blackwell Test GPU",
                    compute_capability=(12, 0),
                    total_vram_gib=32.0,
                    async_engine_count=1,
                    pinned_h2d_gb_s=54.0,
                    matched_tier="sm120_vram_le_32_gib",
                )

            report = probe_hw.run_hardware_probe(
                storage_paths=[root_fast, root_slow],
                sample_mib=0.016,
                chunk_mib=0.008,
                use_direct=False,
                sysfs_root=Path(tmp) / "missing_sysfs",
                dio_probe_fn=fake_dio,
                read_window_fn=fake_read,
                cuda_probe_fn=fake_cuda,
                ram_detect_fn=lambda: (96.0, 82.0),
            )

            self.assertEqual(len(report.storage_probes), 2)
            self.assertEqual(
                report.recommendation.shard_root_weights,
                ((str(root_fast), 2), (str(root_slow), 1)),
            )
            self.assertEqual(report.recommendation.exclusive_host_ram_budget_gib, 80.0)
            self.assertEqual(report.recommendation.vram_budget_gib, 24.0)
            self.assertEqual(report.recommendation.matched_tier, "sm120_vram_le_32_gib")
            self.assertTrue(
                any("1 copy engine" in w for w in report.recommendation.warnings)
            )

            snippet = probe_hw.render_toml_snippet(report)
            parsed = tomllib.loads(snippet)
            self.assertIn("memory", parsed)
            from mirai.config.schema import TrainingConfig

            config = TrainingConfig.from_dict(parsed)
            self.assertEqual(config.memory.device_residency_budget_gib, 24.0)
            self.assertIn("# host_ram_budget_gib = 80.0", snippet)
            self.assertIn("# shard_roots =", snippet)
            self.assertIn('grad_accum_schedule = "layerwise"', snippet)
            self.assertNotIn("layerwise_microbatch_window", parsed["training"])
            constrained = probe_hw.build_hardware_recommendation(
                total_ram_gib=96, available_ram_gib=2, pcie_topology=report.pcie_topology,
                storage_probes=report.storage_probes, cuda=report.cuda,
                aggregate_concurrent_gb_s=report.aggregate_concurrent_gb_s,
            )
            self.assertEqual(constrained.exclusive_host_ram_budget_gib, 1.5)

    def test_real_non_overlapping_read_and_cli_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "weights.safetensors"
            shard.write_bytes(b"\x5a" * (128 * 1024))

            report = probe_hw.run_hardware_probe(
                storage_paths=[shard],
                sample_mib=0.032,
                chunk_mib=0.016,
                use_direct=False,
                skip_cuda=True,
                sysfs_root=Path(tmp) / "no_sysfs",
            )
            self.assertEqual(len(report.storage_probes), 1)
            probe = report.storage_probes[0]
            self.assertGreater(probe.bytes_read_solo, 0)
            self.assertGreater(probe.bytes_read_concurrent, 0)
            self.assertGreater(probe.solo_read_gb_s, 0.0)

            from io import StringIO
            from unittest import mock

            buf = StringIO()
            with mock.patch("sys.stdout", buf):
                rc = probe_hw.main(
                    [
                        "--path",
                        str(shard),
                        "--sample-mib",
                        "0.032",
                        "--chunk-mib",
                        "0.016",
                        "--no-direct",
                        "--skip-cuda",
                        "--sysfs-root",
                        str(Path(tmp) / "no_sysfs"),
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(len(payload["storage_probes"]), 1)
            self.assertEqual(
                payload["recommendation"]["shard_roots_cli"],
                f"{shard}:1",
            )

    def test_small_file_skips_overlapping_concurrent_pass_and_exact_vram_tier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tiny = Path(tmp) / "tiny.safetensors"
            tiny.write_bytes(b"\x11" * 4096)
            offsets: list[int] = []

            def track_read(
                file_path: Path,
                *,
                start_offset: int,
                target_bytes: int,
                chunk_bytes: int,
                align_bytes: int,
                use_direct: bool,
            ) -> tuple[int, float, bool]:
                _ = (file_path, chunk_bytes, align_bytes, use_direct)
                offsets.append(start_offset)
                return target_bytes, 0.001, False

            captured_cuda_kwargs: dict[str, object] = {}

            def capture_cuda(**kwargs: object) -> probe_hw.CudaProbeResult:
                captured_cuda_kwargs.update(kwargs)
                return probe_hw.CudaProbeResult(
                    available=True,
                    device_name="Blackwell 32.004 GiB",
                    compute_capability=(12, 0),
                    total_vram_gib=32.0,
                    exact_vram_gib=32.004,
                    matched_tier="sm120_vram_gt_32_gib",
                )

            report = probe_hw.run_hardware_probe(
                storage_paths=[tiny],
                sample_mib=0.016,
                chunk_mib=0.004,
                use_direct=False,
                sysfs_root=Path(tmp) / "no_sysfs",
                read_window_fn=track_read,
                cuda_probe_fn=capture_cuda,
                ram_detect_fn=lambda: (64.0, 50.0),
            )
            self.assertEqual(offsets, [0])
            self.assertEqual(report.storage_probes[0].bytes_read_concurrent, 0)
            self.assertTrue(
                any("too small for two disjoint" in w for w in report.recommendation.warnings)
            )
            self.assertEqual(captured_cuda_kwargs.get("use_direct"), False)
            # exact_vram_gib > 32.0 uses 0.80 budget fraction (25.6 GiB), not 0.75 (24.0 GiB).
            self.assertEqual(report.recommendation.vram_budget_gib, 25.6)


if __name__ == "__main__":
    unittest.main()
