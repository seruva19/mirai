from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
import os

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class ResumeEquivalenceTests(unittest.TestCase):
    def _assert_state_tree_equal(self, left, right, *, path: str = "root") -> None:
        if torch.is_tensor(left) or torch.is_tensor(right):
            self.assertTrue(
                torch.is_tensor(left) and torch.is_tensor(right),
                path,
            )
            self.assertTrue(torch.equal(left, right), path)
            return
        if isinstance(left, dict) or isinstance(right, dict):
            self.assertIsInstance(left, dict, path)
            self.assertIsInstance(right, dict, path)
            self.assertEqual(set(left), set(right), path)
            for key in sorted(left, key=str):
                self._assert_state_tree_equal(
                    left[key],
                    right[key],
                    path=f"{path}.{key}",
                )
            return
        if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
            self.assertEqual(type(left), type(right), path)
            self.assertEqual(len(left), len(right), path)
            for index, (left_item, right_item) in enumerate(zip(left, right)):
                self._assert_state_tree_equal(
                    left_item,
                    right_item,
                    path=f"{path}[{index}]",
                )
            return
        self.assertEqual(left, right, path)

    def _write_config(
        self,
        *,
        path: Path,
        data_dir: Path,
        cache_path: Path,
        out_dir: Path,
        max_steps: int,
        auto_preprocess_cache: bool = False,
        async_updates: bool = False,
    ) -> None:
        path.write_text(
            textwrap.dedent(
                f"""
                preset = "sparse_moe_test"

                [model]
                type = "sparse_moe_test"

                [dataset]
                path = "{data_dir.as_posix()}"
                cache_path = "{cache_path.as_posix()}"
                auto_preprocess_cache = {str(auto_preprocess_cache).lower()}

                [training]
                max_steps = {max_steps}
                batch_size = 1
                gradient_accumulation = 1
                seed = 999
                gradient_cpu_offload = true
                ema_enabled = {str(not async_updates).lower()}
                ema_decay = 0.95
                posthoc_ema_enabled = {str(not async_updates).lower()}
                posthoc_ema_profile_stds = [0.05, 0.1]
                posthoc_ema_snapshot_every_n_steps = {0 if async_updates else 1}

                [optimizer]
                type = "{'async_cpu_adamw' if async_updates else 'adamw'}"
                stochastic_rounding = {str(not async_updates).lower()}

                [logging]
                output_dir = "{out_dir.as_posix()}"
                save_every_n_steps = 1
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )

    def test_lazy_cache_creation_binds_checkpoint_lineage_for_resume(self) -> None:
        from mirai.core.lineage import snapshot_descriptor_for_path

        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            data_dir = tmpdir / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            torch.save(torch.tensor([0.1], dtype=torch.float32), data_dir / "sample.pt")
            (data_dir / "sample.txt").write_text("caption", encoding="utf-8")

            cache_path = tmpdir / "cache" / "dataset_cache.pt"
            out_dir = tmpdir / "run"
            first_config = tmpdir / "first.toml"
            resume_config = tmpdir / "resume.toml"
            self._write_config(
                path=first_config,
                data_dir=data_dir,
                cache_path=cache_path,
                out_dir=out_dir,
                max_steps=1,
                auto_preprocess_cache=True,
            )
            self._write_config(
                path=resume_config,
                data_dir=data_dir,
                cache_path=cache_path,
                out_dir=out_dir,
                max_steps=2,
                auto_preprocess_cache=True,
            )

            self.assertFalse(cache_path.exists())
            self._run(
                repo_root,
                [sys.executable, "scripts/train.py", "--config", str(first_config)],
            )
            first_checkpoint = torch.load(
                out_dir / "checkpoints" / "step_1.pt",
                map_location="cpu",
            )
            self.assertEqual(
                first_checkpoint["cache_snapshot_id"],
                snapshot_descriptor_for_path(cache_path).snapshot_id,
            )

            self._run(
                repo_root,
                [
                    sys.executable,
                    "scripts/train.py",
                    "--config",
                    str(resume_config),
                    "--resume",
                    str(out_dir / "checkpoints" / "step_1.pt"),
                ],
            )
            resumed_checkpoint = torch.load(
                out_dir / "checkpoints" / "last.pt",
                map_location="cpu",
            )
            self.assertEqual(int(resumed_checkpoint["global_step"]), 2)

    def _run(self, repo_root: Path, cmd: list[str]) -> None:
        config_path = Path(cmd[cmd.index("--config") + 1])
        result = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "-1",
                "MIRAI_GPU_LEASE_PATH": str(
                    config_path.parent / ".mirai_test_gpu_lease.lock"
                ),
            },
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )

    def test_interrupted_resume_matches_uninterrupted(self) -> None:
        self._compare_interrupted_run(async_snapshot=False)

    def test_async_interrupted_resume_matches_synchronous_run(self) -> None:
        self._compare_interrupted_run(async_snapshot=True)

    def test_async_cpu_adamw_resume_preserves_lag_and_publishes_last_adapter(self) -> None:
        self._compare_interrupted_run(async_snapshot=True, async_updates=True)

    def _compare_interrupted_run(self, *, async_snapshot: bool, async_updates: bool = False) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        split_step = 4
        final_step = 24
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            data_dir = tmpdir / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            for idx, value in enumerate([0.1, 0.2, 0.3, 0.4]):
                torch.save(torch.tensor([value], dtype=torch.float32), data_dir / f"sample{idx}.pt")
                (data_dir / f"sample{idx}.txt").write_text(f"caption {idx}", encoding="utf-8")

            cache_path = tmpdir / "cache" / "dataset_cache.pt"
            full_out = tmpdir / "run_full"
            resumed_out = tmpdir / "run_resume"
            cfg_full = tmpdir / "cfg_full.toml"
            cfg_part = tmpdir / "cfg_part.toml"
            cfg_resume = tmpdir / "cfg_resume.toml"
            self._write_config(
                path=cfg_full,
                data_dir=data_dir,
                cache_path=cache_path,
                out_dir=full_out,
                max_steps=final_step,
                async_updates=async_updates,
            )
            self._write_config(
                path=cfg_part,
                data_dir=data_dir,
                cache_path=cache_path,
                out_dir=resumed_out,
                max_steps=split_step,
                async_updates=async_updates,
            )
            self._write_config(
                path=cfg_resume,
                data_dir=data_dir,
                cache_path=cache_path,
                out_dir=resumed_out,
                max_steps=final_step,
                async_updates=async_updates,
            )
            if async_snapshot:
                for config in (cfg_part, cfg_resume):
                    with config.open("a", encoding="utf-8") as stream:
                        stream.write("async_checkpoint = true\nasync_checkpoint_pinned = true\n"
                                     "async_checkpoint_max_gib = 0.125\n")

            self._run(
                repo_root,
                [sys.executable, "scripts/cache.py", "--config", str(cfg_full)],
            )
            self._run(
                repo_root,
                [sys.executable, "scripts/train.py", "--config", str(cfg_full)],
            )
            self._run(
                repo_root,
                [sys.executable, "scripts/train.py", "--config", str(cfg_part)],
            )

            resume_ckpt = resumed_out / "checkpoints" / f"step_{split_step}.pt"
            self._run(
                repo_root,
                [
                    sys.executable,
                    "scripts/train.py",
                    "--config",
                    str(cfg_resume),                    "--resume",
                    str(resume_ckpt),
                ],
            )

            full_last = torch.load(full_out / "checkpoints" / "last.pt", map_location="cpu")
            resumed_last = torch.load(resumed_out / "checkpoints" / "last.pt", map_location="cpu")

            self.assertEqual(int(full_last["global_step"]), int(resumed_last["global_step"]))
            if async_updates:
                for root, checkpoint in ((full_out, full_last), (resumed_out, resumed_last)):
                    meta = checkpoint["optimizer_state"]["async_adamw"]
                    self.assertTrue(meta["pending"])
                    masters = dict(zip(meta["names"], meta["masters"], strict=True))
                    adapter = torch.load(root / "adapter.pt", map_location="cpu")["adapter_state"]
                    for key in ("lora_a", "lora_b"):
                        self.assertTrue(torch.equal(adapter[key], masters[key]))
                    for key, tensor in adapter["model"].items():
                        if key in masters:
                            # The testbed stores the backbone in BF16 and optimizer masters in FP32.
                            torch.testing.assert_close(tensor, masters[key].to(tensor.dtype), rtol=0, atol=0,
                                                       msg=lambda msg, name=key: f"{name}: {msg}")
            state_keys = (
                "trainer_state",
                "strategy_metadata",
                "optimizer_state",
                "scheduler_state",
                "rng_state",
                "torch_rng_state",
                "skipped_steps",
                "consecutive_skipped_steps",
                "early_stop_state",
                "ema_state",
                "posthoc_ema_state",
            )
            for key in state_keys:
                self._assert_state_tree_equal(
                    full_last[key],
                    resumed_last[key],
                    path=key,
                )
            # Compare the complete post-resume trajectory, not only the endpoint.
            for step in range(split_step + 1, final_step + 1):
                full_step = torch.load(
                    full_out / "checkpoints" / f"step_{step}.pt",
                    map_location="cpu",
                )
                resumed_step = torch.load(
                    resumed_out / "checkpoints" / f"step_{step}.pt",
                    map_location="cpu",
                )
                for key in state_keys:
                    self._assert_state_tree_equal(
                        full_step[key],
                        resumed_step[key],
                        path=f"step_{step}.{key}",
                    )


if __name__ == "__main__":
    unittest.main()
