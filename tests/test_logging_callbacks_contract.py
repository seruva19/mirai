from __future__ import annotations

import importlib
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from mirai.core.persistence.checkpoints import CheckpointPolicy, load_checkpoint
from mirai.core.training.observability.callbacks import (
    CheckpointSaver,
    TensorBoardCallback,
    WandbCallback,
)

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None


class _FakeRun:
    def __init__(self) -> None:
        self.logs: list[tuple[dict[str, float], int]] = []
        self.finished = False

    def log(self, payload: dict[str, float], step: int) -> None:
        self.logs.append((dict(payload), int(step)))

    def finish(self) -> None:
        self.finished = True


class _FakeWandb(types.SimpleNamespace):
    def __init__(self) -> None:
        super().__init__()
        self.inits: list[dict[str, object]] = []
        self.run = _FakeRun()

    def init(self, *, project: str, name: str | None, config: dict) -> _FakeRun:
        self.inits.append({"project": project, "name": name, "config": dict(config)})
        return self.run


class LoggingCallbackContractTests(unittest.TestCase):
    def test_pending_failure_precedes_artifact_finalization(self):
        from mirai.core.training.lifecycle import training_loop as loop

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            CheckpointPolicy, "save", side_effect=OSError("disk full")
        ), mock.patch.multiple(
            loop, emit_run_started=mock.DEFAULT, maybe_calibrate_expert_selection=mock.DEFAULT,
            maybe_initialize_lora_ga=mock.DEFAULT, maybe_initialize_lora_eva=mock.DEFAULT,
            finalize_run_artifacts=mock.DEFAULT, emit_run_completed=mock.DEFAULT,
            emit_run_failed=mock.DEFAULT,
        ) as events:
            saver = CheckpointSaver(
                output_dir=tmp, save_every_n_steps=1, build_payload=lambda step: {},
                async_checkpoint=True, async_checkpoint_max_gib=0.001,
            )
            saver.on_step(step=1, metrics={})
            session = mock.Mock(live_control=None, callbacks=[saver], max_steps=1,
                                run_state=mock.Mock(global_step=1), close_callbacks=saver.close)
            with self.assertRaisesRegex(OSError, "disk full"):
                loop.run_training_loop(session)
            events["finalize_run_artifacts"].assert_not_called()
            events["emit_run_completed"].assert_not_called()
            events["emit_run_failed"].assert_called_once()

    def test_close_continues_after_checkpoint_failure(self):
        from mirai.core.training.observability.dispatch import close_step_callbacks

        saver = mock.Mock(spec=CheckpointSaver)
        saver.close.side_effect = OSError("disk full")
        observer = mock.Mock()
        with self.assertRaisesRegex(OSError, "disk full"):
            close_step_callbacks([saver, observer])
        observer.close.assert_called_once_with()

    def test_checkpoint_dispatch_sticky_failure(self):
        from concurrent.futures import Future
        from mirai.core.training.observability.dispatch import dispatch_step_callbacks

        with tempfile.TemporaryDirectory() as tmp:
            saver = CheckpointSaver(
                output_dir=tmp, save_every_n_steps=1, build_payload=lambda step: {},
                async_checkpoint=True, async_checkpoint_max_gib=0.001,
            )
            writer = saver._async_writer
            failed = Future()
            failed.set_exception(OSError("disk full"))
            with mock.patch.object(writer._executor, "submit", return_value=failed):
                saver.on_step(step=1, metrics={})
                for action in (
                    lambda: dispatch_step_callbacks([saver], step=2, metrics={}),
                    writer.wait, lambda: writer.submit(saver.policy, Path(tmp) / "x.pt", {}),
                    saver.close, writer.close,
                ):
                    with self.subTest(action=action), self.assertRaisesRegex(OSError, "disk full"):
                        action()

    def test_checkpoint_dispatch_distinguishes_observers(self):
        from mirai.core.training.observability.dispatch import dispatch_step_callbacks

        observer = mock.Mock()
        observer.on_step.side_effect = RuntimeError("offline")
        with tempfile.TemporaryDirectory() as tmp:
            saver = CheckpointSaver(output_dir=tmp, save_every_n_steps=1,
                                    build_payload=mock.Mock(side_effect=MemoryError("snapshot")))
            with self.assertLogs(level="WARNING"), self.assertRaisesRegex(MemoryError, "snapshot"):
                dispatch_step_callbacks([observer, saver], step=1, metrics={})

    def test_preview_metrics_do_not_repeat_checkpoint(self):
        from mirai.config.schema import TrainingConfig
        from mirai.core.training.lifecycle import training_step_post as post
        from mirai.core.training.lifecycle.session_state import init_training_run_state

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(CheckpointPolicy, "save") as save:
            saver = CheckpointSaver(output_dir=tmp, save_every_n_steps=1, build_payload=lambda step: {})
            observer = mock.Mock()
            session = mock.Mock(config=TrainingConfig(), callbacks=[saver, observer])
            session.run_state = init_training_run_state(trainer=session.trainer, config=session.config)
            session.run_state.global_step = 1
            session.trainer.pipeline.get_sparse_moe_capabilities.return_value.is_sparse_moe = False
            session.optimizer.param_groups = [{"lr": 0.01}]
            control = mock.Mock(force_preview=False, force_validation=False, stop_requested=False)
            previews = [mock.Mock(metrics={"sample": i}, preview={}) for i in range(4)]
            with mock.patch.multiple(
                post, apply_live_training_control=mock.Mock(return_value=control),
                resolve_effective_val_every_n_steps=lambda s: 0,
                resolve_effective_sample_every_n_steps=lambda s: 1,
                build_step_metrics=mock.Mock(return_value={}),
                build_preview_samples=mock.Mock(return_value=previews),
                emit_preview_generated=mock.Mock(), current_vram_used_mb=lambda: 0,
            ), mock.patch.object(saver, "on_step", wraps=saver.on_step) as on_step:
                post.process_completed_training_step(
                    session, curriculum_profile=mock.Mock(), grad_norm_value=0.
                )
                self.assertEqual(observer.on_step.call_count, 5)
                on_step.assert_called_once()
            saver.on_step(step=1, metrics={})
            save.assert_called_once()
            saver.run_id = "another"
            saver.on_step(step=1, metrics={})
            self.assertEqual(save.call_count, 2)

    def test_async_checkpoint_yields_to_packed_demand_only(self):
        import os
        from safetensors.torch import save_file
        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
        from mirai.core.persistence import io_priority
        from mirai.core.persistence.checkpoints import AsyncCheckpointWriter

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, MIRAI_CHECKPOINT_YIELD_MS="100"):
            root = Path(tmp)
            data = torch.arange(24).reshape(4, 6)
            save_file({"w": data}, root / "w.safetensors")
            writer = AsyncCheckpointWriter()
            with StreamingPackedTensorMapping(root / "w.safetensors") as reader:
                shard = reader._region("w").shard
                try:
                    with reader._select_shard_reader(shard, 48, "low"), io_priority.demand_read(root.stat().st_dev + 1):
                        writer.submit(CheckpointPolicy(), root / "warm.pt", {"w": data})
                        writer.wait()
                        self.assertEqual(writer.io_pauses, 0)
                    entered = threading.Event()
                    wait = io_priority._changed.wait_for

                    def waiting(predicate, timeout):
                        entered.set()
                        return wait(predicate, timeout)

                    with mock.patch.object(io_priority._changed, "wait_for", side_effect=waiting):
                        with self.assertRaisesRegex(OSError, "read cancelled"):
                            with reader._select_shard_reader(shard, 48):
                                writer.submit(CheckpointPolicy(), root / "step.pt", {"w": data})
                                self.assertTrue(entered.wait(2))
                                raise OSError("read cancelled")
                    self.assertEqual(writer.wait(), root / "step.pt")
                    self.assertTrue(torch.equal(load_checkpoint(root / "step.pt")["w"], data))
                    self.assertGreater(writer.io_pauses, 0)
                    self.assertNotIn(root.stat().st_dev, io_priority._active)
                finally:
                    writer.close()

    def test_async_checkpoint_yield_budget_expires_during_continuous_reads(self):
        import os
        from mirai.core.persistence import io_priority
        from mirai.core.persistence.checkpoints import AsyncCheckpointWriter

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, MIRAI_CHECKPOINT_YIELD_MS="1"):
            path = Path(tmp) / "sharded.pt"
            writer = AsyncCheckpointWriter()
            data = {str(i): torch.arange(17) + i for i in range(8)}
            data["metadata"] = {"schema_version": 1}
            policy = CheckpointPolicy(shard_threshold_bytes=1, shard_size_bytes=128)
            try:
                with io_priority.demand_read(path.parent.stat().st_dev):
                    writer.submit(policy, path, data)
                    self.assertEqual(writer._pending.result(timeout=3), path)
                    self.assertEqual(writer.io_pauses, 1)
                    self.assertIsNone(writer._executor.submit(io_priority.background_save.get).result(timeout=2))
                torch.testing.assert_close(load_checkpoint(path), data, atol=0, rtol=0)
            finally:
                writer.close()

    def test_wandb_callback_logs_numeric_metrics_and_finishes(self) -> None:
        fake = _FakeWandb()
        previous = sys.modules.get("wandb")
        sys.modules["wandb"] = fake  # type: ignore[assignment]
        try:
            callback = WandbCallback(
                project="project",
                run_name="run",
                config={"rank": 8},
            )
            callback.on_step(
                step=3,
                metrics={"loss": 0.5, "lr": 1e-3, "text": "ignored"},
            )
            callback.close()
        finally:
            if previous is None:
                sys.modules.pop("wandb", None)
            else:
                sys.modules["wandb"] = previous

        self.assertEqual(fake.inits[0]["project"], "project")
        payload, step = fake.run.logs[0]
        self.assertEqual(step, 3)
        self.assertEqual(set(payload), {"loss", "lr"})
        self.assertTrue(fake.run.finished)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_tensorboard_callback_writes_scalar_and_image_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logdir = Path(tmp) / "tensorboard"
            callback = TensorBoardCallback(logdir)
            callback.log_step(
                step=1,
                metrics={"loss": 0.5, "lr": 1e-3, "grad_norm": 0.2},
            )
            callback.log_sample_image(
                step=1,
                tag="samples/preview",
                image=torch.rand((3, 8, 8), dtype=torch.float32),
            )
            callback.close()
            event_files = list(logdir.glob("events.out.tfevents.*"))
            self.assertTrue(event_files)
            self.assertTrue(all(path.stat().st_size > 0 for path in event_files))

    def test_missing_tensorboard_dependency_fails_explicitly(self) -> None:
        real_import_module = importlib.import_module

        def _import_without_tensorboard(name: str):
            if name == "torch.utils.tensorboard":
                raise ModuleNotFoundError("tensorboard")
            return real_import_module(name)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch(
                "mirai.core.training.observability.callbacks.importlib.import_module",
                side_effect=_import_without_tensorboard,
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"logging\.tensorboard=true requires the 'tensorboard' package",
                ):
                    TensorBoardCallback(Path(tmp) / "tensorboard")

    @unittest.skipIf(torch is None, "torch not installed")
    def test_async_checkpoint_failure_never_advertises_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            built, saved = [], []
            with mock.patch.object(CheckpointPolicy, "save", side_effect=OSError("disk full")):
                callback = CheckpointSaver(
                    output_dir=tmp, save_every_n_steps=1, async_checkpoint=True,
                    async_checkpoint_max_gib=0.001, build_payload=lambda step: built.append(step) or {},
                    on_checkpoint_saved=lambda step, path: saved.append(step),
                )
                callback.on_step(step=1, metrics={})
                with self.assertRaisesRegex(OSError, "disk full"):
                    callback.on_step(step=2, metrics={})
                for _ in range(2):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        callback.close()
            self.assertEqual(built, [1])
            self.assertEqual(saved, [])
            self.assertEqual(callback.last_checkpoint_path, "")

    def _check_checkpoint_resume(self, device: str, pinned: bool) -> None:
        def make_optimizer():
            param = torch.nn.Parameter(torch.arange(12, device=device, dtype=torch.float32).reshape(3, 4))
            return param, torch.optim.AdamW([param], lr=0.02, foreach=False)

        def advance(param, optimizer):
            param.grad = param.detach().sin().add(0.5)
            optimizer.step()

        entered, release = threading.Event(), threading.Event()
        save = CheckpointPolicy.save

        def blocked_save(policy, path, payload):
            entered.set()
            self.assertTrue(release.wait(15))
            if pinned and device == "cuda":
                self.assertTrue(payload["trainer_state"]["adapter"].is_pinned())
            return save(policy, path, payload)

        param, optimizer = make_optimizer()
        advance(param, optimizer)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(CheckpointPolicy, "save", blocked_save):
            callback = CheckpointSaver(
                output_dir=tmp, save_every_n_steps=1, async_checkpoint=True,
                async_checkpoint_max_gib=0.001, async_checkpoint_pinned=pinned,
                policy=CheckpointPolicy(shard_threshold_bytes=1, shard_size_bytes=64),
                build_payload=lambda step: {
                    "global_step": step, "trainer_state": {"adapter": param.detach().T},
                    "optimizer_state": optimizer.state_dict(),
                },
            )
            try:
                callback.on_step(step=1, metrics={})
                self.assertTrue(entered.wait(15))
                advance(param, optimizer)
                self.assertFalse(callback.last_checkpoint_path)
            finally:
                release.set()
                callback.close()
            payload = load_checkpoint(callback.last_checkpoint_path)
            restored, resumed = make_optimizer()
            restored.detach().copy_(payload["trainer_state"]["adapter"].T)
            resumed.load_state_dict(payload["optimizer_state"])
            advance(restored, resumed)
            self.assertTrue(torch.equal(param, restored))
            for name, value in optimizer.state[param].items():
                self.assertTrue(torch.equal(value, resumed.state[restored][name]), name)

    def test_cpu_checkpoint_resume_during_next_update(self) -> None:
        for pinned in (False, True):
            with self.subTest(pinned=pinned):
                self._check_checkpoint_resume("cpu", pinned)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_cuda_checkpoint_resume_on_producer_stream(self) -> None:
        with torch.cuda.stream(torch.cuda.Stream()):
            self._check_checkpoint_resume("cuda", True)

    def test_async_checkpoint_uses_immutable_bounded_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = torch.tensor([1.0])
            callback = CheckpointSaver(
                output_dir=tmp,
                save_every_n_steps=1,
                build_payload=lambda step: {"step": step, "value": source},
                async_checkpoint=True,
                async_checkpoint_max_gib=0.001,
            )
            callback.on_step(step=1, metrics={})
            source.add_(5.0)
            callback.close()
            payload = load_checkpoint(Path(tmp) / "step_1.pt")
            torch.testing.assert_close(payload["value"], torch.tensor([1.0]))

    @unittest.skipIf(torch is None, "torch not installed")
    def test_async_checkpoint_rejects_snapshot_over_bound(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            callback = CheckpointSaver(
                output_dir=tmp,
                save_every_n_steps=1,
                build_payload=lambda step: {"value": torch.zeros(1024)},
                async_checkpoint=True,
                async_checkpoint_max_gib=1e-9,
            )
            with self.assertRaisesRegex(MemoryError, "exceeding"):
                callback.on_step(step=1, metrics={})
            callback.close()


if __name__ == "__main__":
    unittest.main()
