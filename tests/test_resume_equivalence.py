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
    def test_ema_checkpoint_metadata(self):
        import random
        from unittest.mock import Mock
        from mirai.config.schema import TrainingConfig
        from mirai.core.persistence.checkpoints import save_checkpoint, load_checkpoint
        from mirai.core.training.lifecycle.session_state import (
            build_checkpoint_payload, init_training_run_state, restore_training_run_state,
        )
        from mirai.core.training.optim.ema import update_ema_state

        config = TrainingConfig()
        config.training.ema_enabled = True
        key = "__mirai_adapter_lineage__"
        live = {
            "weight": torch.tensor([1.], dtype=torch.bfloat16),
            key: torch.tensor([1, 2], dtype=torch.uint8),
            "__mirai_magi2_pruning_digest__": torch.tensor([4], dtype=torch.uint8),
            "a.topology": torch.tensor([1., 2.], dtype=torch.float64),
            "a.schema_version": 2, "label": "adapter", "ids": torch.tensor([3]),
        }
        trainer = Mock(training_policies=None)
        trainer.pipeline.state_dict.return_value = live
        trainer.state_dict.return_value = {}
        trainer.strategy.get_checkpoint_metadata.return_value = {}
        state = init_training_run_state(trainer=trainer, config=config)
        rng = random.Random(7)
        payload = build_checkpoint_payload(
            step=1, trainer=trainer, optimizer=trainer, scheduler=trainer, rng=rng,
            state=state, config=config, manifest_sha256="",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ema.pt"
            save_checkpoint(path, payload)
            restore_training_run_state(state=state, payload=load_checkpoint(path), rng=rng, config=config)
        live["weight"].fill_(3.)
        updated = update_ema_state(state.ema_state, live, decay=0.5)
        torch.testing.assert_close(updated["weight"], torch.tensor([2.]))
        for name, value in live.items():
            if name != "weight":
                if torch.is_tensor(value):
                    torch.testing.assert_close(updated[name], value, atol=0, rtol=0)
                else:
                    self.assertEqual(updated[name], value)
        live[key][0] += 1
        with self.assertRaisesRegex(ValueError, "Adapter lineage changed"):
            update_ema_state(updated, live, decay=0.5)

    def test_offload_master_resume(self):
        from mirai.core.persistence.checkpoints import save_checkpoint, load_checkpoint
        from mirai.core.training.optim.optimizer import CPUOffloadOptimizer

        def make():
            p = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
            return p, CPUOffloadOptimizer(torch.optim.AdamW([p], lr=0.00045, weight_decay=0.))

        def advance(p, opt, count):
            for _ in range(count):
                p.grad = torch.ones_like(p)
                opt.step()

        reference, uninterrupted = make()
        advance(reference, uninterrupted, 5)
        for threshold in (1, 100000):
            with self.subTest(threshold=threshold), tempfile.TemporaryDirectory() as tmp:
                p, opt = make()
                advance(p, opt, 1)
                path = Path(tmp) / "state.pt"
                save_checkpoint(path, {"optimizer_state": opt.state_dict()}, shard_threshold_bytes=threshold)
                restored, resumed = make()
                restored.detach().copy_(p.detach())
                resumed.load_state_dict(load_checkpoint(path)["optimizer_state"])
                advance(restored, resumed, 4)
                self.assertTrue(torch.equal(uninterrupted.param_groups[0]["params"][0],
                                            resumed.param_groups[0]["params"][0]))
                self.assertTrue(torch.equal(reference, restored))

    def test_offload_master_binding_and_validation(self):
        from mirai.core.training.optim.optimizer import build_cpu_offload_optimizer

        p = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        opt = build_cpu_offload_optimizer(torch.optim.AdamW([p]), named_params=[("weight", p)])
        snapshot = opt.state_dict()
        p.detach().zero_()
        opt.load_state_dict(snapshot)
        self.assertTrue(torch.equal(p, torch.ones_like(p)))
        for key, value in (("names", ["other"]), ("version", 0), ("weights", []),
                           ("weights", [torch.zeros(3)]), ("weights", [p.detach()])):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "CPU master"):
                opt.load_state_dict({
                    **snapshot, "cpu_masters": {**snapshot["cpu_masters"], key: value},
                })

    def test_offload_master_legacy(self):
        from mirai.core.training.optim.optimizer import CPUOffloadOptimizer

        p = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
        legacy = torch.optim.AdamW([p]).state_dict()
        opt = CPUOffloadOptimizer(torch.optim.AdamW([p]))
        p.detach().fill_(2.)
        with self.assertLogs("mirai.core.training.optim.optimizer", level="WARNING"):
            opt.load_state_dict(legacy)
        torch.testing.assert_close(opt.param_groups[0]["params"][0], p.float())

    def test_offload_state_types(self):
        from mirai.core.training.optim.optimizer import offload_optimizer_state_to_cpu

        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.AdamW([p])
        buffers = {str(dt): torch.ones(2, dtype=dt)
                   for dt in (torch.uint8, torch.int64, torch.bfloat16, torch.float16)}
        opt.state[p].update(buffers)
        offload_optimizer_state_to_cpu(opt)
        for name, value in buffers.items():
            torch.testing.assert_close(opt.state[p][name], value)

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


def test_resume_stochastic_optimizer_split_decay_groups():
    import random
    from unittest.mock import Mock
    import pytest
    from mirai.config.schema import TrainingConfig
    from mirai.core.training.control.live_control_actions import build_training_runtime_overrides
    from mirai.core.training.lifecycle.session_resume import apply_resume_checkpoint
    from mirai.core.training.lifecycle.session_state import build_checkpoint_payload, init_training_run_state
    from mirai.core.training.optim.adamw_8bit_sr import routed_expert_decay
    from mirai.core.training.optim.optimizer import build_optimizer

    config = TrainingConfig()
    config.optimizer.type = "adamw_8bit_sr"
    config.optimizer.weight_decay = .1
    config.model.params.num_experts = 8
    config.model.params.experts_per_token = 2
    trainer = Mock(training_policies=None)
    trainer.state_dict.return_value = {}
    trainer.strategy.get_checkpoint_metadata.return_value = {}
    rng = random.Random(7)
    state = init_training_run_state(trainer=trainer, config=config)
    named = [(name, torch.nn.Parameter(torch.ones(8, 8))) for name in
             ("blocks.0.attn.q.lora_a", "blocks.0.moe.experts.0.w1.lora_a")]

    def build(decay, lr):
        result = build_optimizer(params=[p for _, p in named], named_params=named,
                                 optimizer_type=config.optimizer.type, lr=lr, weight_decay=.1,
                                 moe_weight_decay=decay, allow_fallback=False)
        return result, torch.optim.lr_scheduler.LambdaLR(result.optimizer, lambda step: .5 ** step)

    old, schedule = build(None, .04)
    assert len(old.optimizer.param_groups) == 1
    for _, param in named:
        param.grad = torch.ones_like(param)
    old.optimizer.step()
    schedule.step()
    payload = build_checkpoint_payload(
        step=1, trainer=trainer, optimizer=old.optimizer, scheduler=schedule, rng=rng,
        state=state, config=config, manifest_sha256="", optimizer_result=old,
        runtime_overrides=build_training_runtime_overrides(),
    )
    current, scheduler = build(routed_expert_decay(.1, top_k=2, num_experts=8), .001)
    optimizer = current.optimizer

    def resume():
        return apply_resume_checkpoint(
            resume_path="legacy.pt", config=config, trainer=trainer, optimizer=optimizer,
            scheduler=scheduler, rng=rng, run_state=state, dataset_snapshot_id="",
            cache_snapshot_id="", model_snapshot_id="", optimizer_result=current,
            checkpoint_payload=payload,
        )

    assert resume().run_state.global_step == 1
    assert [g["weight_decay"] for g in optimizer.param_groups] == [.025, .1]
    assert scheduler.base_lrs == [.04, .04]
    assert scheduler.get_last_lr() == [.02, .02]
    assert len(scheduler.lr_lambdas) == 2
    optimizer.step()
    scheduler.step()
    assert [g["lr"] for g in optimizer.param_groups] == [.01, .01]
    payload["scheduler_state"]["base_lrs"] = [.04, .04]
    with pytest.raises(ValueError, match="base_lrs"):
        resume()


def test_lora_ga_resume_export_and_replacement(tmp_path):
    from mirai.core.models.adapters.lora import LoRALinear, load_lora_state_dict, lora_state_dict
    from mirai.core.persistence.checkpoints import load_checkpoint, save_checkpoint
    from mirai.core.training.adapters import (
        load_adapter_payload, normalize_adapter_state, save_kohya_adapter_safetensors,
        save_diffusers_adapter_safetensors,
    )
    from mirai.core.training.optim.ema import normalize_ema_state, update_ema_state
    from mirai.core.models.adapters.lora_interchange import fuse_lora_state_dict, unfuse_lora_state_dict
    from mirai.core.training.lifecycle.session_resume import apply_resume_checkpoint
    from mirai.core.training.lifecycle.session_state import init_training_run_state
    from mirai.config.schema import TrainingConfig
    from types import SimpleNamespace
    import random

    x = torch.eye(4)

    def fresh(init="kaiming"):
        base = torch.nn.Linear(4, 4, bias=False).requires_grad_(False)
        base.weight.copy_(x)
        model = torch.nn.Sequential(LoRALinear(base, rank=1, alpha=2, init=init))
        return model, torch.optim.SGD([model[0].lora_a, model[0].lora_b], lr=0.01, momentum=0.9)

    def step(model, optimizer):
        optimizer.zero_grad()
        model(x).sum().backward()
        optimizer.step()

    source, opt = fresh("lora_ga")
    gradient = torch.diag(torch.tensor([4., 3., 2., 1.]))
    original = source(x).detach()
    source[0].initialize_from_full_gradient(gradient, stable_gamma=16)
    assert torch.equal(source(x), original)
    ema = normalize_ema_state(lora_state_dict(source))
    step(source, opt)
    expected = source(x).detach()
    state = lora_state_dict(source)
    path = save_checkpoint(tmp_path / "ga.pt", {"adapter_state": state})
    restored, _ = fresh()
    load_lora_state_dict(restored, load_checkpoint(path)["adapter_state"])
    assert torch.equal(restored(x), expected)

    resumed, resumed_opt = fresh("lora_ga")
    config = TrainingConfig()
    config.adapter.lora_init = "lora_ga"
    trainer = SimpleNamespace(
        pipeline=resumed,
        load_state_dict=lambda saved: load_lora_state_dict(resumed, saved["pipeline"]),
    )
    checkpoint = save_checkpoint(tmp_path / "resume.pt", {
        "trainer_state": {"pipeline": state}, "optimizer_state": opt.state_dict(), "global_step": 1,
    }, shard_threshold_bytes=1)
    for _ in range(2):
        result = apply_resume_checkpoint(
            resume_path=str(checkpoint), config=config, trainer=trainer, optimizer=resumed_opt,
            scheduler=None, rng=random.Random(1),
            run_state=init_training_run_state(trainer=trainer, config=config),
            dataset_snapshot_id="", cache_snapshot_id="", model_snapshot_id="",
        )
        assert result.run_state.global_step == 1
        assert torch.equal(resumed(x), expected)

    from mirai.core.training.optim.posthoc_ema import init_posthoc_ema_state, update_posthoc_ema_state

    posthoc = init_posthoc_ema_state(ema, profile_stds=[0.05, 0.1])
    posthoc = update_posthoc_ema_state(posthoc, state, next_step=1)
    updated = update_ema_state(ema, state, decay=0.93)
    for suffix in ("lora_ga_init_a", "lora_ga_init_b", "lora_ga_scale"):
        key = "0." + suffix
        assert torch.equal(updated[key], state[key])
        assert updated[key].dtype == state[key].dtype
        assert torch.equal(posthoc["static_state"][key], state[key])
    with unittest.TestCase().assertRaisesRegex(ValueError, "structural metadata"):
        update_ema_state(ema, {**state, key: state[key] * 2}, decay=0.93)
    for save in (save_kohya_adapter_safetensors, save_diffusers_adapter_safetensors):
        file = save(tmp_path / (save.__name__ + ".safetensors"), adapter_state=state,
                    rank=1, alpha=2, target_modules=["0"], model_path="")
        restored, _ = fresh()
        load_lora_state_dict(restored, normalize_adapter_state(load_adapter_payload(file)))
        assert torch.equal(restored(x), expected)

    converted = fuse_lora_state_dict(unfuse_lora_state_dict(state))
    assert set(converted) == set(state)
    assert all(torch.equal(value, converted[key]) for key, value in state.items())
    step(source, opt)
    step(resumed, resumed_opt)
    assert torch.equal(source(x), resumed(x))
    other, _ = fresh("lora_ga")
    other[0].initialize_from_full_gradient(gradient.flip(0), stable_gamma=16)
    load_lora_state_dict(resumed, lora_state_dict(other))
    assert torch.equal(resumed(x), other(x))
    plain, _ = fresh()
    plain_state = lora_state_dict(plain)
    assert set(plain_state) == {"0.lora_a", "0.lora_b", "0.lora_alpha"}
    load_lora_state_dict(resumed, plain_state)
    assert torch.equal(resumed(x), plain(x))
    assert set(lora_state_dict(resumed)) == set(plain_state)


def test_lora_ga_overflow_preserves_compensation():
    import pytest
    from mirai.core.models.adapters.lora import LoRALinear, load_lora_state_dict, lora_state_dict

    base = torch.nn.Linear(2, 2)
    model = torch.nn.Sequential(LoRALinear(base, rank=1, alpha=1, init="lora_ga"))
    model[0].initialize_from_full_gradient(torch.eye(2), stable_gamma=16)
    previous = model[0]._ga_compensation
    before = base.weight.detach().clone()
    state = lora_state_dict(model)
    state["0.lora_ga_init_a"] = torch.tensor([[2.0**70, 0]])
    state["0.lora_ga_init_b"] = torch.tensor([[2.0**70], [0]])
    state["0.lora_ga_scale"] = torch.ones(1)
    with pytest.raises(ValueError, match="Non-finite LoRA-GA compensation delta"):
        load_lora_state_dict(model, state)
    assert torch.equal(base.weight, before)
    assert model[0]._ga_compensation is previous


def test_lora_ga_rejects_compressed_and_incomplete_state():
    import pytest
    from mirai.core.models.adapters.lora import LoRALinear, load_lora_state_dict, lora_state_dict
    from mirai.core.models.compressed_weights import CompressedLinear

    base = torch.nn.Linear(4, 4)
    packed = CompressedLinear(base)
    with pytest.raises(ValueError, match="LoRA-GA"):
        LoRALinear(packed, rank=1, alpha=1, init="lora_ga")
    source = torch.nn.Sequential(LoRALinear(base, rank=1, alpha=1, init="lora_ga"))
    source[0].initialize_from_full_gradient(torch.eye(4), stable_gamma=16)
    state = lora_state_dict(source)
    target = torch.nn.Sequential(LoRALinear(packed, rank=1, alpha=1))
    with pytest.raises(ValueError, match="LoRA-GA"):
        load_lora_state_dict(target, state)
    before = base.weight.detach().clone()
    state.pop("0.lora_ga_init_a")
    with pytest.raises(ValueError, match="LoRA-GA"):
        load_lora_state_dict(source, state)
    assert torch.equal(base.weight, before)


def test_joint_adaptive_and_bucket_checkpoint():
    from mirai.config.schema import TrainingConfig
    from mirai.core.training.objectives.flow_matching import FlowMatchingObjective

    cfg = TrainingConfig()
    cfg.training.loss_weighting = "adaptive_uncertainty"
    cfg.training.loss_bucket_normalization = "per_bucket_mean"
    source, target = FlowMatchingObjective(), FlowMatchingObjective()
    for objective in (source, target):
        objective.configure(cfg)
    source.bucket_ema["wide"] = 2.5
    with torch.no_grad():
        source.get_named_trainable_parameters()[0][1].fill_(3.)
    state = source.state_dict()
    target.load_state_dict(state)
    assert target.bucket_ema == {"wide": 2.5}
    for (_, a), (_, b) in zip(source.get_named_trainable_parameters(), target.get_named_trainable_parameters()):
        torch.testing.assert_close(a, b)
    target.load_state_dict({"adaptive_weighting": state["adaptive_weighting"]})
    assert target.bucket_ema == {}


def test_session_topology_before_optimizer_and_ema(monkeypatch, tmp_path):
    import pytest
    from unittest.mock import MagicMock
    from mirai.config.schema import TrainingConfig
    from mirai.core.models.adapters.lora import LoRALinear, lora_state_dict, load_lora_state_dict
    from mirai.core.training.lifecycle import training_session as session
    from mirai.core.training.optim.ema import update_ema_state

    class Built(Exception):
        pass

    def model(ranks):
        return torch.nn.Sequential(*(LoRALinear(torch.nn.Linear(4, 4), rank=r, alpha=3.,
                                               init="gora", use_rslora=True) for r in ranks))

    for name in ("ensure_cache_artifacts_for_training", "build_session_artifact_context",
                 "place_pipeline_on_device", "resolve_training_batch_schema",
                 "load_prepared_training_data", "resolve_compute_device", "resolve_compute_dtype",
                 "get_model_family_provider", "load_configured_model_provider_module"):
        monkeypatch.setattr(session, name, MagicMock())
    trainer = MagicMock()
    trainer.training_policies.validation_errors.return_value = []
    pipeline = trainer.pipeline
    monkeypatch.setattr(session, "Trainer", lambda _: trainer)
    calibrate = MagicMock(side_effect=AssertionError("unexpected calibration"))
    monkeypatch.setattr(session, "maybe_initialize_gora", calibrate)
    monkeypatch.setattr(session, "maybe_initialize_esft", calibrate)
    cfg = TrainingConfig()
    cfg.training.ema_enabled = True
    states = []
    init = session.init_training_run_state

    def initialize(**kwargs):
        states.append(init(**kwargs))
        return states[-1]

    monkeypatch.setattr(session, "init_training_run_state", initialize)
    monkeypatch.setattr(session, "build_training_runtime_components", MagicMock(side_effect=Built))

    def run(resume):
        with pytest.raises(Built):
            session.create_training_session(config=cfg, config_path="", runtime_policy_notes=[],
                                            output_dir=tmp_path, resume_path=resume)

    root = model([3, 3])
    pipeline.get_adapter_calibration_root.return_value = root
    pipeline.load_adapter_state.side_effect = lambda state: load_lora_state_dict(root, state)
    pipeline.state_dict.side_effect = lambda: lora_state_dict(root)
    pipeline.requires_pre_optimizer_expert_selection.return_value = False
    saved = lora_state_dict(model([1, 2]))
    monkeypatch.setattr("mirai.core.persistence.checkpoints.load_checkpoint",
                        lambda _: {"trainer_state": {"pipeline": saved}})
    cfg.adapter.lora_init = "gora"
    run("resume")
    assert [module.rank for module in root] == [1, 2]
    assert states[-1].ema_state["0.lora_a"].shape == saved["0.lora_a"].shape

    cfg.adapter.lora_init = "kaiming"
    cfg.adapter.type = "selected_expert"
    cfg.adapter.expert_selection = "esft_gate"
    saved = {"selected_expert_plan": {"layer": torch.tensor([1, 2])}}
    run("resume")
    pipeline.set_selected_expert_plan.assert_called_once_with({"layer": (1, 2)})
    calibrate.assert_not_called()

    cfg.adapter.type = "lora"
    pipeline.requires_pre_optimizer_expert_selection.return_value = True
    pipeline.state_dict.side_effect = None
    pipeline.state_dict.return_value = {"rows": torch.ones(4, 3)}

    def compact():
        pipeline.state_dict.return_value = {"rows": torch.ones(2, 3)}

    pipeline.prepare_compact_expert_lora.side_effect = compact
    monkeypatch.setattr(session, "maybe_initialize_gora", lambda **_: None)
    report = MagicMock()
    report.plan.selected_experts = {"layer": (1, 2)}
    monkeypatch.setattr(session, "maybe_initialize_esft", lambda **_: report)
    run("")
    updated = update_ema_state(states[-1].ema_state, pipeline.state_dict(), decay=0.9)
    assert updated["rows"].shape == (2, 3)


def test_sharded_stream_hash_and_aliases(tmp_path, monkeypatch):
    import hashlib
    import json
    from safetensors import safe_open
    from safetensors.torch import save, save_file
    from mirai.core.persistence.checkpoints import save_checkpoint, load_checkpoint

    base = torch.arange(12, dtype=torch.float32)
    values = [base, base, base[2:6], base.reshape(3, 4).T, base.view(torch.int32), base[1:2:2],
              torch.tensor(5), torch.empty(0), torch.ones(3, dtype=torch.bfloat16),
              torch.arange(1100000, dtype=torch.int32)]
    original_open = Path.open
    original_clone = torch.Tensor.clone
    clones = []

    def guard(path, mode="r", *args, **kwargs):
        if path.suffix == ".safetensors":
            assert mode == "wb"
        return original_open(path, mode, *args, **kwargs)

    def header_only(tensors):
        assert all(tensor.nbytes == 0 for tensor in tensors.values())
        return save(tensors)

    def clone(tensor, *args, **kwargs):
        clones.append(tensor.data_ptr())
        return original_clone(tensor, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr("safetensors.torch.save", header_only)
        patch.setattr(Path, "open", guard)
        patch.setattr(torch.Tensor, "clone", clone)
        path = save_checkpoint(tmp_path / "run.pt", {"values": values},
                               shard_threshold_bytes=1, shard_size_bytes=1024)
    assert values[-1].data_ptr() not in clones
    bundle, = tmp_path.glob("run.pt.bundle-*")
    records = json.loads((bundle / "manifest.json").read_text())["shards"]
    assert len(records) == 2
    for record in records:
        shard = bundle / record["file"]
        data = shard.read_bytes()
        assert hashlib.sha256(data).hexdigest() == record["sha256"]
        expected = {key: values[int(key.split("_")[1])].contiguous().clone() for key in record["tensor_keys"]}
        reference = tmp_path / "reference.safetensors"
        save_file(expected, str(reference))
        assert data == reference.read_bytes()
        with safe_open(str(shard), framework="pt") as handle:
            for key, tensor in expected.items():
                torch.testing.assert_close(handle.get_tensor(key), tensor)
    restored = load_checkpoint(path)["values"]
    torch.testing.assert_close(restored, values)
    assert restored[0].data_ptr() != restored[1].data_ptr()


def test_shard_materializes_negative_view(tmp_path):
    from safetensors.torch import load_file
    from mirai.core.persistence.checkpoints import _write_tensor_shard

    value = torch.tensor([1 + 2j]).conj().imag
    assert value.is_neg() and value.is_contiguous()
    path = tmp_path / "view.safetensors"
    _write_tensor_shard(path, {"value": value})
    torch.testing.assert_close(load_file(path)["value"], torch.tensor([-2.0]))
