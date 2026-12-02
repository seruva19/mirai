"""Contracts for ALLOT lineage, measured optimization and native execution."""

from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.inference.allot_sparsity_plan import (
    AllotLineage, AllotPlan, TrajectoryMeasurement, calibrate_allot, solve_budget,
)


def lineage(**changes):
    return replace(AllotLineage(
        model_sha256="a" * 64, calibration_split_sha256="b" * 64,
        model_type="lingbot-video", sampler="euler", timesteps=(1.0, 0.5),
        geometry=(1, 1, 4), visual_grid=(1, 1, 4), layers=("blocks.0.attn",),
        mapping="basa.1d_visual_window_tokens.v1", backend="auto:sdpa", dtype="torch.float32",
        device_profile="cpu|torch=test|cuda=None", cfg_scale=3.0,
    ), **changes)


def plan(**changes):
    return replace(AllotPlan(lineage(), ((0.5,), (1.0,)), "trajectory", 10.0,
                             1.0, 6.0, 7.0, 0.1, 3, 1), **changes)


def test_artifact_round_trip_and_strict_lineage(tmp_path):
    path = tmp_path / "plan.json"
    plan().save(path)
    assert AllotPlan.load(path) == plan()
    with pytest.raises(FileExistsError):
        plan().save(path)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"version": 1', '"version": 2'), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        AllotPlan.load(path)
    path.write_text('{"format":"a","format":"b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        AllotPlan.load(path)
    for bad in (0.0, 1.1, float("nan"), True):
        with pytest.raises(ValueError):
            plan(densities=((bad,), (1.0,))).validate()
    with pytest.raises(ValueError):
        plan(measured_latency_ms=11).validate()
    with pytest.raises(ValueError):
        plan(lineage=lineage(layers=("same", "same"))).validate()


def test_configuration_disabled_and_unsupported_combinations():
    assert TrainingConfig.from_dict({}).inference.allot_plan_path == ""
    with pytest.raises(ConfigError, match="1-D BASA"):
        TrainingConfig.from_dict({"inference": {"allot_plan_path": "plan.json"}})
    with pytest.raises(ConfigError, match="ESEA"):
        TrainingConfig.from_dict({"inference": {
            "allot_plan_path": "plan.json", "esea_schedule_path": "other.json",
            "sparse_attention_mode": "basa", "sparse_attention_layout": "1d",
        }})
    for mode in ("ab_sparse", "hva", "spade"):
        cfg = TrainingConfig.from_dict({"inference": {
            "allot_plan_path": "plan.json", "sparse_attention_mode": mode,
        }})
        assert cfg.inference.sparse_attention_mode == mode
    with pytest.raises(ConfigError, match="ALLOT"):
        TrainingConfig.from_dict({"inference": {
            "allot_plan_path": "plan.json", "sparse_attention_mode": "spade",
            "sparse_attention_selector": "park",
        }})
    with pytest.raises(ConfigError, match="ALLOT"):
        TrainingConfig.from_dict({"inference": {
            "allot_plan_path": "plan.json", "sparse_attention_mode": "hva",
            "bsa_execution_planner": "wavealign",
        }})


def test_optimizer_ties_budget_and_bounded_expansion():
    options = [[(0.5, 1.0, 1.0), (1.0, 2.0, 0.0)]] * 2
    assert solve_budget(options, 3.0)[0] == (0.5, 1.0)
    assert solve_budget(options, 3.0) == solve_budget(options, 3.0)
    with pytest.raises(ValueError, match="fits"):
        solve_budget(options, 1.0)
    row = [(i / 256, float(i), float(257 - i)) for i in range(1, 257)]
    with pytest.raises(ValueError, match="bounded expansion"):
        solve_budget([row, row, row], 1000.0)


def test_calibration_probes_and_recovers_from_measured_overrun():
    seen = []

    def evaluate(matrix):
        density = matrix[0][0]
        seen.append(density)
        if density == 1:
            return TrajectoryMeasurement(0.0, 10.0, ((8.0,),))
        if density == 0.25:
            return TrajectoryMeasurement(3.0, 6.0, ((2.0,),))
        # The second visit to 0.5 is the complete trajectory measurement.
        latency = 8.0 if seen.count(0.5) > 1 else 6.0
        return TrajectoryMeasurement(1.0, latency, ((4.0,),))

    result = calibrate_allot(lineage(timesteps=(1.0,)), (0.25, 0.5, 1.0), evaluate,
                             budget_kind="trajectory", budget_value_ms=7.0,
                             max_runs=6, correction_rounds=2)
    assert result.densities == ((0.25,),)
    assert seen == [1.0, 0.25, 0.5, 0.5, 0.25]
    assert result.measured_latency_ms <= result.budget_ms
    with pytest.raises(ValueError, match="allowance"):
        calibrate_allot(lineage(timesteps=(1.0,)), (0.5, 1.0), evaluate,
                        budget_kind="frame", budget_value_ms=7.0, max_runs=1)


@pytest.fixture
def allot_device_lease(device):
    if device != "cuda":
        yield
        return
    if os.environ.get("MIRAI_RUN_ALLOT_GPU") != "1" or not torch.cuda.is_available():
        pytest.skip("CUDA contract is opt-in in the leased GPU environment")
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        yield


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_lingbot_attention_is_scoped_to_native_denoising_steps(device, tmp_path, monkeypatch, allot_device_lease):
    from mirai.core.models.basa_attention import BasaPolicy
    from mirai.core.models.lingbot_video.basa import (
        LingBotBasaDensityConsumer, allot_backend_identity, allot_device_profile, bind_lingbot_basa, lingbot_basa_layout,
    )
    from mirai.core.moe.routing.esea_schedule import fingerprint_model
    from mirai.core.training.preview.preview import run_native_denoise_loop
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoAttention

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = LingBotVideoAttention(16, 2, 1e-6, False, True).eval()

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block()])
            self.config = SimpleNamespace(patch_size=(1, 1, 1))

    class Pipeline:
        def __init__(self):
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            self.model = Transformer().eval().to(device=device, dtype=dtype)
            self.windows = []
            bind_lingbot_basa(self.model, BasaPolicy(mode="basa", layout="1d", window_1d=4))

        def get_training_model(self): return self.model
        def preview_latent_geometry(self, **kwargs): return (1, 1, 1, 4)
        def resolve_flow_shift_for_latent_shape(self, shape): return 1.0
        def load_text_encoder(self, *, device): pass
        def offload_text_encoder(self): pass
        def encode_prompt(self, prompt, *, device): return torch.ones(1, 1, 16, device=device)
        def load_vae(self, *, device): self.vae_calls += 1
        def offload_vae(self): pass
        def decode_latents_native(self, latents):
            return latents[0].reshape(1, 1, 1, 4).repeat(1, 3, 1, 1).cpu()

        def forward(self, sample, timestep, text):
            attention = self.model.blocks[0].attn
            self.windows.append(attention._mirai_basa_policy.window_1d)
            hidden = sample.reshape(1, 4, 1).expand(-1, -1, 16)
            hidden = torch.cat((hidden, text["t5"]), dim=1)
            attention._mirai_basa_layout = self.model._mirai_basa_layout_factory(
                (1, 1, 4), [1], 1, None, device=sample.device)
            rotary = torch.ones(1, 5, 4, dtype=torch.complex64, device=sample.device)
            return attention(hidden, rotary)[:, :4, 0].reshape_as(sample)

    torch.manual_seed(937)
    pipeline = Pipeline()
    param = next(pipeline.model.parameters())
    line = lineage(model_sha256=fingerprint_model(pipeline.model),
                   device_profile=allot_device_profile(param),
                   backend=allot_backend_identity("auto", param.device), dtype=str(param.dtype))
    configured = plan(lineage=line)
    consumer = LingBotBasaDensityConsumer(pipeline, "lingbot-video")
    kwargs = dict(pipeline=pipeline, prompt="a", negative_prompt="b", cfg_scale=3.0,
                  seed=5, step=0, denoise_steps=2, scheduler="euler", solver_name="euler",
                  frame_count=1, height=1, width=4, cfg_mode="sequential")
    before, _ = run_native_denoise_loop(**kwargs)
    pipeline.windows.clear()
    allocated, _ = run_native_denoise_loop(**kwargs, allot_plan=configured, allot_consumer=consumer)
    assert pipeline.windows == [2, 2, 4, 4]
    assert not torch.equal(before, allocated)
    assert pipeline.model.blocks[0].attn._mirai_basa_policy.window_1d == 4
    assert pipeline.model._mirai_basa_layout_factory is lingbot_basa_layout
    after, _ = run_native_denoise_loop(**kwargs)
    assert torch.equal(before, after)
    full, _ = run_native_denoise_loop(**kwargs, allot_plan=replace(configured, densities=((1.0,), (1.0,))),
                                      allot_consumer=consumer)
    assert torch.equal(before, full)
    with pytest.raises(ValueError, match="cannot be represented"):
        run_native_denoise_loop(**kwargs, allot_probe=(line, ((0.3,), (1.0,))),
                                allot_consumer=consumer)
    with pytest.raises(ValueError, match="lineage mismatch"):
        run_native_denoise_loop(**kwargs, allot_plan=replace(configured, lineage=replace(line, backend="other")),
                                allot_consumer=consumer)
    if device == "cuda":
        from mirai.core.training.calibration.allot import AllotRequest, calibrate_native_allot

        pipeline.vae_calls = 0
        provider = SimpleNamespace(attention_density_consumer=lambda target: consumer)
        monkeypatch.setattr("mirai.core.training.calibration.allot.get_model_family_provider", lambda _: provider)
        inference = SimpleNamespace(sparse_attention_mode="basa", sparse_attention_layout="1d")
        config = SimpleNamespace(inference=inference, model=SimpleNamespace(type="lingbot-video", path=""),
                                 memory=SimpleNamespace(frozen_weight_packed_state_path=""))
        session = SimpleNamespace(cfg=config, use_native=True, pipeline=pipeline)
        request = AllotRequest("a", "b", 5, 2, 3.0, 1, 1, 4)
        calibrated = calibrate_native_allot(
            session, requests=[request], window_sizes=[2, 0], output_path=tmp_path / "plan.json",
            budget_kind="trajectory", budget_value_ms=1e9, max_evaluations=4,
            max_trajectory_runs=4, warmup_runs=0, correction_rounds=0,
        )
        assert pipeline.vae_calls == 4
        assert calibrated.probe_runs == 3 and calibrated.trajectory_runs == 1
        assert AllotPlan.load(tmp_path / "plan.json") == calibrated


@pytest.mark.parametrize("mode", ["ab_sparse", "hva", "spade"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_block_sparse_allot_native_denoising_steps(device, mode, tmp_path, monkeypatch, allot_device_lease):
    from mirai.core.inference.cfg_schedule import CfgSchedule
    from mirai.core.models.block_sparse_video_attention import BlockSparsePolicy
    from mirai.core.models.lingbot_video.basa import (
        ALLOT_BSA_MAPPINGS, LingBotBasaDensityConsumer, bind_lingbot_block_sparse,
        bind_lingbot_block_sparse_run, lingbot_basa_layout,
    )
    from mirai.core.training.preview.preview import run_native_denoise_loop
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoAttention
    import mirai.core.models.block_sparse_video_attention as bsa

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = LingBotVideoAttention(16, 2, 1e-6, False, True).eval()

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])
            self.config = SimpleNamespace(patch_size=(1, 1, 1))

    class Pipeline:
        def __init__(self):
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            self.model = Transformer().eval().to(device=device, dtype=dtype)
            bind_lingbot_block_sparse(self.model, BlockSparsePolicy(mode=mode, density=0.75))

        def get_training_model(self): return self.model
        def preview_latent_geometry(self, **kwargs): return (1, 1, 1, 4)
        def resolve_flow_shift_for_latent_shape(self, shape): return 1.0
        def load_text_encoder(self, *, device): pass
        def offload_text_encoder(self): pass
        def encode_prompt(self, prompt, *, device): return torch.ones(1, 1, 16, device=device)
        def block_sparse_attention_run(self, seed): return bind_lingbot_block_sparse_run(self.model, seed)
        def load_vae(self, *, device): self.vae_calls += 1
        def offload_vae(self): pass
        def decode_latents_native(self, latents):
            return latents[0].reshape(1, 1, 1, 4).repeat(1, 3, 1, 1).cpu()

        def forward(self, sample, timestep, text):
            hidden = sample.reshape(1, 4, 1).expand(-1, -1, 16)
            hidden = torch.cat((hidden, text["t5"]), dim=1)
            for block in self.model.blocks:
                block.attn._mirai_basa_layout = self.model._mirai_basa_layout_factory(
                    (1, 1, 4), [1], 1, None, device=sample.device)
                rotary = torch.ones(1, 5, 4, dtype=torch.complex64, device=sample.device)
                hidden = block.attn(hidden, rotary)
            return hidden[:, :4, 0].reshape_as(sample)

    torch.manual_seed(937)
    pipeline = Pipeline()
    consumer = LingBotBasaDensityConsumer(pipeline, "lingbot-video")
    line = consumer.calibration_lineage(split_sha256="b" * 64, sampler="euler",
                                        timesteps=(1.0, 0.5), geometry=(1, 1, 4), cfg_scale=3.0)
    assert line.mapping == ALLOT_BSA_MAPPINGS[mode]
    densities = ((0.25, 0.5), (0.75, 1.0))
    configured = plan(lineage=line, densities=densities)
    path = tmp_path / "bsa-plan.json"
    configured.save(path)
    assert AllotPlan.load(path) == configured
    assert consumer.candidates(line, densities=(1.0, 0.5)) == (0.5, 1.0)
    with pytest.raises(ValueError, match="density candidates"):
        consumer.candidates(line, window_sizes=(1, 0))
    calls = []
    original = bsa.block_sparse_attention

    def capture(request, value, picker, **kwargs):
        calls.append((request.step, request.layer, request.branch, request.density))
        return original(request, value, picker, **kwargs)

    monkeypatch.setattr(bsa, "block_sparse_attention", capture)
    kwargs = dict(pipeline=pipeline, prompt="a", negative_prompt="b", cfg_scale=3.0,
                  seed=5, step=0, denoise_steps=2, scheduler="euler", solver_name="euler",
                  frame_count=1, height=1, width=4, cfg_mode="sequential")
    with pipeline.block_sparse_attention_run(5) as run:
        before, _ = run_native_denoise_loop(**kwargs, block_sparse_run=run)
    calls.clear()
    with pipeline.block_sparse_attention_run(5) as run:
        run_native_denoise_loop(**kwargs, block_sparse_run=run, allot_plan=configured, allot_consumer=consumer)
        assert run.allot_densities is None and run.allot_step is None
    assert sorted(calls) == sorted((step, layer, branch, densities[step][layer])
                                   for step in range(2) for layer in range(2)
                                   for branch in ("cond", "uncond"))
    assert pipeline.model._mirai_basa_layout_factory is lingbot_basa_layout
    assert not hasattr(pipeline.model, "_mirai_block_sparse_run")
    with pipeline.block_sparse_attention_run(5) as run:
        after, _ = run_native_denoise_loop(**kwargs, block_sparse_run=run)
    assert torch.equal(before, after)
    with pipeline.block_sparse_attention_run(5) as run:
        with pytest.raises(ValueError, match="ALLOT requires"):
            run_native_denoise_loop(**kwargs, block_sparse_run=run, allot_plan=configured,
                                    allot_consumer=consumer, cfg_schedule=CfgSchedule(uncond_reuse_stride=2))
    with pipeline.block_sparse_attention_run(5) as run:
        with pytest.raises(ValueError, match="lineage mismatch"):
            run_native_denoise_loop(**kwargs, block_sparse_run=run, allot_consumer=consumer,
                                    allot_plan=replace(configured, lineage=replace(line, backend="other")))
    with pipeline.block_sparse_attention_run(5) as run:
        with pytest.raises(ValueError, match="lineage mismatch"):
            wrong_mapping = next(value for value in ALLOT_BSA_MAPPINGS.values() if value != line.mapping)
            run_native_denoise_loop(**kwargs, block_sparse_run=run, allot_consumer=consumer,
                                    allot_plan=replace(configured, lineage=replace(line, mapping=wrong_mapping)))

    if device == "cuda":
        from mirai.core.training.calibration.allot import AllotRequest, calibrate_native_allot

        pipeline.vae_calls = 0
        provider = SimpleNamespace(attention_density_consumer=lambda target: consumer)
        monkeypatch.setattr("mirai.core.training.calibration.allot.get_model_family_provider", lambda _: provider)
        inference = SimpleNamespace(sparse_attention_mode=mode, sparse_attention_layout="3d")
        config = SimpleNamespace(inference=inference, model=SimpleNamespace(type="lingbot-video", path=""),
                                 memory=SimpleNamespace(frozen_weight_packed_state_path=""))
        session = SimpleNamespace(cfg=config, use_native=True, pipeline=pipeline)
        request = AllotRequest("a", "b", 5, 2, 3.0, 1, 1, 4)
        calibrated = calibrate_native_allot(
            session, requests=[request], candidate_densities=[0.5, 1.0], output_path=tmp_path / "calibrated.json",
            budget_kind="trajectory", budget_value_ms=1e9, max_evaluations=6,
            max_trajectory_runs=6, warmup_runs=0, correction_rounds=0,
        )
        assert pipeline.vae_calls == 6
        assert calibrated.lineage.mapping == ALLOT_BSA_MAPPINGS[mode]
        assert AllotPlan.load(tmp_path / "calibrated.json") == calibrated
