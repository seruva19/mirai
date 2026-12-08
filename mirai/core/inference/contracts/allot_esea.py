"""Contracts for joint attention allocation and expert schedules."""

from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mirai.core.inference.allot_sparsity_plan import AllotPlan
from mirai.core.models.basa_attention import BasaPolicy
from mirai.core.models.block_sparse_video_attention import BlockSparsePolicy
from mirai.core.models.lingbot_video.basa import (
    LingBotBasaDensityConsumer, bind_lingbot_basa, bind_lingbot_block_sparse,
    bind_lingbot_block_sparse_run, lingbot_basa_layout,
)
from mirai.core.models.lingbot_video.esea import build_esea_target
from mirai.core.models.lingbot_video.pipeline import LingBotVideoModelFamilyProvider
from mirai.core.moe.routing.esea_schedule import (
    ESEALineage, ESEASchedule, fingerprint_model, topology_from_targets,
)
from mirai.core.training.preview.preview import run_native_denoise_loop
from mirai.vendors.lingbot_video.transformer_lingbot_video import (
    LingBotVideoAttention, LingBotVideoSparseMoeBlock,
)


@pytest.fixture
def device_lease(device):
    if device != "cuda":
        yield
        return
    if os.environ.get("MIRAI_RUN_ALLOT_GPU") != "1" or not torch.cuda.is_available():
        pytest.skip("CUDA contract is opt-in in the leased GPU environment")
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        yield


def make_case(device, mode):
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = LingBotVideoAttention(16, 2, 1e-6, False, True)
            self.ffn = LingBotVideoSparseMoeBlock(
                hidden_size=16, intermediate_size=24, num_experts=3, top_k=2,
                moe_intermediate_size=20, score_func="softmax", norm_topk_prob=True,
                n_group=1, topk_group=1, routed_scaling_factor=1.0, n_shared_experts=0,
            )
            with torch.no_grad():
                for param in self.ffn.parameters():
                    param.normal_(std=0.05)

    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block()])
            self.config = SimpleNamespace(patch_size=(1, 1, 1))

    class Pipeline:
        def __init__(self):
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            self.model = Transformer().eval().to(device=device, dtype=dtype)
            self._layer_router_policy = None
            self.trace = []
            self.attention_trace = []
            self.fail_forward = False
            self.vae_calls = 0
            if mode == "basa":
                bind_lingbot_basa(self.model, BasaPolicy(mode="basa", layout="1d", window_1d=4))
            else:
                bind_lingbot_block_sparse(self.model, BlockSparsePolicy(mode=mode, density=1.0))
            host = self.model.blocks[0].ffn
            self.target = build_esea_target(SimpleNamespace(
                name="blocks.0.ffn.experts", host=host, num_experts=3, top_k=2,
                n_group=1, topk_group=1, norm_topk_prob=True, route_scale=1.0,
            ))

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
            if self.fail_forward:
                raise RuntimeError("injected failure")
            block = self.model.blocks[0]
            hidden = torch.cat((sample.reshape(1, 4, 1).expand(-1, -1, 16), text["t5"]), dim=1)
            block.attn._mirai_basa_layout = self.model._mirai_basa_layout_factory(
                (1, 1, 4), [1], 1, None, device=sample.device)
            rotary = torch.ones(1, 5, 4, dtype=torch.complex64, device=sample.device)
            hidden = block.attn(hidden, rotary)
            hidden = block.ffn(hidden)
            selector = block.ffn.router._route_selection_extension
            self.trace.append((None if selector is None else selector.width,
                               int(block.ffn.router.last_top_indices.shape[-1])))
            sparse_run = getattr(self.model, "_mirai_block_sparse_run", None)
            if mode == "basa":
                self.attention_trace.append(block.attn._mirai_basa_policy.window_1d)
            elif sparse_run.allot_densities is None:
                self.attention_trace.append(sparse_run.policy.density)
            else:
                self.attention_trace.append(sparse_run.allot_densities[sparse_run.allot_step][0])
            return hidden[:, :4, 0].reshape_as(sample)

    class Provider(LingBotVideoModelFamilyProvider):
        def build_esea_calibration_targets(self, pipeline):
            return {pipeline.target.name: pipeline.target}

    torch.manual_seed(814)
    pipeline = Pipeline()
    provider = Provider("lingbot-video")
    consumer = LingBotBasaDensityConsumer(pipeline, "lingbot-video")
    topology = topology_from_targets((pipeline.target,))
    line = ESEALineage(fingerprint_model(pipeline.model), "c" * 64, "lingbot-video",
                       "euler", (1.0, 0.5), (1, 1, 4), "sequential", 3.0, topology)
    schedule = ESEASchedule(
        line, ((1,), (2,)), (((1.0, 0.9, 0.0), (0.9, 1.0, 0.0), (0.0, 0.0, 1.0)),),
        (((0.1, 0.0),), ((0.1, 0.0),)), ((1,), (1,)), 0.9, 1.0, 3,
    ).validate()
    sampling = dict(sampler="euler", timesteps=(1.0, 0.5), geometry=(1, 1, 4),
                    cfg_mode="sequential", cfg_scale=3.0)
    attention_line = consumer.calibration_lineage(
        split_sha256="b" * 64, sampler="euler", timesteps=(1.0, 0.5),
        geometry=(1, 1, 4), cfg_scale=3.0,
    )
    policy = provider.bind_esea_schedule(pipeline, schedule, **sampling).allot_policy()
    attention_line = replace(attention_line, esea_policy=policy)
    plan = AllotPlan(attention_line, ((0.5,), (1.0,)), "trajectory", 1e9,
                     1.0, 2.0, 2.0, 0.1, 3, 1).validate()
    kwargs = dict(pipeline=pipeline, prompt="a", negative_prompt="b", cfg_scale=3.0,
                  seed=5, step=0, denoise_steps=2, scheduler="euler", solver_name="euler",
                  frame_count=1, height=1, width=4, cfg_mode="sequential")
    return pipeline, provider, consumer, schedule, plan, kwargs


def run_case(pipeline, mode, kwargs, **options):
    binding = pipeline.block_sparse_attention_run(5) if mode != "basa" else nullcontext(None)
    with binding as run:
        return run_native_denoise_loop(**kwargs, block_sparse_run=run, **options)[0]


@pytest.mark.parametrize("mode", ["basa", "ab_sparse", "hva", "spade"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_joint_native_policy_scopes_and_restoration(device, mode, tmp_path, device_lease):
    pipeline, provider, consumer, schedule, plan, kwargs = make_case(device, mode)
    path = tmp_path / "plan.json"
    plan.save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 2
    assert AllotPlan.load(path) == plan
    schedule_path = tmp_path / "schedule.json"
    schedule.save(schedule_path)
    assert plan.lineage.esea_policy.schedule_sha256 == json.loads(
        schedule_path.read_text(encoding="utf-8"))["sha256"]
    options = dict(esea_schedule=schedule, esea_provider=provider,
                   allot_plan=plan, allot_consumer=consumer)
    run_case(pipeline, mode, kwargs, **options)
    assert pipeline.trace == [(1, 1), (1, 1), (2, 2), (2, 2)]
    assert pipeline.attention_trace == ([2, 2, 4, 4] if mode == "basa" else [0.5, 0.5, 1.0, 1.0])
    assert pipeline.target.get_selector() is None
    assert pipeline.model._mirai_basa_layout_factory is lingbot_basa_layout
    assert not hasattr(pipeline.model, "_mirai_allot_active")
    assert not hasattr(pipeline.model, "_mirai_block_sparse_run")
    if mode == "basa":
        assert pipeline.model.blocks[0].attn._mirai_basa_policy.window_1d == 4
    baseline = run_case(pipeline, mode, kwargs, esea_schedule=schedule, esea_provider=provider)
    full = replace(plan, densities=((1.0,), (1.0,)))
    actual = run_case(pipeline, mode, kwargs, **{**options, "allot_plan": full})
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    for candidate in (replace(schedule, alpha=2.0), replace(schedule, threshold=0.8),
                      replace(schedule, widths=((2,), (1,)))):
        with pytest.raises(ValueError, match="lineage mismatch"):
            run_case(pipeline, mode, kwargs, **{**options, "esea_schedule": candidate})
    with pytest.raises(ValueError, match="lineage mismatch"):
        run_case(pipeline, mode, kwargs, allot_plan=plan, allot_consumer=consumer)
    with pytest.raises(ValueError, match="lineage mismatch"):
        standalone = replace(plan, lineage=replace(plan.lineage, esea_policy=None))
        run_case(pipeline, mode, kwargs, **{**options, "allot_plan": standalone})
    with pytest.raises(ValueError, match="ALLOT requires"):
        run_case(pipeline, mode, kwargs, **{**options, "esea_calibration": object()})
    pipeline.fail_forward = True
    with pytest.raises(RuntimeError, match="injected failure"):
        run_case(pipeline, mode, kwargs, **options)
    assert pipeline.target.get_selector() is None
    assert pipeline.model._mirai_basa_layout_factory is lingbot_basa_layout
    assert not hasattr(pipeline.model, "_mirai_allot_active")
    assert not hasattr(pipeline.model, "_mirai_block_sparse_run")


@pytest.mark.parametrize("mode", ["basa", "ab_sparse", "hva", "spade"])
def test_joint_inference_session_loads_and_executes_both_artifacts(mode, tmp_path, monkeypatch):
    import mirai.core.inference.session as session_module
    from mirai.config.schema import TrainingConfig
    from mirai.core.inference.session import InferenceSession

    pipeline, provider, _, schedule, plan, _ = make_case("cpu", mode)
    schedule_path, plan_path = tmp_path / "schedule.json", tmp_path / "plan.json"
    schedule.save(schedule_path)
    plan.save(plan_path)
    inference = {"sparse_attention_mode": mode, "esea_schedule_path": str(schedule_path),
                 "allot_plan_path": str(plan_path)}
    if mode == "basa":
        inference["sparse_attention_layout"] = "1d"
    session = object.__new__(InferenceSession)
    session.cfg = TrainingConfig.from_dict({"inference": inference})
    session.pipeline = pipeline
    session.use_native = True
    session._expert_feature_cache = None
    session._compute_device = torch.device("cpu")
    session._compute_dtype = torch.float32
    session._base_placement_dirty = False
    session._residency_strategy = "disabled"
    session._forward_fn = None
    session.checkpoint = session.adapter = session.lora_format = ""
    session.lora_scale = session.effective_scale = 1.0
    session.merge = False
    session.inference_mode = "native"
    session.runtime_policy_notes = []
    monkeypatch.setattr(session_module, "get_model_family_provider", lambda _: provider)
    monkeypatch.setattr(session_module, "runtime_policy_summary", lambda _: {})
    monkeypatch.setattr(session_module, "decode_pipeline_media", lambda **kw: kw["out_path"])
    output = tmp_path / "result.mp4"
    result = session.generate(prompt="a", negative_prompt="b", out_path=output, seed=5,
                              steps=2, cfg_scale=3.0, frames=1, height=1, width=4)
    assert result["status"] == "ok"
    assert pipeline.trace == [(1, 1), (1, 1), (2, 2), (2, 2)]
    assert pipeline.target.get_selector() is None
    assert not hasattr(pipeline.model, "_mirai_allot_active")
    schedule = replace(schedule, alpha=2.0)
    schedule.save(schedule_path, overwrite=True)
    with pytest.raises(ValueError, match="lineage mismatch"):
        session.generate(prompt="a", negative_prompt="b", out_path=output, seed=5,
                         steps=2, cfg_scale=3.0, frames=1, height=1, width=4)
    assert pipeline.target.get_selector() is None
    assert not hasattr(pipeline.model, "_mirai_block_sparse_run")


@pytest.mark.parametrize("mode", ["basa", "ab_sparse", "hva", "spade"])
@pytest.mark.parametrize("device", ["cuda"])
def test_joint_cuda_calibration_uses_schedule_for_every_trajectory(device, mode, tmp_path, monkeypatch, device_lease):
    from mirai.core.training.calibration.allot import AllotRequest, calibrate_native_allot

    pipeline, provider, consumer, schedule, _, _ = make_case(device, mode)
    schedule_path = tmp_path / "schedule.json"
    schedule.save(schedule_path)
    inference = SimpleNamespace(sparse_attention_mode=mode, esea_schedule_path=str(schedule_path),
                                sparse_attention_layout="1d" if mode == "basa" else "3d")
    config = SimpleNamespace(inference=inference, model=SimpleNamespace(type="lingbot-video", path=""),
                             memory=SimpleNamespace(frozen_weight_packed_state_path=""))
    session = SimpleNamespace(cfg=config, use_native=True, pipeline=pipeline)
    monkeypatch.setattr("mirai.core.training.calibration.allot.get_model_family_provider", lambda _: provider)
    request = AllotRequest("a", "b", 5, 2, 3.0, 1, 1, 4)
    candidates = {"window_sizes": [2, 0]} if mode == "basa" else {"candidate_densities": [0.5, 1.0]}
    plan = calibrate_native_allot(
        session, requests=[request], output_path=tmp_path / "plan.json", **candidates,
        budget_kind="trajectory", budget_value_ms=1e9, max_evaluations=4,
        max_trajectory_runs=5, warmup_runs=1, correction_rounds=0,
    )
    assert pipeline.trace == [(1, 1), (1, 1), (2, 2), (2, 2)] * 5
    assert pipeline.vae_calls == 4
    assert plan.lineage.esea_policy is not None
    assert plan.measured_latency_ms <= plan.budget_ms
    assert AllotPlan.load(tmp_path / "plan.json") == plan
    with pytest.raises(ValueError, match="cannot replace its ESEA schedule"):
        calibrate_native_allot(
            session, requests=[request], output_path=schedule_path, **candidates,
            budget_kind="trajectory", budget_value_ms=1e9, max_evaluations=4,
            max_trajectory_runs=5, warmup_runs=1, correction_rounds=0, overwrite=True,
        )
