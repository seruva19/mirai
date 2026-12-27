"""Cross-component invariants for adapter training and calibration."""
from copy import deepcopy
import json
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from torch.nn.utils import parametrize

from mirai.config import training_stack_profile as profile
from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.adapters.expert_tensor_lora import ExpertTensorLoRAExecutor
from mirai.core.models.adapters.lora import LoRAExpertTensorParametrization
from mirai.core.models.adapters.lora_interchange import fuse_lora_state_dict, unfuse_lora_state_dict
from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA
from mirai.core.moe.adaptation.perft_e import PerftEAdapter
from mirai.core.moe.adaptation.router_training import add_drift_loss, record_router_logits
from mirai.core.moe.monitoring.drift import RouterDriftControl
from mirai.core.moe.runtime import specs
from mirai.core.training.lifecycle import session_resume
from mirai.core.training.lifecycle.training_step_pre import _loss_spike_extra_state_hooks
from mirai.core.training.objectives.backward_compaction import BackwardCompaction, active_backward_compaction
from mirai.core.training.objectives.engine import TrainingLossResult, compute_training_loss
from mirai.core.training.objectives.flow_matching import FlowMatchingObjective
from mirai.core.training.optim.zenflow_offload import ZenFlowOffload
from mirai.core.training.runtime import expert_major_accum as windows, stack_workload
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.runtime.execution import accumulate_training_gradients
from mirai.core.training.strategies.base import TrainingInputs
from scripts.tools import autotune_training_stack as tuner


def test_cache_device_and_model(tmp_path, monkeypatch):
    file = tmp_path / "cache.json"
    gpu = "NVIDIA GeForce RTX 5090"
    monkeypatch.setattr(profile, "device_key", lambda: gpu)
    model = {"type": "lingbot-video", "params": {"hidden_size": 128, "num_experts": 4}}

    def write(device, signature):
        file.write_text(json.dumps(dict(device=device, model=signature, overrides={})))

    write("cpu", model)
    assert profile._cached(file, {}) == profile._cached(file, dict(model, path="local")) == {}
    with pytest.raises(ConfigError, match="mismatch"):
        profile._cached(file, dict(model, params={"hidden_size": 256, "num_experts": 4}))
    write(gpu, {})
    assert profile._cached(file, model) == {}
    write("NVIDIA A100", {})
    for gpu in ("NVIDIA GeForce RTX 5090", "cpu"):
        with pytest.raises(ConfigError, match="mismatch"):
            profile._cached(file, model)
    file.write_text("[]")
    with pytest.raises(ConfigError, match="Invalid profile cache JSON"):
        profile._cached(file, {})


@pytest.mark.parametrize("init", ["loftq", "pissa", "eva", "gora", "lora_ga"])
def test_shared_initialization(init):
    cfg = TrainingConfig.from_dict({})
    cfg.adapter.lora_init = f" {init.upper()} "
    cfg.adapter.moe_adapter_basis_mode = "shared_a"
    with pytest.raises(ValueError, match="shared_a"):
        validate_training_runtime_config(cfg)
    expanded = profile.expand_profile({"training": {"training_stack_profile": "balanced"},
                                       "adapter": {"lora_init": cfg.adapter.lora_init}})
    assert "moe_adapter_basis_mode" not in expanded["adapter"]


def test_profile_compatibility():
    training = dict(training_stack_profile="balanced", gradient_accumulation=4,
                    optimizer_cpu_offload=True, fp4_training_recipe=" MXFP4_GRAD ")
    cfg = TrainingConfig.from_dict({})
    cfg.training.expert_major_grad_accum = True
    cfg.training.fp4_training_recipe = training["fp4_training_recipe"]
    with pytest.raises(ValueError, match="expert_major_grad_accum.*fp4_training_recipe"):
        validate_training_runtime_config(cfg)
    assert "expert_major_grad_accum" not in profile.expand_profile({"training": training})["training"]
    training.update(grad_accum_schedule=" Layerwise ")
    for key, value in (("moe_gemm_backend_dx", "torch"), ("moe_fused_gated_mlp", True),
                       ("moe_activation_quant", "fp8"), ("moe_routed_gemm", "auto"),
                       ("moe_expert_autograd", "custom"), ("sharq_activation_decomp", True),
                       ("quant_grid_rotation_mode", "auto"), ("moe_packed_backward", "auto")):
        result = profile.expand_profile(dict(training=training, optimizer={"type": " AdamW "},
                                             adapter=dict(train_router=True, type=" Selected_Expert "),
                                             memory={"frozen_weight_quantization": "fp8", key: value}))
        assert "frozen_weight_backward_precision" not in result["memory"]
        assert "router_drift_control_weight" not in result["training"]
        assert "moe_adapter_basis_mode" not in result["adapter"]
        assert result["optimizer"]["zenflow_async_offload"]


def test_bucket_reduction_and_sampling_order():
    cfg = TrainingConfig.from_dict({"training": dict(expert_major_grad_accum=True,
                                    gradient_accumulation=2, loss_bucket_normalization="per_bucket_mean")})
    parts = [dict(x=torch.tensor(values, requires_grad=True), bucket_ids=["a", "a"])
             for values in ([2., 4.], [7., 8.])]

    def prepare(batch, **kwargs):
        x = batch["x"]
        return TrainingInputs(x, x.detach() / 10, x, x, {})

    def run(batches):
        objective = FlowMatchingObjective()
        objective.configure(cfg)
        updates = []
        results = [compute_training_loss(
            config=cfg, batch=batch, objective=objective, predict=lambda inputs: inputs.noisy_latents,
            strategy=NS(prepare_inputs=prepare, compute_per_sample_loss=lambda prediction, **kw: prediction.square()),
            pipeline=NS(compute_target=lambda noise, **kw: noise, get_training_auxiliary_losses=dict,
                        get_training_diagnostics=dict),
            timestep_sampler=NS(update_loss=lambda t, loss: updates.append((t, loss))),
            loss_fn=None, noise_generator=None, strategy_prepare_accepts_training=False,
        ) for batch in batches]
        loss = sum(r.loss for r in results) * (2 / len(results))
        return loss, torch.autograd.grad(loss, [p["x"] for p in parts]), objective.bucket_ema, updates

    torch.testing.assert_close(run([windows.ExpertWindow(parts)]), run(parts))


def _control():
    control = RouterDriftControl(weight=.5, ema_decay=.8, log_interval=10)
    control.step = 1
    return control


def _loss(x):
    v = x.mean(-1)
    return TrainingLossResult(v.mean(), v.mean(), v, v, torch.ones_like(v), v, v.detach())


def test_drift_window_tail_and_rollback(monkeypatch):
    control, reference = _control(), _control()
    x = torch.arange(24.).reshape(3, 2, 4).requires_grad_()
    base = _loss(torch.zeros_like(x[0]))
    grouped = add_drift_loss(base, control, [x[:2]], 3, width=2).loss * 2
    grouped += add_drift_loss(base, control, [x[2]], 3).loss
    separate = sum(add_drift_loss(base, reference, [v], 3).loss for v in x)
    torch.testing.assert_close(grouped, separate)
    torch.testing.assert_close(torch.autograd.grad(grouped, x), torch.autograd.grad(separate, x))
    assert set(control.anchors) == {"0.2.4"}
    torch.testing.assert_close(control.anchors, reference.anchors)
    trainer = NS(router_drift_control=control, pipeline=NS())
    capture, restore = _loss_spike_extra_state_hooks(NS(trainer=trainer, optimizer=NS()))["router_drift_control"]
    control.metrics = {"rank": 3}
    saved = capture()
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", lambda self: pytest.fail("unexpected synchronization"))
        patch.setattr(torch.Tensor, "__bool__", lambda self: pytest.fail("unexpected synchronization"))
        control.observe(x[0] * float("nan"), layer="0", step=1)
    torch.testing.assert_close(control.anchors, reference.anchors)
    control.anchors["0.2.4"].zero_()
    control.step += 1
    control.metrics.clear()
    restore(saved)
    torch.testing.assert_close(control.anchors, reference.anchors)
    assert control.step == 1 and control.metrics == {"rank": 3}


@pytest.mark.parametrize("deferred", [True, False])
def test_skipped_step_discards_all_observations(deferred):
    control = _control()
    x = torch.ones(2, 4, requires_grad=True)

    def loss(batch):
        record_router_logits(batch["x"])
        return _loss(batch["x"])

    trainer = NS(config=NS(training=NS(router_drift_control_weight=1)), router_drift_control=control,
                 compute_loss_result=loss)
    result = accumulate_training_gradients(
        trainer=trainer, grad_accum=2, params=[x], gradient_cpu_offload=False, defer_step_events=deferred,
        build_batch=lambda i: {"x": x * (float("nan") if i else 1.)},
    )
    assert result.non_finite_loss and not control.anchors


def test_drift_resume_validation(monkeypatch):
    cfg = TrainingConfig.from_dict({})
    cfg.training.router_drift_control_weight = .5
    trainer = NS(pipeline=NS(), load_state_dict=lambda state: None)
    monkeypatch.setattr(session_resume, "validate_resume_checkpoint_compatibility", lambda **kw: None)
    monkeypatch.setattr(session_resume, "restore_training_run_state", lambda **kw: kw["state"])

    def resume(payload):
        session_resume.apply_resume_checkpoint(
            resume_path="", config=cfg, trainer=trainer, optimizer=trainer, scheduler=None, rng=None,
            run_state=NS(), dataset_snapshot_id="", cache_snapshot_id="", model_snapshot_id="",
            checkpoint_payload=payload,
        )

    state = {"router_drift.schema_version": torch.tensor(1),
             "router_drift.reference.0.2.4": torch.ones(4)}
    for payload in ({}, {"router_drift_control": state}):
        with pytest.raises(ValueError, match="router_drift_control"):
            resume(payload)
    state["router_drift.reference.0.2.4"] = torch.ones(2, 4)
    resume({"global_step": 7, "router_drift_control": state})
    assert trainer.router_drift_control.step == 7
    torch.testing.assert_close(trainer.router_drift_control.anchors["0.2.4"], torch.ones(2, 4))
    cfg.training.router_drift_control_weight = 0
    resume({})


def test_bounded_lookahead_and_shared_limit():
    built = []

    def build(i):
        built.append(i)
        return {"x": torch.empty(128 * 1024**2, dtype=torch.uint8, device="meta")}

    stream = windows.training_windows(build, 3, 8)
    assert next(stream)[:2] == (0, 2) and built == [0, 1]
    assert next(stream)[:2] == (2, 1)
    sizes = [80, 80, 224]
    stream = windows.training_windows(
        lambda i: {"x": torch.empty(sizes[i] * 1024**2, dtype=torch.uint8, device="meta")}, 3, 8,
    )
    assert [(start, width) for start, width, _ in stream] == [(0, 1), (1, 1), (2, 1)]
    with windows.routed_buffer_limit(4), pytest.raises(ValueError, match="routed activation"):
        specs.check_routed_buffer(torch.ones(1))


@pytest.mark.parametrize("suffix", ["", "_selected"])
def test_shared_interchange(suffix):
    a, b = torch.randn(2, 4), torch.randn(2, 5, 2)
    left, right = "m.lora_a" + suffix, "m.lora_b" + suffix
    state = {left: a, right: b}
    if suffix:
        state.update({"m.active_expert_ids": torch.tensor([0, 2]),
                      "m.active_expert_mask": torch.tensor([1., 0., 1.])})
    restored = fuse_lora_state_dict(unfuse_lora_state_dict(state))
    torch.testing.assert_close(restored, {**state, left: a.expand(2, -1, -1)})
    with pytest.raises(ValueError, match="rank mismatch"):
        unfuse_lora_state_dict({**state, left: a[:1]})


@pytest.mark.parametrize("mixed", [False, True])
def test_shared_compaction(mixed):
    owner = torch.nn.Module()
    for key in ("w1", "w3", "w2"):
        shape = (3, 4, 4)
        setattr(owner, key, torch.nn.Parameter(torch.randn(shape), requires_grad=False))
        adapter = LoRAExpertTensorParametrization(
            adapter_name=key, shape=shape, layout=("expert", "out", "in"), rank=2, alpha=2,
            moe_adapter_basis_mode="per_expert" if mixed and key == "w3" else "shared_a",
        )
        parametrize.register_parametrization(owner, key, adapter)
        torch.nn.init.normal_(adapter.lora_b)
    x = torch.randn(6, 4, requires_grad=True)
    policy = BackwardCompaction(mode="lrmoe", fraction=.5)
    with active_backward_compaction(policy):
        result = ExpertTensorLoRAExecutor().run_for_loop(owner, x, torch.tensor([2, 1, 3]))
        result.sum().backward()
    assert policy.projections and all(p.grad is not None for p in owner.parameters() if p.requires_grad)
    oracle = []
    for i, piece in enumerate(x.split([2, 1, 3])):
        hidden = torch.nn.functional.silu(piece @ owner.w1[i].T) * (piece @ owner.w3[i].T)
        oracle.append(hidden @ owner.w2[i].T)
    torch.testing.assert_close(result, torch.cat(oracle))


def test_basis_validation():
    with pytest.raises(ValueError, match="moe_adapter_basis_mode"):
        PerftEAdapter(hidden_size=4, num_experts=2, moe_adapter_basis_mode="unknown")
    with pytest.raises(ValueError, match="moe_adapter_basis_mode"):
        ActiveExpertLoRA(adapter_name="m", in_features=4, out_features=4, rank=2, alpha=2,
                         num_experts=2, moe_adapter_basis_mode="unknown")


def test_zenflow_snapshot_and_partition():
    adapter = PerftEAdapter(hidden_size=4, num_experts=4, rank=2, moe_adapter_basis_mode="shared_a")
    named = list(adapter.named_parameters(prefix="blocks.0._mirai_perft_e"))
    named.extend([(name, torch.nn.Parameter(torch.ones(2, 2)))
                  for name in ("blocks.0.experts.1.router", "blocks.0.experts.1.lora_a")])
    params = [p for _, p in named]
    opt = ZenFlowOffload(params, named_params=named, fraction=.25, interval=3, lr=.01, weight_decay=0)
    try:
        eligible = {opt._keys[i][0] for i in opt._eligible}
        assert eligible == {"blocks.0._mirai_perft_e.lora_b", "blocks.0.experts.1.lora_a"}
        for p in params:
            p.grad = torch.ones_like(p)
        opt.step()
        snapshot = opt.state_dict()
        expected = deepcopy(snapshot)
        assert snapshot["pending_cold_grads"]
        opt.step()
        opt.flush()
        torch.testing.assert_close(snapshot, expected)
    finally:
        opt.close()


def test_calibration_capability_locks_and_exact_set(monkeypatch):
    device = torch.device("cuda")
    monkeypatch.setattr(stack_workload, "probe_sm120_scaled_mm_backward_support", lambda p: NS(available=False))
    precision = "memory.frozen_weight_backward_precision"
    assert not stack_workload.supports_native_backward(device, "fp8_scaled_mm")

    def measure(device, shape, options):
        ms = 1 if "adapter.moe_adapter_basis_mode" in options else 2 if options else 3
        return ms, 0, 0, torch.ones(8)

    monkeypatch.setattr(tuner, "measure", measure)
    raw = {"training": {"fused_dit_block": False}, "memory": {"frozen_weight_quantization": "fp8"}}
    for locks in ({}, raw):
        report, _ = tuner.tune(raw, (32, 4, 2, 8, 4), device, .999, user_raw=locks)
        rows = report["phase1"]
        assert len(rows) == 9 and all(r["step_ms"] > 0 for r in rows)
        assert not next(r["applicable"] for r in rows if precision in r["overrides"])
        assert next(r["applicable"] for r in rows if "training.fused_dit_block" in r["overrides"]) == (not locks)
        assert all(precision not in r["overrides"] for r in report["phase2"])
        assert "adapter.moe_adapter_basis_mode" in report["pareto"]["Max-Speed"]["overrides"]
        assert report["pareto"]["Exact-Parity"]["overrides"].keys() <= {
            "training.expert_major_grad_accum", "training.fused_dit_block",
            "memory.moe_tile_skip_null_experts", "memory.moe_permutation_elision",
        }


def test_shape_accumulation(tmp_path, monkeypatch):
    def tune(raw, shape, *args, **kwargs):
        assert raw["training"]["gradient_accumulation"] == shape[4] == 7
        return {"toml": ""}, {}

    monkeypatch.setattr(tuner, "tune", tune)
    monkeypatch.setattr(sys, "argv", ["tuner", "--model-shape", "32,4,2,8,7",
                                      "--save-profile", str(tmp_path / "cache.json")])
    tuner.main()
