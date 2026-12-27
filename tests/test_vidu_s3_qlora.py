import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from mirai.config.loader import load_config
from mirai.config.runtime_policy import validate_runtime_compatibility
from mirai.config.schema import (
    AdapterConfig,
    ConfigError,
    InferenceConfig,
    MemoryConfig,
    ModelConfig,
    ModelParams,
    StrategyConfig,
    TrainingConfig,
    TrainingSection,
)
from mirai.core.models.vidu_s3 import checkpoints, ops
from mirai.core.models.vidu_s3.backbone import ViduS3BackboneConfig, ViduS3MoEBackbone
from mirai.core.models.vidu_s3.pipeline import ViduS3Pipeline
from mirai.core.models.vidu_s3.qlora import save_vidu_s3_adapter_file
from mirai.core.training.objectives.flow_matching import FlowMatchingObjective
from mirai.core.training.objectives.sampling import NoiseGenerator, UniformTimestepSampler
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.trainer import Trainer
from test_vidu_s3_w4a8_backward import _fill
from mirai.core.builtins import register_builtin_components


def _schema_config(params):
    return TrainingConfig.from_dict({"model": {"type": "vidu-s3", "params": params}})


def test_schema_validation_and_public_preset():
    config = _schema_config({})
    assert config.model.params.allow_distilled_training is False
    assert config.model.params.vidu_s3_training_objective == "euler_2step"
    config = _schema_config(
        {
            "allow_distilled_training": True,
            "vidu_s3_training_objective": "grid_velocity_1step",
        }
    )
    assert config.model.params.allow_distilled_training is True
    assert config.model.params.vidu_s3_training_objective == "grid_velocity_1step"
    for value in (1, "true"):
        with pytest.raises(ConfigError, match="allow_distilled_training"):
            _schema_config({"allow_distilled_training": value})
    for value in ("bad", 1, None):
        with pytest.raises(ConfigError, match="vidu_s3_training_objective"):
            _schema_config({"vidu_s3_training_objective": value})

    preset = load_config("configs/vidu_s3/train_qlora_w4a8_disk_stream_32gb_96gb_ram.toml")
    assert preset.model.type == "vidu-s3"
    assert preset.model.params.allow_distilled_training is True
    assert preset.model.params.vidu_s3_training_objective == "euler_2step"
    assert preset.adapter.type == "lora"
    assert preset.adapter.rank == 8
    assert preset.adapter.alpha == 8.0
    assert preset.adapter.target_preset == "all_with_experts"
    assert preset.adapter.train_router is True
    assert preset.training.gradient_checkpointing == "standard"
    assert preset.training.max_steps == 100
    assert preset.training.batch_size == 1
    assert preset.training.gradient_accumulation == 1
    assert preset.training.blocks_to_swap == 29
    assert preset.training.block_swap_mode == "sync"
    assert preset.optimizer.lr == pytest.approx(1e-4)
    assert preset.memory.weight_residency_strategy == "stream_disk"
    assert preset.memory.stream_disk_direct_shards is True


def _gate_config(*, allow: bool) -> TrainingConfig:
    return TrainingConfig(
        preset=None,
        model=ModelConfig(
            type="vidu-s3",
            path="./models/vidu-s3",
            dtype="bf16",
            attention_backend="auto",
            params=ModelParams(
                variant="vidu-s3-editing-pro",
                allow_distilled_training=allow,
                strict_native_assets=False,
            ),
        ),
        strategy=StrategyConfig(type="text_to_video", params={}),
        training=TrainingSection(seed=1, batch_size=1),
        adapter=AdapterConfig(target_preset="all_with_experts", rank=2, alpha=2.0),
    )


def test_distilled_training_gate_fail_closed_and_opt_in(monkeypatch):
    register_builtin_components()
    closed = _gate_config(allow=False)
    with pytest.raises(ValueError, match="inference-only"):
        validate_runtime_compatibility(closed, entrypoint="trainer")
    with pytest.raises(ValueError, match="inference-only"):
        validate_training_runtime_config(closed)

    from mirai.core.training.lifecycle import training_session
    from mirai.core.training.runtime import trainer as runtime_trainer

    with pytest.raises(ValueError, match="inference-only"):
        training_session.create_training_session(
            config=closed,
            config_path="config.toml",
            runtime_policy_notes=[],
            output_dir="unused",
        )
    with pytest.raises(ValueError, match="inference-only"):
        Trainer(closed)

    allowed = _gate_config(allow=True)
    validate_runtime_compatibility(allowed, entrypoint="trainer")
    validate_training_runtime_config(allowed)

    def cache_passed(config):
        raise RuntimeError("cache gate passed")

    monkeypatch.setattr(
        training_session,
        "ensure_cache_artifacts_for_training",
        cache_passed,
    )
    with pytest.raises(SystemExit, match="cache gate passed"):
        training_session.create_training_session(
            config=allowed,
            config_path="config.toml",
            runtime_policy_notes=[],
            output_dir="unused",
        )

    def configure_passed(**kwargs):
        raise RuntimeError("trainer gate passed")

    monkeypatch.setattr(runtime_trainer, "_configure_pipeline_runtime", configure_passed)
    with pytest.raises(RuntimeError, match="trainer gate passed"):
        Trainer(allowed)


def _write_published_tp4(root, *, seed: int = 303):
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    config = ViduS3BackboneConfig(
        hidden_size=128,
        num_heads=4,
        head_dim=32,
        num_layers=2,
        dense_ffn_dim=256,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=128,
        caption_dim=64,
        caption_length=3,
        latent_channels=4,
        patch_size=(1, 2, 2),
        tp_size=4,
        gemm_backend="w4a8",
        sink_frames=1,
        cache_frames=3,
        router_hidden=32,
    )
    model = ViduS3MoEBackbone(config, dtype=torch.float32)
    for module in model.modules():
        if isinstance(module, ops._SignMagProjection):
            _fill(module, torch.random.default_generator)
    checkpoints.save_vidu_s3_checkpoint(model, root, sharded=False)
    (root / "model.safetensors").unlink()
    published = {}
    ranked = defaultdict(dict)
    for key, tensor in model.state_dict().items():
        source_key, rank = checkpoints.resolve_published_source_key(key)
        if rank is None:
            published[source_key] = tensor.contiguous()
        else:
            ranked[source_key][rank] = tensor
    for key, ranks in ranked.items():
        if key.endswith(".inv_smooth") and all(
            torch.equal(value, ranks[0]) for value in ranks.values()
        ):
            published[key] = ranks[0].contiguous()
        else:
            published[key] = torch.stack([ranks[rank] for rank in range(4)])
    weight_map = {}
    items = list(published.items())
    for index in range(3):
        shard_name = f"model-{index}.safetensors"
        shard = dict(items[index::3])
        save_file(shard, str(root / shard_name))
        weight_map.update(dict.fromkeys(shard, shard_name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    return root


@pytest.fixture(scope="module")
def published_tp4(tmp_path_factory):
    return _write_published_tp4(tmp_path_factory.mktemp("vidu_s3_qlora") / "checkpoint", seed=303)


def _adapter_config(preset):
    return SimpleNamespace(
        type="lora",
        target_preset=preset,
        rank=3,
        alpha=3.0,
        train_router=True,
        lora_init="kaiming",
        use_rslora=False,
        timestep_rank_schedule="none",
        timestep_band_min=0.0,
        timestep_band_max=1.0,
    )


def _pipeline(root, objective, preset, *, swapped: bool = True):
    pipe = ViduS3Pipeline(
        dtype=torch.float32,
        family_params={"backbone_path": str(root), "gemm_backend": "w4a8"},
        allow_distilled_training=True,
        vidu_s3_training_objective=objective,
    )
    if swapped:
        pipe.set_weight_residency_strategy(
            strategy="stream_disk",
            blocks_to_swap=2,
            mode="sync",
            stream_disk_direct_shards=True,
        )
        pipe.set_gradient_checkpointing("standard")
        pipe.set_adapter_config(_adapter_config(preset))
        pipe.place_offloaded_modules(device="cpu", strategy="stream_disk")
    else:
        pipe.set_gradient_checkpointing("off")
        pipe.set_adapter_config(_adapter_config(preset))
        pipe.place_offloaded_modules(device="cpu", strategy="disabled")
    return pipe


def _batch(*, paired: bool, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    target = torch.randn(1, 4, 2, 4, 4, generator=generator)
    caption = torch.randn(1, 3, 64, generator=generator)
    if paired:
        return {
            "source_latents": torch.randn(1, 4, 2, 4, 4, generator=generator),
            "target_latents": target,
            "text_embeds": {"caption": caption},
        }
    return {"latents": target, "text_embeds": caption}


def _train_one_step(pipe, batch, *, seed=0):
    inputs = pipe.prepare_training_inputs(
        batch,
        timestep_sampler=UniformTimestepSampler(seed=seed),
        noise_generator=NoiseGenerator(seed=seed + 1),
        objective=None,
        training=True,
    )
    prediction = pipe.forward(
        inputs.noisy_latents,
        inputs.timestep,
        inputs.text_embeds,
        **inputs.extra_forward_kwargs,
    )
    target = pipe.compute_target(
        noise=inputs.noise,
        clean_latents=inputs.clean_latents,
        timesteps=inputs.timestep,
    )
    loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
    assert torch.isfinite(loss)
    params = pipe.get_trainable_parameters()
    assert params
    before = {name: param.detach().clone() for name, param in pipe.get_named_trainable_parameters()}
    frozen_before = {
        name: tensor.detach().clone()
        for name, tensor in pipe.transformer.state_dict().items()
        if any(token in name for token in ("qweight", "group_scale", "channel_scale", "inv_smooth"))
    }
    optimizer = torch.optim.AdamW(params, lr=0.02, weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    assert any(
        param.grad is not None and torch.isfinite(param.grad).all() and bool(param.grad.abs().sum())
        for param in params
    )
    optimizer.step()
    updates = {
        name: (param.detach() - before[name]).abs().max().item()
        for name, param in pipe.get_named_trainable_parameters()
    }
    assert max(updates.values()) > 0.0
    frozen_after = pipe.transformer.state_dict()
    for name, before_tensor in frozen_before.items():
        torch.testing.assert_close(frozen_after[name], before_tensor, rtol=0.0, atol=0.0)
    return loss.detach(), inputs, prediction.detach()


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("objective", ["euler_2step", "grid_velocity_1step"])
@pytest.mark.parametrize("preset", ["attention_only", "attention_and_dense", "all_with_experts"])
def test_train_save_load_infer_end_to_end(published_tp4, preset, objective, paired):
    pipe = _pipeline(published_tp4, objective, preset)
    assert pipe.get_block_swap_state()["stream_disk_direct_shards"] is True
    assert pipe.transformer.gradient_checkpointing is True
    loss, inputs, _ = _train_one_step(pipe, _batch(paired=paired, seed=11), seed=13)
    assert torch.isfinite(loss)
    if objective == "euler_2step":
        torch.testing.assert_close(inputs.timestep, torch.ones_like(inputs.timestep))
    else:
        assert set(inputs.timestep.tolist()) <= {0.75, 1.0}
    expected_source = (
        _batch(paired=paired, seed=11)["source_latents"] if paired else inputs.clean_latents
    )
    torch.testing.assert_close(inputs.extra_forward_kwargs["source_latents"], expected_source)

    state = pipe.state_dict()
    assert state
    assert "__mirai_adapter_lineage__" in state
    tensor_keys = [key for key in state if key != "__mirai_adapter_lineage__"]
    assert tensor_keys
    assert all("lora" in key for key in tensor_keys)
    assert not any(
        token in key
        for key in tensor_keys
        for token in ("base_layer", "qweight", "group_scale", "channel_scale", "inv_smooth")
    )

    inference_latents = torch.randn(1, 4, 2, 4, 4, generator=torch.Generator().manual_seed(19))
    inference_source = torch.randn(1, 4, 2, 4, 4, generator=torch.Generator().manual_seed(23))
    inference_caption = torch.randn(1, 3, 64, generator=torch.Generator().manual_seed(29))
    with torch.no_grad():
        adapted_output = pipe.forward(
            inference_latents,
            0.42,
            inference_caption,
            source_latents=inference_source,
        ).cpu()

    fresh = _pipeline(published_tp4, objective, preset)
    with torch.no_grad():
        base_output = fresh.forward(
            inference_latents,
            0.42,
            inference_caption,
            source_latents=inference_source,
        ).cpu()
    fresh.load_state_dict(state)
    with torch.no_grad():
        restored_output = fresh.forward(
            inference_latents,
            0.42,
            inference_caption,
            source_latents=inference_source,
        ).cpu()
    assert (restored_output - adapted_output).abs().max().item() == 0.0
    assert (restored_output - base_output).abs().max().item() > 0.0


def test_trainer_constructor_loads_toy_training_config(published_tp4):
    register_builtin_components()
    config = TrainingConfig(
        preset=None,
        model=ModelConfig(
            type="vidu-s3",
            path="./models/vidu-s3",
            dtype="fp32",
            attention_backend="auto",
            params=ModelParams(
                variant="vidu-s3-editing-pro",
                allow_distilled_training=True,
                strict_native_assets=False,
                family_params={
                    "backbone_path": str(published_tp4),
                    "gemm_backend": "w4a8",
                },
            ),
        ),
        strategy=StrategyConfig(type="text_to_video", params={}),
        training=TrainingSection(
            seed=1,
            batch_size=1,
            gradient_checkpointing="standard",
            blocks_to_swap=2,
            block_swap_mode="sync",
        ),
        adapter=AdapterConfig(
            target_preset="attention_and_dense",
            rank=2,
            alpha=2.0,
            train_router=True,
        ),
        memory=MemoryConfig(
            weight_residency_strategy="stream_disk",
            stream_disk_direct_shards=True,
        ),
    )
    trainer = Trainer(config)
    assert isinstance(trainer.pipeline, ViduS3Pipeline)
    assert trainer.pipeline.allow_distilled_training is True
    assert trainer.pipeline.vidu_s3_training_objective == "euler_2step"
    assert trainer.pipeline.transformer is not None
    assert trainer.pipeline.transformer.gradient_checkpointing is True
    assert trainer.pipeline.get_trainable_parameters()
    assert trainer.weight_residency_strategy == "stream_disk"
    trainer.close()


def test_flow_matching_objective_end_to_end_step(published_tp4):
    pipe = _pipeline(published_tp4, "grid_velocity_1step", "attention_and_dense")
    objective = FlowMatchingObjective()
    inputs = pipe.prepare_training_inputs(
        _batch(paired=True, seed=31),
        timestep_sampler=UniformTimestepSampler(seed=37),
        noise_generator=NoiseGenerator(seed=41),
        objective=objective,
        training=True,
    )
    prediction = pipe.forward(
        inputs.noisy_latents,
        inputs.timestep,
        inputs.text_embeds,
        **inputs.extra_forward_kwargs,
    )
    target = objective.compute_target(
        pipeline=pipe,
        prediction=prediction,
        clean_latents=inputs.clean_latents,
        noise=inputs.noise,
        timesteps=inputs.timestep,
    )
    loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
    assert torch.isfinite(loss)
    params = pipe.get_trainable_parameters()
    before = [param.detach().clone() for param in params]
    optimizer = torch.optim.AdamW(params, lr=0.02, weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert any(
        (param.detach() - previous).abs().max().item() > 0.0
        for param, previous in zip(params, before, strict=True)
    )


def test_euler_2step_rollout_is_strictly_causal_across_frames(published_tp4):
    pipe = _pipeline(published_tp4, "euler_2step", "all_with_experts")
    pipe.transformer.eval()
    g = torch.Generator().manual_seed(91)
    noisy = torch.randn(1, 4, 2, 4, 4, generator=g)
    source = torch.randn(1, 4, 2, 4, 4, generator=g)
    caption = torch.randn(1, 3, 64, generator=g)
    noisy_perturbed = noisy.clone()
    noisy_perturbed[:, :, 1:] = torch.randn(1, 4, 1, 4, 4, generator=g) * 5.0
    source_perturbed = source.clone()
    source_perturbed[:, :, 1:] = torch.randn(1, 4, 1, 4, 4, generator=g) * 5.0
    with torch.no_grad():
        base = pipe.forward(
            noisy,
            torch.ones(1),
            {"caption": caption},
            source_latents=source,
            vidu_s3_objective="euler_2step",
        )
        perturbed = pipe.forward(
            noisy_perturbed,
            torch.ones(1),
            {"caption": caption},
            source_latents=source_perturbed,
            vidu_s3_objective="euler_2step",
        )
    torch.testing.assert_close(perturbed[:, :, :1], base[:, :, :1], atol=0.0, rtol=0.0)
    assert not torch.equal(perturbed[:, :, 1:], base[:, :, 1:])


def test_euler_2step_gradient_checkpointing_matches_uncheckpointed(published_tp4):
    pipe_plain = _pipeline(published_tp4, "euler_2step", "all_with_experts", swapped=False)
    pipe_ckpt = _pipeline(published_tp4, "euler_2step", "all_with_experts", swapped=True)
    pipe_ckpt.load_adapter_state(pipe_plain.state_dict())
    pipe_plain.set_gradient_checkpointing("off")
    pipe_ckpt.set_gradient_checkpointing("standard")
    g = torch.Generator().manual_seed(97)
    noisy = torch.randn(1, 4, 2, 4, 4, generator=g)
    source = torch.randn(1, 4, 2, 4, 4, generator=g)
    target = torch.randn(1, 4, 2, 4, 4, generator=g)
    caption = torch.randn(1, 3, 64, generator=g)

    def run(pipe):
        out = pipe.forward(
            noisy,
            torch.ones(1),
            {"caption": caption},
            source_latents=source,
            vidu_s3_objective="euler_2step",
        )
        loss = torch.nn.functional.mse_loss(out.float(), target.float())
        loss.backward()
        return out.detach(), [p.grad.detach().clone() for p in pipe.get_trainable_parameters()]

    out_plain, grads_plain = run(pipe_plain)
    out_ckpt, grads_ckpt = run(pipe_ckpt)
    torch.testing.assert_close(out_ckpt, out_plain, atol=0.0, rtol=0.0)
    assert any(grad.count_nonzero().item() > 0 for grad in grads_ckpt)
    for actual, expected in zip(grads_ckpt, grads_plain, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_euler_2step_frame2_loss_propagates_through_frame1_kv_history(published_tp4):
    pipe_plain = _pipeline(published_tp4, "euler_2step", "all_with_experts", swapped=False)
    pipe_ckpt = _pipeline(published_tp4, "euler_2step", "all_with_experts", swapped=True)
    pipe_ckpt.load_adapter_state(pipe_plain.state_dict())
    pipe_plain.set_gradient_checkpointing("off")
    pipe_ckpt.set_gradient_checkpointing("standard")
    g = torch.Generator().manual_seed(103)
    noisy_base = torch.randn(1, 4, 2, 4, 4, generator=g)
    source_base = torch.randn(1, 4, 2, 4, 4, generator=g)
    caption = torch.randn(1, 3, 64, generator=g)

    def run(pipe):
        noisy = noisy_base.clone().requires_grad_(True)
        source = source_base.clone().requires_grad_(True)
        out = pipe.forward(
            noisy,
            torch.ones(1),
            {"caption": caption},
            source_latents=source,
            vidu_s3_objective="euler_2step",
        )
        # Supervise ONLY frame 2 so any gradient on frame 1 inputs must flow via committed KV history.
        loss = out[:, :, 1:].float().square().sum()
        loss.backward()
        return (
            noisy.grad.detach().clone(),
            source.grad.detach().clone(),
            [p.grad.detach().clone() for p in pipe.get_trainable_parameters()],
        )

    noisy_plain, source_plain, grads_plain = run(pipe_plain)
    noisy_ckpt, source_ckpt, grads_ckpt = run(pipe_ckpt)
    assert torch.isfinite(noisy_plain[:, :, :1]).all() and noisy_plain[:, :, :1].abs().max() > 0.0
    assert torch.isfinite(source_plain[:, :, :1]).all() and source_plain[:, :, :1].abs().max() > 0.0
    torch.testing.assert_close(noisy_ckpt, noisy_plain, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(source_ckpt, source_plain, atol=1e-5, rtol=1e-4)
    for actual, expected in zip(grads_ckpt, grads_plain, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_trainer_configures_direct_shard_streaming_before_loading_backbone(
    published_tp4, monkeypatch
):
    from mirai.core.models.vidu_s3 import pipeline as pipeline_module

    calls: list[dict[str, object]] = []
    real_loader = pipeline_module.load_vidu_s3_backbone

    def spy_loader(*args, **kwargs):
        calls.append(dict(kwargs))
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(pipeline_module, "load_vidu_s3_backbone", spy_loader)
    config = TrainingConfig(
        model=ModelConfig(
            type="vidu-s3",
            path=str(published_tp4),
            dtype="fp32",
            params=ModelParams(
                variant="vidu-s3-editing-pro",
                allow_distilled_training=True,
                vidu_s3_training_objective="euler_2step",
                family_params={"backbone_path": str(published_tp4), "gemm_backend": "w4a8"},
            ),
        ),
        training=TrainingSection(
            gradient_checkpointing="standard",
            blocks_to_swap=2,
            block_swap_mode="sync",
        ),
        adapter=AdapterConfig(
            target_preset="attention_and_dense",
            rank=2,
            alpha=2.0,
            train_router=True,
        ),
        memory=MemoryConfig(
            weight_residency_strategy="stream_disk",
            stream_disk_direct_shards=True,
        ),
    )
    trainer = Trainer(config)
    try:
        assert trainer.pipeline.get_trainable_parameters()
        assert len(calls) == 1
        assert calls[0]["stream_disk_direct_shards"] is True
        assert calls[0]["stream_disk_dir"] is None
    finally:
        trainer.close()


def test_pipeline_lineage_rejects_cross_loading_same_layout_different_weights(tmp_path):
    first_dir = _write_published_tp4(tmp_path / "base_a", seed=101)
    second_dir = _write_published_tp4(tmp_path / "base_b", seed=202)
    pipe_a = _pipeline(first_dir, "euler_2step", "attention_and_dense")
    pipe_b = _pipeline(second_dir, "euler_2step", "attention_and_dense")
    assert pipe_a._adapter_lineage["checkpoint_fingerprint"]
    assert (
        pipe_a._adapter_lineage["checkpoint_fingerprint"]
        != pipe_b._adapter_lineage["checkpoint_fingerprint"]
    )
    payload = pipe_a.state_dict()
    with pytest.raises(ValueError, match="checkpoint_fingerprint"):
        pipe_b.load_adapter_state(payload)


def test_pipeline_lineage_detects_single_interior_weight_mutation(published_tp4):
    from mirai.core.models.vidu_s3.qlora import build_vidu_s3_adapter_lineage

    pipe_a = _pipeline(published_tp4, "euler_2step", "attention_and_dense")
    pipe_b = _pipeline(published_tp4, "euler_2step", "attention_and_dense")
    payload = pipe_a.state_dict()
    mutated = False
    with torch.no_grad():
        for name, tensor in pipe_b.transformer.state_dict().items():
            if "lora_" in name or tensor.numel() < 1024 or not tensor.is_floating_point():
                continue
            flat = tensor.reshape(-1)
            mid = flat.numel() // 2
            flat[mid] = flat[mid] + 1.0
            mutated = True
            break
    assert mutated
    pipe_b._adapter_lineage = build_vidu_s3_adapter_lineage(
        pipe_b.transformer,
        pipe_b._adapter_spec,
        variant=pipe_b.variant,
    )
    assert (
        pipe_a._adapter_lineage["checkpoint_fingerprint"]
        != pipe_b._adapter_lineage["checkpoint_fingerprint"]
    )
    with pytest.raises(ValueError, match="checkpoint_fingerprint"):
        pipe_b.load_adapter_state(payload)


def test_inference_validation_remains_enforced_when_distilled_training_enabled():
    bad_task = TrainingConfig(
        model=ModelConfig(
            type="vidu-s3",
            params=ModelParams(
                variant="vidu-s3-editing-pro",
                allow_distilled_training=True,
            ),
        ),
        inference=InferenceConfig(task="text_to_video", denoising_strength=1.0),
    )
    validate_runtime_compatibility(bad_task, entrypoint="trainer")
    with pytest.raises(ValueError, match="inference.task"):
        validate_runtime_compatibility(bad_task, entrypoint="infer")

    bad_strength = TrainingConfig(
        model=ModelConfig(
            type="vidu-s3",
            params=ModelParams(
                variant="vidu-s3-editing-pro",
                allow_distilled_training=True,
            ),
        ),
        inference=InferenceConfig(task="video_to_video", denoising_strength=0.5),
    )
    with pytest.raises(ValueError, match="denoising_strength"):
        validate_runtime_compatibility(bad_strength, entrypoint="infer")

    too_many_refs = TrainingConfig(
        model=ModelConfig(
            type="vidu-s3",
            params=ModelParams(
                variant="vidu-s3-editing-pro",
                allow_distilled_training=True,
            ),
        ),
        inference=InferenceConfig(
            task="video_to_video",
            denoising_strength=1.0,
            reference_images=("a.png", "b.png", "c.png"),
        ),
    )
    with pytest.raises(ValueError, match="reference_images"):
        validate_runtime_compatibility(too_many_refs, entrypoint="infer")


def test_pipeline_forward_preserves_backbone_keyword_interface(published_tp4):
    pipe = _pipeline(published_tp4, "euler_2step", "attention_only")
    g = torch.Generator().manual_seed(111)
    hidden = torch.randn(1, 4, 1, 4, 4, generator=g)
    caption = torch.randn(1, 3, 64, generator=g)
    source = torch.randn(1, 4, 1, 4, 4, generator=g)
    with torch.no_grad():
        via_keywords = pipe.forward(
            hidden_states=hidden,
            timestep=0.75,
            caption_embeds=caption,
            source_latents=source,
        )
        direct = pipe.transformer(
            hidden_states=hidden,
            timestep=0.75,
            caption_embeds=caption,
            source_latents=source,
        )
    torch.testing.assert_close(via_keywords, direct, atol=0.0, rtol=0.0)


def test_grid_velocity_eval_alternates_across_batch_size_one_and_accepts_rank_dropout_one(
    published_tp4,
):
    pipe = _pipeline(published_tp4, "grid_velocity_1step", "attention_only")
    pipe.set_adapter_runtime(rank_dropout=1.0, lora_parameter_dropout=0.0)
    sampler = UniformTimestepSampler(seed=1)
    noise_gen = NoiseGenerator(seed=2)
    objective = FlowMatchingObjective()
    batch = _batch(paired=False, seed=3)
    first = pipe.prepare_training_inputs(
        batch,
        timestep_sampler=sampler,
        noise_generator=noise_gen,
        objective=objective,
        training=False,
    )
    second = pipe.prepare_training_inputs(
        batch,
        timestep_sampler=sampler,
        noise_generator=noise_gen,
        objective=objective,
        training=False,
    )
    assert first.timestep.tolist() == [1.0]
    assert second.timestep.tolist() == [0.75]


def test_inference_session_roundtrips_native_adapter_with_router_and_experts(
    published_tp4,
    tmp_path: Path,
):
    from mirai.core.inference.session import InferenceSession

    train_pipe = _pipeline(
        published_tp4,
        "euler_2step",
        "all_with_experts",
        swapped=True,
    )
    with torch.no_grad():
        for idx, param in enumerate(train_pipe.get_trainable_parameters()):
            param.fill_(0.01 * (idx + 1))
    saved_state = train_pipe.state_dict()
    adapter_file = tmp_path / "vidu_native_adapter.safetensors"
    save_vidu_s3_adapter_file(
        train_pipe.transformer,
        adapter_file,
        lineage=train_pipe._adapter_lineage,
    )

    infer_toml = tmp_path / "infer_vidu_s3.toml"
    infer_toml.write_text(
        f"""
[model]
type = "vidu-s3"
path = "{published_tp4.parent.parent.parent.as_posix()}"
dtype = "fp32"

[model.params]
variant = "vidu-s3-editing-pro"
allow_distilled_training = false

[model.params.family_params]
backbone_path = "{published_tp4.as_posix()}"
gemm_backend = "w4a8"
sink_frames = 1
cache_frames = 3

[memory]
weight_residency_strategy = "stream_disk"
stream_disk_direct_shards = true

[inference]
task = "video_to_video"
denoising_strength = 1.0
blocks_to_swap = 2
""".strip()
        + "\n",
        encoding="utf-8",
    )
    session = InferenceSession.from_config(
        str(infer_toml),
        adapter=str(adapter_file),
        lora_format="auto",
        device_fn=lambda: torch.device("cpu"),
    )
    loaded_state = session.pipeline.state_dict()
    assert loaded_state.keys() == saved_state.keys()
    assert any("proj_lora_a" in key for key in loaded_state)
    assert any("gate_lora_a" in key for key in loaded_state)
    assert any("fc1_lora" in key for key in loaded_state)
    for key, expected in saved_state.items():
        if key == "__mirai_adapter_lineage__":
            assert torch.equal(loaded_state[key], expected)
        else:
            torch.testing.assert_close(loaded_state[key], expected, atol=0.0, rtol=0.0)

    with pytest.raises(ValueError, match="lora_format"):
        InferenceSession.from_config(
            str(infer_toml),
            adapter=str(adapter_file),
            lora_format="kohya",
            device_fn=lambda: torch.device("cpu"),
        )


def test_rejected_native_adapter_rolls_back_and_null_adapter_dtype_roundtrips(
    published_tp4,
    tmp_path: Path,
):
    from mirai.core.inference.session import InferenceSession
    from mirai.core.models.vidu_s3.qlora import (
        build_vidu_s3_adapter_lineage,
        extract_vidu_s3_adapter_state,
        inject_vidu_s3_qlora,
        iter_vidu_s3_adapter_modules,
    )

    # 1. Rejected payload with missing expert tensor rolls back cleanly so a different-rank retry succeeds.
    rank3_pipe = _pipeline(published_tp4, "euler_2step", "all_with_experts", swapped=True)
    bad_payload = dict(rank3_pipe.state_dict())
    missing_key = next(key for key in bad_payload if "fc1_lora" in key)
    del bad_payload[missing_key]

    rank4_pipe = ViduS3Pipeline(
        dtype=torch.float32,
        family_params={"backbone_path": str(published_tp4), "gemm_backend": "w4a8"},
        allow_distilled_training=True,
    )
    rank4_pipe.set_weight_residency_strategy(
        strategy="stream_disk",
        blocks_to_swap=2,
        mode="sync",
        stream_disk_direct_shards=True,
    )
    rank4_pipe.set_adapter_config(
        SimpleNamespace(
            type="lora",
            target_preset="all_with_experts",
            rank=4,
            alpha=4.0,
            train_router=True,
            lora_init="kaiming",
            use_rslora=False,
            timestep_rank_schedule="none",
            timestep_band_min=0.0,
            timestep_band_max=1.0,
        )
    )
    rank4_pipe.place_offloaded_modules(device="cpu", strategy="stream_disk")
    with torch.no_grad():
        for idx, param in enumerate(rank4_pipe.get_trainable_parameters()):
            param.fill_(0.02 * (idx + 1))
    valid_rank4_payload = rank4_pipe.state_dict()

    fresh_pipe = ViduS3Pipeline(
        dtype=torch.float32,
        family_params={"backbone_path": str(published_tp4), "gemm_backend": "w4a8"},
    )
    fresh_pipe.set_weight_residency_strategy(
        strategy="stream_disk",
        blocks_to_swap=2,
        mode="sync",
        stream_disk_direct_shards=True,
    )
    with pytest.raises(ValueError, match="tensor keys do not match"):
        fresh_pipe.validate_adapter_payload(bad_payload)
    assert fresh_pipe._adapter_spec is None
    assert fresh_pipe._pending_adapter_config is None
    assert fresh_pipe._adapter_lineage is None
    assert not list(iter_vidu_s3_adapter_modules(fresh_pipe.transformer))

    fresh_pipe.validate_adapter_payload(valid_rank4_payload)
    fresh_pipe.load_adapter_state(valid_rank4_payload)
    assert fresh_pipe._adapter_spec is not None
    assert fresh_pipe._adapter_spec.rank == 4

    # 2. Native adapter saved with injector default adapter_dtype=None (JSON null) round-trips through InferenceSession.
    null_dtype_pipe = ViduS3Pipeline(
        dtype=torch.float32,
        family_params={"backbone_path": str(published_tp4), "gemm_backend": "w4a8"},
    )
    null_dtype_pipe.set_weight_residency_strategy(
        strategy="stream_disk",
        blocks_to_swap=2,
        mode="sync",
        stream_disk_direct_shards=True,
    )
    null_dtype_pipe.load_model()
    spec_null = inject_vidu_s3_qlora(
        null_dtype_pipe.transformer,
        rank=3,
        alpha=3.0,
        target_preset="all_with_experts",
        train_router=True,
        adapter_dtype=None,
    )
    assert spec_null.adapter_dtype is None
    lineage_null = build_vidu_s3_adapter_lineage(
        null_dtype_pipe.transformer,
        spec_null,
        variant=null_dtype_pipe.variant,
    )
    assert lineage_null["adapter"]["adapter_dtype"] is None
    null_adapter_file = tmp_path / "vidu_null_dtype_adapter.safetensors"
    save_vidu_s3_adapter_file(
        null_dtype_pipe.transformer,
        null_adapter_file,
        lineage=lineage_null,
    )
    expected_null_state = extract_vidu_s3_adapter_state(
        null_dtype_pipe.transformer,
        lineage=lineage_null,
    )

    infer_toml = tmp_path / "infer_null_dtype.toml"
    infer_toml.write_text(
        f"""
[model]
type = "vidu-s3"
path = "{published_tp4.parent.parent.parent.as_posix()}"
dtype = "fp32"

[model.params]
variant = "vidu-s3-editing-pro"
allow_distilled_training = false

[model.params.family_params]
backbone_path = "{published_tp4.as_posix()}"
gemm_backend = "w4a8"
sink_frames = 1
cache_frames = 3

[memory]
weight_residency_strategy = "stream_disk"
stream_disk_direct_shards = true

[inference]
task = "video_to_video"
denoising_strength = 1.0
blocks_to_swap = 2
""".strip()
        + "\n",
        encoding="utf-8",
    )
    session = InferenceSession.from_config(
        str(infer_toml),
        adapter=str(null_adapter_file),
        lora_format="auto",
        device_fn=lambda: torch.device("cpu"),
    )
    assert session.pipeline._adapter_spec is not None
    assert session.pipeline._adapter_spec.adapter_dtype is None
    loaded_null_state = session.pipeline.state_dict()
    assert loaded_null_state.keys() == expected_null_state.keys()


def test_swapped_training_requires_gradient_checkpointing(published_tp4):
    for strategy, blocks_to_swap in (("stream_disk", 0), ("block_swap", 2)):
        cfg = TrainingConfig(
            model=ModelConfig(
                type="vidu-s3",
                path=str(published_tp4.parent.parent.parent),
                dtype="fp32",
                params=ModelParams(
                    variant="vidu-s3-editing-pro",
                    allow_distilled_training=True,
                    family_params={"backbone_path": str(published_tp4)},
                ),
            ),
            training=TrainingSection(
                gradient_checkpointing="off",
                blocks_to_swap=blocks_to_swap,
                block_swap_mode="sync",
            ),
            memory=MemoryConfig(
                weight_residency_strategy=strategy,
                stream_disk_direct_shards=(strategy == "stream_disk"),
            ),
        )
        with pytest.raises(ValueError, match="gradient_checkpointing"):
            validate_runtime_compatibility(cfg, entrypoint="train")

    pipe = _pipeline(published_tp4, "euler_2step", "attention_only")
    pipe.set_weight_residency_strategy(
        strategy="stream_disk",
        blocks_to_swap=0,
        mode="sync",
        stream_disk_direct_shards=True,
    )
    pipe.set_gradient_checkpointing("off")
    pipe.place_offloaded_modules(device="cpu", strategy="stream_disk")
    noisy = torch.randn(1, 4, 1, 4, 4)
    caption = torch.randn(1, 3, 64)
    with pytest.raises(ValueError, match="gradient checkpointing"):
        pipe.forward(
            noisy_latents=noisy,
            timesteps=torch.tensor([1.0]),
            text_embeds=caption,
            vidu_s3_objective="euler_2step",
        )


def test_stream_disk_zero_blocks_to_swap_streams_all_blocks_without_whole_model_move(
    published_tp4,
    monkeypatch: pytest.MonkeyPatch,
):
    pipe = _pipeline(published_tp4, "euler_2step", "attention_only")
    pipe.set_weight_residency_strategy(
        strategy="stream_disk",
        blocks_to_swap=0,
        mode="sync",
        stream_disk_direct_shards=True,
    )
    pipe.set_gradient_checkpointing("standard")

    def forbid_whole_model_to(*args, **kwargs):
        raise AssertionError("stream_disk with blocks_to_swap=0 must not move the whole transformer")

    monkeypatch.setattr(pipe.transformer, "to", forbid_whole_model_to)
    pipe.place_offloaded_modules(device="cpu", strategy="stream_disk")
    assert pipe._block_swap_manager is not None
    assert pipe._block_swap_manager.blocks_to_swap == len(pipe.get_block_swap_units())


def test_runtime_policy_does_not_swallow_internal_validator_type_error(
    monkeypatch: pytest.MonkeyPatch,
):
    import mirai.config.runtime_policy as runtime_policy_module

    class BrokenValidatorProvider:
        def is_trainable_config(self, cfg):
            del cfg
            return True

        def validate_runtime_compatibility(self, cfg, *, entrypoint=None):
            del cfg, entrypoint
            raise TypeError("internal validator bug")

    monkeypatch.setattr(
        runtime_policy_module,
        "_provider_for_config",
        lambda _cfg: BrokenValidatorProvider(),
    )
    cfg = TrainingConfig(model=ModelConfig(type="vidu-s3"))
    with pytest.raises(TypeError, match="internal validator bug"):
        validate_runtime_compatibility(cfg, entrypoint="train")


def test_nvfp4_lora_device_schedule_matches_host(monkeypatch):
    from mirai.core.models.vidu_s3.qlora import ViduS3ExpertLoRA

    base = ops.GroupedNVFP4MLP.from_float(torch.randn(3, 32, 32), torch.randn(3, 32, 32), use_native=False)
    layer = ViduS3ExpertLoRA(base, rank=4, alpha=4)
    for part in (layer.fc1_lora, layer.fc2_lora):
        torch.nn.init.normal_(part.lora_b)
    x = torch.randn(1, 3, 32, requires_grad=True)
    ids = torch.tensor([[[2, 0], [0, 2], [2, 0]]])
    weights = torch.randn(1, 3, 2, requires_grad=True)
    params = (x, weights, *layer.parameters())
    expected = layer(x, ids, weights)
    grads = torch.autograd.grad(expected.sum(), params)
    with pytest.raises(IndexError):
        layer(x, ids + 1, weights)

    def segmented(x, weight, offsets, *_):
        assert torch.equal(offsets, torch.tensor([0, 3, 3, 6]))
        return torch.cat([x[:3] @ weight[0].T, x[3:] @ weight[2].T])

    monkeypatch.setattr(ops, "_triton_enabled", lambda *args: True)
    monkeypatch.setattr(ops._SegmentedLinear, "apply", segmented)
    monkeypatch.setattr(ops, "_route_assignments", lambda *a, **kw: pytest.fail("host routing"))
    project = base._project
    tolist = torch.Tensor.tolist

    def checked_project(x, payload, boundaries, **kwargs):
        assert torch.equal(boundaries, torch.tensor([3, 3, 6]))
        assert boundaries.dtype == torch.int64
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "tolist", tolist)
            return project(x, payload, boundaries, **kwargs)

    monkeypatch.setattr(base, "_project", checked_project)
    monkeypatch.setattr(torch.Tensor, "tolist", lambda t: pytest.fail("host routing read"))
    actual = layer(x, ids, weights)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, ref in zip(torch.autograd.grad(actual.sum(), params), grads, strict=True):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


def _prepare_editing(pipe, batch, seed=13):
    return pipe.prepare_training_inputs(
        batch, timestep_sampler=None, noise_generator=NoiseGenerator(seed),
        objective=None, training=False,
    )


@pytest.mark.parametrize("objective", ["causal_single_chunk", "grid_velocity_1step", "euler_2step"])
@pytest.mark.parametrize("swapped", [True, False])
def test_editing_reference_training(published_tp4, objective, swapped):
    pipe = _pipeline(published_tp4, objective, "all_with_experts", swapped=swapped)
    batch = _batch(paired=True)
    inputs = _prepare_editing(pipe, batch)
    args = inputs.noisy_latents, inputs.timestep, inputs.text_embeds
    with torch.no_grad():
        plain = pipe.forward(*args, **inputs.extra_forward_kwargs)
        for empty in (None, [], ()):
            assert torch.equal(plain, pipe.forward(*args, reference_latents=empty, **inputs.extra_forward_kwargs))
    for count in (1, 2):
        refs = torch.randn(1, count, 4, 1, 4, 4, requires_grad=True)
        batch["reference_latents"] = refs
        _, inputs, pred = _train_one_step(pipe, batch)
        assert pred.shape == inputs.clean_latents.shape
        assert refs.grad.isfinite().all() and refs.grad.flatten(2).abs().sum(-1).gt(0).all()
        grads = [name for name, p in pipe.get_named_trainable_parameters()
                 if p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum()]
        for part in ("x_qkv", "x_proj", "c_qkv", "c_proj", "expert", "router", "mlp"):
            assert any(part in name for name in grads), (part, grads)


def test_single_chunk_history(published_tp4, monkeypatch):
    pipe = _pipeline(published_tp4, "causal_single_chunk", "all_with_experts")
    batch = _batch(paired=True)
    batch["reference_latents"] = torch.randn(2, 4, 1, 4, 4)
    batch["loss_mask"] = torch.arange(2).view(1, 1, 2, 1, 1)
    model = pipe.transformer
    first = _prepare_editing(pipe, batch)
    assert "chunk_history" not in first.extra_forward_kwargs
    inputs = _prepare_editing(pipe, batch)
    assert inputs.loss_mask.eq(1).all() and inputs.timestep.item() == 0.75
    assert inputs.clean_latents.shape[2] == 1
    assert torch.equal(inputs.clean_latents, batch["target_latents"][:, :, 1:])
    assert torch.equal(_prepare_editing(pipe, batch).noisy_latents, first.noisy_latents)
    clean, source, seed = inputs.extra_forward_kwargs["chunk_history"]
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(seed))
    cache = model.prefill_editing(tuple(batch["reference_latents"].unsqueeze(0).unbind(1)),
                                  inputs.text_embeds["caption"])
    model.forward_chunk(pipe.apply_noise(clean, noise, inputs.timestep), source, 0.75,
                        cache=cache, frame_index=0, commit_kv=True)
    expected = model.forward_chunk(inputs.noisy_latents, inputs.extra_forward_kwargs["source_latents"],
                                   0.75, cache=cache, frame_index=1)
    calls = []
    forward = model.forward_chunk

    def trace(*args, **kwargs):
        assert not torch.is_grad_enabled() and args[2] == 0.75 and kwargs["commit_kv"]
        calls.append(kwargs["cache"])
        return forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward_chunk", trace)
    y = pipe.forward(inputs.noisy_latents, inputs.timestep, inputs.text_embeds, **inputs.extra_forward_kwargs)
    torch.testing.assert_close(y, expected)
    actual, = calls
    assert actual.committed_frame_ids == [0] and actual._source_frame is None
    for i in range(model.config.num_layers):
        torch.testing.assert_close(actual.history[i], cache.history[i])
        assert all(not part.requires_grad for part in actual.history[i][0])
        assert actual.caption_kv[i][0].requires_grad and actual.reference_kv[i][0].requires_grad
    y.square().mean().backward()
    assert len(calls) == 1


def test_editing_cache_roundtrip(tmp_path, published_tp4, monkeypatch):
    from PIL import Image

    from mirai.core.dataset.cache import build_cache_from_config, load_cache, load_indexed_cache_records
    from mirai.core.models.vidu_s3 import cache
    from mirai.core.models.vidu_s3.assets import ViduS3Assets
    from mirai.core.models.vidu_s3.vae import Wan22VideoEncoder
    from mirai.core.training.data.batches import build_batch_from_records

    register_builtin_components()
    cfg = _gate_config(allow=False)
    root = tmp_path / "targets"
    aux = root / "inputs"
    aux.mkdir(parents=True)
    cfg.dataset.path = str(root)
    cfg.dataset.cache_path = str(tmp_path / "cache.pt")
    cfg.model.params.family_params = {"text_encoder_weight_quantization": "nf4"}
    for i in range(3):
        (root / f"{i}.mp4").write_bytes(bytes([i]))
        info = {"captions": [f"edit {i}"], "reference_images": [f"inputs/{j}.png" for j in range(i)]}
        if i:
            info["source_video"] = "inputs/source.mp4"
        (root / f"{i}.json").write_text(json.dumps(info))
    (aux / "source.mp4").write_bytes(b"source")
    for j in range(2):
        Image.new("RGB", (15, 20), (j * 255, 0, 0)).save(aux / f"{j}.png")
    with pytest.raises(ValueError, match="allow_distilled_training"):
        build_cache_from_config(cfg)
    cfg.model.params.allow_distilled_training = True
    cfg.model.params.vidu_s3_training_objective = "causal_single_chunk"
    validate_runtime_compatibility(cfg, entrypoint="cache")
    encoder = Wan22VideoEncoder(latent_channels=4)
    events = []

    def prompt(self, caption, device):
        assert self.text_quantization == "nf4"
        assert events[-1] == "offload video"
        events.append(caption)
        return torch.randn(1, 3, 64)

    def pixels(path, *, max_frames):
        return torch.full((3, 6, 65, 68), 220.0 if path.stem == "source" else 10.0)

    monkeypatch.setattr(cache, "_load_video_media", pixels)
    monkeypatch.setattr(cache.ViduS3NativeCacheEncoder, "latent_channels", 4)
    monkeypatch.setattr(ViduS3Assets, "load_video_encoder", lambda self, device: encoder)
    monkeypatch.setattr(ViduS3Assets, "offload_video_encoder", lambda self: events.append("offload video"))
    monkeypatch.setattr(ViduS3Assets, "encode_prompt", prompt)
    monkeypatch.setattr(ViduS3Assets, "offload_text_encoder", lambda self: events.append("offload text"))
    build_cache_from_config(cfg)
    assert events == [item for i in range(3) for item in ("offload video", f"edit {i}", "offload text")]
    records = load_cache(cfg.dataset.cache_path)["records"]
    batch = build_batch_from_records(records)
    assert batch["reference_counts"].tolist() == [0, 1, 2]
    assert batch["latents"].shape == (3, 4, 3, 4, 4)
    assert torch.equal(batch["latents"][0], batch["source_latents"][0])
    assert not torch.equal(batch["latents"][1], batch["source_latents"][1])
    assert not torch.equal(*batch["reference_latents"][2].unbind())
    from mirai.core.training.data.loader import load_prepared_training_data
    from mirai.core.training.lifecycle.training_session import _native_cache_config_for_training

    prepared = load_prepared_training_data(
        cache_path=cfg.dataset.cache_path, model_type=cfg.model.type, strategy_type=cfg.strategy.type,
        val_every_n_steps=0, native_cache_config=_native_cache_config_for_training(cfg),
    )
    batch = build_batch_from_records(prepared.train_records)
    indexed = load_indexed_cache_records(cfg.dataset.cache_path)
    torch.testing.assert_close(build_batch_from_records(indexed)["reference_latents"], batch["reference_latents"])
    pipe = _pipeline(published_tp4, "causal_single_chunk", "all_with_experts", swapped=False)
    events.clear()
    _train_one_step(pipe, batch)
    assert not events
    precomputed = tmp_path / "precomputed"
    precomputed.mkdir()
    torch.save(records[2], precomputed / "pair.pt")
    cfg.dataset.path = str(precomputed)
    cfg.dataset.cache_path = str(tmp_path / "copy.pt")
    copied = build_cache_from_config(cfg)["records"][0]
    assert not events
    for name in ("latent", "text_embed", "extra_tensors"):
        torch.testing.assert_close(copied[name], records[2][name])


def test_single_frame_batch_and_invalid_references(published_tp4):
    cfg = _schema_config({"allow_distilled_training": True, "vidu_s3_training_objective": "causal_single_chunk"})
    assert cfg.model.params.vidu_s3_training_objective == "causal_single_chunk"
    pipe = _pipeline(published_tp4, "causal_single_chunk", "all_with_experts", swapped=False)
    batch = {"latents": torch.randn(2, 4, 1, 4, 4), "text_embeds": torch.randn(2, 3, 64),
             "reference_latents": [[], [torch.randn(4, 1, 2, 2)]], "loss_mask": torch.ones(2)}
    _, inputs, pred = _train_one_step(pipe, batch)
    assert "chunk_history" not in inputs.extra_forward_kwargs
    assert pred.shape == batch["latents"].shape
    assert inputs.loss_mask.shape == pred.shape and inputs.loss_mask.eq(1).all()
    for bad in (torch.randn(2, 3, 4, 1, 4, 4), torch.randn(2, 1, 4, 2, 4, 4), [[], [torch.randn(4)]]):
        with pytest.raises(ValueError, match="reference_latents"):
            pipe.forward(inputs.noisy_latents, inputs.timestep, inputs.text_embeds, reference_latents=bad)


def test_single_chunk_block_swap_eviction(published_tp4, monkeypatch):
    from dataclasses import replace

    pipe = _pipeline(published_tp4, "causal_single_chunk", "all_with_experts", swapped=False)
    pipe.set_weight_residency_strategy(strategy="block_swap", blocks_to_swap=2, mode="sync")
    pipe.set_gradient_checkpointing("standard")
    pipe.place_offloaded_modules(device="cpu", strategy="block_swap")
    model = pipe.transformer
    model.config = replace(model.config, sink_frames=1, cache_frames=2)
    batch = _batch(paired=True)
    for key in ("target_latents", "source_latents"):
        batch[key] = torch.randn(1, 4, 6, 4, 4, requires_grad=True)
    for _ in range(6):
        inputs = _prepare_editing(pipe, batch)
    assert inputs.timestep.item() == 0.75
    active = model._forward_chunk_differentiable
    calls = []

    def observe(*args, **kwargs):
        calls.append(kwargs["cache"])
        assert kwargs["frame_index"] == 5 and not kwargs["commit_kv"]
        return active(*args, **kwargs)

    monkeypatch.setattr(model, "_forward_chunk_differentiable", observe)
    pred = pipe.forward(inputs.noisy_latents, inputs.timestep, inputs.text_embeds, **inputs.extra_forward_kwargs)
    pred.square().mean().backward()
    cache, = calls
    assert cache.committed_frame_ids == [0, 4]
    for key in ("target_latents", "source_latents"):
        grad = batch[key].grad
        assert grad.isfinite().all() and grad[:, :, -1].abs().sum() > 0
        assert not grad[:, :, :-1].count_nonzero()
