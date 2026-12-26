import json
import pytest
import torch
from safetensors.torch import save_file
from mirai.config.loader import load_config
from mirai.core.builtins import register_builtin_components
from mirai.core.lineage import sha256_file
from mirai.core.training.trainer import Trainer
from mirai.core.training.objectives.replay import KINDS
from mirai.core.training.runtime.contract import validate_training_runtime_config
from scripts import dump_velocity_diff, dump_offline_cache


@pytest.mark.parametrize(
    "name,mode", [(n, "precompute") for n in KINDS] + [("velocity_diff", "adapter_toggle")]
)
def test_native_replay(tmp_path, name, mode):
    register_builtin_components()
    model = tmp_path / "model"
    model.mkdir()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    row = dict(
        latents=torch.randn(1, 4, 2, 4, 4),
        text_embeds=torch.randn(1, 3, 32),
        eps=torch.randn(1, 4, 2, 4, 4),
        timestep=torch.tensor([0.5]),
        rejected_latents=torch.randn(1, 4, 2, 4, 4),
    )
    save_file(row, str(inputs / "clip.safetensors"))
    root = tmp_path.as_posix()
    config = tmp_path / "train.toml"
    base = f"""[model]
type="lingbot-video"
path="{root}/model"
dtype="fp32"
[model.params]
variant="tiny-video"
strict_native_assets=false
latent_channels=4
hidden_size=32
num_layers=1
attention_heads=2
patch_size=2
num_experts=2
experts_per_token=1
shared_experts=0
flow_shift=3.0
[adapter]
type="lora"
target_preset="attn_only"
train_router=false
rank=2
alpha=2.0
[training]
seed=1
gradient_checkpointing="off"
"""
    config.write_text(base)
    adapter = tmp_path / "edit.pt"
    spec = dict(
        dataset_snapshot_id="demo",
        conditioning_hash="b" * 64,
        preprocessing_sig="video",
        vae_signature=dict(
            vae_weights_sha256="a" * 64,
            latent_channels=4,
            spatial_stride=8,
            temporal_stride=4,
            channel_mean=[0] * 4,
            channel_std=[1] * 4,
        ),
    )
    opts = f'offline_cache_path="{root}/cache"\n'
    if name == "videorepa":
        opts += "videorepa_weight=0.5\n"
    if name in ("velocity_diff", "offline_teacher_distill"):
        teacher = Trainer(load_config(config))
        with torch.no_grad():
            for param in teacher.get_trainable_parameters():
                param.add_(0.05)
        torch.save({"adapter_state": teacher.pipeline.state_dict()}, adapter)
        teacher.close()
        key = "edit_sha256" if name == "velocity_diff" else "reference_adapter_sha256"
        spec[key] = sha256_file(adapter)
    if name == "velocity_diff":
        opts = f'velocity_diff_manifest="{root}/cache"\nvelocity_diff_ref_mode="{mode}"\n'
        if mode == "precompute":
            opts += f'velocity_diff_ref_cache_path="{root}/ref"\n'
    lineage = tmp_path / "lineage.json"
    lineage.write_text(json.dumps(spec))
    config.write_text(
        base + f'objective="{name}"\noffline_lineage_path="{root}/lineage.json"\n' + opts
    )
    cfg = load_config(config)
    validate_training_runtime_config(cfg)
    with pytest.raises(ValueError, match="manifest"):
        Trainer(cfg)
    cache = tmp_path / "cache"
    args = ["--config", str(config), "--inputs", str(inputs), "--output-dir"]
    if name == "velocity_diff":
        main = dump_velocity_diff.main
        extra = ["--adapter", str(adapter)]
    else:
        main = dump_offline_cache.main
        extra = ["--consumer-kind", KINDS[name]]
        if name == "offline_teacher_distill":
            extra.extend(["--adapter", str(adapter)])
    assert main(args + [str(cache), *extra, "--dry-run"]) == 0
    assert not cache.exists()
    save_file({**row, "eps": torch.zeros(1)}, str(inputs / "bad.safetensors"))
    with pytest.raises(ValueError, match="Invalid offline input"):
        main(args + [str(cache), *extra, "--dry-run"])
    # Replace the invalid input with a separate, valid realization.
    save_file({**row, "latents": row["latents"] + 2}, str(inputs / "bad.safetensors"))
    assert main(args + [str(cache), *extra]) == 0
    if name == "velocity_diff" and mode == "precompute":
        assert (
            dump_offline_cache.main(
                args
                + [
                    str(tmp_path / "ref"),
                    "--consumer-kind",
                    "teacher_velocity",
                    "--from-velocity-diff",
                    str(cache),
                ]
            )
            == 0
        )
    trainer = Trainer(cfg)
    if name == "dpo_offline":
        injected = tmp_path / "injected"
        assert main(args + [str(injected), *extra], provider=lambda *_: trainer.pipeline) == 0
        assert (injected / "manifest.json").is_file()
    params = trainer.get_trainable_parameters()
    opt = torch.optim.SGD(params, lr=0.1)
    before = [p.clone() for p in params]
    batch = dict(latents=row["latents"], text_embeds=row["text_embeds"], sample_id=["clip"])
    with pytest.raises(ValueError, match="lineage|latent"):
        trainer.compute_loss({**batch, "latents": batch["latents"] + 1})
    batch.pop("sample_id")
    batch["text_mask"] = torch.ones(1, 3, dtype=torch.bool)
    loss, _ = trainer.compute_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
    if name == "videorepa":
        assert any(
            n.startswith("objective.") and p.grad.abs().sum() > 0
            for n, p in trainer.get_named_trainable_parameters()
        )
    opt.step()
    assert any(not torch.equal(p, x) for p, x in zip(params, before))
    trainer.close()
    lineage.write_text(json.dumps({**spec, "dataset_snapshot_id": "other"}))
    with pytest.raises(ValueError, match="lineage"):
        Trainer(cfg)
    lineage.write_text(json.dumps(spec))
    shard = next(cache.glob("*.safetensors"))
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Corrupt shard"):
        Trainer(cfg)
