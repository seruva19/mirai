"""Dump native flow predictions for pre-encoded safetensors samples."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from safetensors.torch import load_file

from mirai.config.loader import load_config
from mirai.core.builtins import register_builtin_components
from mirai.core.lineage import sha256_file
from mirai.core.models.flow import shifted_sigma
from mirai.core.models.providers import adapter_toggle
from mirai.core.persistence.offline_teacher_cache import OfflineTeacherCacheWriter, tensor_sha256
from mirai.core.training.objectives.replay import identity, lineage, prepare, tapped, Replay
from mirai.core.training.objectives.velocity_diff_artifact import (
    VelocityDiffExtension,
    VelocityDiffObjectiveKind,
    VelocityDiffWriter,
)


def add_arguments(parser):
    parser.add_argument("--inputs", help="Directory of single-example safetensors files")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--adapter", help="Native teacher, reference, or source adapter")


def load_pipeline(config, adapter):
    from mirai.core.training.trainer import Trainer
    from mirai.core.training.adapters import load_adapter_payload, normalize_adapter_state

    cfg = copy.deepcopy(config)
    t = cfg.training
    t.objective = "flow_matching"
    t.offline_cache_path = t.offline_lineage_path = t.velocity_diff_manifest = (
        t.velocity_diff_ref_cache_path
    ) = ""
    trainer = Trainer(cfg)
    try:
        if adapter:
            trainer.pipeline.load_adapter_state(
                normalize_adapter_state(load_adapter_payload(adapter))
            )
        trainer.pipeline.eval()
        return trainer
    except Exception:
        trainer.close()
        raise


def read_sample(path, kind, channels):
    row = load_file(str(path))
    z = row["latents"]
    eps = row["eps"]
    t = row["timestep"]
    if (
        z.ndim != 5
        or z.shape[:2] != (1, channels)
        or z.shape != eps.shape
        or z.dtype != eps.dtype
        or not z.is_floating_point()
        or t.shape != (1,)
        or not t.is_floating_point()
        or not 1e-5 <= t.item() <= 1 - 1e-5
        or row["text_embeds"].ndim != 3
        or not row["text_embeds"].is_floating_point()
        or ("text_mask" in row and row["text_mask"].shape != row["text_embeds"].shape[:2])
        or row["text_embeds"].shape[0] != 1
        or any(not torch.isfinite(v).all() for v in row.values())
    ):
        raise ValueError(f"Invalid offline input {path.name}")
    if kind == "dpo_pi_ref" and (
        row["rejected_latents"].shape != z.shape or row["rejected_latents"].dtype != z.dtype
    ):
        raise ValueError("Invalid rejected latents")
    return row


@torch.no_grad()
def dump(args, kind, provider=None):
    register_builtin_components()
    config = load_config(args.config)
    from mirai.core.training.objectives.replay import KINDS
    from mirai.core.training.runtime.contract import validate_training_runtime_config

    validate_training_runtime_config(config)
    if not getattr(args, "from_velocity_diff", "") and KINDS.get(config.training.objective) != kind:
        raise ValueError("Requested cache kind differs from training objective")
    sig, vae = lineage(config, kind)
    if not args.inputs or args.shard_size < 1:
        raise ValueError("Expected --inputs and positive --shard-size")
    files = sorted(Path(args.inputs).glob("*.safetensors"))
    if not files:
        raise ValueError("No safetensors inputs")
    carrier = kind == "velocity_diff"
    if sig.reference_adapter_sig != "base":
        if not args.adapter or sha256_file(Path(args.adapter)) != sig.reference_adapter_sig:
            raise ValueError("Offline adapter digest mismatch")
    elif args.adapter:
        raise ValueError("Unexpected adapter for base reference")
    source = getattr(args, "from_velocity_diff", "")
    if source and (kind != "teacher_velocity" or config.training.objective != "velocity_diff"):
        raise ValueError(
            "Recipient reference requires teacher_velocity with velocity_diff configuration"
        )
    replay = None
    if source:
        cfg = copy.deepcopy(config)
        cfg.training.velocity_diff_ref_mode = "adapter_toggle"
        replay = Replay(cfg, source)
    for path in files:
        row = read_sample(path, kind, vae.latent_channels)
        if replay:
            prepared = replay.reader.load_carrier(replay.index[path.stem, ""])
            from mirai.core.training.objectives.velocity_diff_alignment import align_carrier_latent

            aligned = align_carrier_latent(
                prepared["tensors"]["z_0"],
                src_sig=replay.reader.extension.vae_signature,
                dst_sig=vae,
                channel_dim=1,
            )
            if not torch.equal(aligned, row["latents"]):
                raise ValueError("Reference latent differs from carrier")
            if prepared["timestep"] != row["timestep"].float().item() or not torch.equal(
                prepared["tensors"]["eps"], row["eps"]
            ):
                raise ValueError("Reference input differs from carrier")
    if args.dry_run:
        return 0
    trainer = None if provider else load_pipeline(config, args.adapter)
    try:
        pipe = provider(config, args.adapter) if provider else trainer.pipeline
        device = next(iter(pipe.get_trainable_parameters())).device
        kwargs = dict(lineage=sig, shard_size=args.shard_size, overwrite=args.overwrite)
        if carrier:
            ext = VelocityDiffExtension(
                vae,
                "noise_at_1",
                1,
                sig.flow_shift,
                VelocityDiffObjectiveKind.FLOW_VELOCITY,
                "encoded",
                len(files),
                tuple((p.stem, p.stem) for p in files),
            )
            writer = VelocityDiffWriter(args.output_dir, extension=ext, **kwargs)
        else:
            writer = OfflineTeacherCacheWriter(args.output_dir, **kwargs)

        def predict(x):
            return pipe.forward(
                noisy_latents=x.noisy_latents, timesteps=x.timestep, text_embeds=x.text_embeds
            )

        for path in files:
            row = {k: v.to(device) for k, v in read_sample(path, kind, vae.latent_channels).items()}
            text = {"t5": row["text_embeds"]}
            if "text_mask" in row:
                text["text_mask"] = row["text_mask"]
            t = row["timestep"].float()
            eps = row["eps"]
            for role in ("chosen", "rejected") if kind == "dpo_pi_ref" else ("",):
                z = row["rejected_latents" if role == "rejected" else "latents"]
                source_z = (
                    replay.reader.load_carrier(replay.index[path.stem, ""])["tensors"]["z_0"]
                    if replay
                    else z
                )
                rid = identity(path.stem, role, source_z, text, t.item(), eps)
                if replay and replay.index[path.stem, ""] != rid:
                    raise ValueError("Reference realization differs from carrier")
                x = prepare(pipe, z, text, t, eps)
                if kind == "videorepa":
                    _, features = tapped(pipe, config.training.videorepa_layer_index, predict, x)
                    payload = {"teacher_features": features}
                else:
                    pred = predict(x)
                    if pred.shape != z.shape:
                        raise ValueError("Expected video velocity")
                    if carrier:
                        with adapter_toggle(pipe, config):
                            delta = pred.float() - predict(x).float()
                        writer.add_carrier(
                            realization_id=rid,
                            sample_id=path.stem,
                            prompt_id=path.stem,
                            z_0=z,
                            eps=eps,
                            t_raw=t.item(),
                            sigma_used=shifted_sigma([t.item()], sig.flow_shift)[0],
                            dv_source=delta,
                        )
                        continue
                    if role:
                        target = pipe.compute_target(noise=eps, clean_latents=z, timesteps=t)
                        payload = {
                            "ref_mse": (pred.float() - target.float()).square().flatten(1).mean(1)
                        }
                        if role == "chosen":
                            payload["rejected_latents"] = row["rejected_latents"]
                    else:
                        payload = {"teacher_v": pred}
                writer.add_record(
                    realization_id=rid,
                    sample_id=path.stem,
                    pair_role=role,
                    timestep=t.item(),
                    eps_sha256=tensor_sha256(eps),
                    tensors={"eps": eps.clone(), **payload},
                    metadata={"latent_sha256": tensor_sha256(z)},
                )
        print(writer.finalize())
    finally:
        if trainer is not None:
            trainer.close()
    return 0
