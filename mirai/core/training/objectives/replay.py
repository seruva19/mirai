"""Deterministic replay of pre-encoded video flow examples."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

KINDS = {
    "dpo_offline": "dpo_pi_ref",
    "videorepa": "videorepa",
    "offline_teacher_distill": "teacher_velocity",
    "velocity_diff": "velocity_diff",
}


def open_replay(config):
    name = getattr(getattr(config, "training", None), "objective", None)
    if name not in KINDS:
        return None
    t = config.training
    path = getattr(
        t, "velocity_diff_manifest" if name == "velocity_diff" else "offline_cache_path", ""
    )
    if not path or not (Path(path) / "manifest.json").is_file():
        raise ValueError(f"{name} fail-closed: missing offline cache manifest")
    from mirai.core.training.runtime.contract import validate_training_runtime_config

    validate_training_runtime_config(config)
    return Replay(config, path)


def lineage(config, kind):
    from mirai.core.lineage import snapshot_id_for_path
    from mirai.core.persistence.offline_teacher_cache import CacheConsumerKind, CacheLineageSpec
    from .velocity_diff_artifact import VAESignature

    path = Path(config.training.offline_lineage_path)
    if not path.is_file():
        raise ValueError("Missing offline_lineage_path")
    data = json.loads(path.read_text(encoding="utf8"))
    from mirai.core.models.providers import get_model_family_provider

    provider = get_model_family_provider(config.model.type)
    if provider is None:
        raise ValueError("Offline replay requires a registered model provider")
    if kind == "videorepa" and not provider.supports_feature_tap(config):
        raise ValueError("VideoREPA requires a provider with feature taps")
    vae = VAESignature.from_dict(data["vae_signature"])
    hashes = [vae.vae_weights_sha256, data["conditioning_hash"]]
    reference = "base"
    if config.training.objective != "velocity_diff" and "reference_adapter_sha256" in data:
        reference = data["reference_adapter_sha256"]
        hashes.append(reference)
    if kind == "velocity_diff":
        reference = data["edit_sha256"]
        hashes.append(reference)
    if any(
        not isinstance(h, str) or len(h) != 64 or set(h) - set("0123456789abcdef") for h in hashes
    ):
        raise ValueError("Invalid offline lineage digest")
    for key in ("dataset_snapshot_id", "preprocessing_sig"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"Missing offline lineage {key}")
    snapshot = snapshot_id_for_path(config.model.path)
    if snapshot.startswith("missing:"):
        raise ValueError("Missing offline model snapshot")
    signature = CacheLineageSpec(
        consumer_kind=CacheConsumerKind(kind),
        model_snapshot_id=config.model.type + ":" + snapshot,
        reference_adapter_sig=reference,
        dataset_snapshot_id=data["dataset_snapshot_id"],
        vae_weights_sha256=vae.vae_weights_sha256,
        conditioning_hash=data["conditioning_hash"],
        preprocessing_sig=data["preprocessing_sig"],
        extra_metadata=(("vae_signature", json.dumps(data["vae_signature"], sort_keys=True)),)
        if kind != "velocity_diff"
        else (),
        t_convention="noise_at_1",
        flow_shift=provider.offline_flow_shift(config),
        timestep_schedule_sig="explicit",
        scheduler_sig="flow",
        prediction_target_sig="eps-z0",
        guidance_sig="cfg=1",
        quantization_sig=config.memory.frozen_weight_quantization,
        compute_dtype_sig=config.model.dtype,
        feature_layer_sig=str(config.training.videorepa_layer_index) if kind == "videorepa" else "",
    )
    return signature, vae


def identity(sample, role, z, text, t, eps):
    from mirai.core.persistence.offline_teacher_cache import compute_realization_id, tensor_sha256

    if "text_mask" in text:
        mask = text["text_mask"].bool()
        valid = mask.nonzero()
        if not valid.numel():
            raise ValueError("Empty offline text mask")
        end = int(valid[-1, 1]) + 1
        text = {"t5": text["t5"][:, :end]}
        if not mask[:, :end].all():
            text["text_mask"] = mask[:, :end]
    cond = hashlib.sha256(
        json.dumps({k: tensor_sha256(v) for k, v in text.items()}, sort_keys=True).encode()
    ).hexdigest()
    return compute_realization_id(
        sample_id=sample,
        pair_role=role,
        timestep=t,
        eps_sha256=tensor_sha256(eps),
        latent_sha256=tensor_sha256(z),
        conditioning_sha256=cond,
        crop_bucket_sig=str(tuple(z.shape)),
    )


def prepare(pipeline, z, text, t, eps):
    from mirai.core.training.strategies.base import TrainingInputs

    noisy = pipeline.apply_noise(z, eps, t)
    model_t = pipeline.prepare_model_timesteps(t, latents=z)
    return TrainingInputs(noisy, model_t, eps, z, text, objective_timestep=t)


def tapped(pipeline, index, predict, inputs):
    features = []
    layer = pipeline.get_block_swap_units()[index][1]

    def capture(module, args, out):
        x = out[0] if isinstance(out, tuple) else out
        if x.ndim == 2 and inputs.clean_latents.shape[0] == 1:
            x = x.unsqueeze(0)
        if x.ndim != 3 or x.shape[0] != inputs.clean_latents.shape[0]:
            raise ValueError("VideoREPA requires a BND block output")
        features.append(x)

    handle = layer.register_forward_hook(capture)
    try:
        prediction = predict(inputs)
    finally:
        handle.remove()
    if len(features) != 1:
        raise ValueError("VideoREPA requires exactly one block execution")
    return prediction, features[0]


class Replay:
    def __init__(self, config, path):
        from mirai.core.persistence.offline_teacher_cache import OfflineTeacherCacheReader
        from .velocity_diff_artifact import VelocityDiffReader

        self.config = config
        t = config.training
        self.kind = KINDS[t.objective]
        sig, self.vae = lineage(config, self.kind)
        self.ref = None
        if self.kind == "velocity_diff":
            self.reader = VelocityDiffReader(
                path, expected_lineage=sig, recipient_vae_signature=self.vae
            )
            if self.reader.extension.carrier_count != len(self.reader.realization_ids):
                raise ValueError("Invalid carrier count")
            if t.velocity_diff_ref_mode == "precompute":
                self.ref = OfflineTeacherCacheReader(
                    t.velocity_diff_ref_cache_path,
                    expected_lineage=lineage(config, "teacher_velocity")[0],
                )
            elif t.velocity_diff_ref_mode != "adapter_toggle":
                raise ValueError("Invalid velocity reference mode")
        else:
            self.reader = OfflineTeacherCacheReader(path, expected_lineage=sig)
        from mirai.core.persistence.offline_teacher_cache import tensor_sha256
        from mirai.core.models.flow import shifted_sigma

        from .velocity_diff_alignment import align_carrier_latent

        if self.ref is not None and set(self.ref.realization_ids) != set(
            self.reader.realization_ids
        ):
            raise ValueError("Mismatched recipient realization IDs")
        self.index = {}
        self.samples = {}
        for rid in self.reader.realization_ids:
            rec = (
                self.reader.load_carrier(rid)
                if self.kind == "velocity_diff"
                else self.reader.load_record(rid)
            )
            key = rec["sample_id"], rec["pair_role"]
            if not key[0] or key in self.index or not 1e-5 <= rec["timestep"] <= 1 - 1e-5:
                raise ValueError("Duplicate or invalid offline sample")
            self.index[key] = rid
            tensors = rec["tensors"]
            if key[1] != "rejected":
                digest = (
                    tensor_sha256(
                        align_carrier_latent(
                            tensors["z_0"],
                            src_sig=self.reader.extension.vae_signature,
                            dst_sig=self.vae,
                            channel_dim=1,
                        )
                    )
                    if self.kind == "velocity_diff"
                    else rec["metadata"].get("latent_sha256")
                )
                if digest:
                    self.samples[digest] = key[0] if digest not in self.samples else None
            if self.kind != "dpo_pi_ref" and key[1] != "":
                raise ValueError("Unexpected offline pair role")
            field = {
                "teacher_velocity": "teacher_v",
                "dpo_pi_ref": "ref_mse",
                "videorepa": "teacher_features",
                "velocity_diff": "dv_source",
            }[self.kind]
            if not {"eps", field} <= tensors.keys():
                raise ValueError("Missing offline tensors")
            eps = tensors["eps"]
            value = tensors[field]
            if (
                eps.ndim != 5
                or eps.shape[:2] != (1, self.vae.latent_channels)
                or not eps.is_floating_point()
            ):
                raise ValueError("Invalid cached video noise")
            if not value.is_floating_point():
                raise ValueError("Invalid offline target dtype")
            if self.kind == "videorepa":
                if (
                    value.ndim != 3
                    or value.shape[0] != 1
                    or min(value.shape) < 1
                    or value.shape[-1] != getattr(self, "width", value.shape[-1])
                ):
                    raise ValueError("Invalid teacher feature shape")
                self.width = value.shape[-1]
            elif self.kind == "dpo_pi_ref":
                if value.shape != (1,) or value.item() < 0 or key[1] not in ("chosen", "rejected"):
                    raise ValueError("Invalid DPO reference")
                if key[1] == "chosen" and (
                    "rejected_latents" not in tensors
                    or tensors["rejected_latents"].shape != eps.shape
                    or tensors["rejected_latents"].dtype != eps.dtype
                ):
                    raise ValueError("Missing or incompatible rejected latents")
            elif value.shape != eps.shape:
                raise ValueError("Invalid cached velocity shape")
            if self.kind == "velocity_diff":
                if (
                    tensors["z_0"].shape != eps.shape
                    or rec["metadata"]["sigma_used"]
                    != shifted_sigma([rec["timestep"]], sig.flow_shift)[0]
                ):
                    raise ValueError("Invalid carrier geometry or sigma")
                if self.ref is not None:
                    ref = self.ref.load_record(rid)
                    if (
                        ref["eps_sha256"] != rec["eps_sha256"]
                        or ref["timestep"] != rec["timestep"]
                        or ref["sample_id"] != key[0]
                        or ref["pair_role"] != ""
                        or ref["tensors"]["teacher_v"].shape != eps.shape
                        or not ref["tensors"]["teacher_v"].is_floating_point()
                        or ref["tensors"]["eps"].shape != eps.shape
                    ):
                        raise ValueError("Mismatched recipient reference")
        if not self.index or any(
            (s, r) not in self.index
            for s, _ in self.index
            for r in (("chosen", "rejected") if self.kind == "dpo_pi_ref" else ("",))
        ):
            raise ValueError("Incomplete offline cache")

    def configure(self, objective, pipeline):
        t = self.config.training
        if self.kind == "videorepa":
            pipeline.get_block_swap_units()[t.videorepa_layer_index]
            objective.configure_projector(
                student_dim=pipeline.feature_tap_width(),
                teacher_dim=self.width,
                hidden_dim=t.videorepa_projector_dim,
            )
        if self.kind == "velocity_diff" and self.ref is None:
            from mirai.core.models.providers import adapter_toggle

            with adapter_toggle(pipeline, self.config):
                pass

    def prepare(self, batch, pipeline):
        import torch
        from mirai.core.persistence.offline_teacher_cache import tensor_sha256
        from .velocity_diff_alignment import align_carrier_latent

        z = batch["latents"]
        text = {"t5": batch["text_embeds"]}
        if "text_mask" in batch:
            text["text_mask"] = batch["text_mask"]
        ids = batch.get("sample_ids", batch.get("sample_id"))
        if isinstance(ids, str):
            ids = [ids]
        if ids is None:
            ids = [self.samples.get(tensor_sha256(x.unsqueeze(0))) for x in z]
            if None in ids:
                raise ValueError("Missing or ambiguous offline latent, supply sample_ids")
        if len(ids) != len(z) or batch.get("loss_mask") is not None:
            raise ValueError("Offline replay requires one ID per unmasked sample")

        def load(role, latents):
            rows = []
            for i, sample in enumerate(ids):
                rid = self.index.get((sample, role))
                if rid is None:
                    raise ValueError(f"Missing offline sample {sample!r}")
                rec = (
                    self.reader.load_carrier(rid)
                    if self.kind == "velocity_diff"
                    else self.reader.load_record(rid)
                )
                row = rec["tensors"]
                clean = latents[i : i + 1]
                if self.kind == "velocity_diff":
                    aligned = align_carrier_latent(
                        row["z_0"],
                        src_sig=self.reader.extension.vae_signature,
                        dst_sig=self.vae,
                        channel_dim=1,
                    )
                    if not torch.equal(aligned, clean.cpu()):
                        raise ValueError("Carrier latent mismatch")
                    clean = row["z_0"]
                if self.ref is not None:
                    row["v_ref"] = self.ref.load_record(rid)["tensors"]["teacher_v"]
                if (
                    clean.shape != row["eps"].shape
                    or identity(
                        sample,
                        role,
                        clean,
                        {k: v[i : i + 1] for k, v in text.items()},
                        rec["timestep"],
                        row["eps"],
                    )
                    != rid
                ):
                    raise ValueError("Offline realization lineage mismatch")
                rows.append((rec["timestep"], row))
            times = torch.tensor([r[0] for r in rows], device=z.device, dtype=torch.float32)
            values = {k: torch.cat([r[1][k] for r in rows]).to(z.device) for k in rows[0][1]}
            inputs = prepare(pipeline, latents, text, times, values["eps"].to(z))
            inputs.cached = values
            return inputs

        if self.kind != "dpo_pi_ref":
            return load("", z)
        inputs = load("chosen", z)
        rejected = batch.get("rejected_latents", inputs.cached.get("rejected_latents"))
        if rejected is None:
            raise ValueError("Missing rejected latents")
        inputs.rejected = load("rejected", rejected)
        if not torch.equal(inputs.noise, inputs.rejected.noise) or not torch.equal(
            inputs.objective_timestep, inputs.rejected.objective_timestep
        ):
            raise ValueError("DPO pair must share noise and time")
        inputs.ref_chosen_mse = inputs.cached["ref_mse"]
        inputs.ref_rejected_mse = inputs.rejected.cached["ref_mse"]
        return inputs

    def evaluate(self, inputs, pipeline, predict, objective):
        import torch
        from mirai.core.models.providers import adapter_toggle
        from .velocity_diff_alignment import align_velocity_delta

        def target(x):
            return pipeline.compute_target(
                noise=x.noise, clean_latents=x.clean_latents, timesteps=x.objective_timestep
            )

        data = inputs.cached
        if self.kind == "dpo_pi_ref":
            return (predict(inputs), predict(inputs.rejected)), (
                target(inputs),
                target(inputs.rejected),
            )
        if self.kind == "videorepa":
            pred, inputs.student_features = tapped(
                pipeline, self.config.training.videorepa_layer_index, predict, inputs
            )
            inputs.teacher_features = data["teacher_features"]
            return pred, target(inputs)
        if self.kind == "velocity_diff":
            ext = self.reader.extension
            if self.ref is None:
                with torch.no_grad(), adapter_toggle(pipeline, self.config):
                    data["v_ref"] = predict(inputs).detach()
            data["dv_aligned"] = align_velocity_delta(
                data["dv_source"],
                src_sig=ext.vae_signature,
                dst_sig=self.vae,
                src_t_conv=ext.t_convention,
                dst_t_conv="noise_at_1",
                src_v_sign=ext.v_sign,
                dst_v_sign=1,
                channel_dim=1,
            )
            data["video_slice"] = slice(None)
        expected = objective.compute_target(
            pipeline=pipeline,
            prediction=data,
            clean_latents=inputs.clean_latents,
            noise=inputs.noise,
            timesteps=inputs.timestep
            if self.kind == "velocity_diff"
            else inputs.objective_timestep,
        )
        pred = predict(inputs)
        if pred.shape != expected.shape:
            raise ValueError("Offline prediction shape mismatch")
        return pred, expected
