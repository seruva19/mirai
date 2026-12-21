"""CLI dumper for unified sharded offline caches (dpo_pi_ref, teacher_velocity, videorepa).

Currently supports synthetic fixture generation and ``--from-velocity-diff`` conversion.
Real-model provider-backed inference dumping is not yet wired and fails closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from mirai.core.persistence.offline_teacher_cache import (
    CacheConsumerKind,
    CacheLineageSpec,
    OfflineTeacherCacheWriter,
    compute_realization_id,
    tensor_sha256,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dump a sharded offline teacher/reference cache."
    )
    parser.add_argument("--config", type=str, default="", help="Path to training TOML config.")
    parser.add_argument(
        "--consumer-kind",
        type=str,
        required=True,
        choices=[
            CacheConsumerKind.DPO_PI_REF.value,
            CacheConsumerKind.TEACHER_VELOCITY.value,
            CacheConsumerKind.VIDEOREPA.value,
        ],
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--num-samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--from-velocity-diff",
        type=str,
        default="",
        help="Optional Velocity-Diff artifact dir to precompute recipient v_ref carriers.",
    )
    return parser


def _dump_synthetic(args: argparse.Namespace) -> Path:
    gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
    kind = CacheConsumerKind(args.consumer_kind)
    source_rids: list[str] = []
    source_records: list[dict[str, Any]] = []
    vd_manifest_sha = ""
    if args.from_velocity_diff:
        from mirai.core.training.objectives.velocity_diff_artifact import (
            VAESignature,
            VelocityDiffReader,
        )

        vd_dir = Path(args.from_velocity_diff)
        vd_manifest = vd_dir / "manifest.json"
        if not vd_manifest.is_file():
            raise ValueError(f"Velocity-Diff manifest not found: {vd_manifest}")
        payload = json.loads(vd_manifest.read_text(encoding="utf-8"))
        vd_lineage = CacheLineageSpec.from_dict(payload["lineage"])
        vd_vae_sig = VAESignature.from_dict(payload["extension"]["vae_signature"])
        vd_reader = VelocityDiffReader(
            vd_dir,
            expected_lineage=vd_lineage,
            recipient_vae_signature=vd_vae_sig,
        )
        vd_manifest_sha = str(payload.get("manifest_sha256", ""))
        source_rids = sorted(vd_reader.realization_ids)
        source_records = [vd_reader.load_carrier(rid) for rid in source_rids]
    num_samples = len(source_rids) if source_rids else max(1, int(args.num_samples))
    lineage = CacheLineageSpec(
        consumer_kind=kind,
        model_snapshot_id="synthetic_model",
        reference_adapter_sig="base",
        dataset_snapshot_id="synthetic_dataset",
        vae_weights_sha256="0" * 64,
        conditioning_hash=hashlib.sha256(b"synthetic").hexdigest(),
        preprocessing_sig="synthetic",
        t_convention="noise_at_1",
        flow_shift=1.0,
        timestep_schedule_sig="uniform",
        scheduler_sig="flow_match",
        prediction_target_sig="v_mse_mean",
        guidance_sig="cfg=1.0",
        quantization_sig="none",
        compute_dtype_sig="float32",
        feature_layer_sig="layer=0,grid=4x4" if kind == CacheConsumerKind.VIDEOREPA else "",
    )
    writer = OfflineTeacherCacheWriter(
        args.output_dir,
        lineage=lineage,
        shard_size=int(args.shard_size),
        overwrite=bool(args.overwrite),
    )
    with torch.no_grad():
        for idx in range(num_samples):
            if source_records:
                src = source_records[idx]
                z0 = src["tensors"]["z_0"].clone()
                eps = src["tensors"]["eps"].clone()
                eps_sha = str(src["eps_sha256"])
                lat_sha = tensor_sha256(z0)
                t = float(src["timestep"])
                meta: dict[str, Any] = {
                    "source_realization_id": src["realization_id"],
                    "velocity_diff_manifest_sha256": vd_manifest_sha,
                }
            else:
                eps = torch.randn(1, 4, 2, 2, generator=gen, dtype=torch.float32)
                z0 = torch.randn(1, 4, 2, 2, generator=gen, dtype=torch.float32)
                eps_sha = tensor_sha256(eps)
                lat_sha = tensor_sha256(z0)
                t = 0.5
                meta = {}
            if kind == CacheConsumerKind.DPO_PI_REF:
                for role in ("chosen", "rejected"):
                    rid = compute_realization_id(
                        sample_id=f"s{idx:04d}",
                        pair_role=role,
                        timestep=t,
                        eps_sha256=eps_sha,
                        latent_sha256=lat_sha,
                        conditioning_sha256=lineage.conditioning_hash,
                        crop_bucket_sig="synthetic",
                    )
                    ref_mse = torch.tensor([0.5], dtype=torch.float32)
                    writer.add_record(
                        realization_id=rid,
                        sample_id=f"s{idx:04d}",
                        pair_role=role,
                        timestep=t,
                        eps_sha256=eps_sha,
                        tensors={"eps": eps.clone(), "ref_mse": ref_mse},
                        metadata=meta,
                    )
            elif kind == CacheConsumerKind.TEACHER_VELOCITY:
                rid = compute_realization_id(
                    sample_id=f"s{idx:04d}",
                    pair_role="",
                    timestep=t,
                    eps_sha256=eps_sha,
                    latent_sha256=lat_sha,
                    conditioning_sha256=lineage.conditioning_hash,
                    crop_bucket_sig="synthetic",
                )
                teacher_v = eps - z0
                writer.add_record(
                    realization_id=rid,
                    sample_id=f"s{idx:04d}",
                    pair_role="",
                    timestep=t,
                    eps_sha256=eps_sha,
                    tensors={"eps": eps, "teacher_v": teacher_v},
                    metadata=meta,
                )
            else:
                rid = compute_realization_id(
                    sample_id=f"s{idx:04d}",
                    pair_role="",
                    timestep=t,
                    eps_sha256=eps_sha,
                    latent_sha256=lat_sha,
                    conditioning_sha256=lineage.conditioning_hash,
                    crop_bucket_sig="synthetic",
                )
                feats = torch.randn(1, 16, 8, generator=gen, dtype=torch.float32)
                writer.add_record(
                    realization_id=rid,
                    sample_id=f"s{idx:04d}",
                    pair_role="",
                    timestep=t,
                    eps_sha256=eps_sha,
                    tensors={"eps": eps, "teacher_features": feats},
                    metadata=meta,
                )
    return writer.finalize()


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.synthetic:
        manifest_path = _dump_synthetic(args)
        print(f"Wrote synthetic offline cache manifest: {manifest_path}")
        return 0
    if not args.config:
        raise SystemExit("--config is required when --synthetic is not set.")
    raise NotImplementedError(
        "Real-model offline cache dumping requires a loaded ModelFamilyProvider config; "
        "use --synthetic for CPU/fixture validation."
    )


if __name__ == "__main__":
    raise SystemExit(main())
