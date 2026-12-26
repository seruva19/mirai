"""CLI dumper for Velocity-Diff Transfer carrier artifacts.

Requires ``provider.adapter_disable_is_exact(cfg) == True`` when running on a
real pipeline so ``v_edit`` and ``v_base`` are computed sequentially on the
exact same ``x_t`` via ``adapter_toggle``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from mirai.core.persistence.offline_teacher_cache import (
    CacheConsumerKind,
    CacheLineageSpec,
    compute_realization_id,
    tensor_sha256,
)
from mirai.core.training.objectives.velocity_diff_artifact import (
    VAESignature,
    VelocityDiffExtension,
    VelocityDiffObjectiveKind,
    VelocityDiffWriter,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dump a sharded Velocity-Diff carrier artifact."
    )
    parser.add_argument("--config", type=str, default="", help="Path to source model TOML config.")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--num-carriers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    from mirai.core.training.offline_dump import add_arguments
    add_arguments(parser)
    return parser


def _dump_synthetic(args: argparse.Namespace) -> Path:
    gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
    count = max(1, int(args.num_carriers))
    vae_sha = "0" * 64
    vae_sig = VAESignature(
        vae_weights_sha256=vae_sha,
        latent_channels=4,
        spatial_stride=8,
        temporal_stride=4,
        channel_mean=(0.0,) * 4,
        channel_std=(1.0,) * 4,
        vae_name="synthetic_vae",
    )
    lineage = CacheLineageSpec(
        consumer_kind=CacheConsumerKind.VELOCITY_DIFF,
        model_snapshot_id="synthetic_src",
        reference_adapter_sig="base",
        dataset_snapshot_id="synthetic_carriers",
        vae_weights_sha256=vae_sha,
        conditioning_hash=hashlib.sha256(b"synthetic").hexdigest(),
        preprocessing_sig="synthetic",
        t_convention="noise_at_1",
        flow_shift=1.0,
        timestep_schedule_sig="uniform",
        scheduler_sig="flow_match",
        prediction_target_sig="v_raw",
        guidance_sig="cfg=1.0",
        quantization_sig="none",
        compute_dtype_sig="float32",
    )
    ext = VelocityDiffExtension(
        vae_signature=vae_sig,
        t_convention="noise_at_1",
        v_sign=1,
        flow_shift=1.0,
        objective_kind=VelocityDiffObjectiveKind.FLOW_VELOCITY,
        carrier_source="synthetic",
        carrier_count=count,
        prompts=(("p0", "synthetic velocity diff prompt"),),
    )
    writer = VelocityDiffWriter(
        args.output_dir,
        lineage=lineage,
        extension=ext,
        shard_size=int(args.shard_size),
        overwrite=bool(args.overwrite),
    )
    with torch.no_grad():
        for idx in range(count):
            z0 = torch.randn(1, 4, 2, 2, generator=gen, dtype=torch.float32)
            eps = torch.randn(1, 4, 2, 2, generator=gen, dtype=torch.float32)
            dv = torch.randn(1, 4, 2, 2, generator=gen, dtype=torch.float32) * 0.1
            rid = compute_realization_id(
                sample_id=f"c{idx:04d}",
                pair_role="",
                timestep=0.5,
                eps_sha256=tensor_sha256(eps),
                latent_sha256=tensor_sha256(z0),
                conditioning_sha256=lineage.conditioning_hash,
                crop_bucket_sig="synthetic",
            )
            writer.add_carrier(
                realization_id=rid,
                sample_id=f"c{idx:04d}",
                prompt_id="p0",
                z_0=z0,
                eps=eps,
                t_raw=0.5,
                sigma_used=0.5,
                dv_source=dv,
            )
    return writer.finalize()


def main(argv: list[str] | None = None, *, provider=None) -> int:
    args = _build_parser().parse_args(argv)
    if args.synthetic and args.dry_run:
        return 0
    if args.synthetic:
        manifest_path = _dump_synthetic(args)
        print(f"Wrote synthetic Velocity-Diff manifest: {manifest_path}")
        return 0
    if not args.config:
        raise SystemExit("--config is required when --synthetic is not set.")
    from mirai.core.training.offline_dump import dump
    return dump(args, "velocity_diff", provider)


if __name__ == "__main__":
    raise SystemExit(main())
