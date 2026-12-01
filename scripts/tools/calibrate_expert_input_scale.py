"""Fit routing-consistent expert input scales for a tensor precision plan."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mirai.core.builtins import register_builtin_components
from mirai.core.dataset.registration import enforce_dataset_compliance
from mirai.core.training.calibration.expert_input_scale import fit_expert_input_scale_session
from mirai.core.training.lifecycle.training_session import create_training_session
from mirai.core.training.runtime.cli import load_runtime_config
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-examples", type=int, required=True)
    parser.add_argument("--holdout-examples", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--max-evaluations", type=int, required=True)
    parser.add_argument("--step-size", type=float, default=0.05)
    parser.add_argument("--max-workspace-gib", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise ValueError(f"Expert input scale output already exists: {output}.")
    register_builtin_components()
    config, _ = load_runtime_config(args.config, entrypoint="expert-input-scale-calibration")
    validate_training_runtime_config(config)
    enforce_dataset_compliance(
        dataset_path=config.dataset.path, compliance_enabled=config.compliance.enabled,
        usage_mode=config.dataset.usage_mode, require_provenance=config.compliance.require_provenance,
        require_rights_attestation=config.compliance.require_rights_attestation,
    )
    original_output_dir = str(config.logging.output_dir)
    session = None
    with tempfile.TemporaryDirectory(prefix="mirai-expert-input-scale-") as temporary:
        config.logging.output_dir = str(Path(temporary) / "session")
        try:
            with acquire_gpu_lease(
                lock_path=str(resolve_lease_lock_path(ROOT)),
                timeout_seconds=float(os.environ.get("MIRAI_GPU_LEASE_TIMEOUT", "0")),
            ):
                session = create_training_session(
                    config=config, config_path=args.config, runtime_policy_notes=[],
                    output_dir=config.logging.output_dir,
                    preserve_native_parameter_dtypes=True,
                )
                report = fit_expert_input_scale_session(
                    session, plan_path=args.plan, train_examples=args.train_examples,
                    holdout_examples=args.holdout_examples, iterations=args.iterations,
                    max_evaluations=args.max_evaluations, step_size=args.step_size,
                    max_workspace_bytes=int(args.max_workspace_gib * (1024**3)), seed=args.seed,
                )
                report.artifact.save(output, overwrite=args.overwrite)
        finally:
            config.logging.output_dir = original_output_dir
            if session is not None:
                try:
                    session.close_callbacks()
                finally:
                    session.trainer.pipeline.flush_runtime_offloads()
    print(json.dumps({"status": "ok", "output": str(output), **report.to_dict()}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
