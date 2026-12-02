"""Build a per-tensor expert precision plan from routed imatrix evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mirai.config.schema import TrainingConfig
from mirai.core.builtins import register_builtin_components
from mirai.core.dataset.registration import enforce_dataset_compliance
from mirai.core.models.providers import get_model_family_provider
from mirai.core.training.calibration.expert_precision import (
    run_expert_precision_calibration_session,
)
from mirai.core.training.lifecycle.training_session import create_training_session
from mirai.core.training.runtime.cli import load_runtime_config
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease
from mirai.core.training.runtime.gpu_lease import resolve_lease_lock_path


def calibrate_expert_precision(
    config: TrainingConfig,
    *,
    config_path: str | Path,
    output: str | Path,
    calibration_steps: int,
    max_accumulator_gib: float,
    budget_gib: float,
    allowed_formats: tuple[str, ...] | None,
    spectral_gamma: float | None = None,
    contrast_rows_per_expert: int = 32,
    contrast_max_frontier_states: int = 4096,
    contrast_beam_width: int = 16,
    contrast_max_model_evaluations: int = 512,
    contrast_sensitivity: str = "reconstruction",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run an isolated leased calibration session and write a schema-v2 plan."""

    validate_training_runtime_config(config)
    provider = get_model_family_provider(str(config.model.type))
    candidates = provider.expert_precision_candidate_formats() if provider is not None else None
    if allowed_formats is None:
        defaults = ("gguf_iq2", "gguf_iq3", "gguf_iq4", "int8", "bf16")
        allowed_formats = (
            tuple(value for value in defaults if value in candidates) or candidates
            if candidates else defaults
        )
    if candidates is not None:
        unsupported = {str(value).strip().lower() for value in allowed_formats} - set(candidates)
        if unsupported:
            raise ValueError(f"Unsupported expert precision candidate formats: {sorted(unsupported)}.")
    output_path = Path(output)
    if output_path.exists() and not bool(overwrite):
        raise ValueError(
            f"Expert precision output already exists: {output_path}. "
            "Pass --overwrite to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = str(config.model.params.expert_precision_calibration).strip().lower()
    if mode in {"imatrix", "contrast"}:
        enforce_dataset_compliance(
            dataset_path=config.dataset.path,
            compliance_enabled=config.compliance.enabled,
            usage_mode=config.dataset.usage_mode,
            require_provenance=config.compliance.require_provenance,
            require_rights_attestation=config.compliance.require_rights_attestation,
        )
    budget_bytes = int(float(budget_gib) * (1024**3))
    if budget_bytes <= 0:
        raise ValueError("--budget-gib must be positive.")

    original_output_dir = str(config.logging.output_dir)
    session = None
    with tempfile.TemporaryDirectory(prefix="mirai-expert-precision-") as temp_dir:
        config.logging.output_dir = str(Path(temp_dir) / "session")
        try:
            with acquire_gpu_lease(
                lock_path=str(resolve_lease_lock_path(ROOT)),
                timeout_seconds=float(os.environ.get("MIRAI_GPU_LEASE_TIMEOUT", "0")),
            ):
                session = create_training_session(
                    config=config,
                    config_path=str(config_path),
                    runtime_policy_notes=[],
                    output_dir=config.logging.output_dir,
                    preserve_native_parameter_dtypes=True,
                )
                report = run_expert_precision_calibration_session(
                    session,
                    output_path=output_path,
                    calibration_steps=int(calibration_steps),
                    max_accumulator_gib=float(max_accumulator_gib),
                    budget_bytes=budget_bytes,
                    allowed_formats=allowed_formats,
                    spectral_gamma=(
                        float(config.model.params.expert_precision_alphaq_gamma)
                        if spectral_gamma is None
                        else float(spectral_gamma)
                    ),
                    contrast_rows_per_expert=int(contrast_rows_per_expert),
                    contrast_max_frontier_states=int(contrast_max_frontier_states),
                    contrast_beam_width=int(contrast_beam_width),
                    contrast_max_model_evaluations=int(contrast_max_model_evaluations),
                    contrast_sensitivity=contrast_sensitivity,
                    overwrite=bool(overwrite),
                ).to_dict()
        finally:
            config.logging.output_dir = original_output_dir
            if session is not None:
                try:
                    session.close_callbacks()
                finally:
                    session.trainer.pipeline.flush_runtime_offloads()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--max-accumulator-gib", type=float, default=1.0)
    parser.add_argument("--budget-gib", required=True, type=float)
    parser.add_argument(
        "--spectral-gamma",
        type=float,
        default=None,
        help="Override AlphaQ importance curvature; zero selects the data-free default.",
    )
    parser.add_argument(
        "--formats",
        help="Comma-separated candidate formats.",
    )
    parser.add_argument("--contrast-rows-per-expert", type=int, default=32)
    parser.add_argument("--contrast-max-frontier-states", type=int, default=4096)
    parser.add_argument("--contrast-beam-width", type=int, default=16)
    parser.add_argument("--contrast-max-model-evaluations", type=int, default=512)
    parser.add_argument(
        "--contrast-sensitivity", choices=("reconstruction", "task_gradient"),
        default="reconstruction",
        help="Expert sensitivity used by contrast calibration (default: reconstruction).",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    formats = None if args.formats is None else tuple(
        value.strip().lower() for value in str(args.formats).split(",") if value.strip()
    )
    register_builtin_components()
    config, _notes = load_runtime_config(
        args.config,
        entrypoint="expert-precision-calibration",
    )
    report = calibrate_expert_precision(
        config,
        config_path=args.config,
        output=args.output,
        calibration_steps=args.steps,
        max_accumulator_gib=args.max_accumulator_gib,
        budget_gib=args.budget_gib,
        allowed_formats=formats,
        spectral_gamma=args.spectral_gamma,
        contrast_rows_per_expert=args.contrast_rows_per_expert,
        contrast_max_frontier_states=args.contrast_max_frontier_states,
        contrast_beam_width=args.contrast_beam_width,
        contrast_max_model_evaluations=args.contrast_max_model_evaluations,
        contrast_sensitivity=args.contrast_sensitivity,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
