"""Calibrate a LingBot ALLOT plan from a fixed-seed JSON prompt split."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mirai.core.inference.session import InferenceSession
from mirai.core.training.calibration.allot import AllotRequest, calibrate_native_allot
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, help="JSON array of AllotRequest objects")
    parser.add_argument("--output", required=True)
    candidates = parser.add_mutually_exclusive_group(required=True)
    candidates.add_argument("--window-sizes", nargs="+", type=int,
                            help="BASA 1-D visual token counts; 0 means the complete visual grid")
    candidates.add_argument("--densities", nargs="+", type=float,
                            help="block-sparse selector fractions, including 1.0")
    parser.add_argument("--budget-kind", required=True, choices=("trajectory", "frame"))
    parser.add_argument("--budget-ms", required=True, type=float)
    parser.add_argument("--max-evaluations", required=True, type=int)
    parser.add_argument("--max-trajectory-runs", required=True, type=int)
    parser.add_argument("--max-reference-mib", type=int, default=1024)
    parser.add_argument("--correction-rounds", type=int, default=3)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--vae-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config, manifest, output = map(Path, (args.config, args.manifest, args.output))
    if output.resolve() in {config.resolve(), manifest.resolve()}:
        raise ValueError("ALLOT output cannot overwrite its input config or manifest.")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload or any(not isinstance(item, dict) for item in payload):
        raise ValueError("ALLOT manifest must be a non-empty JSON array of requests.")
    requests = [AllotRequest(**item).validate() for item in payload]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(ROOT)),
                           timeout_seconds=float(os.environ.get("MIRAI_GPU_LEASE_TIMEOUT", "0"))):
        session = InferenceSession.from_config(str(config))
        try:
            plan = calibrate_native_allot(
                session, requests=requests, window_sizes=args.window_sizes,
                candidate_densities=args.densities, output_path=output,
                budget_kind=args.budget_kind, budget_value_ms=args.budget_ms,
                max_evaluations=args.max_evaluations, max_trajectory_runs=args.max_trajectory_runs,
                max_reference_bytes=args.max_reference_mib * 1024 * 1024,
                correction_rounds=args.correction_rounds, warmup_runs=args.warmup_runs,
                vae_device=args.vae_device, overwrite=args.overwrite,
            )
        finally:
            session.close()
    print(json.dumps({"status": "ok", "output": str(output), "budget_ms": plan.budget_ms,
                      "measured_latency_ms": plan.measured_latency_ms,
                      "calibration_split_sha256": plan.lineage.calibration_split_sha256}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
