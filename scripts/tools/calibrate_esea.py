"""Calibrate a default-off ESEA schedule from a JSON prompt split."""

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
from mirai.core.training.calibration.esea import ESEARequest, calibrate_esea_schedule
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, help="JSON array of ESEARequest objects")
    parser.add_argument("--output", required=True)
    parser.add_argument("--budget", required=True, type=int, help="Exact total step/layer expert assignments")
    parser.add_argument("--tokens-per-call", type=int, default=16)
    parser.add_argument("--max-capture-bytes", type=int, default=268435456)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config, manifest, output = map(Path, (args.config, args.manifest, args.output))
    if output.resolve() in {config.resolve(), manifest.resolve()}:
        raise ValueError("ESEA output cannot overwrite its input config or manifest.")
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"ESEA schedule already exists: {output}.")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload or any(not isinstance(item, dict) for item in payload):
        raise ValueError("ESEA manifest must be a non-empty JSON array of requests.")
    requests = [ESEARequest(**item).validate() for item in payload]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(ROOT)),
                           timeout_seconds=float(os.environ.get("MIRAI_GPU_LEASE_TIMEOUT", "0"))):
        session = InferenceSession.from_config(str(config))
        try:
            schedule = calibrate_esea_schedule(
                session, requests=requests, output_path=output, budget=args.budget,
                tokens_per_call=args.tokens_per_call, max_capture_bytes=args.max_capture_bytes,
                alpha=args.alpha, threshold=args.threshold, overwrite=args.overwrite,
            )
        finally:
            session.close()
    print(json.dumps({"status": "ok", "output": str(output), "budget": schedule.budget,
                      "calibration_split_sha256": schedule.lineage.calibration_split_sha256}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
