"""Calibrate a native WEST prior from a fixed-seed JSON prompt split."""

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
from mirai.core.training.calibration.west import WestCalibrationRequest, calibrate_native_west
from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="configuration with dense native attention")
    parser.add_argument("--manifest", required=True, help="JSON array of WestCalibrationRequest objects")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--lora-format", choices=("auto", "kohya", "diffusers", "peft", "lycoris"), default="auto")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-trajectories", type=int, default=64)
    parser.add_argument("--max-observations", type=int, default=1_000_000)
    parser.add_argument("--max-map-mib", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config, manifest, output = map(Path, (args.config, args.manifest, args.output))
    if output.resolve() in {config.resolve(), manifest.resolve()}:
        raise ValueError("WEST output cannot overwrite its input config or manifest.")
    if manifest.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("WEST calibration manifest exceeds 16 MiB.")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload or any(not isinstance(item, dict) for item in payload):
        raise ValueError("WEST manifest must be a non-empty JSON array of requests.")
    requests = [WestCalibrationRequest(**item).validate() for item in payload]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(ROOT)),
                           timeout_seconds=float(os.environ.get("MIRAI_GPU_LEASE_TIMEOUT", "0"))):
        session = InferenceSession.from_config(str(config), checkpoint=args.checkpoint, adapter=args.adapter,
                                               lora_scale=args.lora_scale, lora_format=args.lora_format,
                                               merge=args.merge)
        try:
            result = calibrate_native_west(
                session, requests=requests, output_path=output, block_size=args.block_size,
                max_trajectories=args.max_trajectories, max_observations=args.max_observations,
                max_map_bytes=args.max_map_mib * 1024 * 1024, overwrite=args.overwrite,
            )
        finally:
            session.close()
    print(json.dumps({"status": "ok", "output": str(output), "trajectories": result.trajectories,
                      "observations": result.observations, "retained_map_bytes": result.retained_map_bytes,
                      "estimated_map_working_bytes": result.estimated_map_working_bytes,
                      "calibration_sha256": result.prior.calibration_sha256}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
