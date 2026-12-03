"""Measure native speculative expert transfer windows for a captured trace."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True, help="the requests array used to capture the trace")
    parser.add_argument("--trace", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--measurements", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--lora-format", choices=("auto", "kohya", "diffusers", "peft", "lycoris"), default="auto")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--rank", type=int, default=16, help="must equal the rank used for fitting")
    parser.add_argument("--transfer-trials", type=int, default=8)
    parser.add_argument("--max-rows", type=int, default=8192)
    parser.add_argument("--max-probe-mib", type=int, default=256)
    parser.add_argument("--max-probe-experts", type=int, default=1,
                        help="distinct experts to transfer in each measured batch (1-64)")
    args = parser.parse_args()

    config, manifest, trace, profile, measurements = map(
        Path, (args.config, args.manifest, args.trace, args.profile, args.measurements)
    )
    paths = [path.resolve() for path in (config, manifest, trace, profile, measurements)]
    if len(set(paths)) != len(paths):
        raise ValueError("Speculative profile inputs and outputs must have distinct paths.")
    if profile.exists() or measurements.exists():
        raise FileExistsError("Speculative profile outputs must not already exist.")
    if manifest.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Speculative profile manifest exceeds 16 MiB.")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or set(payload) != {"requests"}
            or not isinstance(payload["requests"], list) or not 1 <= len(payload["requests"]) <= 1024
            or any(not isinstance(row, dict) for row in payload["requests"])):
        raise ValueError("Speculative profile manifest requires a bounded requests array.")
    if (not 1 <= args.rank <= 1024 or not 3 <= args.transfer_trials <= 32
            or not 1 <= args.max_rows <= 8192 or not 1 <= args.max_probe_mib <= 256
            or not 1 <= args.max_probe_experts <= 64):
        raise ValueError("Speculative profile bounds are invalid.")
    from mirai.core.training.calibration.west import WestCalibrationRequest

    requests = [WestCalibrationRequest(**row).validate() for row in payload["requests"]]
    from mirai.core.inference.session import InferenceSession
    from mirai.core.models.lingbot_video.spec_prefetch_profile import profile_spec_prefetch
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(ROOT)),
                           timeout_seconds=float(os.environ.get("MIRAI_GPU_LEASE_TIMEOUT", "0"))):
        session = InferenceSession.from_config(str(config), checkpoint=args.checkpoint, adapter=args.adapter,
                                               lora_scale=args.lora_scale, lora_format=args.lora_format,
                                               merge=args.merge)
        try:
            report = profile_spec_prefetch(
                session, requests=requests, trace_path=trace, output_path=profile,
                measurements_path=measurements, rank=args.rank, transfer_trials=args.transfer_trials,
                max_rows=args.max_rows, max_probe_bytes=args.max_probe_mib * 1024 * 1024,
                max_probe_experts=args.max_probe_experts,
            )
        finally:
            session.close()
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
