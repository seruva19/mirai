"""Capture causal denoising pairs and fit a cross-step expert predictor."""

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
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="capture train and held-out native trajectories")
    capture.add_argument("--config", required=True)
    capture.add_argument("--manifest", required=True, help="JSON object with train and held_out request arrays")
    capture.add_argument("--trace", required=True)
    capture.add_argument("--checkpoint", default="")
    capture.add_argument("--adapter", default="")
    capture.add_argument("--lora-scale", type=float, default=1.0)
    capture.add_argument("--lora-format", choices=("auto", "kohya", "diffusers", "peft", "lycoris"), default="auto")
    capture.add_argument("--merge", action="store_true")
    capture.add_argument("--max-trajectories", type=int, default=64)
    capture.add_argument("--max-pairs", type=int, default=8192)
    capture.add_argument("--max-tensor-mib", type=int, default=128)
    fit = commands.add_parser("fit", help="fit a cross-step predictor from a completed trace")
    fit.add_argument("--trace", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--steps", type=int, default=100)
    fit.add_argument("--learning-rate", type=float, default=0.01)
    args = parser.parse_args()
    if args.command == "fit":
        from mirai.core.models.lingbot_video.learned_expert_predictor import fit_predictor

        stats = fit_predictor(args.trace, args.output, steps=args.steps, learning_rate=args.learning_rate)
        print(json.dumps({"status": "ok", "output": args.output, **stats}, indent=2))
        return 0

    from mirai.core.inference.session import InferenceSession
    from mirai.core.models.lingbot_video.learned_expert_calibration import capture_predictor_trace
    from mirai.core.training.calibration.west import WestCalibrationRequest
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    config, manifest, trace = map(Path, (args.config, args.manifest, args.trace))
    if trace.resolve() in {config.resolve(), manifest.resolve()}:
        raise ValueError("Cross-step trace cannot overwrite its config or manifest.")
    if manifest.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Cross-step calibration manifest exceeds 16 MiB.")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or set(payload) != {"train", "held_out"}
            or any(not isinstance(payload[key], list) or not payload[key]
                   or any(not isinstance(row, dict) for row in payload[key])
                   for key in ("train", "held_out"))):
        raise ValueError("Cross-step manifest requires nonempty train and held_out request arrays.")
    splits = {key: [WestCalibrationRequest(**row).validate() for row in payload[key]]
              for key in ("train", "held_out")}
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(ROOT)),
                           timeout_seconds=float(os.environ.get("MIRAI_GPU_LEASE_TIMEOUT", "0"))):
        session = InferenceSession.from_config(str(config), checkpoint=args.checkpoint, adapter=args.adapter,
                                               lora_scale=args.lora_scale, lora_format=args.lora_format,
                                               merge=args.merge)
        try:
            stats = capture_predictor_trace(
                session, train=splits["train"], held_out=splits["held_out"], output_path=trace,
                max_trajectories=args.max_trajectories, max_pairs=args.max_pairs,
                max_bytes=args.max_tensor_mib * 1024 * 1024,
            )
        finally:
            session.close()
    print(json.dumps({"status": "ok", "trace": str(trace), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
