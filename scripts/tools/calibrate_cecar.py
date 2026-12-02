"""Capture native CECAR reuse traces and fit their predictor."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mirai.core.moe.calibration.cecar import fit_reuse_trace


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
    capture.add_argument("--max-visits", type=int, default=1_000_000)
    capture.add_argument("--max-trace-mib", type=int, default=256)
    fit = commands.add_parser("fit", help="fit a predictor from a completed trace on CPU")
    fit.add_argument("--trace", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--seed", type=int, required=True)
    fit.add_argument("--capacity", type=int, required=True)
    fit.add_argument("--capacity-scale", type=int, required=True)
    fit.add_argument("--margin-index", type=int, required=True)
    fit.add_argument("--strength", type=float, required=True)
    fit.add_argument("--hidden-size", type=int, default=32)
    fit.add_argument("--epochs", type=int, default=10)
    fit.add_argument("--batch-size", type=int, default=256)
    fit.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if args.command == "fit":
        trace, output = Path(args.trace), Path(args.output)
        if output.resolve() == trace.resolve():
            raise ValueError("CECAR predictor output cannot replace its trace.")
        if output.exists():
            raise FileExistsError(f"CECAR predictor already exists: {output}.")
        artifact, stats = fit_reuse_trace(
            trace, seed=args.seed, capacity=args.capacity, capacity_scale=args.capacity_scale,
            margin_index=args.margin_index, strength=args.strength, hidden_size=args.hidden_size,
            epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        )
        artifact.save(output)
        print(json.dumps({"status": "ok", "output": str(output), "observations": stats}, indent=2))
        return 0

    from mirai.core.inference.session import InferenceSession
    from mirai.core.models.lingbot_video.cecar_calibration import capture_cecar_trace
    from mirai.core.training.calibration.west import WestCalibrationRequest
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    config, manifest, trace = map(Path, (args.config, args.manifest, args.trace))
    if trace.resolve() in {config.resolve(), manifest.resolve()}:
        raise ValueError("CECAR trace cannot overwrite its config or manifest.")
    if manifest.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("CECAR calibration manifest exceeds 16 MiB.")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or set(payload) != {"train", "held_out"}
            or any(not isinstance(payload[key], list) or not payload[key]
                   or any(not isinstance(row, dict) for row in payload[key])
                   for key in ("train", "held_out"))):
        raise ValueError("CECAR manifest requires nonempty train and held_out request arrays.")
    splits = {key: [WestCalibrationRequest(**row).validate() for row in payload[key]]
              for key in ("train", "held_out")}
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(ROOT)),
                           timeout_seconds=float(os.environ.get("MIRAI_GPU_LEASE_TIMEOUT", "0"))):
        session = InferenceSession.from_config(str(config), checkpoint=args.checkpoint, adapter=args.adapter,
                                               lora_scale=args.lora_scale, lora_format=args.lora_format,
                                               merge=args.merge)
        try:
            result = capture_cecar_trace(
                session, train=splits["train"], held_out=splits["held_out"], output_path=trace,
                max_trajectories=args.max_trajectories, max_visits=args.max_visits,
                max_bytes=args.max_trace_mib * 1024 * 1024,
            )
        finally:
            session.close()
    print(json.dumps({"status": "ok", "trace": str(trace), "trajectories": result.trajectories,
                      "visits": result.visits, "transfer_accounting": result.transfer_accounting,
                      "cache_loads_by_split": result.cache_loads_by_split,
                      "execution": result.execution}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
