"""Capture native adjacent-router observations for speculative prefetch fitting."""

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
    parser.add_argument("--manifest", required=True, help="JSON object with a requests array")
    parser.add_argument("--trace", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--lora-format", choices=("auto", "kohya", "diffusers", "peft", "lycoris"), default="auto")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--max-trajectories", type=int, default=64)
    parser.add_argument("--max-rows", type=int, default=8192)
    parser.add_argument("--max-tensor-mib", type=int, default=192)
    parser.add_argument("--samples-per-branch", type=int, default=128)
    args = parser.parse_args()

    from mirai.core.training.calibration.spec_prefetch import identity_sha256, split_for_prompt
    from mirai.core.training.calibration.west import WestCalibrationRequest

    config, manifest, trace = map(Path, (args.config, args.manifest, args.trace))
    if trace.resolve() in {config.resolve(), manifest.resolve()}:
        raise ValueError("Speculative trace cannot overwrite its config or manifest.")
    if trace.exists():
        raise FileExistsError(f"Speculative trace already exists: {trace}.")
    if manifest.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Speculative trace manifest exceeds 16 MiB.")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict) or set(payload) != {"requests"}
            or not isinstance(payload["requests"], list) or not payload["requests"]
            or any(not isinstance(row, dict) for row in payload["requests"])):
        raise ValueError("Speculative trace manifest requires a nonempty requests array.")
    if (not 1 <= args.max_trajectories <= 1024 or len(payload["requests"]) > args.max_trajectories
            or not 1 <= args.max_rows <= 8192 or not 1 <= args.max_tensor_mib <= 192
            or not 1 <= args.samples_per_branch <= 1_000_000):
        raise ValueError("Speculative trace capture bounds are invalid.")
    requests = [WestCalibrationRequest(**row).validate() for row in payload["requests"]]
    splits = {split_for_prompt(identity_sha256({"prompt": request.prompt,
                                                "negative_prompt": request.negative_prompt}))
              for request in requests}
    if splits != {"train", "held_out"}:
        raise ValueError("Speculative trace manifest must include both deterministic prompt splits.")

    from mirai.core.inference.session import InferenceSession
    from mirai.core.models.lingbot_video.spec_prefetch_calibration import capture_spec_prefetch_trace
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(ROOT)),
                           timeout_seconds=float(os.environ.get("MIRAI_GPU_LEASE_TIMEOUT", "0"))):
        session = InferenceSession.from_config(str(config), checkpoint=args.checkpoint, adapter=args.adapter,
                                               lora_scale=args.lora_scale, lora_format=args.lora_format,
                                               merge=args.merge)
        try:
            stats = capture_spec_prefetch_trace(
                session, requests=requests, output_path=trace, max_trajectories=args.max_trajectories,
                max_rows=args.max_rows, max_bytes=args.max_tensor_mib * 1024 * 1024,
                samples_per_branch=args.samples_per_branch,
            )
        finally:
            session.close()
    print(json.dumps({"status": "ok", "trace": str(trace), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
