"""Calibrate one frozen PACT projection from local safetensors inputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Safetensors file with weight and activation rows")
    parser.add_argument("--output", required=True, help="New PACT calibration state file")
    parser.add_argument("--weight-key", default="weight", help="Frozen projection tensor name")
    parser.add_argument("--activations-key", default="activations", help="Captured activation rows tensor name")
    parser.add_argument("--damping-fraction", type=float, default=0.01)
    args = parser.parse_args(argv)

    output = Path(args.output)
    if os.path.lexists(output):
        raise FileExistsError(f"PACT calibration output already exists: {output}")

    import torch
    from safetensors import safe_open

    from mirai.core.models.compressed_weights.quantization.pact_gptq import calibrate_pact_gptq

    with safe_open(args.input, framework="pt", device="cpu") as tensors:
        weight = tensors.get_tensor(args.weight_key)
        activations = tensors.get_tensor(args.activations_key)
    state = calibrate_pact_gptq(
        weight, activations, damping_fraction=args.damping_fraction,
    ).to_state()

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{output.name}.", suffix=".tmp",
            dir=output.parent, delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            torch.save(state, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.link(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
