"""Fit and export a next-layer expert prefetch predictor from a captured trace."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, help="weights-only CPU trace")
    parser.add_argument("--profile", required=True, help="measured, lineage-matched JSON transfer windows")
    parser.add_argument("--output", required=True, help="new runtime artifact path")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from mirai.core.training.calibration.spec_prefetch import fit_spec_prefetch

    report = fit_spec_prefetch(args.trace, args.profile, args.output, rank=args.rank, steps=args.steps,
                               learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
