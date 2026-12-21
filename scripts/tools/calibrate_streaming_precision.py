"""CLI to build a versioned streaming mixed-precision plan from pre-measured shard evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mirai.core.moe.calibration.precision import (
    StreamingPrecisionCalibrator,
    TensorPrecisionEvidence,
)


def _load_shard_evidence(path: Path, _formats: tuple[str, ...]) -> list[TensorPrecisionEvidence]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("evidence", raw) if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Shard evidence file {path} must contain a non-empty list.")
    return [
        TensorPrecisionEvidence(
            module_name=str(item["module_name"]),
            expert_id=int(item["expert_id"]),
            projection=str(item["projection"]),
            weight_numel=int(item["weight_numel"]),
            format_error={k: float(v) for k, v in item["format_error"].items()},
            format_bytes={k: int(v) for k, v in item["format_bytes"].items()},
            routing_frequency=float(item.get("routing_frequency", 1.0)),
        )
        for item in rows
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a mixed-precision TensorPrecisionPlan shard-by-shard.")
    parser.add_argument("--evidence-shards", nargs="+", required=True, help="JSON files with per-layer evidence.")
    parser.add_argument("--budget-bytes", type=int, required=True, help="Target byte budget for selected formats.")
    parser.add_argument("--output", required=True, help="Output JSON path for TensorPrecisionPlan (schema v2).")
    parser.add_argument("--formats", default="nvfp4,gguf_iq3,gguf_iq2", help="Comma-separated candidate formats.")
    args = parser.parse_args(argv)
    formats = tuple(item.strip() for item in str(args.formats).split(",") if item.strip())
    calibrator = StreamingPrecisionCalibrator(formats=formats)
    calibrator.calibrate_shards(args.evidence_shards, _load_shard_evidence)
    out = calibrator.save_plan(args.output, budget_bytes=int(args.budget_bytes))
    print(f"Wrote precision plan to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
