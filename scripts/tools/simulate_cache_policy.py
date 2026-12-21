"""CLI for comparing eviction policies and exporting per-layer slot quotas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mirai.core.models.compressed_weights.packed.eviction_simulator import (
    compare_eviction_policies,
    compute_layer_miss_curves,
    optimize_per_layer_slots,
    save_per_layer_quotas,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Simulate cache eviction policies on (layer_id, expert_id) traces.")
    parser.add_argument("--trace", required=True, help="JSON file containing [[layer_id, expert_id], ...].")
    parser.add_argument("--capacity-slots", type=int, required=True, help="Uniform slot capacity.")
    parser.add_argument("--slot-bytes", type=int, default=1, help="Bytes per uniform slot.")
    parser.add_argument("--export-quotas", default="", help="Optional output path for per-layer quota JSON.")
    parser.add_argument("--max-slots-per-layer", type=int, default=16, help="Sweep bound for layer miss curves.")
    args = parser.parse_args(argv)
    raw = json.loads(Path(args.trace).read_text(encoding="utf-8"))
    trace = [(int(a), int(b)) for a, b in raw]
    reports = compare_eviction_policies(trace, int(args.capacity_slots), slot_bytes=int(args.slot_bytes))
    summary = {name: rep.__dict__ for name, rep in reports.items()}
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.export_quotas:
        curves = compute_layer_miss_curves(trace, max_slots_per_layer=int(args.max_slots_per_layer), policy="s3_fifo")
        manifest = optimize_per_layer_slots(
            curves,
            total_slots=int(args.capacity_slots),
            slot_bytes=int(args.slot_bytes),
        )
        save_per_layer_quotas(manifest, args.export_quotas)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
