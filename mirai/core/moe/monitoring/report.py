"""Durable router-health report construction from step metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import fmean
from typing import Iterable, Mapping

from mirai.core.moe.monitoring.health import TimestepBucketMetricAccumulator


ROUTER_HEALTH_METRICS = (
    "moe_routing_entropy",
    "moe_expert_utilization_cv",
    "moe_top1_monopoly",
    "moe_unique_expert_fraction",
    "moe_max_deadlock_duration",
    "moe_deadlocked_layer_count",
    "moe_deadlocked_layer_count_depth_q1",
    "moe_deadlocked_layer_count_depth_q2",
    "moe_deadlocked_layer_count_depth_q3",
    "moe_deadlocked_layer_count_depth_q4",
    "moe_max_deadlock_duration_depth_q1",
    "moe_max_deadlock_duration_depth_q2",
    "moe_max_deadlock_duration_depth_q3",
    "moe_max_deadlock_duration_depth_q4",
    "moe_router_underflow_fraction",
    "moe_expert_output_norm_max_over_median",
    "moe_expert_output_norm_min_over_median",
    "moe_expert_output_norm_coverage",
    "moe_combine_weight_l2_norm",
    "moe_combine_weight_sum",
    "moe_max_tokens_per_expert",
    "moe_gate_max1_over_max2",
    "moe_fp32_routing_flip_rate",
    "moe_fp32_routing_tie_fraction",
    "moe_max_vio_microbatch",
    "moe_max_vio_global",
    "moe_activation_outlier_tail_fraction",
)


@dataclass(frozen=True)
class MetricSummary:
    observed_steps: int
    coverage: float
    minimum: float
    mean: float
    maximum: float


def build_router_health_report(
    records: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    rows = tuple(records)
    summaries: dict[str, dict[str, float | int]] = {}
    for metric in ROUTER_HEALTH_METRICS:
        values = [
            float(row[metric])
            for row in rows
            if metric in row and math.isfinite(float(row[metric]))
        ]
        if not values:
            continue
        summary = MetricSummary(
            observed_steps=len(values),
            coverage=(len(values) / len(rows) if rows else 0.0),
            minimum=min(values),
            mean=fmean(values),
            maximum=max(values),
        )
        summaries[metric] = {
            "observed_steps": summary.observed_steps,
            "coverage": summary.coverage,
            "min": summary.minimum,
            "mean": summary.mean,
            "max": summary.maximum,
        }
    bucketed = TimestepBucketMetricAccumulator()
    bucket_observations = 0
    for row in rows:
        bucket_value = row.get("timestep", row.get("sigma"))
        if bucket_value is None:
            continue
        try:
            timestep = float(bucket_value)
        except (TypeError, ValueError):
            continue
        values = {
            metric: row[metric]
            for metric in ROUTER_HEALTH_METRICS
            if metric in row and math.isfinite(float(row[metric]))
        }
        if values:
            bucketed.observe(timestep, values)
            bucket_observations += 1
    result = {
        "schema_version": 1,
        "record_count": len(rows),
        "status": "complete" if summaries else "incomplete",
        "metrics": summaries,
        "missing_metrics": [
            metric for metric in ROUTER_HEALTH_METRICS if metric not in summaries
        ],
    }
    if bucket_observations:
        result["timestep_buckets"] = bucketed.summary()
    return result


__all__ = ["ROUTER_HEALTH_METRICS", "build_router_health_report"]
