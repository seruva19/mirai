"""Step-based curriculum schedule helpers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any


TRAINING_TASK_METADATA_KEY = "training_task"
TRAINING_TASKS = ("text_to_image", "text_to_video", "image_to_video")


@dataclass(frozen=True)
class CurriculumProfile:
    resolution: str | None = None
    frame_count: int | None = None
    task_weights: tuple[tuple[str, float], ...] = ()
    pool_weights: tuple[tuple[str, float], ...] = ()


def _parse_schedule(raw: Any, *, value_type: str) -> dict[int, Any]:
    out: dict[int, Any] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            out[int(key)] = value
        return out
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str) and ":" in item:
                step_text, _, value_text = item.partition(":")
                out[int(step_text.strip())] = value_text.strip()
                continue
            if isinstance(item, dict):
                if "step" in item and "value" in item:
                    out[int(item["step"])] = item["value"]
                    continue
                if len(item) == 1:
                    key, value = next(iter(item.items()))
                    out[int(key)] = value
                    continue
            raise ValueError(f"Invalid curriculum {value_type} schedule item: {item!r}")
        return out
    if raw in {None, ""}:
        return {}
    raise ValueError(f"Invalid curriculum {value_type} schedule payload: {raw!r}")


def _parse_progress_fraction(raw_key: Any, *, value_type: str) -> float:
    if isinstance(raw_key, bool):
        raise ValueError(
            f"Invalid curriculum {value_type} progress key {raw_key!r}: expected float in [0.0, 1.0]."
        )
    try:
        fraction = float(raw_key)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid curriculum {value_type} progress key {raw_key!r}: expected float in [0.0, 1.0]."
        ) from exc
    if not math.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:
        raise ValueError(
            f"Invalid curriculum {value_type} progress key {raw_key!r}: must be finite and in [0.0, 1.0]."
        )
    return fraction


def _parse_progress_schedule(raw: Any, *, value_type: str) -> dict[float, Any]:
    out: dict[float, Any] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            out[_parse_progress_fraction(key, value_type=value_type)] = value
        return out
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str) and ":" in item:
                frac_text, _, value_text = item.partition(":")
                frac = _parse_progress_fraction(frac_text.strip(), value_type=value_type)
                out[frac] = value_text.strip()
                continue
            if isinstance(item, dict):
                if "progress" in item and "value" in item:
                    frac = _parse_progress_fraction(item["progress"], value_type=value_type)
                    out[frac] = item["value"]
                    continue
                if len(item) == 1:
                    key, value = next(iter(item.items()))
                    out[_parse_progress_fraction(key, value_type=value_type)] = value
                    continue
            raise ValueError(
                f"Invalid curriculum {value_type} progress schedule item: {item!r}"
            )
        return out
    if raw in {None, ""}:
        return {}
    raise ValueError(f"Invalid curriculum {value_type} progress schedule payload: {raw!r}")


def progress_fraction_to_step(fraction: float, *, max_steps: int) -> int:
    """Convert normalized progress fraction in ``[0.0, 1.0]`` to a 0-indexed step threshold.

    Rounding rule: ``floor(fraction * max_steps + 1e-12)`` clamped to ``[0, max_steps]``.
    Boundary guarantees: ``0.0 -> 0`` and ``1.0 -> max_steps``.
    """
    max_i = int(max_steps)
    if max_i <= 0:
        raise ValueError("Progress curriculum schedules require max_steps > 0.")
    frac = _parse_progress_fraction(fraction, value_type="progress")
    if frac <= 0.0:
        return 0
    if frac >= 1.0:
        return max_i
    step = int(math.floor(frac * float(max_i) + 1e-12))
    return max(0, min(max_i, step))


def _normalize_task_weights(raw: Any, *, step: int) -> tuple[tuple[str, float], ...]:
    if not isinstance(raw, dict):
        raise ValueError(
            "Invalid curriculum task-mix schedule at step "
            f"{int(step)}: expected a task-to-weight table."
        )
    unknown = sorted(str(task) for task in raw if str(task) not in TRAINING_TASKS)
    if unknown:
        raise ValueError(
            "Invalid curriculum task-mix schedule at step "
            f"{int(step)}: unsupported tasks {unknown}; expected only "
            f"{list(TRAINING_TASKS)}."
        )
    weights: list[tuple[str, float]] = []
    for task in TRAINING_TASKS:
        weight = float(raw.get(task, 0.0))
        if weight < 0.0:
            raise ValueError(
                "Invalid curriculum task-mix schedule at step "
                f"{int(step)}: weight for '{task}' must be >= 0."
            )
        if weight > 0.0:
            weights.append((task, weight))
    if not weights:
        raise ValueError(
            "Invalid curriculum task-mix schedule at step "
            f"{int(step)}: at least one task weight must be > 0."
        )
    return tuple(weights)


def _normalize_pool_weights(raw: Any, *, step: int) -> tuple[tuple[str, float], ...]:
    if not isinstance(raw, dict):
        raise ValueError(
            "Invalid curriculum pool-mix schedule at step "
            f"{int(step)}: expected a pool-to-weight table."
        )
    weights: list[tuple[str, float]] = []
    for raw_pool, raw_weight in sorted(raw.items(), key=lambda item: str(item[0])):
        pool = str(raw_pool).strip()
        if not pool:
            raise ValueError(
                "Invalid curriculum pool-mix schedule at step "
                f"{int(step)}: pool names must be non-empty."
            )
        weight = float(raw_weight)
        if weight < 0.0:
            raise ValueError(
                "Invalid curriculum pool-mix schedule at step "
                f"{int(step)}: weight for '{pool}' must be >= 0."
            )
        if weight > 0.0:
            weights.append((pool, weight))
    if not weights:
        raise ValueError(
            "Invalid curriculum pool-mix schedule at step "
            f"{int(step)}: at least one pool weight must be > 0."
        )
    return tuple(weights)


def _record_metadata_value(record: Any, *, metadata_key: str) -> str:
    value = record.get(metadata_key)
    if value is None:
        metadata = record.get("metadata", {})
        if isinstance(metadata, dict):
            value = metadata.get(metadata_key)
    return str(value or "").strip()


def record_training_task(
    record: Any,
    *,
    metadata_key: str = TRAINING_TASK_METADATA_KEY,
) -> str:
    """Read one canonical training task from cache-record metadata."""

    task = _record_metadata_value(record, metadata_key=metadata_key).lower()
    if task and task not in TRAINING_TASKS:
        raise ValueError(
            f"Record has unsupported curriculum task '{task}' in metadata "
            f"key '{metadata_key}'; expected one of {list(TRAINING_TASKS)}."
        )
    return task


def _record_frame_count(record: Any) -> int | None:
    value = record.get(
        "bucket_frames",
        record.get("frame_count", record.get("frames")),
    )
    if value is None:
        return None
    return int(value)


def _record_resolution(record: Any) -> str:
    value = record.get("bucket_resolution", record.get("resolution"))
    if value is not None and str(value).strip():
        return str(value).strip().lower()
    bucket_h = int(record.get("bucket_h", 0) or 0)
    bucket_w = int(record.get("bucket_w", 0) or 0)
    if bucket_h > 0 and bucket_w > 0:
        return f"{bucket_h}x{bucket_w}"
    return ""


class CurriculumSchedule:
    def __init__(
        self,
        *,
        enabled: bool,
        resolution_schedule: dict[int, str],
        frame_schedule: dict[int, int],
        task_mix_schedule: dict[int, tuple[tuple[str, float], ...]],
        pool_metadata_key: str,
        pool_mix_schedule: dict[int, tuple[tuple[str, float], ...]],
        progress_resolution_schedule: dict[float, str] | None = None,
        progress_frame_schedule: dict[float, int] | None = None,
        max_steps: int | None = None,
    ):
        self.enabled = bool(enabled)
        self._resolution_schedule = dict(sorted(resolution_schedule.items()))
        self._frame_schedule = dict(sorted(frame_schedule.items()))
        self._progress_resolution_schedule = dict(
            sorted((progress_resolution_schedule or {}).items())
        )
        self._progress_frame_schedule = dict(
            sorted((progress_frame_schedule or {}).items())
        )
        self._max_steps = None if max_steps is None else int(max_steps)
        self._task_mix_schedule = dict(sorted(task_mix_schedule.items()))
        self.pool_metadata_key = str(pool_metadata_key).strip()
        self._pool_mix_schedule = dict(sorted(pool_mix_schedule.items()))
        self.task_metadata_key = TRAINING_TASK_METADATA_KEY

    @property
    def uses_progress_schedules(self) -> bool:
        return bool(
            self._progress_resolution_schedule or self._progress_frame_schedule
        )

    def _resolve_resolution_schedule(self, *, max_steps: int | None = None) -> dict[int, str]:
        if not self._progress_resolution_schedule:
            return self._resolution_schedule
        effective_max = self._max_steps if max_steps is None else int(max_steps)
        if effective_max is None or effective_max <= 0:
            raise ValueError(
                "training.curriculum.progress_resolution_schedule requires a positive max_steps."
            )
        resolved: dict[int, str] = {}
        for frac, value in self._progress_resolution_schedule.items():
            resolved[progress_fraction_to_step(frac, max_steps=effective_max)] = str(value)
        return dict(sorted(resolved.items()))

    def _resolve_frame_schedule(self, *, max_steps: int | None = None) -> dict[int, int]:
        if not self._progress_frame_schedule:
            return self._frame_schedule
        effective_max = self._max_steps if max_steps is None else int(max_steps)
        if effective_max is None or effective_max <= 0:
            raise ValueError(
                "training.curriculum.progress_frame_schedule requires a positive max_steps."
            )
        resolved: dict[int, int] = {}
        for frac, value in self._progress_frame_schedule.items():
            resolved[progress_fraction_to_step(frac, max_steps=effective_max)] = int(value)
        return dict(sorted(resolved.items()))

    @classmethod
    def from_config(
        cls,
        raw: dict[str, Any],
        *,
        max_steps: int | None = None,
    ) -> CurriculumSchedule:
        payload = raw if isinstance(raw, dict) else {}
        allowed = {
            "enabled",
            "resolution_schedule",
            "frame_schedule",
            "progress_resolution_schedule",
            "progress_frame_schedule",
            "task_mix_schedule",
            "pool_metadata_key",
            "pool_mix_schedule",
        }
        unknown = sorted(str(key) for key in payload if str(key) not in allowed)
        if unknown:
            raise ValueError(
                "Unknown training.curriculum keys: "
                + ", ".join(unknown)
                + "."
            )
        enabled = bool(payload.get("enabled", False))
        resolution_raw = _parse_schedule(
            payload.get("resolution_schedule", {}),
            value_type="resolution",
        )
        frame_raw = _parse_schedule(
            payload.get("frame_schedule", {}),
            value_type="frame",
        )
        progress_resolution_raw = _parse_progress_schedule(
            payload.get("progress_resolution_schedule", {}),
            value_type="resolution",
        )
        progress_frame_raw = _parse_progress_schedule(
            payload.get("progress_frame_schedule", {}),
            value_type="frame",
        )
        task_mix_raw = _parse_schedule(
            payload.get("task_mix_schedule", {}),
            value_type="task-mix",
        )
        pool_mix_raw = _parse_schedule(
            payload.get("pool_mix_schedule", {}),
            value_type="pool-mix",
        )
        pool_metadata_key = str(payload.get("pool_metadata_key", "")).strip()
        if pool_mix_raw and not pool_metadata_key:
            raise ValueError(
                "training.curriculum.pool_metadata_key must be non-empty when "
                "pool_mix_schedule is configured."
            )
        resolution_schedule = {
            int(step): str(value)
            for step, value in resolution_raw.items()
            if str(value).strip()
        }
        frame_schedule = {
            int(step): int(value)
            for step, value in frame_raw.items()
            if int(value) > 0
        }
        progress_resolution_schedule = {
            float(frac): str(value).strip()
            for frac, value in progress_resolution_raw.items()
            if str(value).strip()
        }
        progress_frame_schedule = {
            float(frac): int(value)
            for frac, value in progress_frame_raw.items()
            if int(value) > 0
        }
        if resolution_schedule and progress_resolution_schedule:
            raise ValueError(
                "training.curriculum cannot combine absolute resolution_schedule "
                "with progress_resolution_schedule."
            )
        if frame_schedule and progress_frame_schedule:
            raise ValueError(
                "training.curriculum cannot combine absolute frame_schedule "
                "with progress_frame_schedule."
            )
        if (progress_resolution_schedule or progress_frame_schedule) and max_steps is not None and int(max_steps) <= 0:
            raise ValueError(
                "Progress curriculum schedules require max_steps > 0."
            )
        task_mix_schedule = {
            int(step): _normalize_task_weights(value, step=int(step))
            for step, value in task_mix_raw.items()
        }
        pool_mix_schedule = {
            int(step): _normalize_pool_weights(value, step=int(step))
            for step, value in pool_mix_raw.items()
        }
        return cls(
            enabled=enabled,
            resolution_schedule=resolution_schedule,
            frame_schedule=frame_schedule,
            progress_resolution_schedule=progress_resolution_schedule,
            progress_frame_schedule=progress_frame_schedule,
            max_steps=max_steps,
            task_mix_schedule=task_mix_schedule,
            pool_metadata_key=pool_metadata_key,
            pool_mix_schedule=pool_mix_schedule,
        )

    def profile_for_step(
        self,
        step: int,
        *,
        max_steps: int | None = None,
    ) -> CurriculumProfile:
        if not self.enabled:
            return CurriculumProfile()
        current_resolution: str | None = None
        current_frames: int | None = None
        current_task_weights: tuple[tuple[str, float], ...] = ()
        current_pool_weights: tuple[tuple[str, float], ...] = ()
        resolution_schedule = self._resolve_resolution_schedule(max_steps=max_steps)
        frame_schedule = self._resolve_frame_schedule(max_steps=max_steps)
        for start_step, resolution in resolution_schedule.items():
            if int(step) >= int(start_step):
                current_resolution = str(resolution)
        for start_step, frame_count in frame_schedule.items():
            if int(step) >= int(start_step):
                current_frames = int(frame_count)
        for start_step, task_weights in self._task_mix_schedule.items():
            if int(step) >= int(start_step):
                current_task_weights = tuple(task_weights)
        for start_step, pool_weights in self._pool_mix_schedule.items():
            if int(step) >= int(start_step):
                current_pool_weights = tuple(pool_weights)
        return CurriculumProfile(
            resolution=current_resolution,
            frame_count=current_frames,
            task_weights=current_task_weights,
            pool_weights=current_pool_weights,
        )

    @property
    def uses_task_mix(self) -> bool:
        return bool(self.enabled and self._task_mix_schedule)

    @property
    def uses_pool_mix(self) -> bool:
        return bool(self.enabled and self._pool_mix_schedule)

    @staticmethod
    def _select_weighted(
        weights: tuple[tuple[str, float], ...],
        *,
        seed: int,
        global_batch_index: int,
        salt: str = "",
    ) -> str | None:
        if not weights:
            return None
        selection_key = f"{int(seed)}:{int(global_batch_index)}"
        if salt:
            selection_key = f"{salt}:{selection_key}"
        digest = hashlib.blake2b(selection_key.encode("utf-8"), digest_size=8).digest()
        unit = int.from_bytes(digest, "little") / float(2**64)
        total = sum(weight for _, weight in weights)
        target = unit * total
        cumulative = 0.0
        for name, weight in weights:
            cumulative += weight
            if target < cumulative:
                return name
        return weights[-1][0]

    def select_task(
        self,
        *,
        step: int,
        seed: int,
        global_batch_index: int,
    ) -> str | None:
        """Choose one task deterministically for a homogeneous microbatch."""

        weights = self.profile_for_step(step).task_weights
        return self._select_weighted(
            weights,
            seed=seed,
            global_batch_index=global_batch_index,
        )

    def select_pool(
        self,
        *,
        step: int,
        seed: int,
        global_batch_index: int,
    ) -> str | None:
        return self._select_weighted(
            self.profile_for_step(step).pool_weights,
            seed=seed,
            global_batch_index=global_batch_index,
            salt="curriculum-pool-v1",
        )

    def filter_records_for_batch(
        self,
        records: list[dict[str, Any]],
        *,
        step: int,
        seed: int,
        global_batch_index: int,
    ) -> tuple[list[dict[str, Any]], str | None]:
        pool = self.select_pool(
            step=step,
            seed=seed,
            global_batch_index=global_batch_index,
        )
        if pool is not None:
            records = [
                record
                for record in records
                if _record_metadata_value(
                    record,
                    metadata_key=self.pool_metadata_key,
                )
                == pool
            ]
            if not records:
                raise ValueError(
                    "Curriculum pool mix selected "
                    f"'{pool}' at step {int(step)}, but the active stage has no "
                    f"matching records in metadata key '{self.pool_metadata_key}'."
                )
        task = self.select_task(
            step=step,
            seed=seed,
            global_batch_index=global_batch_index,
        )
        if task is None:
            return records, None
        filtered = [
            record
            for record in records
            if record_training_task(
                record,
                metadata_key=self.task_metadata_key,
            )
            == task
        ]
        if not filtered:
            raise ValueError(
                "Curriculum task mix selected "
                f"'{task}' at step {int(step)}, but the active stage has no "
                f"matching records in metadata key '{self.task_metadata_key}'."
            )
        return filtered, task

    def validate_records(
        self,
        records: list[dict[str, Any]],
        *,
        max_steps: int | None = None,
    ) -> None:
        """Fail before training when any configured stage/task pool is unusable."""

        if not self.enabled:
            return
        if not self.uses_task_mix and not self.uses_pool_mix and not self.uses_progress_schedules:
            return
        resolution_schedule = self._resolve_resolution_schedule(max_steps=max_steps)
        frame_schedule = self._resolve_frame_schedule(max_steps=max_steps)
        transition_steps = sorted(
            {
                *resolution_schedule,
                *frame_schedule,
                *self._task_mix_schedule,
                *self._pool_mix_schedule,
            }
        )
        for step in transition_steps:
            stage_records = self.filter_records(records, step=step, max_steps=max_steps)
            if self.uses_progress_schedules and not stage_records:
                profile = self.profile_for_step(step, max_steps=max_steps)
                raise ValueError(
                    "Progress curriculum stage at step "
                    f"{int(step)} matches no dataset records "
                    f"(resolution={profile.resolution!r}, frame_count={profile.frame_count!r})."
                )
            if self.uses_pool_mix:
                for record in records:
                    if not _record_metadata_value(
                        record,
                        metadata_key=self.pool_metadata_key,
                    ):
                        raise ValueError(
                            "Every curriculum pool-mix record must have non-empty "
                            f"metadata '{self.pool_metadata_key}'."
                        )
                for pool, _weight in self.profile_for_step(step, max_steps=max_steps).pool_weights:
                    if not any(
                        _record_metadata_value(
                            record,
                            metadata_key=self.pool_metadata_key,
                        )
                        == pool
                        for record in stage_records
                    ):
                        raise ValueError(
                            "Curriculum stage at step "
                            f"{int(step)} assigns positive weight to pool '{pool}', "
                            "but no matching records remain after the stage filters."
                        )
            for task, _weight in self.profile_for_step(step, max_steps=max_steps).task_weights:
                task_records = [
                    record
                    for record in stage_records
                    if record_training_task(
                        record,
                        metadata_key=self.task_metadata_key,
                    )
                    == task
                ]
                if not task_records:
                    raise ValueError(
                        "Curriculum stage at step "
                        f"{int(step)} assigns positive weight to '{task}', "
                        "but no matching records remain after the stage filters."
                    )
                if task == "text_to_image":
                    non_image = [
                        record
                        for record in task_records
                        if _record_frame_count(record) not in {None, 1}
                    ]
                    if non_image:
                        raise ValueError(
                            "Curriculum text_to_image records must have exactly "
                            "one frame."
                        )

    def filter_records(
        self,
        records: list[dict[str, Any]],
        *,
        step: int,
        max_steps: int | None = None,
    ) -> list[dict[str, Any]]:
        profile = self.profile_for_step(step, max_steps=max_steps)
        resolution = profile.resolution
        frame_count = profile.frame_count
        if resolution is None and frame_count is None:
            return records

        def _match(rec: dict[str, Any]) -> bool:
            if resolution is not None:
                rec_resolution = _record_resolution(rec)
                if rec_resolution != str(resolution).strip().lower():
                    return False
            if frame_count is not None:
                rec_frames = _record_frame_count(rec)
                if rec_frames is None or int(rec_frames) != int(frame_count):
                    return False
            return True

        filtered = [rec for rec in records if _match(rec)]
        if not filtered and records:
            # Falling back to the unfiltered set would silently train the stage
            # on every bucket, which is the opposite of the requested schedule.
            raise ValueError(
                "Curriculum stage at step "
                f"{int(step)} matches no dataset records "
                f"(resolution={resolution!r}, frame_count={frame_count!r}). "
                "Align the schedule with the cached bucket resolutions and "
                "frame counts, or remove the stage."
            )
        return filtered
