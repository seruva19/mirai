"""Timestep-aware diagnostics and pre-optimizer rollback for training steps."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Literal

import torch


LOSS_SPIKE_MODES = ("off", "warn_snapshot", "rerun_once")

_Scalar = float | torch.Tensor
_Timesteps = _Scalar | Sequence[float] | None
_SpikeReason = Literal["loss_zscore", "grad_norm", "both"]
_RestoreHook = Callable[[Any], None]
_StateHook = tuple[Callable[[], Any], _RestoreHook | None]
_RNGDevice = int | str | torch.device


@dataclass(frozen=True)
class LossSpikeConfig:
    mode: str = "off"
    zscore_threshold: float = 6.0
    grad_norm_multiplier: float = 5.0
    warmup_steps: int = 20
    timestep_buckets: int = 8
    ema_decay: float = 0.95
    snapshot_dir: str = ""

    def __post_init__(self) -> None:
        if self.mode not in LOSS_SPIKE_MODES:
            raise ValueError(f"Invalid loss spike mode: {self.mode!r}.")
        if not math.isfinite(self.zscore_threshold) or self.zscore_threshold <= 0:
            raise ValueError("Loss spike z-score threshold must be finite and positive.")
        if not math.isfinite(self.grad_norm_multiplier) or self.grad_norm_multiplier <= 0:
            raise ValueError("Loss spike gradient multiplier must be finite and positive.")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("Loss spike warmup must be a nonnegative integer.")
        if type(self.timestep_buckets) is not int or self.timestep_buckets < 1:
            raise ValueError("Loss spike bucket count must be a positive integer.")
        if not 0 <= self.ema_decay < 1:
            raise ValueError("Loss spike EMA decay must be in [0, 1).")


@dataclass(frozen=True)
class LossSpikeDecision:
    is_spike: bool
    reason: _SpikeReason | None
    bucket: int
    zscore: float | None = None
    grad_ratio: float | None = None
    baseline_mean: float | None = None
    baseline_std: float | None = None
    baseline_grad_norm: float | None = None


@dataclass
class _LossEMA:
    count: int = 0
    ema_mean: float = 0.0
    ema_var: float = 0.0

    def update(self, value: float, decay: float) -> None:
        if self.count == 0 or decay == 0:
            self.ema_mean, self.ema_var = value, 0.0
        else:
            delta = value - self.ema_mean
            change = (1 - decay) * delta
            self.ema_mean += change
            self.ema_var = decay * (self.ema_var + delta * change)
        self.count += 1


def _scalar(value: _Scalar) -> float:
    return float(value.detach()) if isinstance(value, torch.Tensor) else float(value)


def _diagnostic_value(value: object, depth: int = 0) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, str):
        return value[:256]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
    if depth < 3 and isinstance(value, Mapping):
        return {key[:128]: _diagnostic_value(item, depth + 1)
                for key, item in islice(value.items(), 16) if isinstance(key, str)}
    if depth < 3 and isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [_diagnostic_value(item, depth + 1) for item in islice(value, 16)]
    return type(value).__name__


class TimestepLossSpikeDetector:
    """Score reduced step loss against the EMA at the batch's mean timestep.

    Warmup counts accepted observations per loss bucket and globally for the
    gradient norm. Bounds default to normalized diffusion timesteps or sigmas.
    Set ``auto_record=False`` and call ``record_accepted`` after a successful
    optimizer step when step acceptance can fail after evaluation.
    """

    def __init__(
        self,
        config: LossSpikeConfig | None = None,
        *,
        timestep_bounds: tuple[float, float] = (0.0, 1.0),
        auto_record: bool = True,
    ) -> None:
        low, high = timestep_bounds
        if not math.isfinite(low) or not math.isfinite(high - low) or low >= high:
            raise ValueError("Loss spike timestep bounds must be finite and increasing.")
        self.config = config if config is not None else LossSpikeConfig()
        self._bounds = timestep_bounds
        self._auto_record = auto_record
        self._loss_buckets: dict[int, _LossEMA] = {}
        self._grad_mean: float | None = None
        self._grad_count = 0

    @staticmethod
    def _mean_timestep(timesteps: _Timesteps) -> float | None:
        if timesteps is None:
            return None
        if isinstance(timesteps, torch.Tensor):
            if timesteps.numel() == 0:
                return None
            samples = timesteps.detach()
            if not samples.is_floating_point() or samples.element_size() < 4:
                samples = samples.float()
            return float(samples.mean())
        if isinstance(timesteps, Sequence):
            return math.fsum(timesteps) / len(timesteps) if len(timesteps) else None
        return float(timesteps)

    def _bucket(self, timesteps: _Timesteps) -> int:
        value = self._mean_timestep(timesteps)
        if value is None:
            return 0
        if not math.isfinite(value):
            raise ValueError("Loss spike timestep or sigma must be finite.")
        low, high = self._bounds
        count = self.config.timestep_buckets
        fraction = (min(high, max(low, value)) - low) / (high - low)
        return min(count - 1, int(fraction * count))

    def evaluate(
        self,
        step: int,
        *,
        loss: _Scalar,
        grad_norm: _Scalar,
        timesteps: _Timesteps = None,
        loss_weight: _Scalar | Sequence[float] | None = None,
    ) -> LossSpikeDecision:
        """Use the already weighted step loss. Step and weight are diagnostic context."""
        if self.config.mode == "off":
            return LossSpikeDecision(False, None, 0)
        loss_value, grad_value = _scalar(loss), _scalar(grad_norm)
        bucket = self._bucket(timesteps)
        baseline = self._loss_buckets.get(bucket)
        mean = baseline.ema_mean if baseline else None
        std = math.sqrt(baseline.ema_var) if baseline else None
        grad_mean = self._grad_mean
        zscore = None
        if mean is not None and std is not None:
            zscore = (loss_value - mean) / max(std, math.ulp(mean))
        grad_ratio = None
        if grad_mean is not None:
            grad_ratio = grad_value / max(grad_mean, math.ulp(grad_mean))

        warmup = self.config.warmup_steps
        loss_spike = not math.isfinite(loss_value) or (
            baseline is not None and baseline.count >= warmup
            and zscore is not None and zscore > self.config.zscore_threshold
        )
        grad_spike = not math.isfinite(grad_value) or grad_value < 0 or (
            self._grad_count >= warmup and grad_ratio is not None
            and grad_ratio > self.config.grad_norm_multiplier
        )
        reason: _SpikeReason | None = None
        if loss_spike:
            reason = "both" if grad_spike else "loss_zscore"
        elif grad_spike:
            reason = "grad_norm"
        if reason is None and self._auto_record:
            self._record(bucket, loss_value, grad_value)
        return LossSpikeDecision(reason is not None, reason, bucket, zscore, grad_ratio,
                                 mean, std, grad_mean)

    def record_accepted(
        self, *, decision: LossSpikeDecision, loss: _Scalar, grad_norm: _Scalar,
    ) -> None:
        """Update a deferred baseline using a matching accepted evaluation."""
        if self.config.mode == "off" or self._auto_record or decision.is_spike:
            return
        loss_value, grad_value = _scalar(loss), _scalar(grad_norm)
        if math.isfinite(loss_value) and math.isfinite(grad_value) and grad_value >= 0:
            self._record(decision.bucket, loss_value, grad_value)

    def _record(self, bucket: int, loss: float, grad_norm: float) -> None:
        decay = self.config.ema_decay
        baseline = self._loss_buckets.get(bucket)
        if baseline is None:
            baseline = self._loss_buckets[bucket] = _LossEMA()
        baseline.update(loss, decay)
        if self._grad_mean is None:
            self._grad_mean = grad_norm
        else:
            self._grad_mean += (1 - decay) * (grad_norm - self._grad_mean)
        self._grad_count += 1

    def state_dict(self) -> dict[str, Any]:
        """Serialize detector EMA baselines for deterministic checkpoint resume."""
        return {
            "version": 1,
            "mode": self.config.mode,
            "timestep_buckets": int(self.config.timestep_buckets),
            "bounds": [float(self._bounds[0]), float(self._bounds[1])],
            "grad_mean": self._grad_mean,
            "grad_count": int(self._grad_count),
            "loss_buckets": {
                str(bucket): {
                    "count": int(ema.count),
                    "ema_mean": float(ema.ema_mean),
                    "ema_var": float(ema.ema_var),
                }
                for bucket, ema in sorted(self._loss_buckets.items())
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore detector EMA baselines and reject policy/bucket mismatches."""
        if not isinstance(state, Mapping):
            raise ValueError("Loss spike checkpoint state must be a mapping.")
        expected_keys = {
            "version",
            "mode",
            "timestep_buckets",
            "bounds",
            "grad_mean",
            "grad_count",
            "loss_buckets",
        }
        if set(state) != expected_keys or state["version"] != 1:
            raise ValueError("Loss spike checkpoint schema mismatch.")
        if (
            state["mode"] != self.config.mode
            or state["timestep_buckets"] != int(self.config.timestep_buckets)
        ):
            raise ValueError("Loss spike checkpoint policy or bucket count mismatch.")
        bounds = state["bounds"]
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or (float(bounds[0]), float(bounds[1])) != (float(self._bounds[0]), float(self._bounds[1]))
        ):
            raise ValueError("Loss spike checkpoint timestep bounds mismatch.")
        grad_count = state["grad_count"]
        grad_mean = state["grad_mean"]
        if type(grad_count) is not int or grad_count < 0:
            raise ValueError("Invalid loss spike checkpoint grad_count.")
        if grad_mean is not None and (
            type(grad_mean) not in {int, float} or not math.isfinite(float(grad_mean)) or float(grad_mean) < 0.0
        ):
            raise ValueError("Invalid loss spike checkpoint grad_mean.")
        raw_buckets = state["loss_buckets"]
        if not isinstance(raw_buckets, Mapping):
            raise ValueError("Invalid loss spike checkpoint loss_buckets.")
        restored_buckets: dict[int, _LossEMA] = {}
        for key, entry in raw_buckets.items():
            try:
                bucket = int(key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid loss spike bucket key: {key!r}.") from exc
            if not 0 <= bucket < self.config.timestep_buckets or not isinstance(entry, Mapping):
                raise ValueError("Invalid loss spike bucket entry.")
            count = entry.get("count")
            mean = entry.get("ema_mean")
            var = entry.get("ema_var")
            if (
                type(count) is not int
                or count < 0
                or type(mean) not in {int, float}
                or type(var) not in {int, float}
                or not math.isfinite(float(mean))
                or not math.isfinite(float(var))
                or float(var) < 0.0
            ):
                raise ValueError("Invalid loss spike bucket statistics.")
            restored_buckets[bucket] = _LossEMA(
                count=count,
                ema_mean=float(mean),
                ema_var=float(var),
            )
        self._loss_buckets = restored_buckets
        self._grad_mean = None if grad_mean is None else float(grad_mean)
        self._grad_count = grad_count

    def write_diagnostic_snapshot(
        self,
        path_or_dir: str | Path | None = None,
        *,
        decision: LossSpikeDecision,
        step: int,
        loss: _Scalar,
        grad_norm: _Scalar,
        timesteps: _Timesteps = None,
        loss_weight: _Scalar | Sequence[float] | None = None,
        batch_metadata: Mapping[str, object] | None = None,
        rng_digests: Mapping[str, str] | None = None,
    ) -> Path | None:
        """Write a spike report using scalars and bounded metadata."""
        destination = path_or_dir or self.config.snapshot_dir
        if self.config.mode == "off" or not decision.is_spike or not destination:
            return None
        path = Path(destination)
        if path.is_dir() or path.suffix.lower() != ".json":
            path = path / f"loss_spike_{step:08d}.json"
        if isinstance(loss_weight, torch.Tensor) and loss_weight.numel() == 1:
            loss_weight = _scalar(loss_weight)
        payload = {
            "step": step,
            "decision": asdict(decision),
            "loss": _scalar(loss),
            "grad_norm": _scalar(grad_norm),
            "timesteps": timesteps,
            "mean_timestep": self._mean_timestep(timesteps),
            "loss_weight": loss_weight,
            "batch_metadata": batch_metadata,
            "rng_digests": rng_digests,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(_diagnostic_value(payload), allow_nan=False, separators=(",", ":"))
        path.write_text(content + "\n", encoding="utf-8")
        return path


@dataclass
class StepRollbackState:
    """One pre-optimizer snapshot for an attempt that owns its gradients."""

    can_restore: bool = False
    unrestorable_reason: str | None = None
    _params: tuple[torch.Tensor, ...] = field(default=(), repr=False)
    _cpu_rng: torch.Tensor | None = field(default=None, repr=False)
    _cuda_rng: tuple[tuple[int, torch.Tensor], ...] = field(default=(), repr=False)
    _hooks: tuple[tuple[_RestoreHook, Any], ...] = field(default=(), repr=False)

    def mark_unrestorable(self, reason: str) -> None:
        self.can_restore = False
        self.unrestorable_reason = reason


def _cuda_rng_indices(devices: Iterable[_RNGDevice] | None) -> tuple[int, ...]:
    if devices is None:
        return tuple(range(torch.cuda.device_count())) if torch.cuda.is_available() else ()
    indices = set()
    for spec in devices:
        device = torch.device("cuda", spec) if isinstance(spec, int) else torch.device(spec)
        if device.type == "cpu":
            continue
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError(f"Cannot capture RNG state for {device}.")
        indices.add(device.index if device.index is not None else torch.cuda.current_device())
    return tuple(sorted(indices))


def capture_step_rollback_state(
    *,
    params: Iterable[torch.Tensor],
    rng_devices: Iterable[_RNGDevice] | None = None,
    extra_state_hooks: Mapping[str, _StateHook] | Iterable[_StateHook] | None = None,
) -> StepRollbackState:
    """Capture before forward for a step whose gradients can be discarded.

    Capture hooks return isolated state without modifying live state. A hook
    can decline rollback with a missing restore callable or a capture error.
    The caller can also mark the capture unrestorable if its execution path
    uses stateful components that cannot be rewound.
    """
    state = StepRollbackState()
    component = "parameters"
    try:
        state._params = tuple(params)
        component = "Torch RNG"
        state._cpu_rng = torch.get_rng_state()
        state._cuda_rng = tuple((index, torch.cuda.get_rng_state(index))
                                for index in _cuda_rng_indices(rng_devices))
        component = "extra state hooks"
        if isinstance(extra_state_hooks, Mapping):
            hooks = extra_state_hooks.items()
        else:
            hooks = enumerate(extra_state_hooks or ())
        captured = []
        for name, hook in hooks:
            component = f"extra state hook {name}"
            capture, restore = hook
            if not callable(capture) or not callable(restore):
                state.mark_unrestorable(f"{component} requires capture and restore callables.")
                return state
            captured.append((restore, capture()))
        state._hooks = tuple(captured)
    except Exception as exc:
        state.mark_unrestorable(f"Could not capture {component}: {exc}")
        return state
    state.can_restore = True
    return state


def restore_step_rollback_state(state: StepRollbackState) -> bool:
    """Restore once before optimizer mutation, or return False without touching live state.

    A restore hook that raises after restoration starts makes the step fatal.
    Continuing with a warning could use partially restored training state.
    """
    if not state.can_restore or state.unrestorable_reason is not None or state._cpu_rng is None:
        return False
    try:
        for restore, snapshot in reversed(state._hooks):
            restore(snapshot)
        for index, rng in state._cuda_rng:
            torch.cuda.set_rng_state(rng, index)
        torch.set_rng_state(state._cpu_rng)
        for param in state._params:
            param.grad = None
    except Exception as exc:
        state.mark_unrestorable(f"Rollback failed during restoration: {exc}")
        raise RuntimeError(state.unrestorable_reason) from exc
    state.mark_unrestorable("Rollback snapshot has already been restored.")
    return True
