"""Deterministic timestep and noise sampling for training objectives."""

from __future__ import annotations

import math
import random
from statistics import NormalDist
from typing import Any, Protocol

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from mirai.core.tensors import is_torch_tensor
from mirai.core.training.masking import resolve_training_progress


TIMESTEP_SAMPLING_MODES = frozenset({"uniform", "logit_normal", "mode"})
TIMESTEP_SCHEDULE_MODES = frozenset(
    {"", "off", "high_to_low", "low_to_high", "adaptive"}
)
MODE_SHIFT_MIN_SCALE = -1.0
MODE_SHIFT_MAX_SCALE = 2.0 / (math.pi - 2.0)

_STANDARD_NORMAL = NormalDist(0.0, 1.0)
_DEFAULT_VIRTUAL_STRATA = 8
_DEFAULT_ADAPTIVE_BINS = 8
_DEFAULT_ADAPTIVE_EMA_DECAY = 0.9
_DEFAULT_ADAPTIVE_FLOOR_WEIGHT = 0.15
_PROGRESS_LOGIT_SHIFT_SCALE = 1.5


def _clamp_progress(progress: float | None) -> float:
    if progress is None:
        return 0.0
    value = float(progress)
    if not math.isfinite(value):
        raise ValueError("Timestep sampler progress must be finite.")
    return max(0.0, min(1.0, value))


class TimestepSampler(Protocol):
    """Checkpointable source of normalized training timesteps."""

    def sample(
        self,
        batch_size: int,
        like=None,
        *,
        progress: float | None = None,
    ) -> Any:
        ...

    def state_dict(self) -> dict:
        ...

    def load_state_dict(self, state: dict) -> None:
        ...


class UniformTimestepSampler:
    def __init__(self, seed: int, eps: float = 1e-5):
        self._rng = random.Random(seed)
        self._eps = eps
        self._torch_generator = None
        if torch is not None:
            self._torch_generator = torch.Generator()
            self._torch_generator.manual_seed(seed)

    def sample(
        self,
        batch_size: int,
        like=None,
        *,
        progress: float | None = None,
    ):
        _ = progress
        lo = self._eps
        hi = 1.0 - self._eps
        if is_torch_tensor(like):
            # Generate on CPU with the seeded generator, then move to target
            # device. torch.Generator only works reliably on CPU.
            t = torch.rand(
                (batch_size,),
                generator=self._torch_generator,
                dtype=like.dtype if like.dtype.is_floating_point else torch.float32,
            )
            t = t * (hi - lo) + lo
            return t.to(device=like.device)
        return [self._rng.uniform(lo, hi) for _ in range(batch_size)]

    def state_dict(self) -> dict:
        out = {"python_rng_state": self._rng.getstate()}
        if self._torch_generator is not None and torch is not None:
            out["torch_rng_state"] = self._torch_generator.get_state()
        return out

    def load_state_dict(self, state: dict) -> None:
        py_state = state.get("python_rng_state")
        if py_state is not None:
            self._rng.setstate(py_state)
        torch_state = state.get("torch_rng_state")
        if (
            torch_state is not None
            and self._torch_generator is not None
            and torch is not None
        ):
            self._torch_generator.set_state(torch_state)


class LogitNormalTimestepSampler(UniformTimestepSampler):
    """Sample ``sigmoid(N(mean, std))`` timesteps."""

    def __init__(
        self,
        seed: int,
        eps: float = 1e-5,
        *,
        mean: float = 0.0,
        std: float = 1.0,
    ):
        if not math.isfinite(float(mean)):
            raise ValueError("Logit-normal timestep mean must be finite.")
        if not math.isfinite(float(std)) or float(std) <= 0.0:
            raise ValueError("Logit-normal timestep std must be finite and > 0.")
        super().__init__(seed=seed, eps=eps)
        self._mean = float(mean)
        self._std = float(std)

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + math.exp(-value))
        exponent = math.exp(value)
        return exponent / (1.0 + exponent)

    def sample(
        self,
        batch_size: int,
        like=None,
        *,
        progress: float | None = None,
    ):
        _ = progress
        lo = self._eps
        hi = 1.0 - self._eps
        if is_torch_tensor(like):
            dtype = like.dtype if like.dtype.is_floating_point else torch.float32
            values = torch.randn(
                (batch_size,),
                generator=self._torch_generator,
                dtype=dtype,
            )
            values = torch.sigmoid(values * self._std + self._mean)
            return values.clamp(min=lo, max=hi).to(device=like.device)
        return [
            min(
                hi,
                max(
                    lo,
                    self._sigmoid(self._rng.gauss(self._mean, self._std)),
                ),
            )
            for _ in range(batch_size)
        ]


class ModeShiftTimestepSampler(UniformTimestepSampler):
    """Sample the rectified-flow mode distribution from uniform variates."""

    def __init__(
        self,
        seed: int,
        eps: float = 1e-5,
        *,
        scale: float = 1.29,
    ):
        scale = float(scale)
        if (
            not math.isfinite(scale)
            or scale < MODE_SHIFT_MIN_SCALE
            or scale > MODE_SHIFT_MAX_SCALE
        ):
            raise ValueError(
                "Mode-shift timestep scale must be finite and in "
                f"[{MODE_SHIFT_MIN_SCALE}, {MODE_SHIFT_MAX_SCALE}]."
            )
        super().__init__(seed=seed, eps=eps)
        self._scale = scale

    def sample(
        self,
        batch_size: int,
        like=None,
        *,
        progress: float | None = None,
    ):
        _ = progress
        lo = self._eps
        hi = 1.0 - self._eps
        if is_torch_tensor(like):
            dtype = like.dtype if like.dtype.is_floating_point else torch.float32
            uniform = torch.rand(
                (batch_size,),
                generator=self._torch_generator,
                dtype=dtype,
            )
            cosine = torch.cos((math.pi / 2.0) * uniform)
            values = (
                1.0
                - uniform
                - self._scale * (cosine.square() - 1.0 + uniform)
            )
            return values.clamp(min=lo, max=hi).to(device=like.device)
        values = []
        for _ in range(batch_size):
            uniform = self._rng.random()
            cosine = math.cos((math.pi / 2.0) * uniform)
            value = (
                1.0
                - uniform
                - self._scale * (cosine * cosine - 1.0 + uniform)
            )
            values.append(min(hi, max(lo, value)))
        return values


class StratifiedScheduledTimestepSampler(UniformTimestepSampler):
    """Opt-in stratified and progress-/loss-adaptive rectified-flow timestep sampler.

    Supports:
    - ``stratified=True``: draws one variate per equal stratum of ``(0, 1)`` for
      ``batch_size >= 2`` (with a seeded random stratum permutation) and rotates
      through a checkpointed permutation of virtual strata when ``batch_size == 1``.
    - ``schedule='high_to_low'`` / ``'low_to_high'``: smooth monotonic logit-space
      warp driven by ``progress`` in ``[0.0, 1.0]``.
    - ``schedule='adaptive'``: importance-samples timestep bins according to a
      checkpointed per-bin EMA of observed per-sample training losses.
    """

    def __init__(
        self,
        *,
        mode: str,
        seed: int,
        eps: float = 1e-5,
        mean: float = 0.0,
        std: float = 1.0,
        mode_scale: float = 1.29,
        stratified: bool = False,
        schedule: str = "",
        num_bins: int = _DEFAULT_ADAPTIVE_BINS,
        ema_decay: float = _DEFAULT_ADAPTIVE_EMA_DECAY,
        floor_weight: float = _DEFAULT_ADAPTIVE_FLOOR_WEIGHT,
    ):
        normalized_mode = str(mode).strip().lower()
        if normalized_mode not in TIMESTEP_SAMPLING_MODES:
            raise ValueError(
                "Timestep sampling mode must be one of: "
                + ", ".join(sorted(TIMESTEP_SAMPLING_MODES))
                + "."
            )
        normalized_schedule = str(schedule).strip().lower()
        if normalized_schedule not in TIMESTEP_SCHEDULE_MODES:
            raise ValueError(
                "Timestep schedule must be one of: "
                + ", ".join(sorted(TIMESTEP_SCHEDULE_MODES))
                + "."
            )
        if not math.isfinite(float(mean)):
            raise ValueError("Logit-normal timestep mean must be finite.")
        if not math.isfinite(float(std)) or float(std) <= 0.0:
            raise ValueError("Logit-normal timestep std must be finite and > 0.")
        mode_scale_f = float(mode_scale)
        if (
            not math.isfinite(mode_scale_f)
            or mode_scale_f < MODE_SHIFT_MIN_SCALE
            or mode_scale_f > MODE_SHIFT_MAX_SCALE
        ):
            raise ValueError(
                "Mode-shift timestep scale must be finite and in "
                f"[{MODE_SHIFT_MIN_SCALE}, {MODE_SHIFT_MAX_SCALE}]."
            )
        if int(num_bins) < 2:
            raise ValueError("Adaptive timestep sampler requires num_bins >= 2.")
        super().__init__(seed=seed, eps=eps)
        self._mode = normalized_mode
        self._mean = float(mean)
        self._std = float(std)
        self._mode_scale = mode_scale_f
        self._stratified = bool(stratified)
        self._schedule = "" if normalized_schedule == "off" else normalized_schedule
        self._progress: float = 0.0
        self._virtual_strata = _DEFAULT_VIRTUAL_STRATA
        self._stratum_cycle: list[int] = []
        self._stratum_index: int = 0
        self._num_bins = int(num_bins)
        self._ema_decay = float(ema_decay)
        self._floor_weight = float(floor_weight)
        self._bin_loss_ema: list[float] = [1.0 for _ in range(self._num_bins)]
        self._bin_counts: list[int] = [0 for _ in range(self._num_bins)]

    @property
    def progress(self) -> float:
        return self._progress

    def set_progress(self, progress: float | None) -> None:
        self._progress = _clamp_progress(progress)

    def adaptive_bin_probabilities(self) -> list[float]:
        """Return normalized per-bin sampling probabilities for ``schedule='adaptive'``."""
        if not any(c > 0 for c in self._bin_counts):
            return [1.0 / self._num_bins for _ in range(self._num_bins)]
        observed = [
            ema for ema, cnt in zip(self._bin_loss_ema, self._bin_counts) if cnt > 0 and math.isfinite(ema) and ema > 0.0
        ]
        baseline = sum(observed) / len(observed) if observed else 1.0
        raw_weights = []
        for ema, cnt in zip(self._bin_loss_ema, self._bin_counts):
            val = ema if (cnt > 0 and math.isfinite(ema) and ema > 0.0) else baseline
            raw_weights.append(val)
        mean_w = sum(raw_weights) / len(raw_weights)
        if mean_w <= 0.0 or not math.isfinite(mean_w):
            return [1.0 / self._num_bins for _ in range(self._num_bins)]
        floor = self._floor_weight
        blended = [
            (1.0 - floor) * (w / mean_w) + floor for w in raw_weights
        ]
        total = sum(blended)
        return [w / total for w in blended]

    def update_loss(self, timesteps: Any, per_sample_loss: Any) -> None:
        """Record per-sample losses into the corresponding timestep EMA bins."""
        if self._schedule != "adaptive":
            return
        if is_torch_tensor(timesteps):
            t_list = [float(v) for v in timesteps.detach().float().reshape(-1).cpu().tolist()]
        elif isinstance(timesteps, (list, tuple)):
            t_list = [float(v) for v in timesteps]
        else:
            t_list = [float(timesteps)]
        if is_torch_tensor(per_sample_loss):
            l_list = [float(v) for v in per_sample_loss.detach().float().reshape(-1).cpu().tolist()]
        elif isinstance(per_sample_loss, (list, tuple)):
            l_list = [float(v) for v in per_sample_loss]
        else:
            l_list = [float(per_sample_loss)]
        if len(t_list) != len(l_list):
            return
        decay = self._ema_decay
        for t_val, loss_val in zip(t_list, l_list):
            if not (math.isfinite(t_val) and math.isfinite(loss_val)) or loss_val < 0.0:
                continue
            clamped_t = max(0.0, min(1.0 - 1e-12, t_val))
            bin_idx = min(self._num_bins - 1, max(0, int(clamped_t * self._num_bins)))
            if self._bin_counts[bin_idx] == 0:
                self._bin_loss_ema[bin_idx] = loss_val
            else:
                self._bin_loss_ema[bin_idx] = (
                    decay * self._bin_loss_ema[bin_idx] + (1.0 - decay) * loss_val
                )
            self._bin_counts[bin_idx] += 1

    def _draw_uniform_unit(self, batch_size: int) -> list[float]:
        b = int(batch_size)
        if b <= 0:
            return []
        if not self._stratified:
            return [self._rng.random() for _ in range(b)]
        if b == 1:
            if self._stratum_index >= len(self._stratum_cycle):
                self._stratum_cycle = list(range(self._virtual_strata))
                self._rng.shuffle(self._stratum_cycle)
                self._stratum_index = 0
            stratum = self._stratum_cycle[self._stratum_index]
            self._stratum_index += 1
            return [(stratum + self._rng.random()) / float(self._virtual_strata)]
        order = list(range(b))
        self._rng.shuffle(order)
        return [(s + self._rng.random()) / float(b) for s in order]

    def _map_base_quantile(self, u: float) -> float:
        u_clamped = max(1e-7, min(1.0 - 1e-7, u))
        if self._mode == "uniform":
            return u_clamped
        if self._mode == "logit_normal":
            z = _STANDARD_NORMAL.inv_cdf(u_clamped)
            return LogitNormalTimestepSampler._sigmoid(z * self._std + self._mean)
        # mode shift
        cosine = math.cos((math.pi / 2.0) * u_clamped)
        return 1.0 - u_clamped - self._mode_scale * (cosine * cosine - 1.0 + u_clamped)

    def _map_adaptive_quantile(self, u: float) -> float:
        probs = self.adaptive_bin_probabilities()
        target = max(0.0, min(1.0 - 1e-12, u))
        cumulative = 0.0
        bin_width = 1.0 / float(self._num_bins)
        for idx, prob in enumerate(probs):
            next_cum = cumulative + prob
            if target < next_cum or idx == self._num_bins - 1:
                local = (target - cumulative) / max(prob, 1e-12)
                local = max(0.0, min(1.0, local))
                return (idx + local) * bin_width
            cumulative = next_cum
        return target

    def _apply_progress_schedule(self, t: float, *, progress: float) -> float:
        if self._schedule not in {"high_to_low", "low_to_high"}:
            return t
        t_safe = max(1e-6, min(1.0 - 1e-6, t))
        logit = math.log(t_safe / (1.0 - t_safe))
        if self._schedule == "high_to_low":
            shift = _PROGRESS_LOGIT_SHIFT_SCALE * (1.0 - 2.0 * progress)
        else:
            shift = _PROGRESS_LOGIT_SHIFT_SCALE * (2.0 * progress - 1.0)
        return LogitNormalTimestepSampler._sigmoid(logit + shift)

    def sample(
        self,
        batch_size: int,
        like=None,
        *,
        progress: float | None = None,
    ):
        effective_progress = (
            self._progress if progress is None else _clamp_progress(progress)
        )
        lo = self._eps
        hi = 1.0 - self._eps
        unit_variates = self._draw_uniform_unit(batch_size)
        values: list[float] = []
        for u in unit_variates:
            if self._schedule == "adaptive":
                raw = self._map_adaptive_quantile(u)
            else:
                raw = self._map_base_quantile(u)
                raw = self._apply_progress_schedule(raw, progress=effective_progress)
            values.append(min(hi, max(lo, raw)))
        if is_torch_tensor(like):
            dtype = like.dtype if like.dtype.is_floating_point else torch.float32
            return torch.tensor(values, dtype=dtype, device=like.device)
        return values

    def state_dict(self) -> dict:
        out = super().state_dict()
        out.update(
            {
                "progress": float(self._progress),
                "stratum_cycle": list(self._stratum_cycle),
                "stratum_index": int(self._stratum_index),
                "bin_loss_ema": [float(v) for v in self._bin_loss_ema],
                "bin_counts": [int(c) for c in self._bin_counts],
            }
        )
        return out

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        if "progress" in state:
            self._progress = _clamp_progress(float(state["progress"]))
        if "stratum_cycle" in state:
            self._stratum_cycle = [int(v) for v in state["stratum_cycle"]]
        if "stratum_index" in state:
            self._stratum_index = int(state["stratum_index"])
        if "bin_loss_ema" in state:
            loaded_ema = [float(v) for v in state["bin_loss_ema"]]
            if len(loaded_ema) != self._num_bins:
                raise ValueError(
                    f"Adaptive timestep checkpoint bin_loss_ema length {len(loaded_ema)} "
                    f"does not match configured num_bins={self._num_bins}."
                )
            self._bin_loss_ema = loaded_ema
        if "bin_counts" in state:
            loaded_counts = [int(c) for c in state["bin_counts"]]
            if len(loaded_counts) != self._num_bins:
                raise ValueError(
                    f"Adaptive timestep checkpoint bin_counts length {len(loaded_counts)} "
                    f"does not match configured num_bins={self._num_bins}."
                )
            self._bin_counts = loaded_counts


def build_timestep_sampler(
    *,
    mode: str,
    seed: int,
    eps: float,
    mean: float = 0.0,
    std: float = 1.0,
    mode_scale: float = 1.29,
    stratified: bool = False,
    schedule: str = "",
) -> TimestepSampler:
    """Construct a configured sampler without changing the uniform default path."""

    normalized = str(mode).strip().lower()
    normalized_schedule = str(schedule).strip().lower()
    if normalized_schedule not in TIMESTEP_SCHEDULE_MODES:
        raise ValueError(
            "Timestep schedule must be one of: "
            + ", ".join(sorted(TIMESTEP_SCHEDULE_MODES))
            + "."
        )
    if bool(stratified) or normalized_schedule not in {"", "off"}:
        return StratifiedScheduledTimestepSampler(
            mode=normalized,
            seed=seed,
            eps=eps,
            mean=mean,
            std=std,
            mode_scale=mode_scale,
            stratified=bool(stratified),
            schedule=normalized_schedule,
        )
    if normalized == "uniform":
        return UniformTimestepSampler(seed=seed, eps=eps)
    if normalized == "logit_normal":
        return LogitNormalTimestepSampler(
            seed=seed,
            eps=eps,
            mean=mean,
            std=std,
        )
    if normalized == "mode":
        return ModeShiftTimestepSampler(
            seed=seed,
            eps=eps,
            scale=mode_scale,
        )
    raise ValueError(
        "Timestep sampling mode must be one of: "
        + ", ".join(sorted(TIMESTEP_SAMPLING_MODES))
        + "."
    )


class NoiseGenerator:
    def __init__(self, seed: int):
        self._rng = random.Random(seed)
        self._torch_generator = None
        if torch is not None:
            self._torch_generator = torch.Generator()
            self._torch_generator.manual_seed(seed)

    def sample(self, batch_size_or_like):
        if is_torch_tensor(batch_size_or_like):
            like = batch_size_or_like
            # Generate on CPU with the seeded generator, then move to target
            # device. torch.Generator only works reliably on CPU.
            noise = torch.randn(
                like.shape,
                generator=self._torch_generator,
                dtype=like.dtype if like.dtype.is_floating_point else torch.float32,
            )
            return noise.to(device=like.device)
        batch_size = int(batch_size_or_like)
        return [self._rng.gauss(0.0, 1.0) for _ in range(batch_size)]

    def state_dict(self) -> dict:
        out = {"python_rng_state": self._rng.getstate()}
        if self._torch_generator is not None and torch is not None:
            out["torch_rng_state"] = self._torch_generator.get_state()
        return out

    def load_state_dict(self, state: dict) -> None:
        py_state = state.get("python_rng_state")
        if py_state is not None:
            self._rng.setstate(py_state)
        torch_state = state.get("torch_rng_state")
        if (
            torch_state is not None
            and self._torch_generator is not None
            and torch is not None
        ):
            self._torch_generator.set_state(torch_state)


__all__ = [
    "MODE_SHIFT_MAX_SCALE",
    "MODE_SHIFT_MIN_SCALE",
    "TIMESTEP_SAMPLING_MODES",
    "TIMESTEP_SCHEDULE_MODES",
    "LogitNormalTimestepSampler",
    "ModeShiftTimestepSampler",
    "NoiseGenerator",
    "StratifiedScheduledTimestepSampler",
    "TimestepSampler",
    "UniformTimestepSampler",
    "build_timestep_sampler",
    "resolve_training_progress",
]
