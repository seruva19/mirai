"""Bounded timestep prediction reuse for one denoising run."""

from __future__ import annotations

import math

import torch


class DiffusionPredictionCache:
    """Reuse the latest prediction when inputs stay close to its anchor."""

    def __init__(self, *, threshold: float, max_reuse: int) -> None:
        if not math.isfinite(threshold) or threshold <= 0 or type(max_reuse) is not int or max_reuse < 1:
            raise ValueError("Diffusion caching requires a finite positive threshold and reuse limit.")
        self.threshold = threshold
        self.max_reuse = max_reuse
        self._inputs: tuple[torch.Tensor, ...] = ()
        self._prediction: tuple[torch.Tensor, ...] | None = None
        self._span = 0
        self.reused = 0
        self.computed = 0
        self.invalidated = 0

    def lookup(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...] | None:
        if self._prediction is None:
            return None
        compatible = len(inputs) == len(self._inputs) and all(
            (new.shape, new.dtype, new.device) == (old.shape, old.dtype, old.device)
            for new, old in zip(inputs, self._inputs)
        )
        if compatible and self._span < self.max_reuse:
            distances = []
            for new, old in zip(inputs, self._inputs, strict=True):
                if new.numel():
                    anchor = old.float()
                    distances.append((new.float() - anchor).abs().mean() / anchor.abs().mean().clamp_min(1e-6))
            if distances and bool(torch.stack(distances).amax() <= self.threshold):
                self._span += 1
                self.reused += 1
                return tuple(value.clone() for value in self._prediction)
        self.invalidated += 1
        self._inputs = ()
        self._prediction = None
        return None

    def store(self, inputs: tuple[torch.Tensor, ...], prediction: tuple[torch.Tensor, ...]) -> None:
        self._inputs = tuple(value.detach().clone() for value in inputs)
        self._prediction = tuple(value.detach().clone() for value in prediction)
        self._span = 0
        self.computed += 1

    def invalidate(self) -> None:
        """Discard an anchor before a separately requested dense refresh."""
        if self._prediction is not None:
            self.invalidated += 1
        self._inputs = ()
        self._prediction = None
        self._span = 0

    def snapshot(self) -> dict[str, int]:
        return {"reused": self.reused, "computed": self.computed, "invalidated": self.invalidated}


class AdaptivePredictionCache(DiffusionPredictionCache):
    """ACID thresholds on input drift with optional first-order TaylorSeer prediction.

    https://arxiv.org/abs/2607.12358 (Algorithm 1), https://arxiv.org/abs/2503.06923.
    The final input is the scalar solver time. Only full evaluations form the secant.
    """

    def __init__(
        self, *, threshold: float, max_reuse: int, steps: int, stable_threshold: float = 0.0,
        stability_delta: float = 0.0, linear_forecast: bool = False,
    ) -> None:
        super().__init__(threshold=threshold, max_reuse=max_reuse)
        if type(steps) is not int or steps < 1:
            raise ValueError("Adaptive diffusion caching requires a positive step count.")
        if type(linear_forecast) is not bool or not (stable_threshold or linear_forecast):
            raise ValueError("Enable adaptive thresholds or linear forecasting.")
        if not math.isfinite(stable_threshold) or (stable_threshold and stable_threshold <= threshold):
            raise ValueError("The stable threshold must be finite and exceed the base threshold.")
        if not 0 <= stability_delta < math.inf or (stability_delta and not stable_threshold):
            raise ValueError("Invalid diffusion cache stability delta.")
        self._steps = steps
        self._high = stable_threshold
        self._delta = stability_delta
        self._linear = linear_forecast
        self._previous: tuple[torch.Tensor, ...] | None = None
        self._previous_time: float | None = None
        self._anchor_time: float | None = None
        self._signal: float | None = None
        self._drift = 0.0
        self._visits = self._stable = self._forecasts = 0

    def invalidate(self) -> None:
        super().invalidate()
        self._previous = self._previous_time = self._anchor_time = self._signal = None
        self._drift = 0.0

    def lookup(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...] | None:
        self._visits += 1
        if len(inputs) < 2 or inputs[-1].numel() != 1:
            raise ValueError("Adaptive diffusion caching requires a single solver time per prediction.")
        if self._prediction is None:
            return None
        if self._visits >= self._steps or len(inputs) != len(self._inputs) or any(
            (x.shape, x.dtype, x.device) != (old.shape, old.dtype, old.device)
            for x, old in zip(inputs, self._inputs)
        ):
            self.invalidate()
            return None
        distances = []
        for x, old in zip(inputs, self._inputs, strict=True):
            if x.numel():
                anchor = old.float()
                distances.append((x.float() - anchor).abs().mean() / anchor.abs().mean().clamp_min(1e-6))
        signal, time = torch.stack((torch.stack(distances).amax(), inputs[-1].float().reshape(()))).tolist()
        if not math.isfinite(signal) or not math.isfinite(time):
            self.invalidate()
            return None
        stable = bool(self._high and self._signal is not None and abs(signal - self._signal) <= self._delta)
        self._stable += int(stable)
        self._signal = signal
        self._drift = self._drift + signal if self._high else signal
        reuse = self._span < self.max_reuse and self._drift <= (self._high if stable else self.threshold)
        if self._linear:
            if self._previous_time is None or self._anchor_time is None or self._previous is None:
                return None
            interval = self._anchor_time - self._previous_time
            ratio = (time - self._anchor_time) / interval if interval else 0.0
            reuse = reuse and 0.0 < ratio <= 1.0
        if not reuse:
            return None
        self._span += 1
        self.reused += 1
        if self._high:
            self._inputs = tuple(x.detach().clone() for x in inputs)
        if self._linear and self._previous is not None:
            self._forecasts += 1
            return tuple(
                torch.lerp(now.float(), before.float(), -ratio).to(now.dtype)
                for now, before in zip(self._prediction, self._previous, strict=True)
            )
        return tuple(value.clone() for value in self._prediction)

    def store(self, inputs: tuple[torch.Tensor, ...], prediction: tuple[torch.Tensor, ...]) -> None:
        if self._prediction is not None:
            self.invalidated += 1
        if self._linear:
            if self._prediction is not None and (
                len(prediction) != len(self._prediction) or any(
                    (a.shape, a.device, a.dtype) != (b.shape, b.device, b.dtype)
                    for a, b in zip(prediction, self._prediction)
                )
            ):
                self._prediction = None
            self._previous = self._prediction
            self._previous_time = self._anchor_time
            self._anchor_time = float(inputs[-1].item())
        super().store(inputs, prediction)
        self._drift = 0.0

    def snapshot(self) -> dict[str, int]:
        return {**super().snapshot(), "stable_steps": self._stable, "forecasted": self._forecasts}
