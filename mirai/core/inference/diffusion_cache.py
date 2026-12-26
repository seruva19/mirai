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
        self._steps = None
        self._visits = 0
        self._begin = 0
        self.reused = 0
        self.computed = 0
        self.invalidated = 0

    def lookup(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...] | None:
        self._visits += 1
        if self._steps is not None and self._visits >= self._steps:
            self.invalidate()
        return self._lookup(inputs, chunked=False)

    def set_schedule(self, effective_steps: int, original_begin_index: int = 0) -> None:
        if effective_steps < 1 or original_begin_index < 0:
            raise ValueError("Invalid prediction cache schedule.")
        self._steps = effective_steps
        self._begin = original_begin_index

    def _lookup(self, inputs, *, chunked):
        if self._prediction is None:
            return None
        compatible = len(inputs) == len(self._inputs) and all(
            (new.shape, new.dtype, new.device) == (old.shape, old.dtype, old.device)
            for new, old in zip(inputs, self._inputs)
        )
        if compatible and self._span < self.max_reuse:
            distances = []
            probes = len(inputs) - int(len(inputs) > 1 and inputs[-1].numel() == 1)
            for new, old in zip(inputs[:probes], self._inputs[:probes], strict=True):
                if new.numel():
                    if chunked and new.numel() > 2**20:
                        rows = max(1, 2**20 // new[0].numel())
                        error = new.new_zeros((), dtype=torch.float32)
                        scale = torch.zeros_like(error)
                        for a, b in zip(new.split(rows), old.split(rows), strict=True):
                            base = b.float()
                            error.add_((a.float() - base).abs_().sum())
                            scale.add_(base.abs().sum())
                        distances.append(error / scale.clamp_min(1e-6 * new.numel()))
                        continue
                    anchor = old.float()
                    distances.append((new.float() - anchor).abs().mean() / anchor.abs().mean().clamp_min(1e-6))
            if distances:
                within_threshold = torch.stack(distances).amax() <= self.threshold
                if probes < len(inputs):
                    finite = torch.isfinite(inputs[-1]).all() & torch.isfinite(self._inputs[-1]).all()
                    if finite.is_cuda and finite.device != within_threshold.device:
                        within_threshold = within_threshold.to(finite.device, non_blocking=True)
                    within_threshold = within_threshold & finite
                if bool(within_threshold):
                    self._span += 1
                    self.reused += 1
                    return tuple(value.clone() for value in self._prediction)
        self.invalidated += 1
        self._inputs = ()
        self._prediction = None
        return None

    def store(self, inputs: tuple[torch.Tensor, ...], prediction: tuple[torch.Tensor, ...]) -> None:
        self._store_owned(tuple(value.detach().clone() for value in inputs),
                          tuple(value.detach().clone() for value in prediction))

    def _store_owned(self, inputs, prediction):
        self._inputs = inputs
        self._prediction = prediction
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


class BlockResidualReplay:
    """Clip-local, inference-only reuse of a contiguous block range."""

    def __init__(self, cache, layer_range, *, layers, steps):
        self.start, self.stop, capacity_mib = layer_range
        if type(cache) is not DiffusionPredictionCache or not 0 <= self.start < self.stop <= layers:
            raise ValueError("Block residual replay needs a fixed diffusion threshold and valid layer range.")
        self.capacity = capacity_mib << 20
        self.cache = cache
        self.steps = steps
        self.index = 0
        self.time = self.anchor = None

    def __enter__(self):
        self.index = 0
        self.cache.invalidate()
        return self

    def __exit__(self, *_):
        self.time = self.anchor = None
        self.cache.invalidate()

    def begin_step(self, timestep):
        if not torch.is_inference_mode_enabled():
            raise RuntimeError("Block residual replay requires inference mode.")
        self.index += 1
        self.time = timestep.reshape(-1)
        if self.index >= self.steps:
            self.cache.invalidate()

    def lookup(self, hidden):
        if not torch.is_inference_mode_enabled() or self.time is None:
            raise RuntimeError("Block residual replay requires an active inference step.")
        if hidden.nbytes * 2 + self.time.nbytes > self.capacity:
            raise MemoryError("Block residual anchor and delta exceed the configured cache capacity.")
        self.time = self.time.to(hidden.device)
        result = self.cache._lookup((hidden, self.time), chunked=True)
        if result is not None:
            return result[0].add_(hidden)
        if self.index < self.steps:
            self.anchor = hidden.clone()
        return None

    def finish(self, hidden):
        if self.anchor is not None:
            self.cache._store_owned((self.anchor, self.time.clone()), (hidden - self.anchor,))
            self.anchor = None
        elif self.index >= self.steps:
            self.cache.computed += 1


def residual_cache_range(value):
    """Validate a half-open layer range with a positive persistent storage cap."""
    if value is None:
        return None
    if (not isinstance(value, (tuple, list)) or len(value) != 3 or any(type(v) is not int for v in value)
            or not 0 <= value[0] < value[1] or value[2] <= 0):
        raise ValueError("block_residual_cache requires [first_layer, exclusive_stop, capacity_mib].")
    return tuple(value)


class AdaptivePredictionCache(DiffusionPredictionCache):
    """ACID thresholds on input drift with optional first-order TaylorSeer prediction.

    https://arxiv.org/abs/2607.12358 (Algorithm 1), https://arxiv.org/abs/2503.06923.
    The final input is the scalar solver time. Only full evaluations form the secant.
    """

    def __init__(
        self, *, threshold: float, max_reuse: int, steps: int, stable_threshold: float = 0.0,
        stability_delta: float = 0.0, linear_forecast: bool = False, forecast_order: int = 1,
    ) -> None:
        super().__init__(threshold=threshold, max_reuse=max_reuse)
        if type(steps) is not int or steps < 1:
            raise ValueError("Adaptive diffusion caching requires a positive step count.")
        if type(forecast_order) is not int or forecast_order not in (1, 2, 3):
            raise ValueError("Adaptive diffusion forecast_order must be 1, 2, or 3.")
        if forecast_order > 1 and not linear_forecast:
            raise ValueError("Higher-order forecasting requires linear_forecast=True.")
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
        self._forecast_order = forecast_order
        self._previous: tuple[torch.Tensor, ...] | None = None
        self._previous_time: float | None = None
        self._anchor_time: float | None = None
        self._last_time: float | None = None
        self._history: list[tuple[float, tuple[torch.Tensor, ...]]] = []
        self._signal: float | None = None
        self._drift = 0.0
        self._visits = self._stable = self._forecasts = 0

    def invalidate(self) -> None:
        super().invalidate()
        self._previous = self._previous_time = self._anchor_time = self._last_time = self._signal = None
        self._history.clear()
        self._drift = 0.0

    @staticmethod
    def _lagrange_extrapolate(
        history: list[tuple[float, tuple[torch.Tensor, ...]]],
        target_time: float,
    ) -> tuple[torch.Tensor, ...] | None:
        n = len(history)
        if n < 2:
            return None
        times = [item[0] for item in history]
        # Require strictly monotonic solver times with non-zero spacing.
        diffs = [times[i + 1] - times[i] for i in range(n - 1)]
        if not (all(d > 0.0 for d in diffs) or all(d < 0.0 for d in diffs)):
            return None
        if not math.isfinite(target_time):
            return None
        weights: list[float] = []
        for i in range(n):
            num = 1.0
            den = 1.0
            ti = times[i]
            for j in range(n):
                if i == j:
                    continue
                tj = times[j]
                if ti == tj:
                    return None
                num *= target_time - tj
                den *= ti - tj
            if den == 0.0:
                return None
            coeff = num / den
            if not math.isfinite(coeff):
                return None
            weights.append(coeff)
        num_outputs = len(history[0][1])
        out: list[torch.Tensor] = []
        for k in range(num_outputs):
            acc = torch.zeros_like(history[-1][1][k], dtype=torch.float32)
            for w, (_t, preds) in zip(weights, history, strict=True):
                acc.add_(preds[k].float(), alpha=w)
            if not bool(torch.isfinite(acc).all()):
                return None
            casted = acc.to(dtype=history[-1][1][k].dtype)
            if not bool(torch.isfinite(casted).all()):
                return None
            out.append(casted)
        return tuple(out)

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
        for x, old in zip(inputs[:-1], self._inputs[:-1], strict=True):
            if x.numel():
                anchor = old.float()
                distances.append((x.float() - anchor).abs().mean() / anchor.abs().mean().clamp_min(1e-6))
        if not distances:
            self.invalidate()
            return None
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
            last_time = self._anchor_time if self._last_time is None else self._last_time
            step_ratio = (time - last_time) / interval if interval else 0.0
            reuse = reuse and 0.0 < ratio <= 1.0 + 1e-6 and step_ratio > 0.0
        if not reuse:
            return None
        if self._linear and self._forecast_order > 1:
            extrap = self._lagrange_extrapolate(self._history, time)
            if extrap is None:
                return None
            self._span += 1
            self.reused += 1
            if self._high:
                self._inputs = tuple(x.detach().clone() for x in inputs)
            self._last_time = time
            self._forecasts += 1
            return extrap
        self._span += 1
        self.reused += 1
        if self._high:
            self._inputs = tuple(x.detach().clone() for x in inputs)
        if self._linear and self._previous is not None:
            self._last_time = time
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
                self._history.clear()
            self._previous = self._prediction
            self._previous_time = self._anchor_time
            self._anchor_time = float(inputs[-1].item())
            self._last_time = self._anchor_time
            if self._forecast_order > 1:
                cloned = tuple(v.detach().clone() for v in prediction)
                if self._history and len(self._history) >= 2:
                    prev_dir = self._history[-1][0] - self._history[-2][0]
                    cur_dir = self._anchor_time - self._history[-1][0]
                    if cur_dir == 0.0 or (prev_dir > 0.0) != (cur_dir > 0.0):
                        self._history.clear()
                elif self._history and self._anchor_time == self._history[-1][0]:
                    self._history.clear()
                self._history.append((self._anchor_time, cloned))
                max_len = self._forecast_order + 1
                if len(self._history) > max_len:
                    self._history = self._history[-max_len:]
        if self._linear and self._forecast_order > 1:
            self._store_owned(tuple(x.detach().clone() for x in inputs), cloned)
        else:
            super().store(inputs, prediction)
        self._drift = 0.0

    def snapshot(self) -> dict[str, int]:
        return {**super().snapshot(), "stable_steps": self._stable, "forecasted": self._forecasts}


class _AccumulatedPredictionCache(DiffusionPredictionCache):
    """One lookup per solver step. Only dense evaluations reset the error budget."""

    def __init__(self, *, threshold, max_reuse, steps, retention_steps=1):
        super().__init__(threshold=threshold, max_reuse=max_reuse)
        if type(steps) is not int or steps < 1 or type(retention_steps) is not int or retention_steps < 1:
            raise ValueError("Cache steps and retention_steps must be positive integers.")
        self.set_schedule(steps)
        self.retention = retention_steps
        self.visits = self.longest = 0
        self.accumulated = self.total = 0.

    def invalidate(self):
        super().invalidate()
        self.accumulated = 0.

    def store(self, inputs, prediction):
        super().store(inputs, prediction)
        self.accumulated = 0.

    def _on_hit(self, inputs):
        pass

    def _error(self, inputs):
        raise NotImplementedError

    def lookup(self, inputs):
        step = self.visits
        self.visits += 1
        if self._prediction is None:
            return None
        if len(inputs) != len(self._inputs) or any(
            (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device)
            for a, b in zip(inputs, self._inputs)
        ):
            self.invalidate()
            return None
        if self.retention <= step < self._steps - self.retention and self._span < self.max_reuse:
            error = self._error(inputs)
            if math.isfinite(error):
                self.accumulated += error
                self.total += error
                if self.accumulated < self.threshold:
                    self._span += 1
                    self._on_hit(inputs)
                    self.longest = max(self.longest, self._span)
                    self.reused += 1
                    return tuple(value.clone() for value in self._prediction)
        self.invalidated += 1
        self._prediction = None
        self._inputs = ()
        return None

    def snapshot(self):
        return {**super().snapshot(), "hits": self.reused, "misses": self.visits - self.reused,
                "accumulated_resets": self.computed, "max_consecutive_skips": self.longest}


class TeaCachePredictionCache(_AccumulatedPredictionCache):
    """TeaCache (arXiv:2411.19108) using the supplied input and timestep probes."""

    def __init__(self, *, coefficients: tuple[float, ...] = (1., 0.), **kwargs):
        super().__init__(**kwargs)
        if not coefficients or any(type(c) not in (int, float) or not math.isfinite(c) for c in coefficients):
            raise ValueError("TeaCache requires finite polynomial coefficients.")
        self.coefficients = tuple(coefficients)

    def _error(self, inputs):
        delta = scale = 0.
        for new, old in zip(inputs, self._inputs, strict=True):
            delta += (new.float() - old.float()).abs().sum()
            scale += old.float().abs().sum()
        drift = float(delta / scale.clamp_min(1e-8))
        if not math.isfinite(drift):
            return math.inf
        value = 0.
        for coefficient in self.coefficients:
            value = value * drift + coefficient
        return value

    def _on_hit(self, inputs):
        self._inputs = tuple(v.detach().clone() for v in inputs)

    def snapshot(self):
        return {**super().snapshot(), "accumulated_rel_l1": self.accumulated, "rescaled_drift_sum": self.total}


class MagCachePredictionCache(_AccumulatedPredictionCache):
    """MagCache (Zehong-Ma/MagCache), with optional online prediction norms."""

    def __init__(self, *, mag_ratios: tuple[float, ...] = (), **kwargs):
        super().__init__(**kwargs)
        if (mag_ratios and len(mag_ratios) not in (self._steps, self._steps - 1)) or any(
            type(r) not in (int, float) or not math.isfinite(r) or r < 0 for r in mag_ratios
        ):
            raise ValueError("MagCache requires a finite nonnegative ratio per step or transition.")
        self.ratios = tuple(mag_ratios)
        self._norm = self._ratio = self._norm_step = None

    def invalidate(self):
        super().invalidate()
        self._norm = self._ratio = self._norm_step = None

    def store(self, inputs, prediction):
        if not self.ratios:
            norm = math.sqrt(sum(float(v.float().square().sum()) for v in prediction))
            gap = max(1, self.visits - self._norm_step) if self._norm_step is not None else 1
            self._ratio = (norm / self._norm) ** (1. / gap) if self._norm else None
            self._norm_step = self.visits
            self._norm = norm
        super().store(inputs, prediction)

    def _error(self, inputs):
        if not all(bool(torch.isfinite(v).all()) for v in inputs):
            return math.inf
        step = self._begin + self.visits - 1
        transition = len(self.ratios) == self._steps + self._begin - 1
        ratio = self.ratios[step - transition] if self.ratios else self._ratio
        return math.inf if ratio is None else abs(1. - ratio)

    def snapshot(self):
        return {**super().snapshot(), "err_accum": self.accumulated, "magnitude_error_sum": self.total}


def build_prediction_cache(config, steps: int) -> DiffusionPredictionCache:
    mode = getattr(config, "diffusion_cache_mode", "auto")
    common = dict(threshold=config.diffusion_cache_threshold, max_reuse=config.diffusion_cache_max_reuse)
    retention = getattr(config, "diffusion_cache_retention_steps", 1)
    if mode == "teacache":
        return TeaCachePredictionCache(**common, steps=steps, retention_steps=retention,
                                       coefficients=config.diffusion_cache_teacache_coefficients)
    if mode == "magcache":
        return MagCachePredictionCache(**common, steps=steps, retention_steps=retention,
                                       mag_ratios=config.diffusion_cache_magcache_ratios)
    high = getattr(config, "diffusion_cache_stable_threshold", 0.)
    forecast = mode == "taylorseer" or getattr(config, "diffusion_cache_linear_forecast", False)
    if high or forecast:
        return AdaptivePredictionCache(
            **common, steps=steps, stable_threshold=high, linear_forecast=forecast,
            stability_delta=getattr(config, "diffusion_cache_stability_delta", 0.),
            forecast_order=getattr(config, "diffusion_cache_forecast_order", 1),
        )
    cache = DiffusionPredictionCache(**common)
    cache.set_schedule(steps)
    return cache
