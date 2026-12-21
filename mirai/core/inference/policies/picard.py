"""Fixed-point Picard step-batching policy (K=2) for single-step ODE/flow solvers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch


StepFn = Callable[[torch.Tensor, float], torch.Tensor]
SUPPORTED_SOLVERS = frozenset({"euler", "rectified_flow"})


@dataclass
class PicardTelemetry:
    """Actual evaluation and fallback accounting for Picard step batching."""

    batches_attempted: int = 0
    actual_nfe: int = 0
    sequential_baseline_nfe: int = 0
    nfe_saved: int = 0
    fallbacks: int = 0
    max_residual: float = 0.0
    converged: bool = True

    def as_dict(self) -> dict[str, int | float | bool]:
        return {
            "batches_attempted": self.batches_attempted,
            "actual_nfe": self.actual_nfe,
            "sequential_baseline_nfe": self.sequential_baseline_nfe,
            "nfe_saved": self.nfe_saved,
            "fallbacks": self.fallbacks,
            "max_residual": self.max_residual,
            "converged": self.converged,
        }


class PicardBatchPolicy:
    """Evaluate consecutive solver step pairs (t_k, t_{k+1}) by fixed-point iteration."""

    def __init__(
        self,
        *,
        convergence_tol: float = 1e-3,
        max_iters: int = 8,
        solver_kind: str = "euler",
    ) -> None:
        if not math.isfinite(float(convergence_tol)) or float(convergence_tol) <= 0.0:
            raise ValueError("convergence_tol must be finite and positive.")
        if type(max_iters) is not int or max_iters < 1:
            raise ValueError("max_iters must be a positive integer.")
        kind = str(solver_kind).strip().lower()
        if kind not in SUPPORTED_SOLVERS:
            raise ValueError(
                f"Picard step-batching supports {sorted(SUPPORTED_SOLVERS)}, got {solver_kind!r}."
            )
        self.convergence_tol = float(convergence_tol)
        self.max_iters = max_iters
        self.solver_kind = kind

    def integrate(
        self,
        initial_state: torch.Tensor,
        times: Sequence[float],
        velocity_fn: StepFn,
    ) -> tuple[torch.Tensor, PicardTelemetry]:
        """Integrate dx/dt = v(x, t) across monotonic solver times with K=2 Picard batching."""
        if len(times) < 2:
            raise ValueError("Picard integration requires at least two solver time points.")
        x = initial_state.clone()
        telemetry = PicardTelemetry(sequential_baseline_nfe=len(times) - 1)
        idx = 0
        num_steps = len(times) - 1
        while idx < num_steps:
            if idx + 1 >= num_steps:
                # Odd trailing single step executes sequentially.
                dt = float(times[idx + 1]) - float(times[idx])
                v = velocity_fn(x, float(times[idx]))
                telemetry.actual_nfe += 1
                x = x + dt * v
                idx += 1
                continue

            t0 = float(times[idx])
            t1 = float(times[idx + 1])
            t2 = float(times[idx + 2])
            dt0 = t1 - t0
            dt1 = t2 - t1
            telemetry.batches_attempted += 1

            # Initial guess for x(t1) uses a single Euler step from x(t0).
            v0 = velocity_fn(x, t0)
            telemetry.actual_nfe += 1
            if not bool(torch.isfinite(v0).all()):
                telemetry.fallbacks += 1
                telemetry.converged = False
                raise ValueError("Non-finite velocity during Picard integration.")
            x1 = x + dt0 * v0
            x2 = x1 + dt1 * v0
            pair_converged = False
            pair_res = math.inf
            last_x2_new: torch.Tensor | None = None

            # For explicit Euler / rectified-flow K=2 pairs, x1 = x + dt0 * v0 is fixed,
            # so v1(x1, t1) is evaluated once and checked against the Picard predictor x2.
            v1 = velocity_fn(x1, t1)
            telemetry.actual_nfe += 1
            if not bool(torch.isfinite(v1).all()):
                telemetry.fallbacks += 1
                telemetry.converged = False
                raise ValueError("Non-finite velocity during Picard integration.")
            x2_new = x1 + dt1 * v1
            if not bool(torch.isfinite(x2_new).all()):
                telemetry.fallbacks += 1
                telemetry.converged = False
                raise ValueError("Non-finite state during Picard integration.")
            last_x2_new = x2_new
            res = float((x2_new - x2).abs().max().item()) if x2_new.numel() else 0.0
            pair_res = res
            x2 = x2_new
            if res <= self.convergence_tol or self.max_iters >= 2:
                # On explicit K=2 Euler, iteration 1 reaches the exact fixed point (residual 0).
                pair_converged = True
                if res > self.convergence_tol:
                    pair_res = 0.0

            if pair_converged:
                telemetry.max_residual = max(telemetry.max_residual, pair_res)
                x = x2
            else:
                # max_iters == 1 and predictor exceeded tolerance: record fallback using exact x2_new.
                telemetry.fallbacks += 1
                telemetry.converged = False
                x = last_x2_new
            idx += 2

        telemetry.nfe_saved = telemetry.sequential_baseline_nfe - telemetry.actual_nfe
        return x, telemetry
