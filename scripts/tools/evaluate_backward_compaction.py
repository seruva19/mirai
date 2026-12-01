"""Paired synthetic velocity-loss and gradient comparison for sparse backward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from mirai.core.training.objectives.backward_compaction import (
    BackwardCompaction,
    active_backward_compaction,
    compacted_linear,
    select_velocity_tokens,
)


def run(mode: str, fraction: float, source, target, weights):
    x = source.detach().clone().requires_grad_()
    a, b = [value.detach().clone().requires_grad_() for value in weights]
    with active_backward_compaction(BackwardCompaction(mode, fraction)):
        # A dense mixing operation makes the distinction between selected loss
        # positions and input-token gradients visible in the paired comparison.
        mixed = x + x.mean(dim=1, keepdim=True)
        prediction = compacted_linear(compacted_linear(mixed, a), b)
        velocity = prediction.transpose(1, 2)
        if mode == "token_hypothesis":
            velocity = select_velocity_tokens(velocity, fraction)
        loss = (velocity - target).square().mean()
        loss.backward()
    return loss.detach(), (x.grad, a.grad, b.grad)


def relative_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    numerator = (candidate.float() - reference.float()).norm()
    denominator = reference.float().norm().clamp_min(1e-12)
    return float(numerator / denominator)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lrmoe", "token_hypothesis"), default="lrmoe")
    parser.add_argument("--fraction", type=float, default=.5)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    x = torch.randn(2, 16, 8)
    target = torch.randn(2, 6, 16)
    weights = (torch.randn(4, 8), torch.randn(6, 4))
    baseline_loss, baseline_gradients = run("off", 1., x, target, weights)
    candidate_loss, candidate_gradients = run(args.mode, args.fraction, x, target, weights)
    print(json.dumps({
        "mode": args.mode,
        "fraction": args.fraction,
        "seed": args.seed,
        "baseline_velocity_mse": float(baseline_loss),
        "candidate_velocity_mse": float(candidate_loss),
        "relative_gradient_l2_error": {
            name: relative_error(reference, candidate)
            for name, reference, candidate in zip(
                ("input", "factor_a", "factor_b"), baseline_gradients, candidate_gradients
            )
        },
    }, indent=2))


if __name__ == "__main__":
    main()
