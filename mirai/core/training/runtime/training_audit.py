"""Reusable 2-step LoRA-A/B training auditor, immutability, routing & autocast gates."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Iterator

import torch
from torch import nn


@dataclass(frozen=True)
class FrozenTensorDigest:
    """Immutable identity & content snapshot of a frozen weight/packed buffer."""

    name: str
    sha256: str
    data_ptr: int
    version: int
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class LoRAStepGradSummary:
    step: int
    lora_a_total: int
    lora_a_zero_or_none: int
    lora_a_nonzero_finite: int
    lora_b_total: int
    lora_b_nonzero_finite: int
    nonfinite_names: tuple[str, ...] = ()
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class AutocastViolation:
    module_name: str
    module_type: str
    observed_dtype: str
    expected_dtype: str


@dataclass(frozen=True)
class TwoStepAuditReport:
    passed: bool
    step1: LoRAStepGradSummary
    step2: LoRAStepGradSummary
    frozen_checked: int
    immutability_violations: tuple[str, ...] = ()
    routing_violations: tuple[str, ...] = ()
    autocast_violations: tuple[AutocastViolation, ...] = ()

    @property
    def all_violations(self) -> tuple[str, ...]:
        items: list[str] = []
        items.extend(self.step1.violations)
        items.extend(self.step2.violations)
        items.extend(self.immutability_violations)
        items.extend(self.routing_violations)
        items.extend(
            f"autocast_fp32_promotion:{v.module_name}({v.module_type}):"
            f"got={v.observed_dtype},expected={v.expected_dtype}"
            for v in self.autocast_violations
        )
        return tuple(items)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    detached = tensor.detach()
    if detached.numel() == 0:
        return hashlib.sha256(b"").hexdigest()
    cpu_contig = detached.to(device="cpu").contiguous().reshape(-1)
    raw = cpu_contig.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def snapshot_frozen_weights(
    model: nn.Module,
    *,
    include_buffers: bool = True,
    exclude_name_substrings: Sequence[str] = ("_step", "running_", "num_batches_tracked"),
) -> dict[str, FrozenTensorDigest]:
    """Capture SHA-256, data_ptr, and autograd _version of every frozen parameter/buffer."""
    digests: dict[str, FrozenTensorDigest] = {}
    excluded = tuple(str(s).lower() for s in exclude_name_substrings)
    for name, param in model.named_parameters():
        if param.requires_grad:
            continue
        if any(token in name.lower() for token in excluded):
            continue
        digests[f"param:{name}"] = FrozenTensorDigest(
            name=f"param:{name}",
            sha256=_tensor_sha256(param),
            data_ptr=int(param.data_ptr()),
            version=int(param._version),
            shape=tuple(int(d) for d in param.shape),
            dtype=str(param.dtype),
        )
    if include_buffers:
        for name, buf in model.named_buffers():
            if buf is None or any(token in name.lower() for token in excluded):
                continue
            digests[f"buffer:{name}"] = FrozenTensorDigest(
                name=f"buffer:{name}",
                sha256=_tensor_sha256(buf),
                data_ptr=int(buf.data_ptr()),
                version=int(buf._version),
                shape=tuple(int(d) for d in buf.shape),
                dtype=str(buf.dtype),
            )
    return digests


def verify_frozen_weights_unchanged(
    model: nn.Module,
    before: dict[str, FrozenTensorDigest],
    *,
    include_buffers: bool = True,
    exclude_name_substrings: Sequence[str] = ("_step", "running_", "num_batches_tracked"),
) -> tuple[str, ...]:
    """Compare current frozen parameters/buffers against an earlier snapshot."""
    after = snapshot_frozen_weights(
        model,
        include_buffers=include_buffers,
        exclude_name_substrings=exclude_name_substrings,
    )
    violations: list[str] = []
    for name, prev in before.items():
        curr = after.get(name)
        if curr is None:
            violations.append(f"frozen_missing:{name}")
            continue
        if curr.data_ptr != prev.data_ptr:
            violations.append(f"frozen_data_ptr_changed:{name}")
        if curr.version != prev.version:
            violations.append(
                f"frozen_version_changed:{name}:before={prev.version},after={curr.version}"
            )
        if curr.sha256 != prev.sha256:
            violations.append(f"frozen_sha256_changed:{name}")
    return tuple(violations)


def verify_tie_aware_routing_parity(
    forward_routes: Sequence[tuple[torch.Tensor, torch.Tensor]],
    replay_routes: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    weight_atol: float = 1e-6,
) -> tuple[str, ...]:
    """Verify exact tie-aware expert index parity and weight agreement across replay."""
    violations: list[str] = []
    if len(forward_routes) != len(replay_routes):
        return (
            f"routing_count_mismatch:forward={len(forward_routes)},replay={len(replay_routes)}",
        )
    for layer_idx, ((f_idx, f_w), (r_idx, r_w)) in enumerate(
        zip(forward_routes, replay_routes, strict=True)
    ):
        if f_idx.shape != r_idx.shape or not torch.equal(f_idx.detach().cpu(), r_idx.detach().cpu()):
            violations.append(f"routing_index_mismatch:layer={layer_idx}")
        if f_w.shape != r_w.shape:
            violations.append(f"routing_weight_shape_mismatch:layer={layer_idx}")
        else:
            f_finite = bool(torch.isfinite(f_w).all().item())
            r_finite = bool(torch.isfinite(r_w).all().item())
            max_diff = float((f_w.detach().float().cpu() - r_w.detach().float().cpu()).abs().max().item()) if f_w.numel() else 0.0
            if not f_finite or not r_finite or not math.isfinite(max_diff) or max_diff > float(weight_atol):
                violations.append(
                    f"routing_weight_mismatch:layer={layer_idx}:max_diff={max_diff:.3e}"
                )
    return tuple(violations)


@contextmanager
def autocast_dtype_gate(
    model: nn.Module,
    *,
    expected_dtype: torch.dtype = torch.bfloat16,
    watched_types: tuple[type[nn.Module], ...] = (nn.Linear,),
    allowlist_name_substrings: Sequence[str] = ("norm", "router", "gate", "embed", "head"),
) -> Iterator[list[AutocastViolation]]:
    """Detect accidental FP32 promotion on hot linear/MoE modules under BF16 autocast."""
    violations: list[AutocastViolation] = []
    handles: list[Any] = []
    allow = tuple(token.lower() for token in allowlist_name_substrings)

    def _make_hook(mod_name: str, mod_type: str):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            tensors: list[torch.Tensor] = []
            if isinstance(out, torch.Tensor):
                tensors.append(out)
            elif isinstance(out, (tuple, list)):
                tensors.extend(item for item in out if isinstance(item, torch.Tensor))
            for tensor in tensors:
                if tensor.is_floating_point() and tensor.numel() > 0 and tensor.dtype == torch.float32:
                    if expected_dtype != torch.float32:
                        violations.append(
                            AutocastViolation(
                                module_name=mod_name,
                                module_type=mod_type,
                                observed_dtype=str(tensor.dtype),
                                expected_dtype=str(expected_dtype),
                            )
                        )
                        return

        return _hook

    for name, module in model.named_modules():
        if not isinstance(module, watched_types):
            continue
        if any(token in name.lower() for token in allow):
            continue
        handles.append(module.register_forward_hook(_make_hook(name, type(module).__name__)))
    try:
        yield violations
    finally:
        for handle in handles:
            handle.remove()


def _collect_lora_ab_params(
    model: nn.Module,
    *,
    target_lora_names: Iterable[str] | None = None,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    allowed = None if target_lora_names is None else set(target_lora_names)
    a_params: list[tuple[str, nn.Parameter]] = []
    b_params: list[tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if allowed is not None and name not in allowed:
            continue
        low = name.lower()
        if low.endswith("lora_a") or ".lora_a." in low or low.endswith("lora_a.weight"):
            a_params.append((name, param))
        elif low.endswith("lora_b") or ".lora_b." in low or low.endswith("lora_b.weight"):
            b_params.append((name, param))
    return a_params, b_params


def _evaluate_step_grads(
    *,
    step: int,
    a_params: Sequence[tuple[str, nn.Parameter]],
    b_params: Sequence[tuple[str, nn.Parameter]],
    expect_a_zero_on_step1: bool,
) -> LoRAStepGradSummary:
    violations: list[str] = []
    nonfinite: list[str] = []
    a_zero_or_none = 0
    a_nonzero_finite = 0
    b_nonzero_finite = 0

    for name, param in a_params:
        g = param.grad
        if g is None:
            a_zero_or_none += 1
            if step == 2:
                violations.append(f"step2_lora_a_grad_none:{name}")
            continue
        if not torch.isfinite(g).all():
            nonfinite.append(name)
            violations.append(f"step{step}_lora_a_nonfinite:{name}")
            continue
        max_abs = float(g.detach().abs().max().item()) if g.numel() else 0.0
        if max_abs == 0.0:
            a_zero_or_none += 1
            if step == 2:
                violations.append(f"step2_lora_a_grad_zero:{name}")
        else:
            a_nonzero_finite += 1
            if step == 1 and expect_a_zero_on_step1:
                violations.append(f"step1_lora_a_nonzero_with_zero_b:{name}:max={max_abs:.3e}")

    for name, param in b_params:
        g = param.grad
        if g is None:
            violations.append(f"step{step}_lora_b_grad_none:{name}")
            continue
        if not torch.isfinite(g).all():
            nonfinite.append(name)
            violations.append(f"step{step}_lora_b_nonfinite:{name}")
            continue
        max_abs = float(g.detach().abs().max().item()) if g.numel() else 0.0
        if max_abs == 0.0:
            violations.append(f"step{step}_lora_b_grad_zero:{name}")
        else:
            b_nonzero_finite += 1

    if not a_params or not b_params:
        violations.append(f"step{step}_missing_lora_ab_targets:a={len(a_params)},b={len(b_params)}")

    return LoRAStepGradSummary(
        step=step,
        lora_a_total=len(a_params),
        lora_a_zero_or_none=a_zero_or_none,
        lora_a_nonzero_finite=a_nonzero_finite,
        lora_b_total=len(b_params),
        lora_b_nonzero_finite=b_nonzero_finite,
        nonfinite_names=tuple(nonfinite),
        violations=tuple(violations),
    )


@dataclass
class TwoStepTrainingAuditor:
    """End-to-end 2-step LoRA-A/B, immutability, routing parity, and autocast gate."""

    expected_autocast_dtype: torch.dtype | None = torch.bfloat16
    watched_autocast_types: tuple[type[nn.Module], ...] = (nn.Linear,)
    allowlist_autocast_substrings: tuple[str, ...] = (
        "norm",
        "router",
        "gate",
        "embed",
        "head",
    )
    expect_a_zero_on_step1: bool = True
    include_buffers: bool = True
    _last_report: TwoStepAuditReport | None = field(default=None, init=False, repr=False)

    def run(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable[[int], torch.Tensor],
        *,
        target_lora_names: Iterable[str] | None = None,
        route_collector: Callable[[int], tuple[Sequence[tuple[torch.Tensor, torch.Tensor]], Sequence[tuple[torch.Tensor, torch.Tensor]]]] | None = None,
        autocast_device_type: str | None = None,
    ) -> TwoStepAuditReport:
        a_params, b_params = _collect_lora_ab_params(model, target_lora_names=target_lora_names)
        frozen_before = snapshot_frozen_weights(model, include_buffers=self.include_buffers)
        routing_violations: list[str] = []
        autocast_violations: list[AutocastViolation] = []
        step_summaries: list[LoRAStepGradSummary] = []

        for step in (1, 2):
            optimizer.zero_grad(set_to_none=True)
            if self.expected_autocast_dtype is not None and autocast_device_type is not None:
                with (
                    autocast_dtype_gate(
                        model,
                        expected_dtype=self.expected_autocast_dtype,
                        watched_types=self.watched_autocast_types,
                        allowlist_name_substrings=self.allowlist_autocast_substrings,
                    ) as step_ac_violations,
                    torch.autocast(
                        device_type=autocast_device_type, dtype=self.expected_autocast_dtype
                    ),
                ):
                    loss = loss_fn(step)
                autocast_violations.extend(step_ac_violations)
            else:
                loss = loss_fn(step)
            loss.backward()
            step_summaries.append(
                _evaluate_step_grads(
                    step=step,
                    a_params=a_params,
                    b_params=b_params,
                    expect_a_zero_on_step1=self.expect_a_zero_on_step1,
                )
            )
            if route_collector is not None:
                fwd_routes, replay_routes = route_collector(step)
                routing_violations.extend(
                    verify_tie_aware_routing_parity(fwd_routes, replay_routes)
                )
            optimizer.step()

        immutability_violations = verify_frozen_weights_unchanged(
            model, frozen_before, include_buffers=self.include_buffers
        )
        passed = (
            not step_summaries[0].violations
            and not step_summaries[1].violations
            and not immutability_violations
            and not routing_violations
            and not autocast_violations
        )
        report = TwoStepAuditReport(
            passed=passed,
            step1=step_summaries[0],
            step2=step_summaries[1],
            frozen_checked=len(frozen_before),
            immutability_violations=immutability_violations,
            routing_violations=tuple(routing_violations),
            autocast_violations=tuple(autocast_violations),
        )
        self._last_report = report
        return report


def run_two_step_training_audit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[int], torch.Tensor],
    **kwargs: Any,
) -> TwoStepAuditReport:
    """Convenience wrapper around ``TwoStepTrainingAuditor.run``."""
    auditor_keys = {
        "expected_autocast_dtype",
        "watched_autocast_types",
        "allowlist_autocast_substrings",
        "expect_a_zero_on_step1",
        "include_buffers",
    }
    auditor_kwargs = {k: v for k, v in kwargs.items() if k in auditor_keys}
    run_kwargs = {k: v for k, v in kwargs.items() if k not in auditor_keys}
    return TwoStepTrainingAuditor(**auditor_kwargs).run(model, optimizer, loss_fn, **run_kwargs)


__all__ = [
    "AutocastViolation",
    "FrozenTensorDigest",
    "LoRAStepGradSummary",
    "TwoStepAuditReport",
    "TwoStepTrainingAuditor",
    "autocast_dtype_gate",
    "run_two_step_training_audit",
    "snapshot_frozen_weights",
    "verify_frozen_weights_unchanged",
    "verify_tie_aware_routing_parity",
]
