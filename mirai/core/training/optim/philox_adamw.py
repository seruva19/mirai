"""Opt-in BF16 AdamW with stateless, name-bound Philox rounding.

The asymmetric moment policy follows https://whitecircle.com/halo/docs/agent-docs/optimization/bf16-optimizer.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Iterable

import torch

_MASK = (1 << 32) - 1


def _name_key(name: str) -> tuple[int, int]:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little"), int.from_bytes(digest[4:8], "little")


def _philox_words(offset: torch.Tensor, step: int, key: tuple[int, int]):
    """Philox4x32-10; offset and step identify an element without RNG state."""
    c0 = offset & _MASK
    c1 = (offset >> 32) & _MASK
    c2 = torch.full_like(offset, step & _MASK)
    c3 = torch.full_like(offset, (step >> 32) & _MASK)
    k0, k1 = key
    for _ in range(10):
        p0 = c0 * 0xD2511F53
        p1 = c2 * 0xCD9E8D57
        c0, c1, c2, c3 = (
            ((p1 >> 32) ^ c1 ^ k0) & _MASK,
            p1 & _MASK,
            ((p0 >> 32) ^ c3 ^ k1) & _MASK,
            p0 & _MASK,
        )
        k0 = (k0 + 0x9E3779B9) & _MASK
        k1 = (k1 + 0xBB67AE85) & _MASK
    return c0, c1


def _round_with_bits(value: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    value = value.float().contiguous()
    source_bits = value.view(torch.int32)
    random_bits = (bits & 0xFFFF).to(torch.int32)
    rounded = ((source_bits + random_bits) & -65536).view(torch.float32)
    return torch.where(torch.isfinite(value), rounded, value).to(torch.bfloat16)


class PhiloxAdamW(torch.optim.Optimizer):
    """BF16 AdamW with an eager reference and grouped CUDA implementation."""

    def __init__(
        self,
        params: Iterable[Any],
        *,
        named_params: Iterable[tuple[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if not math.isfinite(lr) or lr < 0 or not math.isfinite(eps) or eps < 0:
            raise ValueError("Invalid Philox AdamW learning rate or epsilon.")
        if not all(math.isfinite(b) and 0 <= b < 1 for b in betas):
            raise ValueError("Philox AdamW betas must be finite and in [0, 1).")
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Philox AdamW weight decay must be finite and nonnegative.")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        named = list(named_params)
        names = [name for name, _ in named]
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("Philox AdamW requires nonempty stable parameter names.")
        if len(set(names)) != len(names) or len({id(p) for _, p in named}) != len(named):
            raise ValueError("Philox AdamW requires unique parameter names and tensors.")
        if len({_name_key(name) for name in names}) != len(names):
            raise ValueError("Philox AdamW parameter name hashes collide.")
        self._names = {id(p): name for name, p in named}
        params_flat = [p for group in self.param_groups for p in group["params"]]
        if len(params_flat) != len(named) or {id(p) for p in params_flat} != set(self._names):
            raise ValueError("Philox AdamW named parameters must match optimizer parameters.")
        if any(p.dtype != torch.bfloat16 or not p.is_contiguous() for p in params_flat):
            raise ValueError("Philox AdamW requires contiguous BF16 parameters.")
        self._pending_scale = None
        self._pending_skip = None
        self._step_alt: dict[int, torch.Tensor] = {}

    def defer_grad_scale(self, scale: torch.Tensor) -> None:
        if not isinstance(scale, torch.Tensor) or not scale.is_floating_point():
            raise ValueError("Philox AdamW gradient scale must be floating point.")
        self._pending_scale = self._scalar(scale, "gradient scale")

    def skip_next_step_if(self, flag: torch.Tensor) -> None:
        if not isinstance(flag, torch.Tensor) or flag.dtype != torch.bool:
            raise ValueError("Philox AdamW skip flag must be boolean.")
        self._pending_skip = self._scalar(flag, "skip flag")

    @staticmethod
    def _scalar(value: torch.Tensor, name: str) -> torch.Tensor:
        if not isinstance(value, torch.Tensor) or value.numel() != 1:
            raise ValueError(f"Philox AdamW {name} must be a scalar tensor.")
        return value.detach()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._pending_scale = self._pending_skip = None
        super().zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        payload = super().state_dict()
        payload["mirai_philox_adamw"] = {
            "version": 1,
            "names": [[self._names[id(p)] for p in group["params"]] for group in self.param_groups],
        }
        return payload

    def load_state_dict(self, state_dict):
        payload = dict(state_dict)
        metadata = payload.pop("mirai_philox_adamw", None)
        names = [[self._names[id(p)] for p in group["params"]] for group in self.param_groups]
        if metadata != {"version": 1, "names": names}:
            raise ValueError("Philox AdamW checkpoint parameter names or format do not match.")
        groups = payload.get("param_groups", [])
        saved = payload.get("state", {})
        if len(groups) != len(self.param_groups):
            raise ValueError("Philox AdamW checkpoint group count does not match.")
        exact = []
        for group, incoming in zip(self.param_groups, groups):
            ids = incoming.get("params", [])
            if len(ids) != len(group["params"]):
                raise ValueError("Philox AdamW checkpoint parameter count does not match.")
            for param, index in zip(group["params"], ids):
                entry = saved.get(index, {})
                if entry:
                    for key in ("exp_avg", "exp_avg_sq"):
                        value = entry.get(key)
                        if (
                            not isinstance(value, torch.Tensor)
                            or value.dtype != torch.bfloat16
                            or value.shape != param.shape
                        ):
                            raise ValueError(f"Invalid Philox AdamW checkpoint {key}.")
                    step = entry.get("step")
                    if (
                        not isinstance(step, torch.Tensor)
                        or step.dtype != torch.int64
                        or step.numel() != 1
                    ):
                        raise ValueError("Invalid Philox AdamW checkpoint step.")
                exact.append((param, entry))
        super().load_state_dict(payload)
        for param, entry in exact:
            if entry:
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    self.state[param][key] = entry[key].detach().to(device=param.device).clone()
        self._pending_scale = self._pending_skip = None
        self._step_alt.clear()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        items = []
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            values = (group["lr"], group["eps"], group["weight_decay"], beta1, beta2)
            if (
                not all(math.isfinite(float(v)) for v in values)
                or min(values[:3]) < 0
                or not (0 <= beta1 < 1 and 0 <= beta2 < 1)
            ):
                raise ValueError("Invalid Philox AdamW parameter group.")
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if param.numel() == 0:
                    continue
                if (
                    param.dtype != torch.bfloat16
                    or grad.dtype != torch.bfloat16
                    or param.device.type not in {"cpu", "cuda"}
                    or not param.is_contiguous()
                    or grad.is_sparse
                    or not grad.is_contiguous()
                ):
                    raise ValueError(
                        "Philox AdamW requires contiguous dense BF16 parameters and gradients on CPU or CUDA."
                    )
                if any(
                    value is not None and value.device != param.device
                    for value in (self._pending_skip, self._pending_scale)
                ):
                    raise ValueError(
                        "Philox AdamW control tensors must be on the parameter device."
                    )
                items.append((param, grad, group))
        if len({param.device for param, _, _ in items}) > 1:
            raise ValueError("Philox AdamW requires all active parameters on one device.")
        if items and items[0][0].is_cuda:
            from mirai.core.training.optim.philox_adamw_triton import grouped_step

        for param, _, _ in items:
            state = self.state[param]
            if not state:
                state["step"] = torch.zeros((), dtype=torch.int64, device=param.device)
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
            if param.is_cuda and id(param) not in self._step_alt:
                self._step_alt[id(param)] = torch.zeros_like(state["step"])
        try:
            cpu_items = [item for item in items if item[0].device.type == "cpu"]
            cuda_items = [item for item in items if item[0].device.type == "cuda"]
            if cpu_items and (self._pending_skip is None or not bool(self._pending_skip.item())):
                for param, grad, group in cpu_items:
                    self._reference_step(param, grad, group)
            if cuda_items:
                grouped_step(self, cuda_items, self._pending_scale, self._pending_skip)
        finally:
            self._pending_scale = self._pending_skip = None
        return loss

    def _reference_step(self, param, grad, group) -> None:
        state = self.state[param]
        state["step"].add_(1)
        step = int(state["step"].item())
        beta1, beta2 = group["betas"]
        gradient = grad.float()
        if self._pending_scale is not None:
            gradient = gradient * self._pending_scale.float()
        first = state["exp_avg"].float() * beta1 + gradient * (1.0 - beta1)
        second = state["exp_avg_sq"].float() * beta2 + gradient.square() * (1.0 - beta2)
        updated = param.float() * (1.0 - group["lr"] * group["weight_decay"])
        updated = updated - (group["lr"] / (1.0 - beta1**step)) * first / (
            (second / (1.0 - beta2**step)).sqrt() + group["eps"]
        )
        offsets = torch.arange(param.numel(), dtype=torch.int64, device=param.device).reshape(
            param.shape
        )
        weight_noise, variance_noise = _philox_words(
            offsets, step, _name_key(self._names[id(param)])
        )
        state["exp_avg"].copy_(first.to(torch.bfloat16))
        state["exp_avg_sq"].copy_(_round_with_bits(second, variance_noise))
        param.copy_(_round_with_bits(updated, weight_noise))
