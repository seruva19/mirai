"""Experimental FlashOptim-compatible BF16 AdamW reference and fused adapter.

Moment quantization and ECC follow https://github.com/databricks/flashoptim
(FlashOptim 0.1.4, Apache-2.0).
"""

from __future__ import annotations

import importlib
import importlib.metadata
import math
from typing import Any, Iterable

import torch
import torch.nn.functional as F

_GROUP = 32


def _encode(value: torch.Tensor, *, square_root: bool) -> tuple[torch.Tensor, torch.Tensor]:
    flat = value.float().reshape(-1)
    count = flat.numel()
    padded = F.pad(flat, (0, (-count) % _GROUP)).reshape(-1, _GROUP)
    if square_root:
        padded = padded.clamp_min(0).sqrt()
    scale = padded.abs().amax(dim=1).clamp_min(1e-12)
    normalized = padded / scale[:, None]
    if square_root:
        transformed = normalized * 255.0
        dtype = torch.uint8
    else:
        transformed = 2.0 * normalized / (1.0 + normalized.abs()) * 127.0
        dtype = torch.int8
    codes = torch.floor(transformed + 0.5).to(dtype).reshape(-1)[:count]
    return codes.reshape(value.shape), scale.to(torch.float16)


def _decode(codes: torch.Tensor, scale: torch.Tensor, *, square_root: bool) -> torch.Tensor:
    transformed = codes.float().reshape(-1) / (255.0 if square_root else 127.0)
    if not square_root:
        transformed = transformed / (2.0 - transformed.abs())
    expanded_scale = scale.float().repeat_interleave(_GROUP)[: codes.numel()]
    value = transformed * expanded_scale
    if square_root:
        value = value.square()
    return value.reshape(codes.shape)


def _half_ulp(parameter: torch.Tensor) -> torch.Tensor:
    bits = parameter.float().contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 255).clamp_min(1) - 127 - 8
    return torch.ldexp(torch.ones_like(parameter, dtype=torch.float32), exponent)


def _ecc_encode(master: torch.Tensor, parameter: torch.Tensor) -> torch.Tensor:
    scaled = ((master - parameter.float()) / _half_ulp(parameter)).clamp(-1.0, 1.0) * 127.0
    return torch.copysign((scaled.abs() + 0.5).floor(), scaled).to(torch.int8)


def _ecc_decode(parameter: torch.Tensor, error: torch.Tensor) -> torch.Tensor:
    return parameter.float() + error.float() / 127.0 * _half_ulp(parameter)


class FlashAdamWReference(torch.optim.Optimizer):
    """Portable eager reference with the compressed FlashOptim checkpoint format."""

    def __init__(
        self,
        params: Iterable[Any],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if not math.isfinite(lr) or lr < 0 or not math.isfinite(eps) or eps < 0:
            raise ValueError("Invalid FlashAdamW learning rate or epsilon.")
        if not all(math.isfinite(b) and 0 <= b < 1 for b in betas):
            raise ValueError("FlashAdamW betas must be finite and in [0, 1).")
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("FlashAdamW weight decay must be finite and nonnegative.")
        super().__init__(
            params,
            dict(
                lr=lr,
                initial_lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                quantize=True,
                master_bytewidth=3,
            ),
        )
        if any(
            p.dtype != torch.bfloat16 or not p.is_contiguous()
            for group in self.param_groups
            for p in group["params"]
        ):
            raise ValueError("FlashAdamW requires contiguous BF16 parameters.")

    def skip_next_step_if(self, _flag) -> None:
        raise RuntimeError("FlashAdamW does not support a device skip flag.")

    def defer_grad_scale(self, _scale) -> None:
        raise RuntimeError("FlashAdamW does not support deferred gradient scaling.")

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
                not all(math.isfinite(float(x)) for x in values)
                or min(values[:3]) < 0
                or not (0 <= beta1 < 1 and 0 <= beta2 < 1)
            ):
                raise ValueError("Invalid FlashAdamW parameter group.")
            for param in group["params"]:
                grad = param.grad
                if grad is None or param.numel() == 0:
                    continue
                if (
                    param.dtype != torch.bfloat16
                    or grad.dtype != torch.bfloat16
                    or not param.is_contiguous()
                    or grad.is_sparse
                    or not grad.is_contiguous()
                ):
                    raise ValueError(
                        "FlashAdamW requires contiguous dense BF16 parameters and gradients."
                    )
                items.append((param, grad, group))
        for param, grad, group in items:
            state = self.state[param]
            if not state:
                state["step"] = torch.zeros((), dtype=torch.int64)
                state["error_bits"] = torch.zeros_like(param, dtype=torch.int8)
                state["exp_avg_q"], state["exp_avg_scale"] = _encode(
                    torch.zeros_like(param), square_root=False
                )
                state["exp_avg_sq_q"], state["exp_avg_sq_scale"] = _encode(
                    torch.zeros_like(param), square_root=True
                )
            state["step"].add_(1)
            step = int(state["step"].item())
            beta1, beta2 = group["betas"]
            gradient = grad.float()
            first = _decode(state["exp_avg_q"], state["exp_avg_scale"], square_root=False)
            second = _decode(state["exp_avg_sq_q"], state["exp_avg_sq_scale"], square_root=True)
            first = first * beta1 + gradient * (1.0 - beta1)
            second = second * beta2 + gradient.square() * (1.0 - beta2)
            master = _ecc_decode(param, state["error_bits"])
            master = master * (1.0 - group["lr"] * group["weight_decay"])
            master = master - group["lr"] * (first / (1.0 - beta1**step)) / (
                (second / (1.0 - beta2**step)).sqrt() + group["eps"]
            )
            param.copy_(master.to(torch.bfloat16))
            state["error_bits"].copy_(_ecc_encode(master, param))
            state["exp_avg_q"], state["exp_avg_scale"] = _encode(first, square_root=False)
            state["exp_avg_sq_q"], state["exp_avg_sq_scale"] = _encode(second, square_root=True)
        return loss

    def state_dict(self):
        payload = super().state_dict()
        for index, state in list(payload["state"].items()):
            if state:
                payload["state"][index] = {
                    "step": state["step"],
                    "error_bits": state["error_bits"].to(torch.bfloat16),
                    "exp_avg::quantized": state["exp_avg_q"],
                    "exp_avg::scales": state["exp_avg_scale"].view(torch.bfloat16),
                    "exp_avg_sq::quantized": state["exp_avg_sq_q"],
                    "exp_avg_sq::scales": state["exp_avg_sq_scale"].view(torch.bfloat16),
                }
        return payload

    def load_state_dict(self, payload):
        groups = payload.get("param_groups", [])
        incoming = payload.get("state", {})
        if len(groups) != len(self.param_groups):
            raise ValueError("FlashAdamW checkpoint group count does not match.")
        converted = {}
        for current, saved in zip(self.param_groups, groups):
            indices = saved.get("params", [])
            if (
                len(indices) != len(current["params"])
                or saved.get("master_bytewidth") != 3
                or saved.get("quantize") is not True
            ):
                raise ValueError("FlashAdamW checkpoint layout does not match.")
            for param, index in zip(current["params"], indices):
                state = incoming.get(index, {})
                if not state:
                    continue
                required = {
                    "exp_avg::quantized": (torch.int8, param.shape),
                    "exp_avg_sq::quantized": (torch.uint8, param.shape),
                    "exp_avg::scales": (torch.bfloat16, torch.Size([(param.numel() + 31) // 32])),
                    "exp_avg_sq::scales": (
                        torch.bfloat16,
                        torch.Size([(param.numel() + 31) // 32]),
                    ),
                    "error_bits": (torch.bfloat16, param.shape),
                    "step": (torch.int64, torch.Size([])),
                }
                for key, (dtype, shape) in required.items():
                    value = state.get(key)
                    if (
                        not isinstance(value, torch.Tensor)
                        or value.dtype != dtype
                        or value.shape != shape
                    ):
                        raise ValueError(f"Invalid FlashAdamW checkpoint {key}.")
                converted[index] = {
                    "step": state["step"].detach().cpu().clone(),
                    "error_bits": state["error_bits"]
                    .to(device=param.device, dtype=torch.int8)
                    .clone(),
                    "exp_avg_q": state["exp_avg::quantized"].to(device=param.device).clone(),
                    "exp_avg_sq_q": state["exp_avg_sq::quantized"].to(device=param.device).clone(),
                    "exp_avg_scale": state["exp_avg::scales"]
                    .view(torch.float16)
                    .to(device=param.device)
                    .clone(),
                    "exp_avg_sq_scale": state["exp_avg_sq::scales"]
                    .view(torch.float16)
                    .to(device=param.device)
                    .clone(),
                }
        shallow = {"state": {}, "param_groups": groups}
        super().load_state_dict(shallow)
        for current, saved in zip(self.param_groups, groups):
            for param, index in zip(current["params"], saved["params"]):
                if index in converted:
                    self.state[param] = converted[index]


def build_fused_flash_adamw(params, *, lr: float, weight_decay: float):
    """Load the pinned production backend only when explicitly selected."""
    try:
        version = importlib.metadata.version("flashoptim")
        if version != "0.1.4":
            raise RuntimeError(f"flashoptim 0.1.4 required; found {version}.")
        module = importlib.import_module("flashoptim")
    except (ModuleNotFoundError, importlib.metadata.PackageNotFoundError) as exc:
        raise RuntimeError("flash_adamw_fused requires flashoptim 0.1.4 and CUDA Triton.") from exc

    class _FusedFlashAdamW(module.FlashAdamW):
        def skip_next_step_if(self, _flag):
            raise RuntimeError("FlashAdamW does not support a device skip flag.")

        def defer_grad_scale(self, _scale):
            raise RuntimeError("FlashAdamW does not support deferred gradient scaling.")

        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            active = [
                p
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None and p.numel()
            ]
            if any(
                p.dtype != torch.bfloat16
                or p.grad.dtype != torch.bfloat16
                or not p.is_cuda
                or not p.is_contiguous()
                or p.grad.is_sparse
                or not p.grad.is_contiguous()
                for p in active
            ):
                raise ValueError(
                    "Fused FlashAdamW requires contiguous dense CUDA BF16 parameters and gradients."
                )
            versions = {id(p): p._version for p in active}
            try:
                super().step()
                return loss
            finally:
                unchanged = [p for p in active if p._version == versions[id(p)]]
                if unchanged:
                    torch.autograd.graph.increment_version(unchanged)

    return _FusedFlashAdamW(
        params,
        lr=lr,
        weight_decay=weight_decay,
        decouple_lr=False,
        quantize=True,
        compress_state_dict=True,
        master_weight_bits=24,
        fused=True,
    )
