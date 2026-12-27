"""Blockwise signed momentum for Muon (https://github.com/KellerJordan/Muon)."""

import math

import torch

from .muon_math import (
    matrix_sign_newton_schulz as matrix_sign_newton_schulz,
    matrix_sign_newton_schulz_batched,
)


class _PackedMuon(torch.optim.Optimizer):
    block_size = 128
    packed_momentum = True
    bits: int

    def __init__(self, params, *, lr=0.01, momentum=0.95, nesterov=True, weight_decay=0.,
                 ns_steps=5, eps=1e-8, rms_target=0.2):
        if (not all(math.isfinite(x) for x in (lr, weight_decay, momentum, eps, rms_target))
                or not 0 <= momentum < 1 or lr < 0 or weight_decay < 0 or ns_steps < 1 or eps <= 0 or rms_target <= 0):
            raise ValueError("Invalid Muon hyperparameters.")
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay,
                                      ns_steps=ns_steps, eps=eps, rms_target=rms_target))

    def _pack(self, value):
        blocks = torch.nn.functional.pad(value.flatten(), (0, -value.numel() % self.block_size))
        blocks = blocks.view(-1, self.block_size)
        limit = (1 << (self.bits - 1)) - 1
        scales = blocks.abs().amax(1, keepdim=True) / limit
        codes = (blocks / scales.masked_fill(scales == 0, 1)).round().clamp_(-limit, limit).to(torch.int8)
        if self.bits == 4:
            unsigned = (codes + limit).to(torch.uint8)
            codes = unsigned[:, ::2] | (unsigned[:, 1::2] << 4)
        return {"codes": codes, "scales": scales}

    def _unpack(self, state, param):
        if not state:
            return torch.zeros_like(param, dtype=torch.float32)
        if param.ndim < 2:
            return state["momentum"]
        codes = state["codes"]
        if self.bits == 4:
            codes = torch.stack((codes & 15, codes >> 4), -1).flatten(1).to(torch.int8) - 7
        return (codes * state["scales"]).flatten()[:param.numel()].view_as(param)

    def load_state_dict(self, state_dict):
        # The default optimizer loader casts all parameter state to the parameter dtype.
        restored = {}
        for group, saved in zip(self.param_groups, state_dict["param_groups"], strict=True):
            for param, key in zip(group["params"], saved["params"], strict=True):
                state = state_dict["state"].get(key)
                if not state:
                    continue
                count = (param.numel() + self.block_size - 1) // self.block_size
                layout = {
                    "codes": (torch.int8 if self.bits == 8 else torch.uint8, (count, self.block_size * self.bits // 8)),
                    "scales": (torch.float32, (count, 1)),
                } if param.ndim >= 2 else {"momentum": (torch.float32, param.shape)}
                if state.keys() != layout.keys() or any(
                    (state[k].dtype, state[k].shape) != spec for k, spec in layout.items()
                ):
                    raise ValueError("Incompatible packed Muon momentum state.")
                restored[param] = {k: v.to(param.device, copy=True) for k, v in state.items()}
        super().load_state_dict(dict(state_dict, state={}))
        self.state.update(restored)

    @torch.no_grad()
    def step(self, closure=None):
        with torch.enable_grad():
            loss = None if closure is None else closure()
        for group in self.param_groups:
            beta = group["momentum"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad.float()
                momentum = self._unpack(self.state[param], param).lerp_(grad, 1 - beta)
                direction = grad.lerp(momentum, beta) if group["nesterov"] else momentum
                lr = group["lr"]
                if param.ndim >= 2:
                    self.state[param] = self._pack(momentum)
                    matrix = direction.flatten(1)
                    direction = matrix_sign_newton_schulz_batched(
                        matrix, ns_steps=group["ns_steps"], eps=group["eps"]
                    ).reshape_as(param)
                    lr *= group["rms_target"] * math.sqrt(max(matrix.shape))
                else:
                    self.state[param] = {"momentum": momentum}
                param.mul_(1 - group["lr"] * group["weight_decay"]).add_(direction, alpha=-lr)
        return loss


class Muon8Bit(_PackedMuon):
    name = "muon_8bit"
    bits = 8


class MuonQ4(_PackedMuon):
    name = "muon_q4"
    bits = 4
