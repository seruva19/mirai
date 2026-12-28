"""Factored one-sided Adam moments for dense adapter gradients."""

import torch


class FOAM(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, stochastic_rounding=False):
        if not (lr >= 0 and eps > 0 and weight_decay >= 0 and len(betas) == 2
                and all(0 <= b < 1 for b in betas)):
            raise ValueError("Invalid FOAM hyperparameters")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                     weight_decay=weight_decay, stochastic_rounding=stochastic_rounding))

    def load_state_dict(self, state_dict):
        # Optimizer casts floating state to parameter dtype, losing row precision.
        super().load_state_dict(state_dict)
        for group, saved in zip(self.param_groups, state_dict["param_groups"]):
            for p, idx in zip(group["params"], saved["params"]):
                if idx in state_dict["state"]:
                    v = state_dict["state"][idx]["v_row"]
                    shape = (*p.shape[:-1], 1) if p.ndim >= 2 else p.shape
                    if v.shape != shape or v.dtype != torch.float32:
                        raise ValueError("Incompatible FOAM second moment")
                    self.state[p]["v_row"] = v.to(device=p.device, copy=True)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("FOAM requires dense gradients")
                square = p.grad.float().square()
                if p.ndim >= 2:
                    square = square.mean(-1, keepdim=True)
                state = self.state[p]
                if not state:
                    state.update(step=0, m=torch.zeros_like(p), v_row=torch.zeros_like(square))
                state["step"] += 1
                t = state["step"]
                m = state["m"].lerp_(p.grad, 1 - b1)
                v = state["v_row"].lerp_(square, 1 - b2)
                denom = (v / (1 - b2**t)).sqrt_().add_(group["eps"])
                updated = p.float().mul(1 - lr * group["weight_decay"])
                updated.addcdiv_(m.float(), denom, value=-lr / (1 - b1**t))
                if group["stochastic_rounding"] and p.dtype == torch.bfloat16:
                    from .stochastic_rounding import stochastic_round_bfloat16

                    updated = stochastic_round_bfloat16(updated)
                p.copy_(updated)
        return loss
