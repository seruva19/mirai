"""Experimental role-aware SkewAdam and selected-expert MESH-Full.

SkewAdam follows Algorithm 1 of https://arxiv.org/abs/2607.19058. MESH-Full
follows Algorithms 1--2 and Appendix B.4 of https://arxiv.org/abs/2608.04407;
its expert momentum is explicit optimizer state, not the paper's hidden buffer.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Any

import torch

from mirai.core.training.optim.selected_expert_plan import SelectedExpertPlanBinding, SelectedExpertRegionMixin
from mirai.core.training.optim.stochastic_rounding import stochastic_round_bfloat16


class OptimizerParameterRole(str, Enum):
    BACKBONE = "backbone"
    EXPERT = "expert"
    ROUTER = "router"


def _role_decay(group, role):
    if role == OptimizerParameterRole.ROUTER:
        return 0.0
    if role == OptimizerParameterRole.EXPERT and group.get("moe_weight_decay") is not None:
        return group["moe_weight_decay"]
    return group["weight_decay"]


def _validate_hyperparameters(lr, weight_decay, betas, eps, steps, scale):
    values = (float(lr), float(weight_decay), float(eps), float(scale))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Optimizer hyperparameters must be finite.")
    if values[0] < 0 or values[1] < 0 or values[2] <= 0 or values[3] <= 0:
        raise ValueError("lr and weight_decay must be non-negative; eps and scale must be positive.")
    if len(betas) != 2 or any(not math.isfinite(float(b)) or not 0 <= float(b) < 1 for b in betas):
        raise ValueError("Optimizer betas must be finite and in [0, 1).")
    if isinstance(steps, bool) or not math.isfinite(float(steps)) or int(steps) != steps or int(steps) < 1:
        raise ValueError("Sinkhorn rounds must be a positive integer.")


def sinkhorn_direction(gradient: torch.Tensor, *, rounds: int = 5, eps: float = 1e-8) -> torch.Tensor:
    """Normalize each last-two-axis matrix, with scalar/vector fallback."""
    if isinstance(rounds, bool) or not math.isfinite(float(rounds)) or int(rounds) != rounds or int(rounds) < 1:
        raise ValueError("Sinkhorn rounds must be a positive integer.")
    if not math.isfinite(float(eps)) or float(eps) <= 0:
        raise ValueError("Sinkhorn epsilon must be finite and positive.")
    original_shape = gradient.shape
    value = gradient.float()
    if value.ndim < 2:
        value = value.reshape(1, -1)
    for _ in range(int(rounds)):
        value = value / (torch.linalg.vector_norm(value, dim=-1, keepdim=True) + eps)
        value = value / (torch.linalg.vector_norm(value, dim=-2, keepdim=True) + eps)
    return value.reshape(original_shape)


def _skew_direction(gradient, state, *, role, betas, eps):
    beta1, beta2 = betas
    state["step"] = int(state.get("step", 0)) + 1
    step = state["step"]
    factored = gradient.ndim >= 2 and role != OptimizerParameterRole.ROUTER
    if factored:
        if "v_row" not in state:
            state["v_row"] = gradient.new_zeros((*gradient.shape[:-1], 1))
            state["v_col"] = gradient.new_zeros((*gradient.shape[:-2], 1, gradient.shape[-1]))
        row, col = state["v_row"], state["v_col"]
        squared = gradient.square()
        row.mul_(beta2).add_(squared.mean(dim=-1, keepdim=True), alpha=1 - beta2)
        col.mul_(beta2).add_(squared.mean(dim=-2, keepdim=True), alpha=1 - beta2)
        row_mean = row.mean(dim=-2, keepdim=True).clamp_min_(1e-15)
        # Both reductions have consumed the square, which owns its storage even
        # when the source gradient is a noncontiguous or expanded view.
        denominator = torch.mul(
            (row / row_mean).clamp_min_(eps).sqrt_(),
            col.clamp_min(eps).sqrt_(),
            out=squared,
        )
    else:
        if "v" not in state:
            state["v"] = torch.zeros_like(gradient)
        second = state["v"]
        second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
        denominator = second.clamp_min(eps).sqrt_()
    if role == OptimizerParameterRole.BACKBONE:
        if "m" not in state:
            state["m"] = torch.zeros_like(gradient)
        momentum = state["m"]
        momentum.mul_(beta1).add_(gradient, alpha=1 - beta1)
        direction = momentum / (1 - beta1 ** step)
        direction.mul_(math.sqrt(1 - beta2 ** step))
    else:
        direction = gradient * math.sqrt(1 - beta2 ** step)
    direction.div_(denominator)
    rms = torch.linalg.vector_norm(direction) / math.sqrt(direction.numel())
    return direction.div_(rms.clamp_min_(1.0))


def _clone_state(value, device):
    if torch.is_tensor(value):
        return value.detach().to(device=device).clone()
    if isinstance(value, dict):
        return {key: _clone_state(item, device) for key, item in value.items()}
    return value


def _tensor_state_bytes(value):
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, Mapping):
        return sum(_tensor_state_bytes(item) for item in value.values())
    return 0


def optimizer_owned_tensor_bytes(optimizer: torch.optim.Optimizer) -> int:
    """Count persistent tensor state, including all expert momentum buffers."""
    return int(sum(_tensor_state_bytes(state) for state in optimizer.state.values()))


class _SelectedRoleOptimizer(SelectedExpertRegionMixin, torch.optim.Optimizer):
    _algorithm = ""

    def __init__(self, params: Iterable[Any], *, expert_ids=(), named_params=(),
                 expert_ids_by_name=None, parameter_roles=None, lr=1e-4,
                 weight_decay=0.0, moe_weight_decay=None, betas=(0.9, 0.999), eps=1e-8,
                 sinkhorn_rounds=5, sinkhorn_scale=10.0, stochastic_rounding=False):
        parameters = tuple(params)
        named = tuple((str(name), parameter) for name, parameter in named_params)
        if not parameters:
            raise ValueError("Optimizer requires at least one parameter.")
        if len({id(parameter) for parameter in parameters}) != len(parameters):
            raise ValueError("Optimizer parameters must be unique.")
        if named and (len(named) != len(parameters) or {id(p) for _, p in named} != {id(p) for p in parameters} or len({n for n, _ in named}) != len(named) or len({id(p) for _, p in named}) != len(named)):
            raise ValueError("Named optimizer parameters must cover each parameter exactly once.")
        if parameter_roles is not None:
            if not named or set(parameter_roles) != {name for name, _ in named}:
                raise ValueError("Explicit parameter roles must cover every named parameter.")
            try:
                roles = {id(p): OptimizerParameterRole(parameter_roles[name]) for name, p in named}
            except (TypeError, ValueError) as exc:
                raise ValueError("Parameter role must be backbone, expert, or router.") from exc
        else:
            roles = {id(p): OptimizerParameterRole.EXPERT for p in parameters}
        experts = tuple(p for p in parameters if roles[id(p)] == OptimizerParameterRole.EXPERT)
        named_experts = tuple((n, p) for n, p in named if roles[id(p)] == OptimizerParameterRole.EXPERT)
        if not experts:
            raise ValueError("A selected-expert optimizer requires expert parameters.")
        self._binding = SelectedExpertPlanBinding(experts, expert_ids=expert_ids,
                                                  named_params=named_experts,
                                                  expert_ids_by_name=expert_ids_by_name)
        _validate_hyperparameters(lr, weight_decay, betas, eps, sinkhorn_rounds, sinkhorn_scale)
        if any(not p.is_floating_point() or p.numel() == 0 for p in parameters):
            raise ValueError("Optimizer parameters must be nonempty floating-point tensors.")
        if moe_weight_decay is not None and (not math.isfinite(moe_weight_decay) or moe_weight_decay < 0):
            raise ValueError("moe_weight_decay must be finite and non-negative.")
        super().__init__(parameters, dict(moe_weight_decay=moe_weight_decay, lr=float(lr), weight_decay=float(weight_decay),
                                         betas=tuple(float(b) for b in betas), eps=float(eps),
                                         sinkhorn_rounds=int(sinkhorn_rounds), sinkhorn_scale=float(sinkhorn_scale)))
        self._roles = roles
        self._names = {id(parameter): name for name, parameter in named}
        self.stochastic_rounding = bool(stochastic_rounding)
        self.expert_ids = self._binding.expert_ids
        self.expert_ids_by_name = self._binding.expert_ids_by_name

    def _metadata(self):
        parameters = [p for group in self.param_groups for p in group["params"]]
        return {"version": 1, "algorithm": self._algorithm,
                "roles": [self._roles[id(p)].value for p in parameters],
                "names": [self._names.get(id(p)) for p in parameters],
                "shapes": [tuple(p.shape) for p in parameters],
                "selection": [self._binding.ids_for(p) if self._roles[id(p)] == OptimizerParameterRole.EXPERT else () for p in parameters],
                "stochastic_rounding": self.stochastic_rounding}

    def state_dict(self):
        payload = super().state_dict()
        payload["mirai_selected_role_optimizer"] = self._metadata()
        return payload

    def owned_state_bytes_by_role(self) -> dict[str, int]:
        """Count persistent optimizer tensor bytes by parameter role."""
        counts = {role.value: 0 for role in OptimizerParameterRole}
        for parameter, state in self.state.items():
            counts[self._roles[id(parameter)].value] += _tensor_state_bytes(state)
        return counts

    def load_state_dict(self, state_dict):
        payload = dict(state_dict)
        if payload.pop("mirai_selected_role_optimizer", None) != self._metadata():
            raise ValueError("Selected-expert optimizer checkpoint execution policy, selection, or topology mismatch.")
        parameters = [p for group in self.param_groups for p in group["params"]]
        saved_groups = payload.get("param_groups", ())
        if not isinstance(saved_groups, (tuple, list)) or len(saved_groups) != len(self.param_groups):
            raise ValueError("Selected-expert optimizer checkpoint group count mismatch.")
        for saved_group, current_group in zip(saved_groups, self.param_groups):
            if (not isinstance(saved_group, Mapping)
                    or not isinstance(saved_group.get("params"), (tuple, list))
                    or len(saved_group["params"]) != len(current_group["params"])):
                raise ValueError("Selected-expert optimizer checkpoint parameter count mismatch.")
            try:
                decay = saved_group.get("moe_weight_decay")
                if decay is not None and (not math.isfinite(decay) or decay < 0):
                    raise ValueError("Invalid expert decay.")
                _validate_hyperparameters(saved_group["lr"], saved_group["weight_decay"],
                                          saved_group["betas"], saved_group["eps"],
                                          saved_group["sinkhorn_rounds"], saved_group["sinkhorn_scale"])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Selected-expert optimizer checkpoint hyperparameters are invalid.") from exc
        saved_ids = [p for group in saved_groups for p in group["params"]]
        if (len(parameters) != len(saved_ids)
                or any(not isinstance(key, int) or isinstance(key, bool) for key in saved_ids)
                or len(set(saved_ids)) != len(saved_ids)):
            raise ValueError("Selected-expert optimizer checkpoint parameter count mismatch.")
        saved = payload.get("state", {})
        if not isinstance(saved, Mapping) or not set(saved).issubset(saved_ids):
            raise ValueError("Selected-expert optimizer checkpoint state ownership mismatch.")
        exact_states = [_clone_state(saved.get(key, {}), p.device) for key, p in zip(saved_ids, parameters)]
        for parameter, state in zip(parameters, exact_states):
            self._validate_saved_state(parameter, state)
        # Legacy groups stored only the effective expert decay when overridden.
        payload["param_groups"] = [
            dict(saved_group, weight_decay=current["weight_decay"], moe_weight_decay=saved_group["weight_decay"])
            if "moe_weight_decay" not in saved_group and current.get("moe_weight_decay") is not None
            else saved_group
            for saved_group, current in zip(saved_groups, self.param_groups)
        ]
        super().load_state_dict(payload)
        for parameter, state in zip(parameters, exact_states):
            if state:
                self.state[parameter] = state

    def _validate_saved_state(self, parameter, state):
        if not isinstance(state, dict):
            raise ValueError("Selected-expert optimizer checkpoint state must be a mapping.")
        if not state:
            return
        role = self._roles[id(parameter)]
        if role == OptimizerParameterRole.EXPERT:
            rows = state.get("expert_rows")
            if set(state) != {"expert_rows"} or not isinstance(rows, dict) or not set(rows).issubset(self._binding.ids_for(parameter)):
                raise ValueError("Selected-expert optimizer checkpoint row ownership mismatch.")
            for value in rows.values():
                self._validate_row_state(tuple(parameter.shape[1:]), role, value)
        else:
            self._validate_row_state(tuple(parameter.shape), role, state)

    def _validate_row_state(self, shape, role, state):
        if not isinstance(state, dict) or not isinstance(state.get("step"), int) or state["step"] < 1:
            raise ValueError("Selected-expert optimizer checkpoint step is invalid.")
        if self._algorithm == "mesh_full" and role == OptimizerParameterRole.EXPERT:
            expected = {"momentum": shape}
        else:
            expected = {}
            if role == OptimizerParameterRole.BACKBONE:
                expected["m"] = shape
            if len(shape) >= 2 and role != OptimizerParameterRole.ROUTER:
                expected.update(v_row=(*shape[:-1], 1), v_col=(*shape[:-2], 1, shape[-1]))
            else:
                expected["v"] = shape
        if set(state) != {"step", *expected}:
            raise ValueError("Selected-expert optimizer checkpoint state keys mismatch.")
        for key, expected_shape in expected.items():
            value = state[key]
            if not torch.is_tensor(value) or value.dtype != torch.float32 or tuple(value.shape) != expected_shape:
                raise ValueError(f"Selected-expert optimizer checkpoint {key} topology mismatch.")

    def _update(self, current, gradient, state, role, group):
        if self._algorithm == "mesh_full" and role == OptimizerParameterRole.EXPERT:
            state["step"] = int(state.get("step", 0)) + 1
            if "momentum" not in state:
                state["momentum"] = torch.zeros_like(gradient)
            momentum = state["momentum"]
            momentum.mul_(group["betas"][0]).add_(gradient)
            direction = sinkhorn_direction(momentum, rounds=group["sinkhorn_rounds"], eps=group["eps"])
            direction = direction * group["sinkhorn_scale"]
        else:
            direction = _skew_direction(gradient, state, role=role, betas=group["betas"], eps=group["eps"])
        weight_decay = _role_decay(group, role)
        result = current.float().mul(1 - group["lr"] * weight_decay).add_(direction, alpha=-group["lr"])
        if self.stochastic_rounding and current.dtype == torch.bfloat16:
            return stochastic_round_bfloat16(result)
        return result.to(dtype=current.dtype)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            _validate_hyperparameters(group["lr"], group["weight_decay"], group["betas"], group["eps"], group["sinkhorn_rounds"], group["sinkhorn_scale"])
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise RuntimeError("Selected-expert optimizers require dense gradients.")
                role = self._roles[id(parameter)]
                if role != OptimizerParameterRole.EXPERT:
                    state = self.state[parameter]
                    parameter.copy_(self._update(parameter, parameter.grad.float(), state, role, group))
                    continue
                selected = self._binding.ids_for(parameter)
                # Dense zero rows do not distinguish unrouted experts from exactly
                # zero routed gradients. Transfer one compact activity mask per tensor.
                active = torch.stack([torch.count_nonzero(parameter.grad[row]) for row in selected]).to("cpu").tolist()
                for expert_id, has_gradient in zip(selected, active):
                    if not has_gradient:
                        continue
                    gradient = parameter.grad[expert_id].float()
                    rows = self.state[parameter].setdefault("expert_rows", {})
                    state = rows.setdefault(expert_id, {})
                    parameter[expert_id].copy_(self._update(parameter[expert_id], gradient, state, role, group))
        return loss


class SelectedExpertSkewAdam(_SelectedRoleOptimizer):
    """SkewAdam with exact router state and row-keyed selected expert state."""
    _algorithm = "skew_adam"


class SelectedExpertMESHFull(_SelectedRoleOptimizer):
    """MESH-Full expert recurrence; other explicit roles use SkewAdam."""
    _algorithm = "mesh_full"


class _MESHGradientBuffer:
    """Selected-row hidden buffers for the prepare/backward/step lifecycle.

    The storage dtype is the parameter gradient dtype: PyTorch requires an
    attached gradient to match its parameter's dtype.
    """

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.regions = optimizer.selected_expert_regions()
        self.rows = {region.parameter: {} for region in self.regions}
        self.activity = {}
        self.norms = {}
        self.handles = []
        self.phase = "idle"

    def owns(self, parameter):
        return parameter in self.rows

    def raw_norm(self, parameter):
        return self.norms.get(parameter)

    def _remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @torch.no_grad()
    def prepare_backward(self):
        if self.phase != "idle":
            raise RuntimeError("MESH gradient buffer is not idle.")
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            raise RuntimeError("MESH hidden momentum does not support distributed execution.")
        self.activity.clear()
        self.norms.clear()
        try:
            for region in self.regions:
                p = region.parameter
                if p.grad is not None and torch.count_nonzero(p.grad).item():
                    raise RuntimeError("MESH requires cleared gradients before backward.")
                p.grad = None
                stored = self.rows[p]
                if stored:
                    if any(value.device != p.device or value.dtype != p.dtype for value in stored.values()):
                        raise RuntimeError("MESH hidden buffers require resident parameters with unchanged dtype.")

                def capture(gradient, region=region):
                    parameter = region.parameter
                    if parameter in self.activity:
                        raise RuntimeError("MESH permits one gradient contribution per backward.")
                    if gradient.is_sparse:
                        raise RuntimeError("MESH requires dense gradients.")
                    norm_dtype = torch.float64 if gradient.dtype == torch.float64 else torch.float32
                    self.norms[parameter] = torch.linalg.vector_norm(gradient.detach(), ord=2, dtype=norm_dtype)
                    self.activity[parameter] = torch.stack(
                        [torch.count_nonzero(gradient[row]) for row in region.expert_ids]
                    ).ne(0)
                    return gradient

                self.handles.append(p.register_hook(capture))
            self.phase = "prepared"
        except BaseException:
            self.discard()
            raise

    @torch.no_grad()
    def finish_backward(self):
        if self.phase != "prepared":
            raise RuntimeError("MESH backward was not prepared.")
        self._remove_hooks()
        for region in self.regions:
            if region.parameter not in self.activity:
                continue
            p = region.parameter
            beta = self.optimizer.param_groups[0]["betas"][0]
            for row, value in self.rows[p].items():
                p.grad[row].add_(value.mul(beta))
        self.phase = "ready"

    def discard(self):
        self._remove_hooks()
        for region in self.regions:
            region.parameter.grad = None
        self.activity.clear()
        self.norms.clear()
        if self.phase != "poisoned":
            self.phase = "idle"

    def state_dict(self):
        if self.phase != "idle":
            raise RuntimeError("MESH cannot checkpoint an in-flight or failed update.")
        return {"version": 1, "dtypes": [str(region.parameter.dtype) for region in self.regions], "rows": [
            {row: value.detach().clone() for row, value in self.rows[region.parameter].items()}
            for region in self.regions
        ]}

    def validate_checkpoint(self, payload):
        if (not isinstance(payload, Mapping) or set(payload) != {"version", "dtypes", "rows"}
                or payload["version"] != 1
                or payload["dtypes"] != [str(region.parameter.dtype) for region in self.regions]):
            raise ValueError("Invalid MESH hidden-buffer checkpoint.")
        rows = payload["rows"]
        if not isinstance(rows, (list, tuple)) or len(rows) != len(self.regions):
            raise ValueError("MESH hidden-buffer checkpoint topology mismatch.")
        result = {}
        for region, saved in zip(self.regions, rows):
            p = region.parameter
            if not isinstance(saved, Mapping) or any(type(row) is not int or row not in region.expert_ids for row in saved):
                raise ValueError("MESH hidden-buffer checkpoint selection mismatch.")
            result[p] = {}
            for row, value in saved.items():
                if (not torch.is_tensor(value) or value.dtype != p.dtype
                        or tuple(value.shape) != tuple(p.shape[1:])
                        or not torch.isfinite(value).all()):
                    raise ValueError("MESH hidden-buffer checkpoint tensor mismatch.")
                result[p][row] = value.detach().to(device=p.device).clone()
        return result

    def hidden_bytes(self):
        return sum(_tensor_state_bytes(rows) for rows in self.rows.values())


class SelectedExpertMESH(_SelectedRoleOptimizer):
    """MESH hidden-buffer momentum; non-expert roles retain SkewAdam policy.

    The prepare/stash protocol follows sections 4.2 and B.5--B.6 of
    https://arxiv.org/abs/2608.04407.
    """
    _algorithm = "mesh"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._gradient_buffer = _MESHGradientBuffer(self)

    @property
    def gradient_buffer(self):
        return self._gradient_buffer

    def hidden_buffer_tensor_bytes(self):
        return self._gradient_buffer.hidden_bytes()

    def _validate_saved_state(self, parameter, state):
        if self._roles[id(parameter)] == OptimizerParameterRole.EXPERT and state:
            raise ValueError("MESH expert momentum cannot be optimizer state.")
        super()._validate_saved_state(parameter, state)

    def zero_grad(self, set_to_none=True):
        buffer = self._gradient_buffer
        buffer._remove_hooks()
        buffer.activity.clear()
        buffer.norms.clear()
        if buffer.phase != "poisoned":
            buffer.phase = "idle"
        super().zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        hidden = self._gradient_buffer.state_dict()
        payload = super().state_dict()
        payload["mirai_mesh_hidden_buffer"] = hidden
        return payload

    def load_state_dict(self, state_dict):
        if self._gradient_buffer.phase != "idle":
            raise RuntimeError("MESH cannot restore an in-flight or failed update.")
        payload = dict(state_dict)
        hidden = self._gradient_buffer.validate_checkpoint(payload.pop("mirai_mesh_hidden_buffer", None))
        super().load_state_dict(payload)
        self._gradient_buffer.rows = hidden

    @torch.no_grad()
    def step(self, closure=None):
        buffer = self._gradient_buffer
        if closure is not None or buffer.phase != "ready":
            raise RuntimeError("MESH requires one trainer-prepared backward and does not support closures.")
        checks = {}
        for group in self.param_groups:
            _validate_hyperparameters(group["lr"], group["weight_decay"], group["betas"], group["eps"], group["sinkhorn_rounds"], group["sinkhorn_scale"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    buffer.discard()
                    raise RuntimeError("MESH requires finite dense gradients before step.")
                checks.setdefault(p.device, []).append(torch.isfinite(p.grad).all().view(1))
        activity = {}
        for device, flags in checks.items():
            masks = [(p, mask) for p, mask in buffer.activity.items() if p.device == device]
            status = torch.cat([*flags, *(mask for _, mask in masks)]).cpu().tolist()
            if not all(status[:len(flags)]):
                buffer.discard()
                raise RuntimeError("MESH requires finite dense gradients before step.")
            offset = len(flags)
            for p, mask in masks:
                activity[p] = status[offset:offset + mask.numel()]
                offset += mask.numel()
        new_rows = {p: dict(rows) for p, rows in buffer.rows.items()}
        try:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    role = self._roles[id(p)]
                    if role != OptimizerParameterRole.EXPERT:
                        p.copy_(self._update(p, p.grad.float(), self.state[p], role, group))
                        continue
                    ids = self._binding.ids_for(p)
                    for row, active in zip(ids, activity.get(p, ())):
                        if not active:
                            continue
                        hidden = p.grad[row]
                        direction = sinkhorn_direction(hidden, rounds=group["sinkhorn_rounds"], eps=group["eps"])
                        result = p[row].float().mul(1 - group["lr"] * _role_decay(group, role))
                        result.add_(direction, alpha=-group["lr"] * group["sinkhorn_scale"])
                        p[row].copy_(stochastic_round_bfloat16(result) if self.stochastic_rounding and p.dtype == torch.bfloat16 else result.to(p.dtype))
                        new_rows[p][row] = hidden.detach().clone()
            buffer.rows = new_rows
            buffer.phase = "idle"
        except BaseException:
            buffer.phase = "poisoned"
            buffer.discard()
            raise
