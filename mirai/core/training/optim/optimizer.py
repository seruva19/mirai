"""Optimizer factory with capability fallback policy."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
import importlib
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping
from mirai.core.training.optim.router_fp32_master import (
    is_router_parameter_name as _is_router_parameter,
)
from mirai.core.registry import Registry
from mirai.core.training.optim.prodigy import Prodigy

_log = logging.getLogger(__name__)

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover
    raise RuntimeError(f"Torch is required for optimizer setup: {exc}")

_TORCH_ADAMW = torch.optim.AdamW


@dataclass(frozen=True)
class OptimizerCapabilities:
    supports_stochastic_rounding: bool = False
    async_cpu: bool = False
    requires_device_state: bool = False
    bitsandbytes: bool = False
    paged: bool = False
    paired_lora: bool = False
    hybrid_lora: bool = False
    requires_zero_decay: bool = False
    muon: bool = False
    selected_expert: bool = False
    skew_mesh: bool = False
    hidden_momentum: bool = False

    @property
    def supports_cpu_offload(self) -> bool:
        return not (self.async_cpu or self.requires_device_state or self.bitsandbytes
                    or self.paired_lora or self.hybrid_lora or self.selected_expert)


_DEFAULT_CAPABILITIES = OptimizerCapabilities()
_capabilities: dict[str, OptimizerCapabilities] = {}
OPTIMIZER_CAPABILITIES: Mapping[str, OptimizerCapabilities] = MappingProxyType(_capabilities)


def get_optimizer_capabilities(name: str) -> OptimizerCapabilities:
    """Leave unknown names to the builder or aggregate runtime validation."""
    return OPTIMIZER_CAPABILITIES.get(name.strip().lower(), _DEFAULT_CAPABILITIES)


@dataclass
class OptimizerBuildResult:
    optimizer: torch.optim.Optimizer
    resolved_type: str
    used_fallback: bool


@dataclass
class _OptimizerBuildContext:
    """Resolved inputs shared by every registered optimizer builder."""

    opt_params: Any
    lr: float
    weight_decay: float
    has_param_groups: bool
    allow_fallback: bool
    seed: int = 0
    selected_expert_ids: tuple[int, ...] = ()
    selected_expert_plan: dict[str, tuple[int, ...]] | None = None
    selected_expert_named_params: tuple[tuple[str, Any], ...] = ()
    selected_expert_parameter_roles: dict[str, str] | None = None
    stochastic_rounding: bool = False
    prodigy_beta3: float = 0.0
    prodigy_decouple: bool = True
    prodigy_use_bias_correction: bool = False
    prodigy_safeguard_warmup: bool = False
    prodigy_d0: float = 1e-6
    prodigy_d_coef: float = 1.0
    prodigy_growth_rate: float = math.inf
    prodigy_slice_p: int = 1
    lora_pairs: tuple[Any, ...] = ()
    lora_pro_damping: float = 1e-8
    muon_state_quantization: str = "none"
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_eps: float = 1e-8
    muon_rms_target: float = 0.2
    lora_muon_gauge_rebalance_interval: int = 0
    lora_muon_gauge_rebalance_alpha: float = 1.0
    router_lr_scale: float = 1.0
    moe_weight_decay: float | None = None


# Builder signature: (context) -> OptimizerBuildResult. Builtins register at
# import (below); third parties add a type via ``@register_optimizer("name")``.
OptimizerBuilder = Callable[[_OptimizerBuildContext], OptimizerBuildResult]
OptimizerRegistry: Registry[OptimizerBuilder] = Registry("optimizer")


def register_optimizer(
    name: str, capabilities: OptimizerCapabilities = _DEFAULT_CAPABILITIES,
) -> Callable[[OptimizerBuilder], OptimizerBuilder]:
    def register(builder: OptimizerBuilder) -> OptimizerBuilder:
        OptimizerRegistry.register(name, builder)
        _capabilities[name.strip().lower()] = capabilities
        return builder

    return register


class CPUOffloadOptimizer(torch.optim.Optimizer):
    """CPU-master adapter for an already constructed optimizer.

    The wrapped optimizer owns FP32 CPU shadow parameters and state. Model
    parameters remain on their execution device and only LoRA-sized values and
    gradients cross the device boundary at each optimizer step.
    """

    def __init__(
        self, optimizer: torch.optim.Optimizer, *, named_params: list[tuple[str, Any]] | None = None,
    ) -> None:
        self._inner_optimizer = optimizer
        names = {id(param): name for name, param in named_params or ()}
        self._master_names: list[str | None] = []
        self._model_shadow_pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []
        shadow_groups: list[dict[str, Any]] = []
        for group in optimizer.param_groups:
            shadow_group = {key: value for key, value in group.items() if key != "params"}
            shadows: list[torch.nn.Parameter] = []
            group_names = group.get("param_names")
            for index, model_param in enumerate(group["params"]):
                name = group_names[index] if group_names is not None else names.get(id(model_param))
                self._master_names.append(name)
                shadow = torch.nn.Parameter(
                    model_param.detach().to(device="cpu", dtype=torch.float32).clone(),
                    requires_grad=True,
                )
                shadows.append(shadow)
                self._model_shadow_pairs.append((model_param, shadow))
            shadow_group["params"] = shadows
            shadow_groups.append(shadow_group)
        super().__init__(shadow_groups, dict(getattr(optimizer, "defaults", {})))
        optimizer.param_groups = self.param_groups
        optimizer.state = self.state
        self._last_transfer_ops = 0

    @torch.no_grad()
    def rebind_master_parameters(self) -> None:
        """Refresh FP32 masters after live initialization, before the first step."""
        for model_param, shadow in self._model_shadow_pairs:
            shadow.copy_(model_param)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        if closure is not None:
            raise RuntimeError("CPUOffloadOptimizer does not support optimizer closures.")
        transfer_ops = 0
        for model_param, shadow in self._model_shadow_pairs:
            cpu_grad = getattr(model_param, "_mirai_cpu_grad", None)
            grad = cpu_grad if isinstance(cpu_grad, torch.Tensor) else model_param.grad
            if grad is None:
                shadow.grad = None
                continue
            shadow.grad = (
                grad.detach()
                if grad.device.type == "cpu" and grad.dtype == torch.float32
                else grad.detach().to(device="cpu", dtype=torch.float32)
            )
            transfer_ops += 1
        loss = self._inner_optimizer.step()
        for model_param, shadow in self._model_shadow_pairs:
            model_param.copy_(shadow.to(device=model_param.device, dtype=model_param.dtype))
            transfer_ops += 1
        self._last_transfer_ops = transfer_ops
        return loss

    def supports_offloaded_gradients(self) -> bool:
        return True

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._inner_optimizer.zero_grad(set_to_none=set_to_none)
        for model_param, _shadow in self._model_shadow_pairs:
            if hasattr(model_param, "_mirai_cpu_grad"):
                delattr(model_param, "_mirai_cpu_grad")
            if set_to_none:
                model_param.grad = None
            elif model_param.grad is not None:
                model_param.grad.zero_()

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["cpu_masters"] = {
            "version": 1,
            "names": list(self._master_names),
            "weights": [shadow.detach().clone() for _, shadow in self._model_shadow_pairs],
        }
        return state

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        state = dict(state_dict)
        if "cpu_masters" in state:
            payload = state.pop("cpu_masters")
            if not isinstance(payload, dict) or payload.get("version") != 1:
                raise ValueError("Unsupported CPU master checkpoint version.")
            if payload.get("names") != self._master_names:
                raise ValueError("CPU master parameter names or order changed.")
            weights = payload.get("weights")
            if not isinstance(weights, list) or len(weights) != len(self._model_shadow_pairs):
                raise ValueError("CPU master parameter count changed.")
            for weight, (_, shadow) in zip(weights, self._model_shadow_pairs):
                if (not isinstance(weight, torch.Tensor) or weight.dtype != torch.float32
                        or weight.shape != shadow.shape):
                    raise ValueError("Invalid CPU master parameter shape or dtype.")
        else:
            _log.warning("Checkpoint lacks FP32 CPU masters. Rebuilding from live parameters "
                         "with possible precision loss.")
            weights = [model.detach() for model, _ in self._model_shadow_pairs]

        if getattr(self._inner_optimizer, "packed_momentum", False):
            self._inner_optimizer.load_state_dict(state)
            self.state = self._inner_optimizer.state
            self.param_groups = self._inner_optimizer.param_groups
        else:
            super().load_state_dict(state)
        for weight, (model, shadow) in zip(weights, self._model_shadow_pairs):
            shadow.copy_(weight)
            model.copy_(shadow)
        self._inner_optimizer.param_groups = self.param_groups
        self._inner_optimizer.state = self.state

    def consume_transfer_ops(self) -> int:
        value = int(self._last_transfer_ops)
        self._last_transfer_ops = 0
        return value


def build_cpu_offload_optimizer(
    optimizer: torch.optim.Optimizer, *, named_params: list[tuple[str, Any]] | None = None,
) -> CPUOffloadOptimizer:
    if isinstance(optimizer, CPUOffloadOptimizer):
        return optimizer
    if optimizer.state:
        raise ValueError("CPU optimizer offload must be configured before the first update.")
    return CPUOffloadOptimizer(optimizer, named_params=named_params)


def _iter_optimizer_params(opt_params: Any) -> Any:
    for item in opt_params:
        if isinstance(item, dict):
            yield from item.get("params", [])
        else:
            yield item


def _all_params_on_cuda(opt_params: Any) -> bool:
    """True only when every optimizer parameter lives on a CUDA device.

    bitsandbytes 8-bit optimizers execute their update kernels on GPU tensors;
    if the trainable parameters are still on CPU (e.g. device dispatch withheld
    from a run), the 8-bit step fails at execution time. A ``cuda.is_available()``
    probe is therefore insufficient — the parameters themselves must be resident
    on CUDA for the 8-bit path to be usable.
    """
    params = list(_iter_optimizer_params(opt_params))
    if not params:
        return False
    return all(
        getattr(getattr(p, "device", None), "type", "cpu") == "cuda" for p in params
    )


def _safe_adamw(
    *,
    opt_params: Any,
    lr: float,
    weight_decay: float,
    has_param_groups: bool,
) -> Any:
    if has_param_groups:
        return _TORCH_ADAMW(opt_params, lr=lr)
    return _TORCH_ADAMW(opt_params, lr=lr, weight_decay=weight_decay)


def warmup_optimizer_warning(*, optimizer_type: str, warmup_steps: int) -> str | None:
    key = optimizer_type.strip().lower()
    if key == "prodigy" and warmup_steps > 0:
        return (
            "optimizer.type='prodigy' with warmup_steps > 0 applies an external warmup on top "
            "of Prodigy dynamics; this is usually discouraged. Prefer warmup_steps=0."
        )
    return None


def _is_routed_expert_parameter(name: str) -> bool:
    """Match routed MoE expert weights/adapters while excluding routers and shared experts."""
    key = name.lower()
    if _is_router_parameter(key) or "shared_expert" in key:
        return False
    parts = key.split(".")
    return any(
        part in {"experts", "routed_experts", "expert_adapters", "_mirai_expert_lora"}
        or part.startswith("expert_")
        for part in parts
    )


def build_param_groups(
    *,
    named_params,
    base_lr: float,
    weight_decay: float,
    weight_decay_filter: str,
    loraplus_lr_ratio: float,
    module_lr_multipliers: dict[str, float] | None = None,
    router_lr_scale: float = 1.0,
    moe_weight_decay: float | None = None,
    paired_param_ids: frozenset[int] | None = None,
) -> list[dict]:
    named = list(named_params)
    mode = weight_decay_filter.strip().lower()
    if mode not in {"none", "lora_b_bias", "router_aware"}:
        raise ValueError(f"Unsupported weight_decay_filter '{weight_decay_filter}'.")
    if not math.isfinite(float(router_lr_scale)) or float(router_lr_scale) <= 0.0:
        raise ValueError("router_lr_scale must be finite and > 0.")
    if moe_weight_decay is not None and (
        not math.isfinite(float(moe_weight_decay)) or float(moe_weight_decay) < 0.0
    ):
        raise ValueError("moe_weight_decay must be finite and >= 0.")

    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    multipliers = {
        str(k).strip().lower(): float(v)
        for k, v in dict(module_lr_multipliers or {}).items()
        if str(k).strip()
    }

    def _module_multiplier(name: str) -> float:
        key = name.lower()
        if "cross_attn" in key or ("cross" in key and "attn" in key):
            return float(multipliers.get("cross_attn", 1.0))
        if "self_attn" in key or ("attn" in key and "cross" not in key and "temporal" not in key):
            return float(multipliers.get("self_attn", 1.0))
        # Router parameters are nested under the sparse-MoE feed-forward module
        # (``ffn.router.weight``), so this branch must precede the ffn branch to
        # be reachable at all. Absent an explicit "router" entry it resolves to
        # the ffn multiplier, which keeps the ffn group's meaning unchanged.
        if _is_router_parameter(key):
            return float(multipliers.get("router", multipliers.get("ffn", 1.0)))
        if "ffn" in key or "mlp" in key:
            return float(multipliers.get("ffn", 1.0))
        if "temporal" in key:
            return float(multipliers.get("temporal", 1.0))
        return float(multipliers.get("other", 1.0))

    def _lr_for_name(name: str) -> float:
        lr = float(base_lr) * _module_multiplier(name)
        if _is_router_parameter(name):
            lr *= float(router_lr_scale)
        if "lora_b" in name.lower():
            lr *= float(loraplus_lr_ratio)
        return lr

    for name, param in named:
        key = name.lower()
        is_paired = paired_param_ids is not None and id(param) in paired_param_ids
        if key.startswith("objective.adaptive_weighting."):
            # EDM2 optimizes the uncertainty head without decoupled decay.
            decay_value = 0.0
        elif mode == "none":
            decay_value = (
                float(moe_weight_decay)
                if moe_weight_decay is not None and _is_routed_expert_parameter(key)
                else float(weight_decay)
            )
        elif mode == "router_aware" and _is_router_parameter(key):
            # Decay pulls router logits toward zero, which flattens the routing
            # distribution the frozen checkpoint encodes.
            decay_value = 0.0
        elif key.endswith("bias") or ("lora_b" in key and not is_paired):
            decay_value = 0.0
        elif moe_weight_decay is not None and _is_routed_expert_parameter(key):
            decay_value = float(moe_weight_decay)
        else:
            decay_value = float(weight_decay)
        lr_value = _lr_for_name(name)
        grouped.setdefault((lr_value, decay_value), []).append(param)

    out: list[dict] = []
    for (lr_value, decay_value), params_in_group in sorted(grouped.items(), key=lambda item: item[0]):
        out.append({"params": params_in_group, "lr": lr_value, "weight_decay": decay_value})
    return out


def build_optimizer(
    *,
    zenflow_async_offload: bool = False,
    zenflow_hot_expert_fraction: float = 0.2,
    zenflow_cold_update_interval: int = 2,
    params,
    named_params=None,
    optimizer_type: str,
    lr: float,
    weight_decay: float,
    weight_decay_filter: str = "none",
    loraplus_lr_ratio: float = 1.0,
    module_lr_multipliers: dict[str, float] | None = None,
    allow_fallback: bool,
    seed: int = 0,
    selected_expert_ids: Any = (),
    selected_expert_plan: dict[str, tuple[int, ...]] | None = None,
    selected_expert_parameter_roles: dict[str, str] | None = None,
    stochastic_rounding: bool = False,
    prodigy_beta3: float = 0.0,
    prodigy_decouple: bool = True,
    prodigy_use_bias_correction: bool = False,
    prodigy_safeguard_warmup: bool = False,
    prodigy_d0: float = 1e-6,
    prodigy_d_coef: float = 1.0,
    prodigy_growth_rate: float = math.inf,
    prodigy_slice_p: int = 1,
    lora_pairs: tuple[Any, ...] = (),
    lora_pro_damping: float = 1e-8,
    muon_state_quantization: str = "none",
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_ns_steps: int = 5,
    muon_eps: float = 1e-8,
    muon_rms_target: float = 0.2,
    lora_muon_gauge_rebalance_interval: int = 0,
    lora_muon_gauge_rebalance_alpha: float = 1.0,
    router_lr_scale: float = 1.0,
    moe_weight_decay: float | None = None,
) -> OptimizerBuildResult:
    if named_params is not None:
        named_params = tuple(named_params)
    param_groups = None
    normalized_type = str(optimizer_type).strip().lower()
    capabilities = get_optimizer_capabilities(normalized_type)
    paired_param_ids: frozenset[int] | None = None
    if capabilities.hybrid_lora and lora_pairs:
        paired_param_ids = frozenset(
            pid
            for pair in lora_pairs
            for pid in (id(pair.lora_a), id(pair.lora_b))
        )
    if named_params is not None and not capabilities.selected_expert:
        param_groups = build_param_groups(
            named_params=named_params,
            base_lr=lr,
            weight_decay=weight_decay,
            weight_decay_filter=weight_decay_filter,
            loraplus_lr_ratio=loraplus_lr_ratio,
            module_lr_multipliers=module_lr_multipliers,
            router_lr_scale=router_lr_scale,
            moe_weight_decay=moe_weight_decay,
            paired_param_ids=paired_param_ids,
        )
    from mirai.config.schema import canonical_muon_quantization

    quantization = canonical_muon_quantization(normalized_type, muon_state_quantization)
    opt_params = param_groups if param_groups is not None else params

    if zenflow_async_offload:
        if normalized_type != "adamw" or stochastic_rounding:
            raise ValueError("ZenFlow requires standard AdamW")
        from .zenflow_offload import ZenFlowOffload

        optimizer = ZenFlowOffload(
            opt_params, named_params=named_params or (), lr=lr, weight_decay=weight_decay,
            fraction=zenflow_hot_expert_fraction, interval=zenflow_cold_update_interval,
        )
        return OptimizerBuildResult(optimizer=optimizer, resolved_type="adamw", used_fallback=False)

    ctx = _OptimizerBuildContext(
        opt_params=opt_params,
        lr=lr,
        weight_decay=weight_decay,
        has_param_groups=param_groups is not None,
        allow_fallback=allow_fallback,
        seed=seed,
        selected_expert_ids=tuple(int(value) for value in selected_expert_ids),
        selected_expert_plan={
            str(name): tuple(int(value) for value in ids)
            for name, ids in dict(selected_expert_plan or {}).items()
        },
        selected_expert_named_params=tuple(named_params or ()),
        selected_expert_parameter_roles=selected_expert_parameter_roles,
        stochastic_rounding=bool(stochastic_rounding),
        prodigy_beta3=float(prodigy_beta3),
        prodigy_decouple=bool(prodigy_decouple),
        prodigy_use_bias_correction=bool(prodigy_use_bias_correction),
        prodigy_safeguard_warmup=bool(prodigy_safeguard_warmup),
        prodigy_d0=float(prodigy_d0),
        prodigy_d_coef=float(prodigy_d_coef),
        prodigy_growth_rate=float(prodigy_growth_rate),
        prodigy_slice_p=int(prodigy_slice_p),
        lora_pairs=tuple(lora_pairs),
        lora_pro_damping=float(lora_pro_damping),
        muon_state_quantization=quantization,
        muon_momentum=float(muon_momentum),
        muon_nesterov=bool(muon_nesterov),
        muon_ns_steps=int(muon_ns_steps),
        muon_eps=float(muon_eps),
        muon_rms_target=float(muon_rms_target),
        lora_muon_gauge_rebalance_interval=int(
            lora_muon_gauge_rebalance_interval
        ),
        lora_muon_gauge_rebalance_alpha=float(
            lora_muon_gauge_rebalance_alpha
        ),
        router_lr_scale=float(router_lr_scale),
        moe_weight_decay=None if moe_weight_decay is None else float(moe_weight_decay),
    )
    builder = OptimizerRegistry.get(normalized_type)
    return builder(ctx)


@register_optimizer("foam", OptimizerCapabilities(supports_stochastic_rounding=True))
def _build_foam(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    from .foam import FOAM

    opt = FOAM(ctx.opt_params, lr=ctx.lr, weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
               stochastic_rounding=ctx.stochastic_rounding)
    return OptimizerBuildResult(optimizer=opt, resolved_type="foam", used_fallback=False)


@register_optimizer("adamw", OptimizerCapabilities(
    supports_stochastic_rounding=True,
))
def _build_adamw(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    if ctx.stochastic_rounding:
        from mirai.core.training.optim.stochastic_rounding import (
            StochasticRoundingAdamW,
        )

        optimizer = StochasticRoundingAdamW(
            ctx.opt_params,
            lr=ctx.lr,
            weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
        )
        return OptimizerBuildResult(
            optimizer=optimizer,
            resolved_type="adamw",
            used_fallback=False,
        )
    opt = _safe_adamw(
        opt_params=ctx.opt_params,
        lr=ctx.lr,
        weight_decay=ctx.weight_decay,
        has_param_groups=ctx.has_param_groups,
    )
    return OptimizerBuildResult(optimizer=opt, resolved_type="adamw", used_fallback=False)


def _grouped_adamw(ctx: _OptimizerBuildContext, *, fused: bool) -> OptimizerBuildResult:
    if ctx.stochastic_rounding:
        raise ValueError("Grouped AdamW does not support stochastic rounding.")
    optimizer = _TORCH_ADAMW(
        ctx.opt_params,
        lr=ctx.lr,
        weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
        fused=fused,
        foreach=not fused,
    )
    name = "adamw_fused" if fused else "adamw_foreach"
    return OptimizerBuildResult(optimizer=optimizer, resolved_type=name, used_fallback=False)


@register_optimizer("adamw_foreach")
def _build_foreach_adamw(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    return _grouped_adamw(ctx, fused=False)


@register_optimizer("adamw_fused")
def _build_fused_adamw(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    return _grouped_adamw(ctx, fused=True)


def _async_cpu_adamw(ctx, compressed):
    from .async_adamw import AsyncCPUAdamW

    if ctx.stochastic_rounding:
        raise ValueError("Asynchronous AdamW does not support stochastic rounding.")
    optimizer = AsyncCPUAdamW(
        ctx.opt_params, named_params=ctx.selected_expert_named_params,
        lr=ctx.lr, weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
        compressed=compressed,
    )
    name = "async_cpu_flash_adamw" if compressed else "async_cpu_adamw"
    return OptimizerBuildResult(optimizer=optimizer, resolved_type=name, used_fallback=False)


@register_optimizer("async_cpu_adamw", OptimizerCapabilities(
    async_cpu=True,
))
def _build_async_cpu_adamw(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    return _async_cpu_adamw(ctx, False)


@register_optimizer("async_cpu_flash_adamw", OptimizerCapabilities(
    async_cpu=True,
))
def _build_async_cpu_flash_adamw(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    return _async_cpu_adamw(ctx, True)


@register_optimizer("adamw_bf16_sr", OptimizerCapabilities(
    requires_device_state=True,
))
def _build_adamw_bf16_sr(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    from mirai.core.training.optim.philox_adamw import PhiloxAdamW

    optimizer = PhiloxAdamW(
        ctx.opt_params,
        named_params=ctx.selected_expert_named_params,
        lr=ctx.lr,
        weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
    )
    return OptimizerBuildResult(optimizer=optimizer, resolved_type="adamw_bf16_sr", used_fallback=False)


@register_optimizer("adamw_8bit_sr", OptimizerCapabilities(
    supports_stochastic_rounding=True, requires_device_state=True,
))
def _build_adamw_8bit_sr(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    from mirai.core.training.optim.adamw_8bit_sr import AdamW8BitSR

    optimizer = AdamW8BitSR(
        ctx.opt_params,
        seed=ctx.seed,
        named_params=ctx.selected_expert_named_params or None,
        lr=ctx.lr,
        weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
    )
    return OptimizerBuildResult(optimizer=optimizer, resolved_type="adamw_8bit_sr", used_fallback=False)


@register_optimizer("flash_adamw", OptimizerCapabilities(
    requires_device_state=True,
))
def _build_flash_adamw(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    from mirai.core.training.optim.flash_adamw import FlashAdamWReference

    optimizer = FlashAdamWReference(
        ctx.opt_params,
        lr=ctx.lr,
        weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
    )
    return OptimizerBuildResult(optimizer=optimizer, resolved_type="flash_adamw", used_fallback=False)


@register_optimizer("flash_adamw_fused", OptimizerCapabilities(
    requires_device_state=True,
))
def _build_flash_adamw_fused(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    from mirai.core.training.optim.flash_adamw import build_fused_flash_adamw

    optimizer = build_fused_flash_adamw(
        ctx.opt_params,
        lr=ctx.lr,
        weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
    )
    return OptimizerBuildResult(optimizer=optimizer, resolved_type="flash_adamw_fused", used_fallback=False)


@register_optimizer("lora_pro_adamw", OptimizerCapabilities(
    supports_stochastic_rounding=True, paired_lora=True, requires_zero_decay=True,
))
def _build_lora_pro_adamw(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    from mirai.core.training.optim.lora_pro import LoRAProAdamW

    optimizer = LoRAProAdamW(
        ctx.opt_params,
        pairs=ctx.lora_pairs,
        lr=ctx.lr,
        weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
        damping=ctx.lora_pro_damping,
        stochastic_rounding=ctx.stochastic_rounding,
    )
    return OptimizerBuildResult(
        optimizer=optimizer,
        resolved_type="lora_pro_adamw",
        used_fallback=False,
    )


@register_optimizer("muon_8bit", OptimizerCapabilities(muon=True))
@register_optimizer("muon_q4", OptimizerCapabilities(muon=True))
def _build_lowbit_muon(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    from .muon_lowbit import Muon8Bit, MuonQ4

    cls = Muon8Bit if ctx.muon_state_quantization == "int8" else MuonQ4
    optimizer = cls(
        ctx.opt_params, lr=ctx.lr, weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
        momentum=ctx.muon_momentum, nesterov=ctx.muon_nesterov, ns_steps=ctx.muon_ns_steps,
        eps=ctx.muon_eps, rms_target=ctx.muon_rms_target,
    )
    return OptimizerBuildResult(optimizer=optimizer, resolved_type=cls.name, used_fallback=False)


@register_optimizer("lora_muon", OptimizerCapabilities(
    supports_stochastic_rounding=True, paired_lora=True, muon=True,
))
def _build_lora_muon(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    from mirai.core.training.optim.lora_muon import LoRAMuon

    optimizer = LoRAMuon(
        ctx.opt_params,
        pairs=ctx.lora_pairs,
        lr=ctx.lr,
        momentum=ctx.muon_momentum,
        weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
        gauge_rebalance_interval=ctx.lora_muon_gauge_rebalance_interval,
        gauge_rebalance_alpha=ctx.lora_muon_gauge_rebalance_alpha,
        stochastic_rounding=ctx.stochastic_rounding,
    )
    return OptimizerBuildResult(
        optimizer=optimizer,
        resolved_type="lora_muon",
        used_fallback=False,
    )


@register_optimizer("lora_muon_hybrid", OptimizerCapabilities(
    supports_stochastic_rounding=True, hybrid_lora=True, muon=True,
))
def _build_lora_muon_hybrid(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    from mirai.core.training.optim.lora_muon import LoRAMuonHybrid

    optimizer = LoRAMuonHybrid(
        ctx.opt_params,
        pairs=ctx.lora_pairs,
        named_params=ctx.selected_expert_named_params,
        lr=ctx.lr,
        momentum=ctx.muon_momentum,
        nesterov=ctx.muon_nesterov,
        ns_steps=ctx.muon_ns_steps,
        eps=ctx.muon_eps,
        rms_target=ctx.muon_rms_target,
        weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
        router_lr_scale=ctx.router_lr_scale,
        gauge_rebalance_interval=ctx.lora_muon_gauge_rebalance_interval,
        gauge_rebalance_alpha=ctx.lora_muon_gauge_rebalance_alpha,
        stochastic_rounding=ctx.stochastic_rounding,
        router_lr_scale_applied=ctx.has_param_groups,
    )
    return OptimizerBuildResult(
        optimizer=optimizer,
        resolved_type="lora_muon_hybrid",
        used_fallback=False,
    )


@register_optimizer("selected_expert_adamw", OptimizerCapabilities(
    supports_stochastic_rounding=True, selected_expert=True,
))
def _build_selected_expert_adamw(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    return _build_selected_expert_adamw_family(ctx, low_bit=False)


def _build_selected_expert_adamw_family(
    ctx: _OptimizerBuildContext,
    *,
    low_bit: bool,
) -> OptimizerBuildResult:
    if ctx.has_param_groups:
        raise ValueError(
            "selected_expert_adamw requires ungrouped expert tensors; "
            "weight-decay and LoRA+ parameter grouping must be disabled."
        )
    from mirai.core.training.optim.selected_expert_adamw import SelectedExpertAdamW
    from mirai.core.training.optim.low_bit_state import (
        SOLO_4_2_BETAS,
        SOLO_4_2_STATE_FORMAT,
    )

    effective_wd = ctx.moe_weight_decay if ctx.moe_weight_decay is not None else ctx.weight_decay
    optimizer = SelectedExpertAdamW(
        ctx.opt_params,
        expert_ids=ctx.selected_expert_ids,
        named_params=ctx.selected_expert_named_params,
        expert_ids_by_name=ctx.selected_expert_plan,
        lr=ctx.lr,
        weight_decay=effective_wd,
        stochastic_rounding=ctx.stochastic_rounding,
        betas=SOLO_4_2_BETAS if low_bit else (0.9, 0.999),
        state_format=SOLO_4_2_STATE_FORMAT if low_bit else "native",
    )
    resolved_type = (
        "selected_expert_adamw_4_2bit" if low_bit else "selected_expert_adamw"
    )
    return OptimizerBuildResult(
        optimizer=optimizer,
        resolved_type=resolved_type,
        used_fallback=False,
    )


@register_optimizer("selected_expert_adamw_4_2bit", OptimizerCapabilities(
    supports_stochastic_rounding=True, selected_expert=True,
))
def _build_selected_expert_adamw_4_2bit(
    ctx: _OptimizerBuildContext,
) -> OptimizerBuildResult:
    return _build_selected_expert_adamw_family(ctx, low_bit=True)


@register_optimizer("selected_expert_adam_mini", OptimizerCapabilities(
    supports_stochastic_rounding=True, selected_expert=True,
))
def _build_selected_expert_adam_mini(
    ctx: _OptimizerBuildContext,
) -> OptimizerBuildResult:
    if ctx.has_param_groups:
        raise ValueError(
            "selected_expert_adam_mini requires ungrouped expert tensors; "
            "weight-decay and LoRA+ parameter grouping must be disabled."
        )
    from mirai.core.training.optim.selected_expert_adam_mini import (
        SelectedExpertAdamMini,
    )

    effective_wd = ctx.moe_weight_decay if ctx.moe_weight_decay is not None else ctx.weight_decay
    optimizer = SelectedExpertAdamMini(
        ctx.opt_params,
        expert_ids=ctx.selected_expert_ids,
        named_params=ctx.selected_expert_named_params,
        expert_ids_by_name=ctx.selected_expert_plan,
        lr=ctx.lr,
        weight_decay=effective_wd,
        stochastic_rounding=ctx.stochastic_rounding,
    )
    return OptimizerBuildResult(
        optimizer=optimizer,
        resolved_type="selected_expert_adam_mini",
        used_fallback=False,
    )


def _build_selected_expert_skew_mesh(ctx: _OptimizerBuildContext, *, mesh_full: bool, hidden: bool = False) -> OptimizerBuildResult:
    if ctx.has_param_groups:
        raise ValueError("Selected-expert SkewAdam and MESH-Full require ungrouped tensors.")
    from mirai.core.training.optim.selected_expert_skew_mesh import (
        SelectedExpertMESHFull,
        SelectedExpertMESH,
        SelectedExpertSkewAdam,
    )

    cls = SelectedExpertMESH if hidden else SelectedExpertMESHFull if mesh_full else SelectedExpertSkewAdam
    name = "selected_expert_mesh" if hidden else "selected_expert_mesh_full" if mesh_full else "selected_expert_skew_adam"
    optimizer = cls(
        ctx.opt_params,
        expert_ids=ctx.selected_expert_ids,
        named_params=ctx.selected_expert_named_params,
        expert_ids_by_name=ctx.selected_expert_plan,
        parameter_roles=ctx.selected_expert_parameter_roles,
        lr=ctx.lr,
        weight_decay=ctx.weight_decay,
        moe_weight_decay=ctx.moe_weight_decay,
        stochastic_rounding=ctx.stochastic_rounding,
    )
    return OptimizerBuildResult(optimizer=optimizer, resolved_type=name, used_fallback=False)


@register_optimizer("selected_expert_skew_adam", OptimizerCapabilities(
    supports_stochastic_rounding=True, selected_expert=True, skew_mesh=True,
))
def _build_selected_expert_skew_adam(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    return _build_selected_expert_skew_mesh(ctx, mesh_full=False)


@register_optimizer("selected_expert_mesh_full", OptimizerCapabilities(
    supports_stochastic_rounding=True, selected_expert=True, skew_mesh=True,
))
def _build_selected_expert_mesh_full(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    return _build_selected_expert_skew_mesh(ctx, mesh_full=True)


@register_optimizer("selected_expert_mesh", OptimizerCapabilities(
    supports_stochastic_rounding=True, selected_expert=True, skew_mesh=True, hidden_momentum=True,
))
def _build_selected_expert_mesh(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    return _build_selected_expert_skew_mesh(ctx, mesh_full=False, hidden=True)


def _build_selected_expert_muon_family(
    ctx: _OptimizerBuildContext,
    *,
    adaptive: bool,
) -> OptimizerBuildResult:
    if ctx.has_param_groups:
        raise ValueError(
            "Selected-expert Muon requires ungrouped expert tensors; "
            "parameter grouping must be disabled."
        )
    from mirai.core.training.optim.selected_expert_muon import (
        SelectedExpertAdaMuon,
        SelectedExpertMuon,
    )

    optimizer_type = (
        "selected_expert_adamuon" if adaptive else "selected_expert_muon"
    )
    optimizer_cls = SelectedExpertAdaMuon if adaptive else SelectedExpertMuon
    effective_wd = ctx.moe_weight_decay if ctx.moe_weight_decay is not None else ctx.weight_decay
    optimizer = optimizer_cls(
        ctx.opt_params,
        expert_ids=ctx.selected_expert_ids,
        named_params=ctx.selected_expert_named_params,
        expert_ids_by_name=ctx.selected_expert_plan,
        lr=ctx.lr,
        weight_decay=effective_wd,
        momentum=ctx.muon_momentum,
        nesterov=ctx.muon_nesterov,
        ns_steps=ctx.muon_ns_steps,
        eps=ctx.muon_eps,
        rms_target=ctx.muon_rms_target,
        stochastic_rounding=ctx.stochastic_rounding,
    )
    return OptimizerBuildResult(
        optimizer=optimizer,
        resolved_type=optimizer_type,
        used_fallback=False,
    )


@register_optimizer("selected_expert_muon", OptimizerCapabilities(
    supports_stochastic_rounding=True, selected_expert=True, muon=True,
))
def _build_selected_expert_muon(
    ctx: _OptimizerBuildContext,
) -> OptimizerBuildResult:
    return _build_selected_expert_muon_family(ctx, adaptive=False)


@register_optimizer("selected_expert_adamuon", OptimizerCapabilities(
    supports_stochastic_rounding=True, selected_expert=True, muon=True,
))
def _build_selected_expert_adamuon(
    ctx: _OptimizerBuildContext,
) -> OptimizerBuildResult:
    return _build_selected_expert_muon_family(ctx, adaptive=True)


@register_optimizer("prodigy")
def _build_prodigy(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    opt = Prodigy(
        ctx.opt_params,
        lr=ctx.lr,
        weight_decay=0.0 if ctx.has_param_groups else ctx.weight_decay,
        beta3=None if ctx.prodigy_beta3 == 0.0 else ctx.prodigy_beta3,
        decouple=ctx.prodigy_decouple,
        use_bias_correction=ctx.prodigy_use_bias_correction,
        safeguard_warmup=ctx.prodigy_safeguard_warmup,
        d0=ctx.prodigy_d0,
        d_coef=ctx.prodigy_d_coef,
        growth_rate=ctx.prodigy_growth_rate,
        slice_p=ctx.prodigy_slice_p,
    )
    return OptimizerBuildResult(optimizer=opt, resolved_type="prodigy", used_fallback=False)


@register_optimizer("adamw_8bit", OptimizerCapabilities(
    bitsandbytes=True,
))
def _build_adamw_8bit(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("bitsandbytes AdamW8bit requires CUDA runtime.")
        if not _all_params_on_cuda(ctx.opt_params):
            raise RuntimeError(
                "bitsandbytes AdamW8bit requires trainable parameters resident on CUDA."
            )
        bnb = importlib.import_module("bitsandbytes")
        if not hasattr(getattr(bnb, "optim", None), "AdamW8bit"):
            raise RuntimeError("bitsandbytes install lacks AdamW8bit.")
        if not ctx.has_param_groups:
            opt = bnb.optim.AdamW8bit(ctx.opt_params, lr=ctx.lr, weight_decay=ctx.weight_decay)
        else:
            opt = bnb.optim.AdamW8bit(ctx.opt_params, lr=ctx.lr)
        return OptimizerBuildResult(
            optimizer=opt,
            resolved_type="adamw_8bit",
            used_fallback=False,
        )
    except Exception as exc:
        if not ctx.allow_fallback:
            raise RuntimeError(
                "optimizer.type='adamw_8bit' requested but bitsandbytes is unavailable."
            ) from exc
        warnings.warn(
            f"optimizer.type='adamw_8bit' unavailable ({exc}); falling back to adamw.",
            stacklevel=2,
        )
        opt = _safe_adamw(
            opt_params=ctx.opt_params,
            lr=ctx.lr,
            weight_decay=ctx.weight_decay,
            has_param_groups=ctx.has_param_groups,
        )
        return OptimizerBuildResult(optimizer=opt, resolved_type="adamw", used_fallback=True)


@register_optimizer("adafactor")
def _build_adafactor(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    try:
        # Prefer transformers.optimization.Adafactor, then pytorch_optimizer.
        try:
            tf_opt = importlib.import_module("transformers.optimization")
            Adafactor = tf_opt.Adafactor
        except (ModuleNotFoundError, AttributeError):
            pytorch_opt = importlib.import_module("pytorch_optimizer")
            Adafactor = pytorch_opt.Adafactor
        # Adafactor manages its own LR schedule; pass lr=None for adaptive mode.
        if not ctx.has_param_groups:
            opt = Adafactor(
                ctx.opt_params,
                lr=ctx.lr,
                weight_decay=ctx.weight_decay,
                relative_step=False,
                scale_parameter=False,
            )
        else:
            opt = Adafactor(ctx.opt_params, lr=ctx.lr, relative_step=False, scale_parameter=False)
        return OptimizerBuildResult(
            optimizer=opt, resolved_type="adafactor", used_fallback=False
        )
    except Exception as exc:
        if not ctx.allow_fallback:
            raise RuntimeError(
                "optimizer.type='adafactor' requested but neither transformers nor "
                "pytorch_optimizer is available."
            ) from exc
        warnings.warn(
            f"optimizer.type='adafactor' unavailable ({exc}); falling back to adamw.",
            stacklevel=2,
        )
        opt = _safe_adamw(
            opt_params=ctx.opt_params,
            lr=ctx.lr,
            weight_decay=ctx.weight_decay,
            has_param_groups=ctx.has_param_groups,
        )
        return OptimizerBuildResult(optimizer=opt, resolved_type="adamw", used_fallback=True)


@register_optimizer("lion")
def _build_lion(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    try:
        pytorch_opt = importlib.import_module("pytorch_optimizer")
        LionCls = pytorch_opt.Lion
    except (ModuleNotFoundError, AttributeError):
        from mirai.core.training.optim.lion import LionFallback as LionCls  # type: ignore[assignment]
    if not ctx.has_param_groups:
        opt = LionCls(ctx.opt_params, lr=ctx.lr, weight_decay=ctx.weight_decay)
    else:
        opt = LionCls(ctx.opt_params, lr=ctx.lr)
    return OptimizerBuildResult(optimizer=opt, resolved_type="lion", used_fallback=False)


@register_optimizer("came")
def _build_came(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    try:
        pytorch_opt = importlib.import_module("pytorch_optimizer")
        CAME = pytorch_opt.CAME
        if not ctx.has_param_groups:
            opt = CAME(ctx.opt_params, lr=ctx.lr, weight_decay=ctx.weight_decay)
        else:
            opt = CAME(ctx.opt_params, lr=ctx.lr)
        return OptimizerBuildResult(optimizer=opt, resolved_type="came", used_fallback=False)
    except (ModuleNotFoundError, AttributeError) as exc_came:
        if not ctx.allow_fallback:
            raise RuntimeError(
                "optimizer.type='came' requested but pytorch_optimizer.CAME "
                "is unavailable and optimizer.allow_fallback=false."
            ) from exc_came
        # First fallback: adafactor (same memory-efficient spirit)
        try:
            try:
                tf_opt = importlib.import_module("transformers.optimization")
                Adafactor = tf_opt.Adafactor
            except (ModuleNotFoundError, AttributeError):
                pytorch_opt2 = importlib.import_module("pytorch_optimizer")
                Adafactor = pytorch_opt2.Adafactor
            warnings.warn(
                f"optimizer.type='came' unavailable ({exc_came}); falling back to adafactor.",
                stacklevel=2,
            )
            if not ctx.has_param_groups:
                opt = Adafactor(
                    ctx.opt_params,
                    lr=ctx.lr,
                    weight_decay=ctx.weight_decay,
                    relative_step=False,
                    scale_parameter=False,
                )
            else:
                opt = Adafactor(
                    ctx.opt_params, lr=ctx.lr, relative_step=False, scale_parameter=False
                )
            return OptimizerBuildResult(
                optimizer=opt, resolved_type="adafactor", used_fallback=True
            )
        except Exception:
            warnings.warn(
                "optimizer.type='came' and adafactor both unavailable; falling back to adamw.",
                stacklevel=2,
            )
            opt = _safe_adamw(
                opt_params=ctx.opt_params,
                lr=ctx.lr,
                weight_decay=ctx.weight_decay,
                has_param_groups=ctx.has_param_groups,
            )
        return OptimizerBuildResult(
            optimizer=opt, resolved_type="adamw", used_fallback=True
        )


@register_optimizer("paged_adamw_8bit", OptimizerCapabilities(
    bitsandbytes=True, paged=True,
))
def _build_paged_adamw_8bit(ctx: _OptimizerBuildContext) -> OptimizerBuildResult:
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("bitsandbytes PagedAdamW8bit requires CUDA runtime.")
        if not _all_params_on_cuda(ctx.opt_params):
            raise RuntimeError(
                "bitsandbytes PagedAdamW8bit requires trainable parameters resident on CUDA."
            )
        bnb = importlib.import_module("bitsandbytes")
        optimizer_cls = getattr(getattr(bnb, "optim", None), "PagedAdamW8bit", None)
        if optimizer_cls is None:
            raise RuntimeError("bitsandbytes install lacks PagedAdamW8bit.")
        if not ctx.has_param_groups:
            opt = optimizer_cls(ctx.opt_params, lr=ctx.lr, weight_decay=ctx.weight_decay)
        else:
            opt = optimizer_cls(ctx.opt_params, lr=ctx.lr)
        return OptimizerBuildResult(
            optimizer=opt,
            resolved_type="paged_adamw_8bit",
            used_fallback=False,
        )
    except Exception as exc:
        if not ctx.allow_fallback:
            raise RuntimeError(
                "optimizer.type='paged_adamw_8bit' requested but "
                "bitsandbytes PagedAdamW8bit is unavailable."
            ) from exc
        warnings.warn(
            "optimizer.type='paged_adamw_8bit' unavailable "
            f"({exc}); falling back to adamw.",
            stacklevel=2,
        )
        opt = _safe_adamw(
            opt_params=ctx.opt_params,
            lr=ctx.lr,
            weight_decay=ctx.weight_decay,
            has_param_groups=ctx.has_param_groups,
        )
        return OptimizerBuildResult(
            optimizer=opt, resolved_type="adamw", used_fallback=True
        )


def offload_optimizer_state_to_cpu(optimizer: torch.optim.Optimizer) -> int:
    if isinstance(optimizer, CPUOffloadOptimizer):
        return optimizer.consume_transfer_ops()
    moved = 0
    for state in optimizer.state.values():
        if not isinstance(state, dict):
            continue
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.detach().cpu()
                moved += 1
    return moved


SELECTED_EXPERT_OPTIMIZER_TYPES = frozenset(
    name for name, caps in OPTIMIZER_CAPABILITIES.items() if caps.selected_expert
)
