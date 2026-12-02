"""Native parameter ownership for mixed selected-expert training."""

from __future__ import annotations

import torch

from mirai.core.training.optim.selected_expert_skew_mesh import OptimizerParameterRole
from mirai.vendors.lingbot_video.transformer_lingbot_video import (
    LingBotVideoGroupedExperts,
    LingBotVideoRouter,
    LingBotVideoSparseMoeBlock,
)


def bind_lingbot_selected_expert_roles(transformer):
    """Classify each dense transformer parameter by its native owning module."""
    named = tuple(transformer.named_parameters(remove_duplicate=False))
    if not named or len({id(parameter) for _, parameter in named}) != len(named):
        raise ValueError("Mixed selected-expert training requires unique transformer parameters.")
    blocks = [module for module in transformer.modules() if type(module) is LingBotVideoSparseMoeBlock]
    if not blocks:
        raise ValueError("Mixed selected-expert training requires native sparse MoE blocks.")
    expert_ids, router_ids = set(), set()
    for block in blocks:
        experts, router = block.experts, block.router
        if type(experts) is not LingBotVideoGroupedExperts or type(router) is not LingBotVideoRouter:
            raise ValueError("Mixed selected-expert training requires native expert and router ownership.")
        expert_named = dict(experts.named_parameters())
        router_named = dict(router.named_parameters())
        if set(expert_named) != {"w1", "w2", "w3"} or set(router_named) != {"weight"}:
            raise ValueError("Mixed selected-expert training requires unmodified expert and router modules.")
        expert_ids.update(id(parameter) for parameter in expert_named.values())
        router_ids.update(id(parameter) for parameter in router_named.values())
    if (len(expert_ids) != 3 * len(blocks) or len(router_ids) != len(blocks)
            or expert_ids & router_ids):
        raise ValueError("Mixed selected-expert ownership overlaps across MoE blocks.")
    all_experts = {id(module) for module in transformer.modules()
                   if getattr(module, "mirai_expert_tensor_host", False)}
    all_routers = {id(module) for module in transformer.modules() if isinstance(module, LingBotVideoRouter)}
    if (all_experts != {id(block.experts) for block in blocks}
            or all_routers != {id(block.router) for block in blocks}):
        raise ValueError("Mixed selected-expert training found unowned expert or router modules.")
    result = {}
    for name, parameter in named:
        if (not parameter.is_floating_point() or parameter.layout != torch.strided
                or parameter.is_meta or parameter.numel() == 0):
            raise ValueError(f"Mixed selected-expert parameter {name!r} is not a materialized dense floating tensor.")
        role = (OptimizerParameterRole.EXPERT if id(parameter) in expert_ids else
                OptimizerParameterRole.ROUTER if id(parameter) in router_ids else
                OptimizerParameterRole.BACKBONE)
        result[name] = (parameter, role)
    if {role for _, role in result.values()} != set(OptimizerParameterRole):
        raise ValueError("Mixed selected-expert training requires backbone, expert, and router parameters.")
    return result
