"""LingBot route and runtime identity for packed expert recovery."""

from __future__ import annotations

import json
import platform
from typing import Any

import torch

from .scalar_expert_folding import _runtime_identity


def recovery_runtime_identity(pipeline: Any, device: torch.device) -> str:
    return json.dumps({
        "model": _runtime_identity(pipeline), "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": str(device), "device_name": torch.cuda.get_device_name(device),
        "capability": torch.cuda.get_device_capability(device), "cpu": platform.processor(),
        "threads": torch.get_num_threads(),
    }, sort_keys=True, separators=(",", ":"), allow_nan=False)


def recovery_layout(pipeline: Any, layers: tuple[Any, ...]) -> dict[str, dict[str, Any]]:
    if (any(module.training for module in pipeline.transformer.modules())
            or pipeline._moe_routing_mode != "token_choice"
            or pipeline._cache_aware_routing_mode != "off"):
        raise ValueError("Expert recovery requires evaluation with unmodified token-choice routing.")
    result = {}
    for layer in layers:
        parts = layer.name.split(".")
        if len(parts) != 4 or parts[0] != "blocks" or parts[2:] != ["ffn", "experts"]:
            raise ValueError("Expert recovery requires named native sparse layers.")
        ffn = pipeline.transformer.blocks[int(parts[1])].ffn
        owner, router = ffn.experts, ffn.router
        if (owner is not layer.owner or int(router.num_experts) != int(owner.num_experts)
                or not 1 <= int(router.top_k) <= int(owner.num_experts)
                or any(getattr(router, name, None) is not None for name in (
                    "_expert_deletion_plan", "_expert_choice_extension", "_lightweight_expert_extension",
                    "_route_selection_extension", "_route_score_extension", "_router_logit_extension",
                    "_router_distillation_extension", "decoupled_routing", "_dataset_token_allowed"))
                or bool(router._subset_size) or router._dataset_hard_active
                or router._dataset_routing_mode != "emergent" or router._dataset_domain_experts
                or float(router._dataset_prior_scale) != 0.0):
            raise ValueError("Expert recovery requires fixed unmodified native routes.")
        gate = owner.projection_for_role("gate")
        down = owner.projection_for_role("down")
        projections = {name: {"shape": list(owner.expert_weight_shape(name)),
                              "group_size": int(getattr(owner, f"{name}_group_size"))}
                       for name in owner.expert_mlp_spec.tensor_names}
        result[layer.name] = {
            "experts": int(owner.num_experts), "input_width": int(owner.expert_weight_shape(gate)[2]),
            "output_width": int(owner.expert_weight_shape(down)[1]),
            "cache_namespace": owner._expert_device_cache_namespace,
            "projections": projections,
            "mlp": {"activation": owner.expert_mlp_spec.activation,
                    "combiner": owner.expert_mlp_spec.combiner,
                    "roles": {role: owner.projection_for_role(role) for role in ("gate", "up", "down")}},
            "routing": {"top_k": int(router.top_k), "score_func": str(router.score_func),
                        "normalize": bool(router.norm_topk_prob), "route_scale": float(router.route_scale),
                        "n_group": int(router.n_group or 1), "topk_group": int(router.topk_group or 1)},
        }
    if not result:
        raise ValueError("Expert recovery requires native sparse expert layers.")
    return result


__all__ = ["recovery_layout", "recovery_runtime_identity"]
