"""LingBot bindings for the provider-neutral ESEA router contract."""

from __future__ import annotations

from typing import Any

from mirai.core.moe.routing.esea_schedule import ESEATarget


def build_esea_target(target: Any) -> ESEATarget:
    host = target.host
    router = host.router
    original_name = router._route_selection_layer_name

    def validate_baseline() -> None:
        if (router.training or router._route_selection_extension is not None
                or router._route_score_extension is not None or router._router_logit_extension is not None
                or router._lightweight_expert_extension is not None or router._expert_choice_extension is not None
                or router._expert_deletion_plan is not None or router.decoupled_routing is not None
                or bool(getattr(router, "_subset_size", 0))
                or router._dataset_routing_mode != "emergent"
                or getattr(router, "_dataset_token_allowed", None) is not None
                or getattr(router, "saliency_harnessing", None) is not None
                or host.chain_of_experts is not None
                or host._mirai_expert_input_scale is not None
                or host._mirai_adjugate_expert_extension is not None):
            raise ValueError("ESEA requires an unmodified evaluation token-choice router and expert path.")

    def capture_routes(rows: Any) -> tuple[Any, Any]:
        return (router.last_top_indices.index_select(0, rows),
                router.last_top_scores.index_select(0, rows))

    def set_selector(selector: Any) -> None:
        router.set_route_selection_extension(
            layer_name=target.name if selector is not None else original_name,
            selector=selector,
        )

    return ESEATarget(
        name=str(target.name), num_experts=int(target.num_experts), top_k=int(target.top_k),
        n_group=int(target.n_group), topk_group=int(target.topk_group),
        norm_topk_prob=bool(target.norm_topk_prob), route_scale=float(target.route_scale),
        validate_baseline=validate_baseline,
        get_capture_observer=host.get_diet_capture_observer,
        set_capture_observer=host.set_diet_capture_observer,
        capture_routes=capture_routes,
        get_selector=lambda: router._route_selection_extension,
        set_selector=set_selector,
    )
