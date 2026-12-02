"""LingBot binding for artifact-backed cache-aware inference."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import torch

from mirai.core.models.bsa_selectors import west_adapter_signature
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.moe.adaptation.cache_aware_router import (
    CacheAvailability,
    CacheAwareRoutes,
    ReuseHistory,
    ReusePredictorArtifact,
    cecar_logit_selection,
)
from mirai.core.moe.routing.esea_schedule import fingerprint_model
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock


def _layers(pipeline: Any, device: torch.device) -> list[tuple[str, Any, Any]]:
    cache = pipeline._expert_device_cache
    if not cache.enabled or cache.admission_policy != "lru":
        raise ValueError("CECAR requires an enabled LRU expert device cache.")
    if pipeline.transformer.training or pipeline._cache_aware_routing_mode != "off":
        raise ValueError("CECAR requires evaluation with MaskCoFT disabled.")
    policy = pipeline._moe_optimization_policy
    if (pipeline._moe_routing_mode != "token_choice" or policy.moe_routed_gemm != "disabled"
            or policy.moe_expert_autograd != "standard" or policy.moe_fused_gated_mlp
            or (policy.moe_gemm_backend_forward or policy.moe_gemm_backend) not in {"auto", "bmm"}):
        raise ValueError("CECAR requires standard direct token-choice expert execution.")
    result = []
    namespaces = set()
    for index, block in enumerate(pipeline.transformer.blocks):
        ffn = block.ffn
        if not isinstance(ffn, LingBotVideoSparseMoeBlock):
            continue
        router, owner = ffn.router, ffn.experts
        if (type(owner) is not CompressedGroupedExperts or owner._quant_format != "int8"
                or owner.expert_weight_access not in {"active_dequant", "chunked_dequant"}
                or owner._expert_device_cache is not cache or not owner._expert_device_cache_namespace
                or owner._expert_device_cache_namespace in namespaces or owner._packed_source is not None
                or owner._physical_weight_provider is not None or owner._expert_deletion_plan is not None
                or owner._routed_adapter_gate is not None or owner._expert_rotation_keys
                or owner.has_ragged_intermediate_widths() or owner._flexmoe_channel_mask is not None
                or getattr(owner, "_temporal_expert_run", None) is not None
                or ffn.chain_of_experts is not None or ffn._mirai_token_chunk_policy is not None
                or ffn.adjugate_experts is not None or ffn._mirai_adjugate_expert_extension is not None
                or ffn._mirai_expert_input_scale is not None
                or router._expert_deletion_plan is not None or router._expert_choice_extension is not None
                or router._lightweight_expert_extension is not None or router._route_selection_extension is not None
                or router._route_score_extension is not None or router._router_logit_extension is not None
                or router.decoupled_routing is not None or bool(getattr(router, "_subset_size", 0))
                or getattr(router, "_dataset_token_allowed", None) is not None):
            raise ValueError("CECAR requires unmodified, materialized packed INT8 expert execution.")
        if getattr(ffn._mirai_moe_kernel_backend, "name", "") != "torch_chunked":
            raise ValueError("CECAR requires the direct torch_chunked expert backend.")
        owner.expert_cache_availability(device)
        namespaces.add(owner._expert_device_cache_namespace)
        result.append((f"blocks.{index}.ffn", ffn, owner))
    if not result:
        raise ValueError("CECAR requires at least one packed expert layer.")
    return result


def cecar_lineage(pipeline: Any, *, device: Any, scope: dict[str, Any]) -> dict[str, Any]:
    """Describe the loaded model and exact sampling scope for predictor training."""
    target = torch.device(device)
    layers = _layers(pipeline, target)
    required = {"task", "frames", "height", "width", "steps", "scheduler", "cfg_scale", "dtype"}
    if not isinstance(scope, dict) or set(scope) != required:
        raise ValueError("CECAR sampling scope is incomplete.")
    topology = []
    for name, ffn, owner in layers:
        router = ffn.router
        available = owner.expert_cache_availability(target)
        topology.append({
            "name": name, "num_experts": int(router.num_experts), "top_k": int(router.top_k),
            "n_group": int(router.n_group or 1), "topk_group": int(router.topk_group or 1),
            "score_func": str(router.score_func), "normalize": bool(router.norm_topk_prob),
            "route_scale": float(router.route_scale), "namespace": available.layout.namespace,
            "projections": list(available.layout.projections),
            "mapping": list(available.layout.logical_to_physical),
            "shapes": [list(owner.expert_weight_shape(p)) for p in available.layout.projections],
        })
    return {"model_sha256": fingerprint_model(pipeline.transformer),
            "adapter_sha256": west_adapter_signature(pipeline.transformer),
            "scope": {**scope, "cache_bytes": int(pipeline._expert_device_cache.snapshot()["capacity_bytes"]),
                      "layers": topology}}


class CecarRun:
    def __init__(self, layers: list[tuple[str, Any, Any]], artifact: ReusePredictorArtifact,
                 device: torch.device, cache: Any) -> None:
        self.layers, self.artifact, self.device, self.cache = layers, artifact, device, cache
        self.scorer = artifact.validate().to(device=device)
        self.generation, _ = cache.availability_snapshot()
        self.branch = ""
        self.step = -1
        self.histories: dict[tuple[str, str], ReuseHistory] = {}
        self.pending: dict[str, tuple[CacheAvailability, torch.Tensor]] = {}
        self.visited: set[str] = set()
        self.next_step = {"cond": 0, "uncond": 0}

    def begin_branch(self, step: int, branch: str) -> None:
        if (self.branch or branch not in {"cond", "uncond"} or type(step) is not int
                or step != self.next_step.get(branch)):
            raise ValueError("CECAR requires distinct sequential CFG branches.")
        if self.cache.availability_snapshot()[0] != self.generation:
            raise ValueError("CECAR cache generation changed during inference.")
        self.step, self.branch = step, branch
        self.visited.clear()

    def end_branch(self) -> None:
        if not self.branch or self.pending or len(self.visited) != len(self.layers):
            raise RuntimeError("CECAR requires exactly one completed visit per expert layer and branch.")
        self.next_step[self.branch] += 1
        self.branch = ""

    def select(self, name: str, ffn: Any, owner: Any, logits: torch.Tensor,
               indices: torch.Tensor, *, training: bool, native_gate_scores: torch.Tensor,
               native_top_weights: torch.Tensor, valid_token_mask: Any, route_scope_mask: Any,
               norm_topk_prob: bool, route_scale: float, **_: Any) -> CacheAwareRoutes:
        if training or not self.branch or name in self.pending or name in self.visited:
            raise RuntimeError("CECAR selector is outside its inference branch.")
        for mask in (valid_token_mask, route_scope_mask):
            if mask is not None and not bool(torch.as_tensor(mask, dtype=torch.bool).all()):
                raise ValueError("CECAR requires all routed tokens to be eligible.")
        before = owner.expert_cache_availability(logits.device)
        mapping = before.layout.logical_to_physical
        count = max((x for x in mapping if x is not None), default=-1) + 1
        if before.generation != self.generation or count < 1:
            raise ValueError("CECAR expert layout or cache generation changed.")
        key = (name, self.branch)
        sequence = f"{name}/{self.branch}"
        history = self.histories.setdefault(key, ReuseHistory(sequence=sequence, generation=self.generation,
                                                               physical_experts=count))
        router = ffn.router
        def choices(adjusted: torch.Tensor) -> torch.Tensor:
            scores = adjusted.softmax(dim=-1) if router.score_func == "softmax" else adjusted.sigmoid()
            scores = scores + router.e_score_correction_bias.unsqueeze(0)
            return router._group_limited_choice_scores(scores) if int(router.n_group or 1) > 1 else scores

        with torch.no_grad():
            predicted = self.scorer(history.features().to(logits.device), capacity=self.artifact.capacity,
                                    capacity_scale=self.artifact.capacity_scale)
            routes = cecar_logit_selection(
                logits, native_gate_scores, indices, native_top_weights, availability=before,
                expected_generation=self.generation, eviction_scores=predicted,
                margin_index=self.artifact.margin_index, strength=self.artifact.strength,
                normalize=norm_topk_prob and indices.shape[-1] > 1, route_scale=route_scale,
                choice_transform=choices,
            )
        self.pending[name] = (before, routes.indices.detach())
        return routes

    def observed(self, name: str, owner: Any) -> None:
        if name not in self.pending or not self.branch:
            raise RuntimeError("CECAR observed an unpaired expert access.")
        before, indices = self.pending.pop(name)
        after = owner.expert_cache_availability(self.device)
        history = self.histories[(name, self.branch)]
        history.record_executed(indices.unique().cpu().tolist(), before=before, after=after,
                                sequence=f"{name}/{self.branch}")
        with torch.no_grad():
            scores = self.scorer(history.features().to(self.device), capacity=self.artifact.capacity,
                                 capacity_scale=self.artifact.capacity_scale).cpu().tolist()
        priorities = {key: scores[physical] for physical in set(before.layout.logical_to_physical)
                      if physical is not None for key in before.layout.keys(physical, str(self.device))
                      if key in after.ready_keys}
        self.cache.reprioritize_ready(priorities, generation=self.generation)
        self.visited.add(name)


@contextmanager
def cecar_execution(pipeline: Any, *, device: Any, scope: dict[str, Any],
                    artifact_path: str) -> Iterator[CecarRun]:
    target = torch.device(device)
    if target.type != "cuda":
        raise ValueError("CECAR requires CUDA expert execution.")
    if target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    layers = _layers(pipeline, target)
    lineage = cecar_lineage(pipeline, device=target, scope=scope)
    artifact = ReusePredictorArtifact.load(artifact_path, expected_lineage=lineage)
    if any(artifact.margin_index > int(ffn.router.num_experts) for _, ffn, _ in layers):
        raise ValueError("CECAR margin exceeds router expert count.")
    pipeline._expert_device_cache.clear()
    run = CecarRun(layers, artifact, target, pipeline._expert_device_cache)
    handles = []
    installed = []
    try:
        for name, ffn, owner in layers:
            router = ffn.router
            previous_name = router._route_selection_layer_name
            def select(_layer: str, _scores: torch.Tensor, indices: torch.Tensor, *,
                       score_logits: torch.Tensor, _name=name, _ffn=ffn, _owner=owner, **kwargs: Any):
                return run.select(_name, _ffn, _owner, score_logits, indices, **kwargs)
            select._mirai_apply_in_eval = True
            router.set_route_selection_extension(layer_name=name, selector=select)
            installed.append((router, previous_name))
            handles.append(ffn.register_forward_hook(
                lambda _module, _args, _result, _name=name, _owner=owner: run.observed(_name, _owner)
            ))
        yield run
    finally:
        for handle in handles:
            handle.remove()
        for router, name in installed:
            router.set_route_selection_extension(layer_name=name, selector=None)
