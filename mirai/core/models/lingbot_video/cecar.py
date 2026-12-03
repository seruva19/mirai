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
    validate_cecar_execution_signature,
)
from mirai.core.moe.calibration.cecar import ReuseTraceWriter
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


def cecar_execution_signature(pipeline: Any, layers: list[tuple[str, Any, Any]]) -> dict[str, Any]:
    """Record the expert paths that determine physical cache observations."""
    policy = pipeline._moe_optimization_policy
    signature = {
        "format": "mirai.cecar.execution", "version": 1,
        "dispatch": policy.moe_dispatch, "preprocess": policy.moe_dispatch_preprocess,
        "batched_dequant": policy.moe_batched_dequant, "pair_dequant": policy.moe_pair_dequant,
        "batched_gather": policy.moe_batched_gather,
        "gemm_forward": policy.moe_gemm_backend_forward or policy.moe_gemm_backend,
        "layers": {name: {"access": owner.expert_weight_access,
                          "chunk_size": owner.expert_dequant_chunk_size}
                   for name, _ffn, owner in layers},
    }
    validate_cecar_execution_signature(signature)
    return signature


def require_cecar_execution_signature(artifact: ReusePredictorArtifact, pipeline: Any,
                                      layers: list[tuple[str, Any, Any]]) -> None:
    expected = artifact.training.get("execution")
    if expected is not None and expected != cecar_execution_signature(pipeline, layers):
        raise ValueError("CECAR predictor expert execution settings do not match its training traces.")


def _score_context(device: torch.device) -> tuple[bool, torch.dtype | None, str]:
    enabled = torch.is_autocast_enabled(device.type)
    return (enabled, torch.get_autocast_dtype(device.type) if enabled else None,
            torch.get_float32_matmul_precision())


class CecarRun:
    def __init__(self, layers: list[tuple[str, Any, Any]], artifact: ReusePredictorArtifact,
                 device: torch.device, cache: Any) -> None:
        self.layers, self.artifact, self.device, self.cache = layers, artifact, device, cache
        self.scorer = artifact.validate().to(device=device)
        self.generation, _ = cache.availability_snapshot()
        self.branch = ""
        self.step = -1
        self.histories: dict[tuple[str, str], ReuseHistory] = {}
        self._predictions: dict[tuple[str, str], tuple[torch.Tensor, tuple[bool, torch.dtype | None, str]]] = {}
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
        history = self.histories.get(key)
        if history is None:
            history = ReuseHistory(sequence=f"{name}/{self.branch}", generation=self.generation,
                                   physical_experts=count)
            self.histories[key] = history
        router = ffn.router
        def choices(adjusted: torch.Tensor) -> torch.Tensor:
            scores = adjusted.softmax(dim=-1) if router.score_func == "softmax" else adjusted.sigmoid()
            scores = scores + router.e_score_correction_bias.unsqueeze(0)
            return router._group_limited_choice_scores(scores) if int(router.n_group or 1) > 1 else scores

        with torch.no_grad():
            cached = self._predictions.pop(key, None)
            if cached is not None and cached[0].device == logits.device and cached[1] == _score_context(logits.device):
                predicted = cached[0]
            else:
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
        key = (name, self.branch)
        self._predictions.pop(key, None)
        before, indices = self.pending.pop(name)
        after = owner.expert_cache_availability(self.device)
        history = self.histories[key]
        history.record_executed(indices.unique().cpu().tolist(), before=before, after=after,
                                sequence=f"{name}/{self.branch}")
        with torch.no_grad():
            score_context = _score_context(self.device)
            scores = self.scorer(history.features().to(self.device), capacity=self.artifact.capacity,
                                 capacity_scale=self.artifact.capacity_scale).detach()
            cpu_scores = scores.cpu().tolist()
        priorities = {key: cpu_scores[physical] for physical in set(before.layout.logical_to_physical)
                      if physical is not None for key in before.layout.keys(physical, str(self.device))
                      if key in after.ready_keys}
        self.cache.reprioritize_ready(priorities, generation=self.generation)
        self.visited.add(name)
        self._predictions[key] = (scores, score_context)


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
    require_cecar_execution_signature(artifact, pipeline, layers)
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


_TRANSFER_COUNTERS = {
    "requests": "transfer_request_calls", "requested_rows": "transfer_requested_rows",
    "hit_rows": "transfer_hit_rows", "miss_rows": "transfer_miss_rows",
    "unique_rows": "transfer_unique_rows", "bytes": "transfer_bytes",
}


class CecarTraceRun:
    """Observe a single native trajectory without selecting routes or changing LRU."""

    def __init__(self, layers: list[tuple[str, Any, Any]], *, writer: ReuseTraceWriter,
                 trajectory: int, device: torch.device, cache: Any, steps: int, branches: tuple[str, ...]) -> None:
        self.layers, self.writer, self.trajectory = layers, writer, trajectory
        self.device, self.cache, self.steps, self.branches = device, cache, steps, branches
        self.generation, ready = cache.availability_snapshot()
        if ready:
            raise ValueError("CECAR trace requires a cold expert cache for every prompt.")
        self.histories: dict[tuple[str, str], ReuseHistory] = {}
        self.handles: list[Any] = []
        self.branch = ""
        self.step = -1
        self.next_call = 0
        self.next_layer = 0
        self.pending: tuple[Any, ...] | None = None

    def attach(self) -> None:
        if self.handles:
            raise RuntimeError("CECAR trace hooks are already attached.")
        try:
            for index, (_name, ffn, _owner) in enumerate(self.layers):
                def router_hook(_module, _args, kwargs, output, index=index):
                    self._routed(index, kwargs, output)
                self.handles.append(ffn.router.register_forward_hook(router_hook, with_kwargs=True))
                self.handles.append(ffn.register_forward_hook(
                    lambda _module, _args, _output, index=index: self._executed(index)))
        except BaseException:
            self.close()
            raise

    def begin_branch(self, step: int, branch: str) -> None:
        expected = (self.next_call // len(self.branches), self.branches[self.next_call % len(self.branches)])
        if (self.branch or (step, branch) != expected or step >= self.steps
                or self.cache.availability_snapshot()[0] != self.generation):
            raise ValueError("CECAR trace branch or cache generation changed.")
        self.branch, self.step, self.next_layer = branch, step, 0

    def _routed(self, index: int, kwargs: dict[str, Any], output: Any) -> None:
        if (torch.is_grad_enabled() or not self.branch or self.pending is not None or index != self.next_layer
                or not isinstance(output, tuple) or len(output) < 2):
            raise RuntimeError("CECAR trace needs one ordered inference visit per layer.")
        name, _ffn, owner = self.layers[index]
        indices, scores = output[:2]
        if (not isinstance(indices, torch.Tensor) or not isinstance(scores, torch.Tensor)
                or indices.ndim != 2 or scores.shape != indices.shape
                or indices.device != self.device or not bool(torch.isfinite(scores).all())
                or bool((scores < 0).any())):
            raise ValueError("CECAR trace received invalid native routes.")
        before = owner.expert_cache_availability(self.device)
        mapping = before.layout.logical_to_physical
        count = max((x for x in mapping if x is not None), default=-1) + 1
        if before.generation != self.generation or count < 1 or any(x is None for x in mapping):
            raise ValueError("CECAR trace expert layout or cache generation changed.")
        selected = sorted(int(x) for x in indices.unique().cpu().tolist())
        if any(not 0 <= x < len(mapping) for x in selected):
            raise ValueError("CECAR trace selected an invalid logical expert.")
        if owner.has_logical_expert_aliases():
            # Aliased dispatch suppresses zero-score routes after the padding mask.
            active = scores != 0
            valid = kwargs.get("valid_token_mask")
            if valid is not None:
                active = active & torch.as_tensor(valid, device=indices.device, dtype=torch.bool).reshape(-1, 1)
            active_ids = indices[active].unique().cpu().tolist()
        else:
            active_ids = selected
        physical = sorted({mapping[int(x)] for x in active_ids})
        sequence = f"{name}/{self.branch}"
        history = self.histories.setdefault((name, self.branch), ReuseHistory(
            sequence=sequence, generation=self.generation, physical_experts=count))
        hot = [all(key in before.ready_keys for key in before.layout.keys(i, before.device))
               for i in range(count)]
        counters = self.cache.snapshot()
        self.pending = (before, history, history.features().tolist(), hot, selected, physical,
                        {key: int(counters[value]) for key, value in _TRANSFER_COUNTERS.items()})

    def _executed(self, index: int) -> None:
        if self.pending is None or index != self.next_layer or not self.branch:
            raise RuntimeError("CECAR trace observed an unpaired expert execution.")
        name, _ffn, owner = self.layers[index]
        before, history, features, hot, selected, physical, counters = self.pending
        after = owner.expert_cache_availability(self.device)
        mapping = before.layout.logical_to_physical
        representatives = [next(i for i in selected if mapping[i] == p) for p in physical]
        history.record_executed(representatives, before=before, after=after, sequence=f"{name}/{self.branch}")
        snapshot = self.cache.snapshot()
        loads = {key: int(snapshot[value]) - counters[key] for key, value in _TRANSFER_COUNTERS.items()}
        if any(value < 0 for value in loads.values()):
            raise ValueError("CECAR cache counters changed unexpectedly.")
        self.writer.append({"trajectory": self.trajectory, "step": self.step, "branch": self.branch,
                            "layer": name, "features": features, "hot": hot,
                            "selected_logical": selected, "executed_physical": physical,
                            "cache_loads": loads})
        self.pending = None
        self.next_layer += 1

    def end_branch(self) -> None:
        if not self.branch or self.pending is not None or self.next_layer != len(self.layers):
            raise RuntimeError("CECAR trace branch is incomplete.")
        self.next_call += 1
        self.branch = ""

    def finish(self) -> None:
        if (self.branch or self.pending is not None or self.next_call != self.steps * len(self.branches)
                or self.cache.availability_snapshot()[0] != self.generation):
            raise ValueError("CECAR trace trajectory is incomplete.")

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def trace_transfer_accounting(layers: list[tuple[str, Any, Any]], device: torch.device) -> str:
    """Classify counted cache loads; direct and singleton transfers can bypass the counters."""
    if device.type == "cuda" and all(
            getattr(owner, f"{p}_int8").device.type == "cpu"
            and getattr(owner, f"{p}_scale").device.type == "cpu"
            and getattr(owner, f"{p}_scale").dtype == torch.float32
            for _, _, owner in layers for p in owner.expert_mlp_spec.tensor_names):
        return "cpu_to_cuda_cache_load_subset"
    return "cache_loads_only"
