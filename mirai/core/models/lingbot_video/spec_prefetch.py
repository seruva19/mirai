"""LingBot binding for next-layer transfer-only expert prediction."""

from __future__ import annotations

from typing import Any

import torch

from mirai.core.moe.runtime.dynamic_expert_folding import module_version_signature
from mirai.core.moe.runtime.spec_prefetch import SpecPrefetchArtifact, predict_priorities


def spec_prefetch_lineage(pipeline: Any, layers: tuple[Any, ...], device: torch.device,
                          scope: dict[str, Any]) -> dict[str, Any]:
    """Describe the actual model, execution, sampling, cache and transfer device."""
    from mirai.core.models.bsa_selectors import west_adapter_signature
    from mirai.core.models.attention_backends import attention_backend_status
    from mirai.core.moe.routing.esea_schedule import fingerprint_model
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoAttention

    required = {"task", "frames", "height", "width", "steps", "scheduler", "cfg_scale", "dtype"}
    if not isinstance(scope, dict) or set(scope) != required or len(layers) < 2:
        raise ValueError("Speculative prefetch requires an exact sampling scope and adjacent MoE layers.")
    modules = dict(pipeline.transformer.named_modules())
    topology = []
    for layer in layers:
        router = modules[layer.name.removesuffix(".experts") + ".router"]
        owner = layer.owner
        layout = owner.expert_cache_availability(device).layout
        topology.append({
            "layer": layer.name, "namespace": layout.namespace, "projections": list(layout.projections),
            "mapping": list(layout.logical_to_physical),
            "shapes": [list(owner.expert_weight_shape(name)) for name in layout.projections],
            "input_dim": int(router.weight.shape[1]), "num_experts": int(router.num_experts),
            "top_k": int(router.top_k), "n_group": int(router.n_group or 1),
            "topk_group": int(router.topk_group or 1), "score_func": str(router.score_func),
            "normalize": bool(router.norm_topk_prob), "route_scale": float(router.route_scale),
        })
    policy = pipeline._moe_optimization_policy
    execution_keys = ("expert_weight_access", "expert_dequant_chunk_size", "kernel_backend", "moe_dispatch",
                      "moe_dispatch_preprocess", "moe_dispatch_counting_sort", "moe_gemm_backend",
                      "moe_gemm_backend_forward", "moe_batched_dequant", "moe_pair_dequant",
                      "moe_batched_gather", "moe_fused_gated_mlp", "moe_activation_backend")
    return {
        "model_sha256": fingerprint_model(pipeline.transformer),
        "adapter_sha256": west_adapter_signature(pipeline.transformer),
        "scope": dict(scope),
        "cache": {"policy": pipeline._expert_device_cache.admission_policy,
                  "capacity_bytes": int(pipeline._expert_device_cache.snapshot()["capacity_bytes"])},
        "layers": topology,
        "execution": {**{key: getattr(policy, key) for key in execution_keys},
                      "attention": {name: str(module.backend) for name, module in modules.items()
                                    if isinstance(module, LingBotVideoAttention)},
                      "varlen_auto_candidates": {
                          name: bool(attention_backend_status(name, device=device, varlen=True).available)
                          for name in ("flash4", "flash3")},
                      "sdpa": [bool(torch.backends.cuda.flash_sdp_enabled()),
                               bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
                               bool(torch.backends.cuda.math_sdp_enabled())],
                      "torch": str(torch.__version__), "cuda": str(torch.version.cuda)},
        "device": {"name": torch.cuda.get_device_name(device),
                   "capability": list(torch.cuda.get_device_capability(device))},
        "prediction": "same-branch-adjacent-router-input-low-rank/v1",
    }


class SpecPrefetchRun:
    """Branch-local read-only router-input hooks and asynchronous transfer lifetime."""

    def __init__(self, transformer: torch.nn.Module, residency: Any, artifact: SpecPrefetchArtifact,
                 planner: Any) -> None:
        self.transformer, self.residency, self.artifact = transformer, residency, artifact
        self._planner = planner
        self._reservation = f"spec_prefetch:{id(self)}"
        self._handles: list[Any] = []
        self._routers = []
        self._weights = []
        self._branch = ""
        self._last_steps: dict[str, int] = {}
        self._next_index = 0
        self._signature = module_version_signature(transformer)
        self._generation = residency.prediction_generation()
        modules = dict(transformer.named_modules())
        layers = residency.layers
        if transformer.training or len(layers) < 2 or len(artifact.adapters) != len(layers) - 1:
            raise ValueError("Speculative prefetch requires an evaluated adjacent-layer model.")
        for layer in layers:
            name = layer.name.removesuffix(".experts") + ".router"
            router = modules.get(name)
            if (not layer.name.endswith(".experts") or router is None or router.training
                    or not isinstance(getattr(router, "weight", None), torch.Tensor)
                    or getattr(router, "_route_selection_extension", None) is not None
                    or getattr(router, "_route_score_extension", None) is not None
                    or getattr(router, "_router_logit_extension", None) is not None
                    or getattr(router, "_expert_deletion_plan", None) is not None
                    or getattr(router, "decoupled_routing", None) is not None
                    or bool(getattr(router, "_subset_size", 0))
                    or getattr(router, "_dataset_token_allowed", None) is not None):
                raise ValueError("Speculative prefetch requires unmodified native routers.")
            self._routers.append(router)
        for index, adapter in enumerate(artifact.adapters):
            adapter.validate()
            if (adapter.source != layers[index].name or adapter.target != layers[index + 1].name
                    or adapter.down.shape[1] != self._routers[index].weight.shape[1]
                    or adapter.up.shape[0] != int(layers[index + 1].owner.num_experts)):
                raise ValueError("Speculative predictor does not match adjacent expert topology.")
        weight_bytes = sum(4 * (a.down.numel() + a.up.numel()) for a in artifact.adapters)
        scratch_bytes = max(4 * 1024 * (2 * a.down.shape[1] + a.down.shape[0]
                                         + 3 * a.up.shape[0] + 1) + 4 * a.up.shape[0]
                            for a in artifact.adapters)
        planner.reserve_new(self._reservation, weight_bytes + scratch_bytes)
        try:
            self._weights = [(a.down.to(device=residency.device, dtype=torch.float32),
                              a.up.to(device=residency.device, dtype=torch.float32))
                             for a in artifact.adapters]
        except BaseException:
            planner.release(self._reservation)
            raise

    def _check(self) -> None:
        if (module_version_signature(self.transformer) != self._signature
                or self.residency.prediction_generation() != self._generation):
            raise RuntimeError("Speculative prefetch model or cache changed during generation.")

    def attach(self) -> None:
        if self._handles:
            raise RuntimeError("Speculative prefetch is already bound.")
        try:
            for index, router in enumerate(self._routers):
                def hook(_module, inputs, kwargs, index=index):
                    self._observe(index, inputs, kwargs)
                self._handles.append(router.register_forward_pre_hook(hook, with_kwargs=True))
        except BaseException:
            self.close()
            raise

    def begin_branch(self, step: int, branch: str) -> None:
        if (self._branch or branch not in {"cond", "uncond"} or type(step) is not int
                or step != self._last_steps.get(branch, -1) + 1):
            raise ValueError("Speculative prefetch branch and step lineage is invalid.")
        self._check()
        self.residency.begin_branch(step, branch)
        self._branch, self._step, self._next_index = branch, step, 0

    def _observe(self, index: int, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if (not self._branch or index != self._next_index or torch.is_grad_enabled()
                or not inputs or not isinstance(inputs[0], torch.Tensor)
                or inputs[0].ndim != 2 or inputs[0].device != self.residency.device
                or kwargs.get("route_scope_mask") is not None or kwargs.get("logit_delta") is not None):
            raise RuntimeError("Speculative prefetch requires ordered dense inference router inputs.")
        self._next_index += 1
        if index == len(self._weights):
            return
        mask = kwargs.get("valid_token_mask")
        if mask is not None:
            if (not isinstance(mask, torch.Tensor) or mask.numel() != inputs[0].shape[0]
                    or mask.device != inputs[0].device or not mask.is_contiguous()):
                raise ValueError("Speculative prefetch received an invalid token mask.")
        down, up = self._weights[index]
        ranking = predict_priorities(inputs[0], down, up, mask)
        if ranking:
            adapter = self.artifact.adapters[index]
            self.residency.schedule_speculative(adapter.target, ranking, adapter.window)

    def end_branch(self) -> None:
        if not self._branch or self._next_index != len(self._routers):
            raise RuntimeError("Speculative prefetch did not visit every expert layer.")
        self._check()
        self.residency.end_branch()
        self._last_steps[self._branch] = self._step
        self._branch = ""

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._weights.clear()
        self._branch = ""
        self._planner.release(self._reservation)
