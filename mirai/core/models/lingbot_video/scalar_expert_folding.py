"""Native LingBot binding for calibrated scalar expert folding."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
import hashlib
import json
from typing import Any

import torch

from mirai.core.models.bsa_selectors import west_adapter_signature
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.moe.runtime.dynamic_expert_folding import (
    ScalarFoldingBundle, fold_routes_reference, model_state_fingerprint, module_version_signature,
    require_scalar_folding_evidence,
)
from mirai.core.moe.runtime.specs import get_active_moe_optimization_policy
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoSparseMoeBlock


def scalar_folding_layout(pipeline: Any) -> dict[str, dict[str, Any]]:
    """Return the supported exact layer layout, rejecting competing runtime policies."""
    policy = pipeline._moe_optimization_policy
    if (any(module.training for module in pipeline.transformer.modules())
            or pipeline._moe_routing_mode != "token_choice"
            or pipeline._cache_aware_routing_mode != "off" or policy.moe_routed_gemm != "disabled"
            or policy.moe_expert_autograd != "standard" or policy.moe_activation_backend != "torch"
            or policy.moe_dispatch != "vectorized" or policy.moe_dispatch_preprocess != "host"
            or policy.moe_dispatch_counting_sort or policy.moe_fused_gated_mlp
            or policy.pact_nvfp4_dataflow or policy.sharq_activation_decomp
            or policy.quant_grid_rotation_mode != "off"
            or (policy.moe_gemm_backend_forward or policy.moe_gemm_backend) not in {"auto", "bmm"}):
        raise ValueError("Scalar folding requires evaluation with host vectorized direct BMM dispatch and unmodified routing.")
    layers: dict[str, dict[str, Any]] = {}
    for index, block in enumerate(pipeline.transformer.blocks):
        ffn = block.ffn
        if not isinstance(ffn, LingBotVideoSparseMoeBlock):
            continue
        router, owner = ffn.router, ffn.experts
        if (type(owner) is not CompressedGroupedExperts or owner._quant_format != "int8"
                or owner.expert_weight_access != "chunked_dequant" or int(owner.expert_dequant_chunk_size) < 2
                or getattr(ffn._mirai_moe_kernel_backend, "name", "") != "torch_chunked"
                or owner._packed_source is not None or owner._physical_weight_provider is not None
                or owner._expert_device_cache.enabled or owner.expert_lora or owner._routed_adapter_gate is not None
                or owner.has_logical_expert_aliases() or owner._expert_deletion_plan is not None
                or owner._expert_rotation_keys or owner.has_ragged_intermediate_widths()
                or owner._flexmoe_channel_mask is not None or owner._prototype_calibration_observer is not None
                or owner._whitening_calibration_observer is not None or owner._flexmoe_taylor_observer is not None
                or owner.active_routed_output_observer() is not None
                or owner.active_routed_intermediate_observer() is not None
                or getattr(owner, "_temporal_expert_run", None) is not None
                or ffn.chain_of_experts is not None or ffn._mirai_token_chunk_policy is not None
                or ffn.adjugate_experts is not None or ffn._mirai_adjugate_expert_extension is not None
                or ffn._mirai_expert_input_scale is not None
                or any(getattr(ffn, name, None) is not None for name in (
                    "_mirai_importance_calibration_observer", "_mirai_expert_output_observer",
                    "_mirai_expert_intermediate_observer"))
                or router._expert_deletion_plan is not None or router._expert_choice_extension is not None
                or router._lightweight_expert_extension is not None or router._route_selection_extension is not None
                or router._route_score_extension is not None or router._router_logit_extension is not None
                or router.decoupled_routing is not None or bool(router._subset_size)
                or router._dataset_token_allowed is not None or router._dataset_hard_active
                or not owner.expert_mlp_spec.uses_gated_product or owner.expert_mlp_spec.activation != "silu"
                or int(owner.num_experts) != int(router.num_experts)
                or not 1 <= int(router.top_k) <= int(router.num_experts)):
            raise ValueError("Scalar folding requires unmodified materialized packed INT8 SwiGLU experts.")
        name = f"blocks.{index}.ffn"
        projections = {}
        for projection in owner.expert_mlp_spec.tensor_names:
            projections[projection] = {
                "shape": list(owner.expert_weight_shape(projection)),
                "group_size": int(getattr(owner, f"{projection}_group_size")),
            }
        layers[name] = {"num_experts": int(router.num_experts), "top_k": int(router.top_k),
                        "score_func": str(router.score_func), "normalize": bool(router.norm_topk_prob),
                        "route_scale": float(router.route_scale), "n_group": int(router.n_group or 1),
                        "topk_group": int(router.topk_group or 1), "projections": projections}
    if not layers:
        raise ValueError("Scalar folding requires at least one sparse expert layer.")
    return layers


def _runtime_identity(pipeline: Any) -> str:
    model = pipeline.transformer
    config = getattr(model, "config", None)
    if config is None or not hasattr(config, "__dict__"):
        raise ValueError("Scalar folding requires the native transformer configuration.")
    options = []
    for name, module in model.named_modules():
        value = getattr(module, "_mirai_runtime_options", None)
        if value is not None:
            if not is_dataclass(value):
                raise ValueError("Scalar folding requires typed native runtime options.")
            options.append((name, asdict(value)))
    state = {"type": f"{type(model).__module__}.{type(model).__qualname__}", "config": vars(config),
             "options": options, "policy": asdict(pipeline._moe_optimization_policy)}
    try:
        encoded = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise ValueError("Scalar folding requires serializable native runtime identity.") from exc
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def scalar_folding_lineage(pipeline: Any) -> dict[str, Any]:
    """Describe the actual model and adapter state used to build a calibration bundle."""
    layout = scalar_folding_layout(pipeline)
    identity = _runtime_identity(pipeline)
    state = model_state_fingerprint(pipeline.transformer)
    baseline = "sha256:" + hashlib.sha256(("mirai.scalar_fold_model.v1\0" + state + "\0" + identity).encode()).hexdigest()
    return {"baseline_fingerprint": baseline,
            "adapter_fingerprint": "sha256:" + west_adapter_signature(pipeline.transformer), "layout": layout}


class ScalarFoldingRun:
    def __init__(self, pipeline: Any, bundle: ScalarFoldingBundle, device: torch.device) -> None:
        self.pipeline, self.bundle, self.device = pipeline, bundle, device
        self.version = module_version_signature(pipeline.transformer)
        self.runtime_identity = _runtime_identity(pipeline)
        self.branch = ""
        self.visited: set[str] = set()
        self.next_step = {"cond": 0, "uncond": 0}

    def _check_state(self) -> None:
        if (module_version_signature(self.pipeline.transformer) != self.version
                or _runtime_identity(self.pipeline) != self.runtime_identity
                or "sha256:" + west_adapter_signature(self.pipeline.transformer) != self.bundle.adapter_fingerprint
                or scalar_folding_layout(self.pipeline) != {name: layer.layout for name, layer in self.bundle.layers.items()}):
            raise RuntimeError("Model, adapter or expert layout changed during scalar folding.")

    def begin_branch(self, step: int, branch: str) -> None:
        if self.branch or branch not in self.next_step or type(step) is not int or step != self.next_step[branch]:
            raise ValueError("Scalar folding requires distinct sequential CFG branches.")
        self._check_state()
        self.branch = branch
        self.visited.clear()

    def end_branch(self) -> None:
        if not self.branch or self.visited != set(self.bundle.layers):
            raise RuntimeError("Scalar folding requires one visit per expert layer and branch.")
        self._check_state()
        self.next_step[self.branch] += 1
        self.branch = ""

    def remap(self, name: str, tokens: torch.Tensor, scores: torch.Tensor,
              indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.is_grad_enabled() or not self.branch or name not in self.bundle.layers or name in self.visited:
            raise RuntimeError("Scalar folding requires one inference-only visit within an active branch.")
        if get_active_moe_optimization_policy() != self.pipeline._moe_optimization_policy:
            raise RuntimeError("Scalar folding requires the validated active expert execution policy.")
        if (tokens.device != self.device or tokens.dtype != torch.bfloat16 or tokens.ndim != 2
                or scores.device != self.device or indices.device != self.device
                or not scores.is_floating_point()
                or scores.shape != indices.shape or indices.ndim != 2
                or indices.shape != (tokens.shape[0], self.bundle.layers[name].layout["top_k"])):
            raise ValueError("Scalar folding requires BF16 tokens and matching native Top-K slots on its device.")
        self.visited.add(name)
        layer = self.bundle.layers[name]
        return fold_routes_reference(scores, indices, layer.retained, layer.projector)


def _load_bundle(pipeline: Any, path: str) -> ScalarFoldingBundle:
    lineage = scalar_folding_lineage(pipeline)
    return ScalarFoldingBundle.load(path, baseline=lineage["baseline_fingerprint"],
                                    adapter=lineage["adapter_fingerprint"], layout=lineage["layout"])


@contextmanager
def _bind_bundle(pipeline: Any, bundle: ScalarFoldingBundle, device: torch.device):
    run = ScalarFoldingRun(pipeline, bundle, device)
    attached = []
    try:
        for name in bundle.layers:
            index = int(name.split(".")[1])
            ffn = pipeline.transformer.blocks[index].ffn
            if getattr(ffn, "_mirai_scalar_folding", None) is not None:
                raise RuntimeError("Scalar folding is already active on this layer.")
            ffn._mirai_scalar_folding = (run, name)
            attached.append(ffn)
        yield run
    finally:
        for ffn in attached:
            del ffn._mirai_scalar_folding


@contextmanager
def scalar_folding_execution(pipeline: Any, path: str, device: torch.device):
    version = module_version_signature(pipeline.transformer)
    runtime = _runtime_identity(pipeline)
    adapter = "sha256:" + west_adapter_signature(pipeline.transformer)
    bundle = _load_bundle(pipeline, path)
    require_scalar_folding_evidence(bundle)
    if (version != module_version_signature(pipeline.transformer) or runtime != _runtime_identity(pipeline)
            or adapter != "sha256:" + west_adapter_signature(pipeline.transformer)
            or adapter != bundle.adapter_fingerprint):
        raise RuntimeError("Model, runtime or adapter state changed while loading scalar-folding evidence.")
    with _bind_bundle(pipeline, bundle, device) as run:
        yield run


@contextmanager
def scalar_folding_evaluation(pipeline: Any, path: str, device: torch.device):
    """Bind the same policy for a controlled held-out evaluator, without publishing evidence."""
    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 0):
        raise ValueError("Scalar-folding evaluation requires CUDA SM80+.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    version = module_version_signature(pipeline.transformer)
    runtime = _runtime_identity(pipeline)
    adapter = "sha256:" + west_adapter_signature(pipeline.transformer)
    bundle = _load_bundle(pipeline, path)
    if (version != module_version_signature(pipeline.transformer) or runtime != _runtime_identity(pipeline)
            or adapter != "sha256:" + west_adapter_signature(pipeline.transformer)
            or adapter != bundle.adapter_fingerprint):
        raise RuntimeError("Model, runtime or adapter state changed while loading the scalar-folding bundle.")
    with _bind_bundle(pipeline, bundle, device) as run:
        yield run
