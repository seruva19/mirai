"""Capture bounded native adjacent-router observations for speculative prefetch."""

from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
import random
from typing import Any, Sequence
import uuid

import torch

from mirai.core.models.lingbot_video.spec_prefetch import spec_prefetch_lineage
from mirai.core.moe.runtime.dynamic_expert_folding import module_version_signature
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer
from mirai.core.training.calibration.spec_prefetch import (
    identity_sha256, load_spec_prefetch_trace, split_for_prompt,
)
from mirai.core.training.calibration.west import WestCalibrationRequest
from mirai.vendors.lingbot_video.transformer_lingbot_video import (
    LingBotVideoRouter, LingBotVideoSparseMoeBlock,
)

_MAX_ROWS = 8192
_MAX_TENSOR_BYTES = 192 * 1024 * 1024
_MAX_FILE_BYTES = 256 * 1024 * 1024
_MAX_TOKENS = 1_000_000


class _TraceBuffer:
    def __init__(self, *, max_rows: int, max_bytes: int) -> None:
        self.rows: list[dict[str, Any]] = []
        self.max_rows = max_rows
        self.max_bytes = max_bytes
        self.used = 0

    def reserve(self, size: int) -> None:
        if self.used + size > self.max_bytes:
            raise ValueError("Speculative trace exceeds its tensor byte bound.")
        self.used += size


class SpecPrefetchTraceCapture:
    """Observe router outputs without replacing or modifying routing decisions."""

    def __init__(self, transformer: torch.nn.Module, residency: Any, *,
                 trajectory_id: str, prompt_sha256: str, steps: int,
                 branches: tuple[str, ...], samples: int, buffer: _TraceBuffer) -> None:
        self.transformer, self.residency, self.layers = transformer, residency, tuple(residency.layers)
        self.trajectory_id, self.prompt_sha256 = trajectory_id, prompt_sha256
        self.steps, self.branches, self.samples, self.buffer = steps, branches, samples, buffer
        self._signature = module_version_signature(transformer)
        self._handles: list[Any] = []
        self._routers: list[LingBotVideoRouter] = []
        self._visits, self._next, self._branch = 0, 0, ""
        self._step = -1
        self._indices = None
        self._mask = None
        self._token_count = 0
        self._previous = None
        modules = dict(transformer.named_modules())
        if transformer.training or len(self.layers) < 2:
            raise ValueError("Speculative trace requires an evaluated adjacent-layer model.")
        for layer in self.layers:
            name = layer.name.removesuffix(".experts") + ".router"
            router = modules.get(name)
            if (not layer.name.endswith(".experts") or not isinstance(router, LingBotVideoRouter)
                    or router.training or not isinstance(getattr(router, "weight", None), torch.Tensor)
                    or any(getattr(router, attr, None) is not None for attr in (
                        "_route_selection_extension", "_route_score_extension", "_router_logit_extension",
                        "_expert_deletion_plan", "decoupled_routing", "_expert_choice_extension",
                        "_lightweight_expert_extension", "_dataset_token_allowed"))
                    or bool(getattr(router, "_subset_size", 0))):
                raise ValueError("Speculative trace requires unmodified native routers.")
            self._routers.append(router)

    def attach(self) -> None:
        if self._handles:
            raise RuntimeError("Speculative trace hooks are already attached.")
        try:
            for index, router in enumerate(self._routers):
                def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any],
                         output: Any, *, index: int = index) -> None:
                    self._observe(index, args, kwargs, output)
                self._handles.append(router.register_forward_hook(hook, with_kwargs=True))
        except BaseException:
            self.close()
            raise

    def begin_branch(self, step: int, branch: str) -> None:
        expected_step, branch_index = divmod(self._visits, len(self.branches))
        if (self._branch or type(step) is not int or expected_step >= self.steps
                or step != expected_step or branch != self.branches[branch_index]
                or module_version_signature(self.transformer) != self._signature):
            raise ValueError("Speculative trace branch, step or model lineage changed.")
        self.residency.begin_branch(step, branch)
        self._step, self._branch, self._next = step, branch, 0
        self._indices, self._mask, self._previous = None, None, None

    def _select_indices(self, tokens: torch.Tensor, mask: Any) -> None:
        count = tokens.shape[0]
        if not 1 <= count <= _MAX_TOKENS:
            raise ValueError("Speculative trace token count exceeds its bound.")
        if mask is not None:
            if (not isinstance(mask, torch.Tensor) or mask.ndim != 1 or mask.numel() != count
                    or mask.device != tokens.device or not mask.is_contiguous()
                    or not bool(((mask == 0) | (mask == 1)).all())):
                raise ValueError("Speculative trace requires a binary valid-token mask.")
            self._mask = mask.detach().clone()
            valid = torch.nonzero(mask, as_tuple=False).flatten()
            available = int(valid.numel())
        else:
            valid = None
            available = count
        if not available:
            raise ValueError("Speculative trace requires at least one valid token.")
        seed = int(identity_sha256([self.trajectory_id, self._step, self._branch])[:16], 16)
        positions = sorted(random.Random(seed).sample(range(available), min(self.samples, available)))
        selected = torch.tensor(positions, dtype=torch.int64, device=tokens.device)
        self._indices = selected if valid is None else valid.index_select(0, selected)
        self._token_count = count

    def _observe(self, index: int, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
        if (not self._branch or index != self._next or torch.is_grad_enabled()
                or len(args) != 1 or not isinstance(args[0], torch.Tensor)
                or args[0].ndim != 2 or args[0].device != self.residency.device
                or args[0].dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or set(kwargs) - {"valid_token_mask", "route_scope_mask", "logit_delta"}
                or kwargs.get("logit_delta") is not None or kwargs.get("route_scope_mask") is not None
                or not isinstance(output, tuple) or len(output) != 5):
            raise RuntimeError("Speculative trace requires ordered dense native router calls.")
        tokens, mask = args[0], kwargs.get("valid_token_mask")
        router = self._routers[index]
        if tokens.shape[1] != router.weight.shape[1]:
            raise ValueError("Speculative trace router input width changed.")
        if index == 0:
            self._select_indices(tokens, mask)
        elif (tokens.shape[0] != self._token_count or (mask is None) != (self._mask is None)
              or (mask is not None and (not isinstance(mask, torch.Tensor)
                  or mask.device != tokens.device or not torch.equal(mask, self._mask)))):
            raise ValueError("Speculative trace token layout changed between routers.")
        assert self._indices is not None
        count = int(self._indices.numel())
        if index:
            selected, scores = output[0], output[3]
            if (not isinstance(selected, torch.Tensor) or not isinstance(scores, torch.Tensor)
                    or selected.device != tokens.device or scores.device != tokens.device
                    or tuple(selected.shape) != (self._token_count, int(router.top_k))
                    or tuple(scores.shape) != (self._token_count, int(router.num_experts))
                    or selected.dtype != torch.int64 or not scores.is_floating_point()):
                raise ValueError("Speculative trace received invalid native router outputs.")
            if len(self.buffer.rows) >= self.buffer.max_rows:
                raise ValueError("Speculative trace exceeds its pair row bound.")
            self.buffer.reserve(count * (4 * int(router.num_experts) + 8 * int(router.top_k)))
            probabilities = scores.index_select(0, self._indices).detach().to(device="cpu", dtype=torch.float32)
            experts = selected.index_select(0, self._indices).detach().to(device="cpu", dtype=torch.int64)
            if (not bool(torch.isfinite(probabilities).all()) or bool((probabilities < 0).any())
                    or bool((probabilities.sum(-1) <= 0).any())
                    or bool((experts < 0).any()) or bool((experts >= int(router.num_experts)).any())):
                raise ValueError("Speculative trace router scores or selections are invalid.")
            if int(router.top_k) > 1:
                ordered = experts.sort(dim=-1).values
                if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
                    raise ValueError("Speculative trace router selections are not unique.")
            probabilities = (probabilities / probabilities.sum(-1, keepdim=True)).contiguous().clone()
            experts = experts.contiguous().clone()
            assert self._previous is not None
            self.buffer.rows.append({
                "trajectory_id": self.trajectory_id, "prompt_sha256": self.prompt_sha256,
                "step": self._step, "branch": self._branch,
                "source": self.layers[index - 1].name, "target": self.layers[index].name,
                "inputs": self._previous, "target_probabilities": probabilities, "target_experts": experts,
            })
            self._previous = None
        if index + 1 < len(self._routers):
            self.buffer.reserve(count * tokens.shape[1] * tokens.element_size())
            self._previous = tokens.index_select(0, self._indices).detach().to(device="cpu").contiguous().clone()
            if not bool(torch.isfinite(self._previous).all()):
                raise ValueError("Speculative trace router inputs must be finite.")
        self._next += 1

    def end_branch(self) -> None:
        if not self._branch or self._next != len(self._routers) or self._previous is not None:
            raise RuntimeError("Speculative trace did not visit every router in order.")
        if module_version_signature(self.transformer) != self._signature:
            raise RuntimeError("Speculative trace model changed during inference.")
        self.residency.end_branch()
        self._visits += 1
        self._branch = ""
        self._indices, self._mask = None, None

    def finish(self) -> None:
        if self._branch or self._visits != self.steps * len(self.branches):
            raise RuntimeError("Speculative trace trajectory is incomplete.")

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._indices, self._mask, self._previous = None, None, None
        self._branch = ""


def _publish_trace(output: Path, payload: dict[str, Any]) -> None:
    staging = output.with_name(f".{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        with staging.open("xb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if staging.stat().st_size > _MAX_FILE_BYTES:
            raise ValueError("Speculative trace exceeds its file byte bound.")
        load_spec_prefetch_trace(staging)
        os.link(staging, output)
    finally:
        if staging.exists():
            staging.unlink()


def capture_spec_prefetch_trace(session: Any, *, requests: Sequence[WestCalibrationRequest],
                                output_path: str | Path, max_trajectories: int = 64,
                                max_rows: int = _MAX_ROWS, max_bytes: int = _MAX_TENSOR_BYTES,
                                samples_per_branch: int = 128) -> dict[str, int]:
    """Capture complete, sampled adjacent-router pairs from native denoising."""
    requests = tuple(requests)
    if (type(max_trajectories) is not int or not 1 <= max_trajectories <= 1024
            or not requests or len(requests) > max_trajectories
            or type(max_rows) is not int or not 1 <= max_rows <= _MAX_ROWS
            or type(max_bytes) is not int or not 1 <= max_bytes <= _MAX_TENSOR_BYTES
            or type(samples_per_branch) is not int or not 1 <= samples_per_branch <= _MAX_TOKENS):
        raise ValueError("Speculative trace capture bounds are invalid.")
    for request in requests:
        request.validate()
    first = requests[0]
    scope_of = lambda r: (r.steps, float(r.cfg_scale), r.frames, r.height, r.width, r.scheduler)
    if any(scope_of(request) != scope_of(first) for request in requests):
        raise ValueError("Speculative trace requests must share sampler, geometry and CFG scale.")
    identities = [(identity_sha256(asdict(r)), identity_sha256({
        "prompt": r.prompt, "negative_prompt": r.negative_prompt})) for r in requests]
    if (len({item[0] for item in identities}) != len(identities)
            or {split_for_prompt(item[1]) for item in identities} != {"train", "held_out"}):
        raise ValueError("Speculative trace requires unique trajectories and both prompt splits.")
    cfg, pipeline = session.cfg, session.pipeline
    inference = cfg.inference
    if (not session.use_native or getattr(session, "_forward_fn", None) is not None
            or getattr(session, "_residency_strategy", "disabled") not in {"", "disabled"}
            or session._compute_dtype != torch.bfloat16
            or getattr(cfg.memory, "expert_device_cache_policy", "") != "oled_temporal"
            or getattr(pipeline._moe_optimization_policy, "expert_device_cache_policy", "") != "oled_temporal"
            or getattr(pipeline, "_cache_aware_routing_mode", "off") != "off"
            or getattr(inference, "spec_prefetch_artifact_path", "")
            or getattr(inference, "learned_expert_prefetch", False)
            or getattr(inference, "learned_expert_prefetch_predictor_path", "")
            or getattr(inference, "sparse_attention_mode", "dense") != "dense"
            or getattr(inference, "allot_plan_path", "") or getattr(inference, "esea_schedule_path", "")
            or getattr(inference, "cecar_predictor_path", "")
            or getattr(inference, "sparse_cache_coupling", "off") != "off"
            or getattr(inference, "expert_feature_cache", "off") != "off"
            or getattr(session, "_expert_feature_cache", None) is not None
            or getattr(inference, "temporal_expert_feature_cache", False)
            or getattr(inference, "temporal_expert_cpu_max_misses", 0)
            or getattr(inference, "expert_miss_surrogate_path", "")
            or getattr(inference, "expert_folding_mode", "off") != "off"
            or getattr(inference, "diffusion_cache_threshold", 0.0)
            or getattr(inference, "moe_token_chunk_size", 0)
            or getattr(inference, "rhymeflow_keyframe_density", 1.0) != 1.0
            or getattr(inference, "cfg_mode", "sequential") != "sequential"
            or tuple(getattr(inference, "cfg_interval", (0.0, 1.0))) != (0.0, 1.0)
            or getattr(inference, "uncond_reuse_stride", 1) != 1
            or getattr(pipeline, "high_noise_model", None) is not None
            or getattr(pipeline, "uses_previous_clean_routing_guidance", lambda: False)()):
        raise ValueError("Speculative trace requires clean OLED native BF16 sequential dense inference.")
    device = torch.device(session._compute_device)
    if device.type != "cuda":
        raise ValueError("Speculative native trace capture requires CUDA.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    output = Path(output_path).resolve()
    if output.exists():
        raise FileExistsError(f"Speculative trace already exists: {output}.")
    for source in (getattr(cfg.model, "path", ""), getattr(cfg.memory, "frozen_weight_packed_state_path", ""),
                   getattr(session, "checkpoint", ""), getattr(session, "adapter", "")):
        if source:
            source_path = Path(source).resolve()
            if output == source_path or (source_path.is_dir() and source_path in output.parents):
                raise ValueError("Speculative trace cannot overwrite a model source artifact.")
    layers = tuple(TemporalExpertLayer(f"blocks.{index}.ffn.experts", block.ffn.experts)
                   for index, block in enumerate(pipeline.transformer.blocks)
                   if isinstance(block.ffn, LingBotVideoSparseMoeBlock))
    if any(getattr(layer.owner, "_packed_source", None) is not None for layer in layers):
        raise ValueError("Speculative trace requires materialized packed expert tensors.")
    branches = ("cond", "uncond") if first.cfg_scale > 1 else ("cond",)
    expected = len(requests) * first.steps * len(branches) * (len(layers) - 1)
    if len(layers) < 2 or expected > max_rows:
        raise ValueError("Speculative trace needs adjacent layers within its pair row bound.")
    scope = {"task": "text_to_video", "frames": first.frames, "height": first.height,
             "width": first.width, "steps": first.steps, "scheduler": first.scheduler,
             "cfg_scale": float(first.cfg_scale), "dtype": str(session._compute_dtype)}
    lineage = spec_prefetch_lineage(pipeline, layers, device, scope)
    buffer = _TraceBuffer(max_rows=max_rows, max_bytes=max_bytes)
    from mirai.core.training.preview.preview import run_native_denoise_loop

    for request, (trajectory_id, prompt_hash) in zip(requests, identities):
        with pipeline.temporal_expert_execution(inference, device, scope=scope) as residency:
            if (len(residency.layers) != len(layers)
                    or any(a.name != b.name or a.owner is not b.owner for a, b in zip(residency.layers, layers))):
                raise ValueError("Speculative trace temporal layer topology changed.")
            capture = SpecPrefetchTraceCapture(
                pipeline.transformer, residency, trajectory_id=trajectory_id, prompt_sha256=prompt_hash,
                steps=first.steps, branches=branches, samples=samples_per_branch, buffer=buffer,
            )
            try:
                capture.attach()
                run_native_denoise_loop(
                    pipeline=pipeline, prompt=request.prompt, negative_prompt=request.negative_prompt,
                    cfg_scale=float(request.cfg_scale), seed=request.seed, step=0, denoise_steps=request.steps,
                    scheduler=request.scheduler, solver_name=request.scheduler, frame_count=request.frames,
                    height=request.height, width=request.width, cfg_mode="sequential", temporal_expert_run=capture,
                )
                capture.finish()
            finally:
                capture.close()
        if spec_prefetch_lineage(pipeline, layers, device, scope) != lineage:
            raise ValueError("Speculative trace model or execution lineage changed.")
    if len(buffer.rows) != expected:
        raise ValueError("Speculative trace did not collect every adjacent pair.")
    payload = {"format": "mirai.spec_prefetch.trace", "version": 1,
               "lineage": lineage, "rows": buffer.rows}
    _publish_trace(output, payload)
    return {"trajectories": len(requests), "pairs": len(buffer.rows), "tensor_bytes": buffer.used}
