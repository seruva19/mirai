"""Fixed-layout full-transformer graph binding for native MAGI-2 sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .grouped_moe import Magi2QuantizedGroupedMoEBackend
from .packed_mlp_graph import Magi2PackedPageBinding, Magi2SequentialGraphStaging
from .prepared_transformer_graph import Magi2PreparedTransformerGraph
from .quantized_experts import magi2_expert_store
from mirai.core.moe.runtime.graph_compatible_offload import SequentialGraphStaging
from mirai.core.training.residency.unified_paged_pool import UnifiedPagedPool
from mirai.core.training.residency.memory_safety import current_memory_safety_policy
from mirai.vendors.magi2_preview.model import magi2_preview as native
from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy


def _metadata(value: torch.Tensor) -> tuple[Any, ...]:
    return value.device, value.dtype, tuple(value.shape), tuple(value.stride())


def _validate_host_budget(sources: tuple[tuple[torch.Tensor, ...], ...], limit: int) -> None:
    requested = sum(value.numel() * value.element_size() for source in sources for value in source)
    policy = current_memory_safety_policy()
    policy_limit = int(float(policy.max_pinned_host_gib) * 1024**3)
    if requested > min(limit, policy_limit):
        raise MemoryError("MAGI sampler graph pinned snapshots exceed the configured host budget.")
    floor = int(float(policy.minimum_system_memory_gib) * 1024**3)
    if floor > 0:
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError("memory.minimum_system_memory_gib requires psutil.") from exc
        if requested > max(0, int(psutil.virtual_memory().available) - floor):
            raise MemoryError("MAGI sampler graph pinned snapshots exceed available host memory above the floor.")


@dataclass(frozen=True)
class _Layout:
    activation: tuple[Any, ...]
    time: tuple[Any, ...] | None
    coords: tuple[Any, ...]
    modalities: tuple[Any, ...]
    q_metadata: tuple[Any, ...]
    k_metadata: tuple[Any, ...]
    q_offsets: tuple[int, ...]
    k_offsets: tuple[int, ...]
    max_q: int
    max_k: int

    @classmethod
    def from_packed(cls, packed: tuple[Any, ...]) -> _Layout:
        varlen = packed[3]
        return cls(
            *cls.schema(packed),
            tuple(varlen.cu_seqlens_q.detach().cpu().tolist()),
            tuple(varlen.cu_seqlens_k.detach().cpu().tolist()),
            varlen.max_seqlen_q, varlen.max_seqlen_k,
        )

    @staticmethod
    def schema(packed):
        x, coords, modalities, varlen, time_values = packed
        if type(varlen) is not native.VarlenHandler:
            raise ValueError("MAGI sampler graph requires native attention boundaries.")
        return (
            _metadata(x), None if time_values is None else _metadata(time_values),
            _metadata(coords), _metadata(modalities),
            _metadata(varlen.cu_seqlens_q), _metadata(varlen.cu_seqlens_k),
        )


@dataclass(frozen=True)
class _SamplerStep:
    x: torch.Tensor
    time: torch.Tensor | None


@dataclass
class _CapturedLayout:
    layout: _Layout
    coords: torch.Tensor
    modalities: torch.Tensor
    x: torch.Tensor
    time: torch.Tensor | None
    graph: Magi2PreparedTransformerGraph
    q_offsets: torch.Tensor
    k_offsets: torch.Tensor

    def validate_step(self, packed) -> _SamplerStep:
        x, coords, modalities, varlen, time = packed
        layout = self.layout
        expected = (layout.activation, layout.time, layout.coords, layout.modalities,
                    layout.q_metadata, layout.k_metadata)
        if (_Layout.schema(packed) != expected or varlen.max_seqlen_q != layout.max_q
                or varlen.max_seqlen_k != layout.max_k):
            raise RuntimeError("MAGI sampler graph input layout changed during sampling.")
        comparisons = (
            coords.eq(self.coords).all(), modalities.eq(self.modalities).all(),
            varlen.cu_seqlens_q.eq(self.q_offsets).all(), varlen.cu_seqlens_k.eq(self.k_offsets).all(),
        )
        if not bool(torch.stack([check.to(x.device) for check in comparisons]).all()):
            raise RuntimeError("MAGI sampler graph input layout changed during sampling.")
        return _SamplerStep(x, time)


class Magi2SamplerGraph:
    """One sampling request, bounded CFG layouts and one leased staging slot."""

    def __init__(self, pipeline: Any, *, max_pinned_bytes: int, allow_conditional: bool = False) -> None:
        self.pipeline = pipeline
        self.model = pipeline.transformer
        self.proxy = pipeline.data_proxy
        self.binding = getattr(pipeline, "_paged_expert_binding", None)
        if type(self.proxy) is not Magi2DataProxy or type(self.binding) is not Magi2PackedPageBinding:
            raise ValueError("MAGI sampler graph requires the native proxy and paged expert binding.")
        if self.binding._closed or type(max_pinned_bytes) is not int or max_pinned_bytes <= 0:
            raise ValueError("MAGI sampler graph requires an open binding and positive pinned budget.")
        if type(allow_conditional) is not bool:
            raise ValueError("MAGI sampler graph conditional support must be explicit.")
        if self.binding._pool is not None:
            raise ValueError("MAGI sampler graph requires a paged binding without an active eager arena.")
        if (getattr(pipeline, "_block_swap_manager", None) is not None
                or getattr(pipeline, "_moe_token_chunk_policy", None) is not None
                or getattr(pipeline, "_expert_feature_cache", None) is not None):
            raise ValueError("MAGI sampler graph does not support swapping, chunking or expert caching.")
        layers = tuple(module for module in self.model.modules() if type(module) is native.CoreMultiHeadMoE)
        if not layers:
            raise ValueError("MAGI sampler graph requires native routed layers.")
        backends = tuple(module._mirai_moe_kernel_backend for module in layers)
        if any(type(backend) is not Magi2QuantizedGroupedMoEBackend
               or backend._paged_graph_provider is not self.binding or backend.token_chunk_size
               for backend in backends):
            raise ValueError("MAGI sampler graph requires the unmodified paged packed backend.")
        self._layers, self._backends = layers, backends
        self._max_pinned_bytes = max_pinned_bytes
        self._allow_conditional = allow_conditional
        self._max_captures = 1 + int(allow_conditional)
        self._pool: UnifiedPagedPool | None = None
        self._staging: Magi2SequentialGraphStaging | None = None
        self._stream: torch.cuda.Stream | None = None
        self._layouts: dict[str, _CapturedLayout] = {}
        self._entered = False

    def __enter__(self) -> Magi2SamplerGraph:
        if self._entered:
            raise RuntimeError("MAGI sampler graph is already active.")
        for module in self._layers:
            module._mirai_moe_kernel_backend = None
        self._entered = True
        return self

    @property
    def has_capture(self) -> bool:
        return bool(self._layouts)

    @property
    def capture_count(self) -> int:
        return len(self._layouts)

    def _ensure_staging(self, x: torch.Tensor) -> None:
        if self._staging is not None:
            return
        stores = tuple(magi2_expert_store(module) for module in self._layers)
        sources = tuple(Magi2PackedPageBinding._describe(store)[1] for store in stores)
        _validate_host_budget(sources, self._max_pinned_bytes)
        fields = sources[0]
        logical = SequentialGraphStaging._layout(fields)[1]
        page = self.binding.page_bytes
        capacity = ((logical + page - 1) // page) * page
        if capacity > self.binding.max_arena_bytes:
            raise MemoryError("MAGI sampler graph staging exceeds the configured arena budget.")
        pool = None
        try:
            pool = UnifiedPagedPool(
                planner=self.binding.planner, owner="magi2-sampler-graph",
                capacity_bytes=capacity, page_bytes=page, device=x.device,
            )
            staging = Magi2SequentialGraphStaging(
                pool, stores, stream=self._stream, source_epoch=0,
                max_pinned_bytes=self._max_pinned_bytes,
                activation_backend=self.binding.activation_backend,
                max_captures=self._max_captures,
            )
        except BaseException:
            if pool is not None:
                pool.close()
            raise
        self._pool, self._staging = pool, staging

    def _create(self, packed: tuple[Any, ...], caller: Any, kind: str) -> _CapturedLayout:
        x, coords, modalities, varlen, time_values = packed
        if x.device != self.binding.device:
            raise ValueError("MAGI sampler graph input and paged binding must share a CUDA device.")
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=x.device)
        self._ensure_staging(x)
        layout = _Layout.from_packed(packed)
        coords_copy, modalities_copy = coords.detach().clone(), modalities.detach().clone()
        self._stream.wait_stream(caller)
        with torch.cuda.stream(self._stream):
            static_x = x.detach().clone()
            static_time = None if time_values is None else time_values.detach().clone()
            prepared = self.model._prepare_fixed_forward(static_x, coords, modalities, varlen, static_time)
            # CUDA graph pools stay separate because the schedule does not preserve capture order.
            graph = Magi2PreparedTransformerGraph(
                self.model, prepared, static_x, static_time, pool=self._pool, stream=self._stream,
                source_epoch=0, max_pinned_bytes=self._max_pinned_bytes,
                activation_backend=self.binding.activation_backend, staging=self._staging,
            )
            graph.capture()
        captured = _CapturedLayout(
            layout, coords_copy, modalities_copy, static_x, static_time, graph,
            varlen.cu_seqlens_q.detach().clone(), varlen.cu_seqlens_k.detach().clone(),
        )
        self._layouts[kind] = captured
        return captured

    @staticmethod
    def _batch_size(model_input: Any) -> int:
        x_t = getattr(model_input, "x_t", None)
        if not isinstance(x_t, torch.Tensor) or x_t.ndim == 0:
            raise ValueError("MAGI sampler graph requires batched native sampler input.")
        return int(x_t.shape[0])

    def _forward(self, model_input: Any, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._entered:
            raise RuntimeError("MAGI sampler graph is not active.")
        expected_batch = 2 if kind == "pair" else 1
        if self._batch_size(model_input) != expected_batch:
            raise ValueError(f"MAGI sampler graph {kind} execution received the wrong CFG batch.")
        if kind == "conditional" and not self._allow_conditional:
            raise ValueError("MAGI sampler graph conditional-only execution requires scheduled CFG.")
        with torch.inference_mode(False), torch.no_grad():
            packed = self.proxy.process_input(model_input)
            x, coords, modalities, varlen, time_values = packed
            if x.device.type != "cuda" or x.device != self.binding.device:
                raise ValueError("MAGI sampler graph requires input on its paged CUDA device.")
            caller = torch.cuda.current_stream(x.device)
            captured = self._layouts.get(kind)
            if captured is None:
                captured = self._create(packed, caller, kind)
                step = _SamplerStep(x, time_values)
            else:
                step = captured.validate_step(packed)
            for value in (x, coords, modalities, varlen.cu_seqlens_q, varlen.cu_seqlens_k, time_values):
                if value is not None:
                    value.record_stream(self._stream)
            self._stream.wait_stream(caller)
            with torch.cuda.stream(self._stream):
                captured.x.copy_(step.x)
                if captured.time is not None:
                    captured.time.copy_(step.time)
                output = captured.graph.replay(source_epoch=0, output_stream=caller)
            return self.proxy.process_output(output)

    def pair_forward(self, model_input: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward(model_input, "pair")

    def conditional_forward(self, model_input: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward(model_input, "conditional")

    def __call__(self, model_input: Any) -> tuple[torch.Tensor, torch.Tensor]:
        batch = self._batch_size(model_input)
        if batch == 2:
            return self.pair_forward(model_input)
        if batch == 1:
            return self.conditional_forward(model_input)
        raise ValueError("MAGI sampler graph requires a two-branch or scheduled conditional input.")

    def close(self) -> None:
        if not self._entered:
            return
        error = None
        try:
            resources = [captured.graph for captured in self._layouts.values()]
            resources.extend(resource for resource in (self._staging, self._pool) if resource is not None)
            for resource in resources:
                try:
                    resource.close()
                except BaseException as exc:
                    if error is None:
                        error = exc
            if error is not None:
                raise error
        finally:
            self._layouts.clear()
            self._pool = self._staging = self._stream = None
            for module, backend in zip(self._layers, self._backends, strict=True):
                module._mirai_moe_kernel_backend = backend
            self._entered = False

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
