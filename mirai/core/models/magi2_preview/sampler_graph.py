"""Fixed-layout full-transformer graph binding for native MAGI-2 sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .grouped_moe import Magi2QuantizedGroupedMoEBackend
from .packed_mlp_graph import Magi2PackedPageBinding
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
        x, coords, modalities, varlen, time_values = packed
        if type(varlen) is not native.VarlenHandler:
            raise ValueError("MAGI sampler graph requires native attention boundaries.")
        return cls(
            _metadata(x), None if time_values is None else _metadata(time_values),
            _metadata(coords), _metadata(modalities),
            _metadata(varlen.cu_seqlens_q), _metadata(varlen.cu_seqlens_k),
            tuple(varlen.cu_seqlens_q.detach().cpu().tolist()),
            tuple(varlen.cu_seqlens_k.detach().cpu().tolist()),
            varlen.max_seqlen_q, varlen.max_seqlen_k,
        )


class Magi2SamplerGraph:
    """One sampling request, one graph and one leased sequential staging slot."""

    def __init__(self, pipeline: Any, *, max_pinned_bytes: int) -> None:
        self.pipeline = pipeline
        self.model = pipeline.transformer
        self.proxy = pipeline.data_proxy
        self.binding = getattr(pipeline, "_paged_expert_binding", None)
        if type(self.proxy) is not Magi2DataProxy or type(self.binding) is not Magi2PackedPageBinding:
            raise ValueError("MAGI sampler graph requires the native proxy and paged expert binding.")
        if self.binding._closed or type(max_pinned_bytes) is not int or max_pinned_bytes <= 0:
            raise ValueError("MAGI sampler graph requires an open binding and positive pinned budget.")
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
        self._pool = self._graph = self._stream = None
        self._layout = self._coords = self._modalities = None
        self._x = self._time = None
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
        return self._graph is not None

    def _create(self, packed: tuple[Any, ...], caller: Any) -> None:
        x, coords, modalities, varlen, time_values = packed
        if x.device != self.binding.device:
            raise ValueError("MAGI sampler graph input and paged binding must share a CUDA device.")
        stores = tuple(magi2_expert_store(module) for module in self._layers)
        sources = tuple(Magi2PackedPageBinding._describe(store)[1] for store in stores)
        _validate_host_budget(sources, self._max_pinned_bytes)
        fields = sources[0]
        logical = SequentialGraphStaging._layout(fields)[1]
        page = self.binding.page_bytes
        capacity = ((logical + page - 1) // page) * page
        if capacity > self.binding.max_arena_bytes:
            raise MemoryError("MAGI sampler graph staging exceeds the configured arena budget.")
        self._layout = _Layout.from_packed(packed)
        self._coords, self._modalities = coords.detach().clone(), modalities.detach().clone()
        self._stream = torch.cuda.Stream(device=x.device)
        self._stream.wait_stream(caller)
        with torch.cuda.stream(self._stream):
            self._x = x.detach().clone()
            self._time = None if time_values is None else time_values.detach().clone()
            prepared = self.model._prepare_fixed_forward(self._x, coords, modalities, varlen, self._time)
            self._pool = UnifiedPagedPool(
                planner=self.binding.planner, owner="magi2-sampler-graph",
                capacity_bytes=capacity, page_bytes=page, device=x.device,
            )
            self._graph = Magi2PreparedTransformerGraph(
                self.model, prepared, self._x, self._time, pool=self._pool, stream=self._stream,
                source_epoch=0, max_pinned_bytes=self._max_pinned_bytes,
                activation_backend=self.binding.activation_backend,
            )
            self._graph.capture()

    def __call__(self, model_input: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._entered:
            raise RuntimeError("MAGI sampler graph is not active.")
        with torch.inference_mode(False), torch.no_grad():
            packed = self.proxy.process_input(model_input)
            x, coords, modalities, varlen, time_values = packed
            if x.device.type != "cuda" or x.device != self.binding.device:
                raise ValueError("MAGI sampler graph requires input on its paged CUDA device.")
            caller = torch.cuda.current_stream(x.device)
            if self._graph is None:
                self._create(packed, caller)
            elif (_Layout.from_packed(packed) != self._layout
                  or not torch.equal(coords, self._coords)
                  or not torch.equal(modalities, self._modalities)):
                raise RuntimeError("MAGI sampler graph input layout changed during sampling.")
            for value in (x, coords, modalities, varlen.cu_seqlens_q, varlen.cu_seqlens_k, time_values):
                if value is not None:
                    value.record_stream(self._stream)
            self._stream.wait_stream(caller)
            with torch.cuda.stream(self._stream):
                self._x.copy_(x)
                if self._time is not None:
                    self._time.copy_(time_values)
                output = self._graph.replay(source_epoch=0, output_stream=caller)
            return self.proxy.process_output(output)

    def close(self) -> None:
        if not self._entered:
            return
        if self._graph is not None:
            self._graph.close()
            self._graph = None
        elif self._stream is not None:
            self._stream.synchronize()
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        for module, backend in zip(self._layers, self._backends, strict=True):
            module._mirai_moe_kernel_backend = backend
        self._entered = False

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
