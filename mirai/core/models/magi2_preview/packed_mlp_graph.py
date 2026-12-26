"""Bounded CUDA Graph reuse for packed expert inference."""

from __future__ import annotations

import os
from collections import OrderedDict, deque
from contextlib import ExitStack
from dataclasses import dataclass
from threading import Lock, RLock
from typing import TYPE_CHECKING, Any

import torch

from mirai.core.models.compressed_weights.packed.packed_trace import trace_graph_mlp, tracing_expert_decodes

if TYPE_CHECKING:
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import GroupedFP4PageTable
    from mirai.core.moe.runtime.graph_compatible_offload import DirectPageCaptureDescriptor


@dataclass
class _CapturedMlp:
    rows: torch.Tensor
    ends: torch.Tensor
    output: torch.Tensor
    graph: torch.cuda.CUDAGraph
    weights: tuple[torch.Tensor, ...]
    done: torch.cuda.Event
    failed: bool = False

    def load(self, rows, ends):
        count = rows.shape[0]
        self.rows[:count].copy_(rows)
        self.rows[count:].zero_()
        self.ends.copy_(ends)
        self.ends[-1:].fill_(self.rows.shape[0])


class PackedMlpGraphCache:
    """Reuse fixed row buckets and hold captured weight storage until eviction."""

    def __init__(self, capacity: int):
        if not 1 <= capacity <= 8:
            raise ValueError("Packed MLP graph cache capacity must be in [1, 8].")
        self._capacity = capacity
        self._entries = OrderedDict()
        self._lock = Lock()

    def run(self, rows, ends, weights, execute):
        count = rows.shape[0]
        bucket = 1 << (count - 1).bit_length()
        current = torch.cuda.current_stream(rows.device)
        key = (
            rows.device, current.cuda_stream, rows.dtype, rows.shape[1], bucket, ends.dtype, ends.numel(),
            tuple((tensor.data_ptr(), tensor.shape, tensor.stride()) for tensor in weights),
        )
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                if len(self._entries) == self._capacity:
                    oldest = next(iter(self._entries))
                    evicted = self._entries[oldest]
                    if evicted.failed:
                        raise RuntimeError("Packed graph completion could not be verified.")
                    evicted.done.synchronize()
                    del self._entries[oldest]
                entry = self._capture(rows, ends, weights, execute, bucket, current)
                self._entries[key] = entry
            else:
                if entry.failed:
                    raise RuntimeError("Packed graph completion could not be verified.")
                self._entries.move_to_end(key)
            try:
                entry.load(rows, ends)
                entry.graph.replay()
                result = entry.output[:count].clone()
                entry.done.record(current)
            except BaseException:
                entry.failed = True
                raise
            return result

    def invalidate(self) -> None:
        """Drain and discard captures before their weight storage is repurposed."""
        with self._lock:
            if any(entry.failed for entry in self._entries.values()):
                raise RuntimeError("Packed graph completion could not be verified.")
            for entry in self._entries.values():
                entry.done.synchronize()
            self._entries.clear()

    @staticmethod
    def _capture(rows, ends, weights, execute, bucket, current):
        static_rows = rows.new_zeros((bucket, rows.shape[1]))
        static_rows[:rows.shape[0]].copy_(rows)
        static_ends = ends.clone()
        static_ends[-1:].fill_(bucket)
        warm = torch.cuda.Stream(device=rows.device)
        warm.wait_stream(current)
        with torch.cuda.stream(warm):
            execute(static_rows, static_ends)
        warm.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warm):
            output = execute(static_rows, static_ends)
        return _CapturedMlp(static_rows, static_ends, output, graph, weights, torch.cuda.Event())


@dataclass(frozen=True)
class _PackedField:
    projection: str
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    size_bytes: int


@dataclass(frozen=True)
class _PackedLayout:
    format: str
    native_fp4_layout: bool
    scale_rule: str
    groups: int
    weight_shapes: tuple[tuple[int, ...], ...]
    weight_dtypes: tuple[torch.dtype, ...]
    fields: tuple[_PackedField, ...]


@dataclass(frozen=True)
class _PackedMlpWorkspace:
    gate: torch.Tensor
    up: torch.Tensor
    hidden: torch.Tensor
    output: torch.Tensor
    tile_rows: torch.Tensor
    tile_ends: torch.Tensor
    activation_scratch: tuple[torch.Tensor, torch.Tensor] | None = None
    output_workspace: torch.Tensor | None = None


def _execute_packed_mlp(
    store: Any, layout: _PackedLayout, payload: tuple[torch.Tensor, ...],
    rows: torch.Tensor, ends: torch.Tensor, activation_backend: str,
    workspace: _PackedMlpWorkspace | None = None,
    page_descriptor: DirectPageCaptureDescriptor | None = None,
    *, allow_cpu_reference: bool = False,
) -> torch.Tensor:
    from .grouped_moe import _ConfiguredSwiGlu7, _swiglu7_forward

    fields: dict[str, list[torch.Tensor]] = {key: [] for key in ("W_gate", "W_up", "W_down")}
    if page_descriptor is None:
        for descriptor, value in zip(layout.fields, payload, strict=True):
            fields.setdefault(descriptor.projection, []).append(value.view(descriptor.dtype).reshape(descriptor.shape))
        direct_fields = None
    else:
        direct_fields = _direct_page_fields(layout, page_descriptor)

    if workspace is not None:
        from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import prepare_persistent_tile_ends

        prepare_persistent_tile_ends(ends, workspace.tile_rows, workspace.tile_ends)

    def project(key: str, values: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if direct_fields is not None:
            from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import (
                grouped_fp4_page_table_projection,
            )

            page_fields = direct_fields[key]
            projection_index = ("W_gate", "W_up", "W_down").index(key)
            columns = layout.weight_shapes[projection_index][2]
            return grouped_fp4_page_table_projection(
                values, page_fields, ends, columns=columns, max_group_rows=rows.shape[0],
                transposed_storage=layout.native_fp4_layout, format=layout.format, out=out,
                tile_ends=None if workspace is None else workspace.tile_ends,
                output_workspace=None if workspace is None else workspace.output_workspace,
            )
        return store.fused_packed_projection_from_fields(
            key, fields[key], values, ends, max_group_rows=rows.shape[0],
            transposed=False, persistent=True, out=out,
            tile_ends=None if workspace is None else workspace.tile_ends,
            **({"allow_cpu_reference": True} if allow_cpu_reference else {}),
        )

    if workspace is not None:
        if fields.get("W_gate_up"):
            gate, up = project("W_gate_up", rows, workspace.gate).chunk(2, dim=-1)
        else:
            gate = project("W_gate", rows, workspace.gate)
            up = project("W_up", rows, workspace.up)
        hidden = _swiglu7_forward(
            gate, up, output_dtype=store.expert_weight_dtype("W_down"), backend=activation_backend,
            out=workspace.hidden, scratch=workspace.activation_scratch,
        )
        return project("W_down", hidden, workspace.output)
    if fields.get("W_gate_up"):
        gate, up = project("W_gate_up", rows).chunk(2, dim=-1)
    else:
        gate, up = project("W_gate", rows), project("W_up", rows)
    hidden = _ConfiguredSwiGlu7.apply(gate, up, store.expert_weight_dtype("W_down"), activation_backend)
    return project("W_down", hidden)


def _direct_page_fields(
    layout: _PackedLayout, descriptor: DirectPageCaptureDescriptor,
) -> dict[str, GroupedFP4PageTable]:
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import GroupedFP4PageTable

    if (len(descriptor.logical_sizes) != len(layout.fields)
            or tuple(descriptor.logical_sizes) != tuple(field.size_bytes for field in layout.fields)):
        raise ValueError("Direct MAGI page sizes do not match the captured packed field layout.")
    field_indices = {(field.projection, field.name): index for index, field in enumerate(layout.fields)}
    result = {}
    for key in ("W_gate", "W_up", "W_down"):
        names = (f"{key}_codes", f"{key}_scales", f"{key}_global_scale")
        try:
            indices = tuple(field_indices[(key, name)] for name in names)
        except KeyError as exc:
            raise ValueError("Direct MAGI FP4 fields must contain codes, scales, and global scales.") from exc
        result[key] = GroupedFP4PageTable(
            arena_bytes=descriptor.arena_storage,
            page_table=descriptor.page_table,
            page_bytes=descriptor.page_bytes,
            max_pages_per_field=descriptor.max_pages_per_handle,
            codes_field_index=indices[0],
            scales_field_index=indices[1],
            global_scales_field_index=indices[2],
            codes_length_bytes=descriptor.logical_sizes[indices[0]],
            scales_length_bytes=descriptor.logical_sizes[indices[1]],
            global_scales_length_bytes=descriptor.logical_sizes[indices[2]],
        )
    return result


class Magi2PackedPageBinding:
    """One explicitly budgeted page arena shared by sequential MAGI expert layers.

    Packed fields stay on the host. The gather path accounts for the page
    table, padded gather workspace and one full layer of packed weights. The
    direct FP4 path omits the gather workspace. If enabled, fixed graph inputs
    and named MLP buffers also use an arena workspace. Other
    CUDA Graph allocations and temporary pinned host copies are separate.
    Calls and teardown are serialized by this object. Page reuse is ordered on
    the execution stream, and a bounded queue limits outstanding host staging.
    Group boundaries are validated on the device before graph replay.
    """

    def __init__(self, *, planner: Any, owner: str, max_arena_bytes: int,
                 page_bytes: int, device: torch.device | str, activation_backend: str = "torch",
                 spare_pages: int = 0, pool_graph_inputs: bool = False,
                 direct_fp4: bool = False) -> None:
        from mirai.core.training.residency.device_residency import DeviceResidencyPlanner

        if not isinstance(planner, DeviceResidencyPlanner) or not planner.enabled:
            raise ValueError("Paged MAGI experts require an enabled shared residency planner.")
        if type(max_arena_bytes) is not int or max_arena_bytes <= 0:
            raise ValueError("Paged MAGI experts require a positive arena byte limit.")
        if type(page_bytes) is not int or page_bytes <= 0 or page_bytes % 8:
            raise ValueError("Paged MAGI expert page size must be positive and divisible by eight.")
        if type(spare_pages) is not int or spare_pages < 0:
            raise ValueError("Paged MAGI spare pages must be a non-negative integer.")
        if type(direct_fp4) is not bool:
            raise ValueError("Paged MAGI direct_fp4 must be a boolean.")
        target = torch.device(device)
        if target.type != "cuda" or target.index is None:
            raise ValueError("Paged MAGI experts require an explicit CUDA device index.")
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("Paged MAGI expert reservation needs a non-empty owner.")
        if activation_backend not in {"torch", "triton"}:
            raise ValueError("Paged MAGI experts require the torch or triton activation backend.")
        if direct_fp4:
            try:
                from mirai.core.models.compressed_weights.quantization import grouped_fp4_triton
            except ImportError as exc:
                raise ValueError("Direct paged MAGI FP4 requires the persistent Triton page-table backend.") from exc
            if (not callable(getattr(grouped_fp4_triton, "grouped_fp4_page_table_projection", None))
                    or not hasattr(grouped_fp4_triton, "GroupedFP4PageTable")):
                raise ValueError("Direct paged MAGI FP4 requires the persistent Triton page-table backend.")
            try:
                capability = torch.cuda.get_device_capability(target)
            except (AssertionError, RuntimeError, ValueError) as exc:
                raise ValueError("Direct paged MAGI FP4 requires an available explicit CUDA device.") from exc
            if capability[0] < 8:
                raise ValueError("Direct paged MAGI FP4 requires CUDA SM80 or newer.")
        self.planner, self.owner = planner, owner.strip()
        self.max_arena_bytes, self.page_bytes, self.device = max_arena_bytes, page_bytes, target
        self.spare_pages = spare_pages
        self.direct_fp4 = direct_fp4
        self._pool_graph_inputs = pool_graph_inputs
        self._input_lease = None
        self.activation_backend = activation_backend
        self._lock = Lock()
        self._pool = self._executor = self._workspace = self._layout = None
        self._stream = self._capture = self._capture_key = None
        self._static_rows = self._static_ends = self._mlp_workspace = None
        self._source_identity: dict[tuple[int, int, int], torch.Tensor] = {}
        self._inflight: deque[Any] = deque()
        self._failed = self._closed = False

    @staticmethod
    def _describe(store: Any) -> tuple[_PackedLayout, tuple[torch.Tensor, ...]]:
        from .quantized_experts import (
            MAGI2_ROUTED_EXPERT_TENSOR_NAMES, Magi2PackedExpertStore,
        )

        if type(store) is not Magi2PackedExpertStore or not store.supports_fused_packed_projection():
            raise ValueError("Paged MAGI graphs require a supported uniform packed expert store.")
        if (not store.is_fully_loaded() or store.expert_weight_access != "full_dequant"
                or getattr(store, "_packed_range_reader", None) is not None or store.has_fused_gate_up
                or getattr(store, "rotation_group_size", 0)):
            raise ValueError("Paged MAGI graphs require complete host-resident, untransformed expert fields.")
        fields, tensors = [], []
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            for name in store._buffer_names(key):
                tensor = getattr(store, name)
                if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                        or not tensor.is_contiguous() or tensor.requires_grad or tensor.numel() == 0):
                    raise ValueError("Paged MAGI expert fields must be nonempty contiguous frozen CPU tensors.")
                if tensor.is_inference():
                    raise ValueError("Load paged MAGI expert fields outside torch.inference_mode() to track mutations.")
                fields.append(_PackedField(key, name, tuple(tensor.shape), tensor.dtype,
                                           tensor.numel() * tensor.element_size()))
                tensors.append(tensor)
        layout = _PackedLayout(
            store.quant_format, store.has_native_fp4_layout, store.nvfp4_scale_rule, store.num_groups,
            tuple(store.expert_weight_shape(key) for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES),
            tuple(store.expert_weight_dtype(key) for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES), tuple(fields),
        )
        return layout, tuple(tensors)

    @staticmethod
    def required_arena_bytes(
        layout: _PackedLayout, page_bytes: int, spare_pages: int = 0, *, direct_fp4: bool = False,
    ) -> int:
        if type(page_bytes) is not int or page_bytes <= 0:
            raise ValueError("Paged MAGI arena page size must be a positive integer.")
        if type(spare_pages) is not int or spare_pages < 0:
            raise ValueError("Paged MAGI spare pages must be a non-negative integer.")
        if type(direct_fp4) is not bool:
            raise ValueError("Paged MAGI direct_fp4 must be a boolean.")
        if direct_fp4:
            Magi2PackedPageBinding._validate_direct_layout(layout)
        pages = tuple((field.size_bytes + page_bytes - 1) // page_bytes for field in layout.fields)
        rows = len(pages) * max(pages)
        table_pages = (rows * 8 + page_bytes - 1) // page_bytes
        gather_pages = 0 if direct_fp4 else rows
        return (sum(pages) + gather_pages + table_pages + spare_pages) * page_bytes

    @staticmethod
    def _validate_direct_layout(layout: _PackedLayout) -> None:
        if not isinstance(layout, _PackedLayout) or layout.format not in {"nvfp4", "mxfp4"}:
            raise ValueError("Direct paged MAGI supports only NVFP4 and MXFP4 expert layouts.")
        if (type(layout.native_fp4_layout) is not bool or layout.groups <= 0
                or len(layout.weight_shapes) != 3 or len(layout.weight_dtypes) != 3
                or len(layout.fields) != 9):
            raise ValueError("Direct paged MAGI requires one complete three-projection FP4 layout.")
        if layout.format == "mxfp4" and not layout.native_fp4_layout:
            raise ValueError("Direct paged MAGI MXFP4 requires its native contraction-major layout.")
        width = 32 if layout.format == "mxfp4" else 16
        expected_names = ("codes", "scales", "global_scale")
        for key, weight_shape, weight_dtype in zip(
            ("W_gate", "W_up", "W_down"), layout.weight_shapes, layout.weight_dtypes, strict=True,
        ):
            if (len(weight_shape) != 3 or weight_shape[0] != layout.groups
                    or any(type(dimension) is not int or dimension <= 0 for dimension in weight_shape)
                    or weight_dtype not in (torch.float16, torch.bfloat16)):
                raise ValueError("Direct paged MAGI requires positive FP16 or BF16 projection shapes.")
            selected = tuple(field for field in layout.fields if field.projection == key)
            if tuple(field.name for field in selected) != tuple(f"{key}_{name}" for name in expected_names):
                raise ValueError("Direct paged MAGI FP4 fields must contain codes, scales, and global scales.")
            blocks = (weight_shape[1] * weight_shape[2] + width - 1) // width
            expected_shapes = (
                (layout.groups, blocks, width // 2),
                (layout.groups, blocks),
                (layout.groups,),
            )
            if (tuple(field.shape for field in selected) != expected_shapes
                    or tuple(field.dtype for field in selected) != (torch.uint8, torch.uint8, torch.float32)):
                raise ValueError("Direct paged MAGI FP4 field shapes or dtypes are unsupported.")
            for field, shape in zip(selected, expected_shapes, strict=True):
                count = 1
                for dimension in shape:
                    count *= dimension
                element_size = 4 if field.dtype == torch.float32 else 1
                if field.size_bytes != count * element_size:
                    raise ValueError("Direct paged MAGI FP4 field byte lengths do not match their layout.")

    def _initialize(self, layout: _PackedLayout) -> None:
        from mirai.core.moe.runtime.graph_compatible_offload import GraphPageSpec, require_paged_graph_executor
        from mirai.core.training.residency.unified_paged_pool import UnifiedPagedPool

        pages = tuple((field.size_bytes + self.page_bytes - 1) // self.page_bytes for field in layout.fields)
        rows = len(pages) * max(pages)
        required = self.required_arena_bytes(
            layout, self.page_bytes, self.spare_pages, direct_fp4=self.direct_fp4,
        )
        if required > self.max_arena_bytes:
            raise MemoryError(f"Paged MAGI arena requires {required} bytes, limit is {self.max_arena_bytes}.")
        pool = UnifiedPagedPool(planner=self.planner, owner=self.owner, capacity_bytes=required,
                                page_bytes=self.page_bytes, device=self.device,
                                virtual_pages=os.getenv("MIRAI_CUDA_VMM_POOL") == "1")
        try:
            executor = require_paged_graph_executor(pool, GraphPageSpec(len(pages), max(pages), self.page_bytes))
            workspace = None
            if not self.direct_fp4:
                workspace, _ = pool.request_contiguous_workspace(
                    "magi-packed-gather", rows * self.page_bytes, suffix=True,
                )
            stream = torch.cuda.Stream(device=self.device)
        except BaseException:
            if "executor" in locals():
                executor.close()
            pool.close()
            raise
        self._pool, self._executor, self._workspace = pool, executor, workspace
        self._stream, self._layout = stream, layout

    @staticmethod
    def _field_keys(tensors: tuple[torch.Tensor, ...]) -> tuple[tuple[int, int, int], ...]:
        return tuple((id(tensor), tensor.data_ptr(), tensor._version) for tensor in tensors)

    def _stage(self, tensors: tuple[torch.Tensor, ...], keys: tuple[tuple[int, int, int], ...]) -> tuple[Any, ...]:
        for key in tuple(self._source_identity):
            if self._pool.current_handle(key) is None:
                del self._source_identity[key]
        if len(set(keys)) != len(keys):
            raise ValueError("Paged MAGI expert fields must have distinct tensor identities.")
        handles = []
        for field, tensor, key in zip(self._layout.fields, tensors, keys, strict=True):
            if tensor._version != key[2]:
                raise RuntimeError("Paged MAGI expert fields changed during staging.")
            handle = self._pool.current_handle(key)
            if handle is None:
                version = tensor._version
                source = torch.empty_like(tensor, device="cpu", pin_memory=True)
                source.copy_(tensor)
                if tensor._version != version:
                    raise RuntimeError("Paged MAGI expert fields changed during staging.")
                handle, created = self._pool.request_ordered_weight(
                    key, field.size_bytes, stream=self._stream, forecast=keys,
                )
                if not created:
                    raise RuntimeError("Paged MAGI field ownership changed during staging.")
                try:
                    self._executor.queue(handle, (source,), stream=self._stream)
                except BaseException:
                    try:
                        self._pool.invalidate(handle)
                    except RuntimeError:
                        pass
                    raise
                self._source_identity[key] = tensor
            handles.append(handle)
        if any(tensor._version != key[2] for tensor, key in zip(tensors, keys, strict=True)):
            raise RuntimeError("Paged MAGI expert fields changed during staging.")
        return tuple(handles)

    def _apply_backpressure(self) -> None:
        """Keep transfers and page-table staging bounded to two invocations."""
        while self._inflight and self._inflight[0].query():
            self._inflight.popleft()
        if len(self._inflight) >= 2:
            self._inflight[0].synchronize()
            self._inflight.popleft()
        self._pool.reap()

    @staticmethod
    def _validate_boundaries(ends: torch.Tensor, row_count: int) -> torch.Tensor:
        valid = ((ends[0] >= 0) & torch.all(ends[1:] >= ends[:-1]) & (ends[-1] == row_count))
        # A failed device assertion is asynchronous; keep any subsequent graph
        # access in bounds even before the failure reaches the host.
        safe = torch.where(valid, ends, torch.zeros_like(ends))
        torch._assert_async(valid, "Paged MAGI group ends must be cumulative and cover all rows.")
        return safe

    def _compute(self, store: Any, payload: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return _execute_packed_mlp(store, self._layout, payload, self._static_rows,
                                   self._static_ends, self.activation_backend, self._mlp_workspace)

    def _release_graph_inputs(self) -> None:
        self._static_rows = self._static_ends = self._mlp_workspace = None
        if self._input_lease is not None:
            if self._pool.device.type == "cuda":
                fence = self._executor._last_use
                if fence is None:
                    raise RuntimeError("Paged MAGI graph workspace has no completion fence.")
                if not fence.query():
                    fence.synchronize()
                self._input_lease.release(fence)
                self._pool.reap()
            else:
                self._input_lease.release()
            self._pool.invalidate(self._input_lease.handle)
            self._input_lease = None

    def _allocate_graph_inputs(
        self, rows: torch.Tensor, ends: torch.Tensor, bucket: int, *, forecast: tuple[tuple[int, int, int], ...],
    ) -> None:
        shape = (bucket, rows.shape[1])
        if not self._pool_graph_inputs:
            self._static_rows = rows.new_empty(shape)
            self._static_ends = ends.new_empty(ends.shape)
            return
        gate_shape, up_shape, down_shape = self._layout.weight_shapes
        if gate_shape[2] != up_shape[2] or gate_shape[2] != down_shape[1]:
            raise ValueError("Paged MAGI expert projections must share the gated intermediate width.")
        hidden_dtype = self._layout.weight_dtypes[2]
        specs = (
            ("rows", shape, rows.dtype),
            ("ends", tuple(ends.shape), ends.dtype),
            ("gate", (bucket, gate_shape[2]), rows.dtype),
            ("up", (bucket, up_shape[2]), rows.dtype),
            ("hidden", (bucket, down_shape[1]), hidden_dtype),
            ("output", (bucket, down_shape[2]), hidden_dtype),
            ("tile_rows", tuple(ends.shape), ends.dtype),
            ("tile_ends", tuple(ends.shape), torch.int32),
        )
        if self.activation_backend == "torch":
            from .grouped_moe import _SWIGLU7_ROW_CHUNK

            scratch_shape = (min(bucket, _SWIGLU7_ROW_CHUNK), gate_shape[2])
            specs += (("activation_gate", scratch_shape, torch.float32),
                      ("activation_other", scratch_shape, torch.float32))
        slices = []
        size = 0
        for name, view_shape, dtype in specs:
            element_size = torch.empty((), dtype=dtype).element_size()
            size = (size + element_size - 1) // element_size * element_size
            count = 1
            for dimension in view_shape:
                count *= dimension
            stop = size + count * element_size
            slices.append((name, view_shape, dtype, size, stop))
            size = stop
        if size > self.spare_pages * self.page_bytes:
            raise MemoryError("Paged MAGI graph buffers exceed the configured workspace budget.")
        handle, _ = self._pool.request_contiguous_workspace(
            "magi-graph-inputs", size, evict_weights=True, forecast=forecast, allow_alias=True,
        )
        self._input_lease = self._pool.acquire_workspace(handle)
        storage = self._input_lease.contiguous_bytes()
        views = {name: storage[start:stop].view(dtype).view(view_shape)
                 for name, view_shape, dtype, start, stop in slices}
        self._static_rows, self._static_ends = views["rows"], views["ends"]
        activation_scratch = ((views["activation_gate"], views["activation_other"])
                              if self.activation_backend == "torch" else None)
        self._mlp_workspace = _PackedMlpWorkspace(
            *(views[name] for name in ("gate", "up", "hidden", "output", "tile_rows", "tile_ends")),
            activation_scratch=activation_scratch,
            output_workspace=storage,
        )

    def run(self, store: Any, rows: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
        if (torch.is_grad_enabled() or not rows.is_cuda or rows.device != self.device
                or rows.dtype not in (torch.float16, torch.bfloat16) or rows.ndim != 2
                or rows.shape[0] == 0 or ends.device != self.device or ends.ndim != 1
                or ends.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Paged MAGI graphs require nonempty no-grad CUDA rows outside another capture.")
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("Paged MAGI graphs cannot run inside another CUDA capture.")
        layout, tensors = self._describe(store)
        if self.direct_fp4 and self._layout is None:
            self._validate_direct_layout(layout)
        if not ends.numel() or ends.numel() != layout.groups or rows.shape[1] != layout.weight_shapes[0][1]:
            raise ValueError("Paged MAGI graph input does not match the packed expert layout.")
        bucket = 1 << (rows.shape[0] - 1).bit_length()
        if bucket > torch.iinfo(ends.dtype).max:
            raise ValueError("Paged MAGI row bucket exceeds the group-end dtype.")
        key = (rows.dtype, rows.shape[1], bucket, ends.numel())
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("Paged MAGI binding is closed or its completion could not be verified.")
            if self._layout is None:
                self._initialize(layout)
            elif self._layout != layout:
                raise ValueError("Paged MAGI layers must share the captured codec and field layout.")
            current = torch.cuda.current_stream(self.device)
            try:
                self._apply_backpressure()
                self._stream.wait_stream(current)
                if self._capture is not None and (
                    self._capture_key != key or bucket > torch.iinfo(self._static_ends.dtype).max
                ):
                    self._executor.invalidate(self._capture, stream=self._stream)
                    self._executor._last_use.synchronize()
                    self._pool.reap()
                    self._capture = None
                    self._release_graph_inputs()
                keys = self._field_keys(tensors)
                if self._capture is None:
                    self._allocate_graph_inputs(rows, ends, bucket, forecast=keys)
                handles = self._stage(tensors, keys)
                self._executor.publish(handles, stream=self._stream)
                with torch.cuda.stream(self._stream):
                    safe_ends = self._validate_boundaries(ends, rows.shape[0])
                    self._static_rows.zero_()
                    self._static_rows[:rows.shape[0]].copy_(rows)
                    self._static_ends.copy_(safe_ends)
                    self._static_ends[-1:].fill_(bucket)
                    if self._capture is None:
                        if self.direct_fp4:
                            self._capture = self._executor.capture_direct(
                                handles, stream=self._stream,
                                compute=lambda descriptor: _execute_packed_mlp(
                                    store, self._layout, (), self._static_rows, self._static_ends,
                                    self.activation_backend, self._mlp_workspace, page_descriptor=descriptor,
                                ),
                            )
                        else:
                            self._capture = self._executor.capture(
                                handles, self._workspace, stream=self._stream,
                                compute=lambda payload: self._compute(store, payload),
                            )
                        self._capture_key = key
                    result_lease = self._executor.replay(self._capture, handles, stream=self._stream)
                    try:
                        result = result_lease.result()[:rows.shape[0]].clone()
                    finally:
                        result_lease.release()
                    self._inflight.append(self._executor._last_use)
                current.wait_stream(self._stream)
                result.record_stream(current)
            except BaseException:
                self._failed = True
                raise
            trace_graph_mlp(store, 0, ends.numel(), rows.dtype, ends=ends, bucket=bucket)
            return result

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._executor is not None:
                self._stream.synchronize()
                self._pool.reap()
                if self._capture is not None:
                    self._executor.invalidate(self._capture, stream=self._stream)
                self._executor.close()
                self._release_graph_inputs()
                self._pool.close()
            self._source_identity.clear()
            self._inflight.clear()
            self._capture = self._capture_key = None
            self._static_rows = self._static_ends = self._mlp_workspace = None
            self._pool = self._executor = self._workspace = self._layout = None
            self._stream = None
            self._closed = True


class Magi2SequentialGraphStaging:
    """Internal fixed-store packed MLP staging for one externally defined graph."""

    def __init__(self, pool: Any, stores: tuple[Any, ...], *, stream: Any,
                 source_epoch: int, max_pinned_bytes: int, activation_backend: str = "torch",
                 max_captures: int = 1) -> None:
        from mirai.core.moe.runtime.graph_compatible_offload import SequentialGraphStaging

        if not isinstance(stores, tuple) or not stores:
            raise ValueError("Sequential MAGI graphs require a nonempty tuple of packed stores.")
        if activation_backend not in {"torch", "triton"}:
            raise ValueError("Sequential MAGI graphs require the torch or triton activation backend.")
        descriptions = tuple(Magi2PackedPageBinding._describe(store) for store in stores)
        layout = descriptions[0][0]
        if any(description[0] != layout for description in descriptions):
            raise ValueError("Sequential MAGI stores must have the same codec and field layout.")
        self._stores, self._layout = stores, layout
        self._decode_layouts = {}
        self._sources = tuple(description[1] for description in descriptions)
        self.activation_backend = activation_backend
        self._staging = SequentialGraphStaging(
            pool, self._sources, stream=stream, source_epoch=source_epoch,
            max_pinned_bytes=max_pinned_bytes, validate_sources=self._validate_stores,
            max_captures=max_captures,
        )
        try:
            self._validate_stores()
        except BaseException:
            self._staging.close()
            raise

    @property
    def pool(self) -> Any:
        return self._staging.pool

    @property
    def stream(self) -> Any:
        return self._staging._stream

    @property
    def source_epoch(self) -> int:
        return self._staging._epoch

    @property
    def max_pinned_bytes(self) -> int:
        return self._staging.max_pinned_bytes

    @property
    def stores(self) -> tuple[Any, ...]:
        return self._stores

    @property
    def host_bytes(self) -> int:
        """Bytes in owned pinned tensor storages, excluding allocator caching."""
        return self._staging.host_bytes

    @property
    def device_bytes(self) -> int:
        """Physical pool bytes exclusively leased to the staging slot."""
        return self._staging.device_bytes

    @property
    def completion_event(self) -> Any:
        """Fence for a producer stream to wait on before rewriting graph inputs."""
        return self._staging.completion_event

    def _validate_stores(self) -> None:
        for store, expected in zip(self._stores, self._sources, strict=True):
            try:
                layout, tensors = Magi2PackedPageBinding._describe(store)
            except (TypeError, ValueError, RuntimeError) as error:
                raise RuntimeError("A packed graph source changed; create a new staging owner.") from error
            if layout != self._layout or any(a is not b for a, b in zip(tensors, expected, strict=True)):
                raise RuntimeError("A packed graph source changed; create a new staging owner.")

    def stage(self, index: int, rows: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
        """Stage one store and record its packed MLP on the capture stream."""
        if (type(index) is not int or not 0 <= index < len(self._stores)
                or rows.device != self._staging.pool.device or rows.ndim != 2 or not rows.shape[0]
                or rows.dtype not in (torch.float16, torch.bfloat16)
                or rows.shape[1] != self._layout.weight_shapes[0][1]
                or ends.device != rows.device or ends.ndim != 1
                or ends.numel() != self._layout.groups or ends.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Sequential MAGI graph inputs do not match the packed expert layout.")
        result = self._staging.stage(
            index,
            lambda payload: _execute_packed_mlp(self._stores[index], self._layout, payload, rows,
                                                Magi2PackedPageBinding._validate_boundaries(ends, rows.shape[0]),
                                                self.activation_backend),
        )
        if self._staging._phase == "capture":
            # Dynamic route ends may be graph intermediates. Retain only scalar metadata.
            self._decode_layouts.setdefault(len(self._staging._captures), []).append((index, rows.dtype))
        return result

    def capture(self, compute: Any, *, inputs: tuple[torch.Tensor, ...], source_epoch: int,
                input_ready: Any | None = None) -> None:
        self._staging.capture(compute, inputs=inputs, source_epoch=source_epoch, input_ready=input_ready)

    def capture_shared(self, compute: Any, *, inputs: tuple[torch.Tensor, ...], source_epoch: int,
                       input_ready: Any | None = None) -> int:
        return self._staging.capture_shared(compute, inputs=inputs, source_epoch=source_epoch,
                                            input_ready=input_ready)

    def replay(self, *, source_epoch: int, input_ready: Any | None = None,
               output_stream: Any | None = None, capture_index: int | None = None) -> tuple[torch.Tensor, ...]:
        result = self._staging.replay(source_epoch=source_epoch, input_ready=input_ready,
                                      output_stream=output_stream, capture_index=capture_index)
        if tracing_expert_decodes():
            for index, dtype in self._decode_layouts[capture_index or 0]:
                trace_graph_mlp(self._stores[index], 0, self._layout.groups, dtype)
        return result

    def close(self) -> None:
        self._staging.close()


@dataclass
class _CapturedComputeIsland:
    rows: torch.Tensor
    ends: torch.Tensor
    count: torch.Tensor
    workspace: _PackedMlpWorkspace
    replay: Any
    slots: tuple[torch.Tensor, ...]
    done: torch.cuda.Event | None
    failed: bool = False

    def synchronize(self) -> None:
        if self.failed:
            raise RuntimeError("Packed compute-island completion could not be verified.")
        if self.done is not None:
            self.done.synchronize()


class PackedComputeIslandGraph:
    """Stage packed fields before replaying a fixed-size expert MLP."""

    def __init__(self, max_buckets=8, *, activation_backend="torch", activation_quant="none", capture_runner=None,
                 ring_depth=1):
        if type(max_buckets) is not int or max_buckets < 1:
            raise ValueError("max_buckets must be a positive integer.")
        if type(ring_depth) is not int or not 1 <= ring_depth <= min(4, max_buckets):
            raise ValueError("ring_depth must be between 1 and 4 and fit the graph cache.")
        self.ring_depth = ring_depth
        self._producers = {}
        if activation_quant != "none":
            raise ValueError("Packed compute-island capture requires activation_quant='none'; SM120 providers are incompatible.")
        self.max_buckets = max_buckets
        self.activation_backend = activation_backend
        self.capture_runner = capture_runner
        self._entries = OrderedDict()
        self._lock = RLock()
        self._captures = self._replays = self._io_stages = 0
        self._closed = False

    def close(self) -> None:
        """Drain in-flight replays before releasing their captured buffers."""
        with self._lock:
            for entry in self._entries.values():
                entry.synchronize()
            for producer in self._producers.values():
                producer.synchronize()
            self._producers.clear()
            self._entries.clear()
            self._closed = True

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(captures=self._captures, replays=self._replays,
                        io_stages=self._io_stages, active_buckets=len(self._entries))

    @staticmethod
    def _capture(execute, stream, device):
        warmup = torch.cuda.Stream(device=device)
        warmup.wait_stream(stream)
        with torch.cuda.stream(warmup):
            execute()
        warmup.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warmup):
            execute()
        return graph.replay

    def _producer(self, rows):
        if not rows.is_cuda or self.ring_depth == 1:
            return None
        with torch.cuda.device(rows.device):
            if self._closed or torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Graph staging requires an open cache outside capture.")
            if rows.device not in self._producers:
                self._producers[rows.device] = torch.cuda.Stream(device=rows.device)
            producer = self._producers[rows.device]
            # All immutable weights are ready at layer entry. A wait at every
            # segment would serialize the producer behind the previous replay.
            producer.wait_stream(torch.cuda.current_stream(rows.device))
            return producer

    @torch.no_grad()
    def run_segments(self, store, rows, ends, segments):
        with self._lock:
            producer = self._producer(rows)
            return torch.cat([
                self.run(
                    store, rows[segment.row_start:segment.row_stop],
                    ends[segment.group_start:segment.group_stop] - segment.row_start,
                    group_start=segment.group_start, group_stop=segment.group_stop, _producer=producer,
                )
                for segment, _ in segments if segment.row_count
            ])

    def _descriptor_key(self, bucket):
        if self.ring_depth == 1:
            return (*bucket, 0)
        # LRU order doubles as the rotation order. An evicted lane is
        # recaptured lazily without retaining metadata for discarded shapes.
        lanes = [key for key in self._entries if key[:-1] == bucket]
        if len(lanes) == self.ring_depth:
            return lanes[0]
        return next((*bucket, i) for i in range(self.ring_depth) if (*bucket, i) not in self._entries)

    @staticmethod
    def _weight_arena(fields, device):
        sizes = [(field.size_bytes + 255) // 256 * 256 for field in fields]
        arena = torch.empty(sum(sizes), dtype=torch.uint8, device=device)
        return tuple(
            part[:field.size_bytes].view(field.dtype).view(field.shape)
            for part, field in zip(arena.split(sizes), fields, strict=True)
        )

    @torch.no_grad()
    def run(self, store, rows, ends, *, group_start=0, group_stop=None, _producer=None):
        from .quantized_experts import Magi2PackedExpertStore

        if not isinstance(store, Magi2PackedExpertStore) or not store.supports_fused_packed_projection():
            raise ValueError("Packed compute-island capture requires supported uniform packed experts.")
        if rows.ndim != 2 or not rows.shape[0]:
            raise ValueError("Packed compute-island capture needs a nonempty activation matrix.")
        if rows.device.type != "cuda" and self.capture_runner is None:
            raise ValueError("Packed compute-island capture requires CUDA.")
        if rows.is_cuda:
            with torch.cuda.device(rows.device):
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError("Packed compute-island staging requires execution outside CUDA capture.")
                stream = torch.cuda.current_stream(rows.device)
        else:
            stream = None
        group_stop = store.num_groups if group_stop is None else group_stop
        if not (ends.ndim == 1 and ends.numel() == group_stop - group_start > 0
                and ends.device == rows.device and ends.dtype in (torch.int32, torch.int64)):
            raise ValueError("Packed compute-island group ends do not match the staged expert range.")
        projections = ("W_gate_up", "W_down") if store.has_fused_gate_up else ("W_gate", "W_up", "W_down")
        bucket = 1 << (rows.shape[0] - 1).bit_length()

        with self._lock, ExitStack() as leases:
            if self._closed:
                raise RuntimeError("Packed compute-island graph is closed.")
            producer = self._producer(rows) if _producer is None else _producer
            if producer is not None:
                leases.enter_context(torch.cuda.stream(producer))
            staged = tuple(
                (key, name, tensor)
                for key in projections
                for name, tensor in zip(
                    store._buffer_names(key),
                    store._packed_segment(key, group_start, group_stop, device=rows.device, leases=leases),
                    strict=True,
                )
            )
            fields = tuple(
                _PackedField(key, name, tuple(value.shape), value.dtype, value.numel() * value.element_size())
                for key, name, value in staged
            )
            logical_keys = ("W_gate", "W_up", "W_down")
            layout = _PackedLayout(
                store.quant_format, store.has_native_fp4_layout, store.nvfp4_scale_rule, ends.numel(),
                tuple(store.expert_weight_shape(key)[1:] for key in logical_keys),
                tuple(store.expert_weight_dtype(key) for key in logical_keys), fields,
            )
            key = self._descriptor_key((
                rows.device, None if stream is None else stream.cuda_stream, rows.dtype, ends.dtype, layout, bucket,
            ))
            entry = self._entries.get(key)
            if entry is None:
                if len(self._entries) == self.max_buckets:
                    oldest = next(iter(self._entries))
                    self._entries[oldest].synchronize()
                    del self._entries[oldest]
                reusable = None
                if self.ring_depth == 1:
                    reusable = next(
                        (item.slots for existing, item in self._entries.items() if existing[:-2] == key[:-2]), None,
                    )
                if self.ring_depth > 1:
                    slots = self._weight_arena(fields, rows.device)
                else:
                    slots = reusable if reusable is not None else tuple(
                        torch.empty_like(value, memory_format=torch.contiguous_format) for _, _, value in staged
                    )
                static_rows = rows.new_empty((bucket, rows.shape[1]))
                static_ends = torch.empty_like(ends)
                count = ends.new_empty(())
                width = layout.weight_shapes[0][1]
                hidden_dtype = layout.weight_dtypes[2]
                scratch = None
                if self.activation_backend == "torch":
                    from .grouped_moe import _SWIGLU7_ROW_CHUNK

                    scratch = tuple(
                        rows.new_empty((min(bucket, _SWIGLU7_ROW_CHUNK), width), dtype=torch.float32)
                        for _ in range(2)
                    )
                work = _PackedMlpWorkspace(
                    rows.new_empty((bucket, width * (2 if store.has_fused_gate_up else 1))),
                    rows.new_empty((bucket, width)), rows.new_empty((bucket, width), dtype=hidden_dtype),
                    rows.new_empty((bucket, layout.weight_shapes[2][1]), dtype=hidden_dtype),
                    torch.empty_like(ends), torch.empty_like(ends, dtype=torch.int32), scratch,
                )
                if producer is not None:
                    # The cache can be dropped without close, including during
                    # a failed capture. Protect allocations on both streams.
                    for tensor in (slots[0], static_rows, static_ends, count, work.gate, work.up, work.hidden,
                                   work.output, work.tile_rows, work.tile_ends, *(scratch or ())):
                        tensor.record_stream(stream)
            else:
                if entry.failed:
                    raise RuntimeError("Packed compute-island completion could not be verified.")
                slots, static_rows, static_ends, count = entry.slots, entry.rows, entry.ends, entry.count
                if producer is not None:
                    producer.wait_event(entry.done)

            for slot, (_, _, source) in zip(slots, staged, strict=True):
                slot.copy_(source)
            if producer is not None:
                # Release source leases on their borrowing stream. The
                # descriptor remains owned until replay and output cloning end.
                leases.close()
                stream.wait_stream(producer)
            static_rows[:rows.shape[0]].copy_(rows)
            static_rows[rows.shape[0]:].zero_()
            static_ends.copy_(ends)
            count.fill_(rows.shape[0])
            self._io_stages += 1
            if entry is None:
                def execute():
                    valid = ((static_ends[0] >= 0) & torch.all(static_ends[1:] >= static_ends[:-1])
                             & (static_ends[-1] == count))
                    torch._assert_async(valid, "Packed compute-island ends must be cumulative and cover all rows.")
                    safe = torch.where(valid, static_ends, torch.zeros_like(static_ends))
                    safe[-1:].fill_(bucket)
                    return _execute_packed_mlp(
                        store, layout, slots, static_rows, safe, self.activation_backend, work,
                        allow_cpu_reference=not rows.is_cuda,
                    )

                replay = (self.capture_runner(execute) if self.capture_runner is not None
                          else self._capture(execute, stream, rows.device))
                entry = _CapturedComputeIsland(
                    static_rows, static_ends, count, work, replay, slots,
                    torch.cuda.Event() if rows.is_cuda else None,
                )
                self._entries[key] = entry
                self._captures += 1
            self._entries.move_to_end(key)
            try:
                entry.replay()
                result = entry.workspace.output[:rows.shape[0]].clone()
            finally:
                if entry.done is not None:
                    try:
                        entry.done.record(stream)
                    except BaseException:
                        entry.failed = True
                        raise
            self._replays += 1
            trace_graph_mlp(
                store, group_start, group_stop, rows.dtype, ends=ends, bucket=bucket,
                fused=rows.is_cuda,
            )
            return result
