"""Fixed-layout CUDA Graph execution for the native MAGI-2 refiner.

The owner captures only dense transformer branch compute. The data proxy, text
encoding, CFG arithmetic and the Python Flow-UniPC solver remain outside
capture. Captures use fixed compact-token input storage, frozen coordinate and
attention metadata, frozen modality permutations and fixed output storage. The
captured region contains no random operations and this owner never seeds,
advances or restores an RNG generator.

Memory accounting deliberately separates exact staging/pool/logical tensor
storage from measured process-wide CUDA allocator deltas. PyTorch does not
expose a byte-exportable breakdown of graph-private memory pools, so allocator
measurements are labeled measured and the residual workspace term is labeled an
estimate rather than exact truth.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from typing import Any

import torch


MAGI2_REFINER_GRAPH_PAGE_BYTES = 2 * 1024 * 1024
MAGI2_REFINER_GRAPH_MAX_BRANCHES = 2


class Magi2RefinerGraphMode(str, Enum):
    """Typed off-by-default execution family for refiner CUDA graphs."""

    OFF = "off"
    STAGED = "staged"
    RESIDENT = "resident"


def parse_refiner_cuda_graph_mode(value: Any) -> Magi2RefinerGraphMode:
    """Parse the family option strictly; unknown values fail closed."""
    if isinstance(value, Magi2RefinerGraphMode):
        return value
    if value is None:
        raise ValueError(
            "MAGI-2 family_params.refiner_cuda_graph must be 'off', 'staged', or 'resident'; got None."
        )
    name = str(value).strip().lower()
    try:
        return Magi2RefinerGraphMode(name)
    except ValueError as error:
        raise ValueError(
            "MAGI-2 family_params.refiner_cuda_graph must be 'off', 'staged', "
            f"or 'resident'; got {value!r}."
        ) from error


@dataclass(frozen=True)
class Magi2RefinerGraphMemory:
    """Memory evidence owned or measured by one refiner graph owner."""

    weight_staging_pinned_bytes: int = 0
    weight_staging_device_logical_bytes: int = 0
    weight_staging_device_padded_bytes: int = 0
    resident_weight_logical_bytes: int = 0
    fixed_input_logical_bytes: int = 0
    fixed_metadata_logical_bytes: int = 0
    fixed_output_logical_bytes: int = 0
    measured_allocator_allocated_delta_bytes: int | None = None
    measured_allocator_reserved_delta_bytes: int | None = None
    estimated_workspace_bytes: int | None = None
    capture_count: int = 0

    def as_dict(self) -> dict[str, int | None]:
        return {
            "weight_staging_pinned_bytes": self.weight_staging_pinned_bytes,
            "weight_staging_device_logical_bytes": self.weight_staging_device_logical_bytes,
            "weight_staging_device_padded_bytes": self.weight_staging_device_padded_bytes,
            "resident_weight_logical_bytes": self.resident_weight_logical_bytes,
            "fixed_input_logical_bytes": self.fixed_input_logical_bytes,
            "fixed_metadata_logical_bytes": self.fixed_metadata_logical_bytes,
            "fixed_output_logical_bytes": self.fixed_output_logical_bytes,
            "measured_allocator_allocated_delta_bytes": self.measured_allocator_allocated_delta_bytes,
            "measured_allocator_reserved_delta_bytes": self.measured_allocator_reserved_delta_bytes,
            "estimated_workspace_bytes": self.estimated_workspace_bytes,
            "capture_count": self.capture_count,
        }


def _input_signature(tensor: torch.Tensor) -> tuple[Any, ...]:
    return (id(tensor), tensor.data_ptr(), tensor.dtype, tuple(tensor.shape),
            tuple(tensor.stride()), tensor.device)


def _tensor_state_signature(tensor: torch.Tensor) -> tuple[Any, ...]:
    return (id(tensor), tensor.data_ptr(), tensor._version, tensor.dtype,
            tuple(tensor.shape), tuple(tensor.stride()), tensor.device)


def _reachable_tensor_bytes(*roots: Any) -> int:
    """Sum distinct tensor storage reachable from bounded metadata objects."""
    total = 0
    seen_objects: set[int] = set()
    seen_storage: set[tuple[str, int | None, int, int]] = set()

    def walk(value: Any, depth: int) -> None:
        nonlocal total
        if isinstance(value, torch.Tensor):
            if value.device.type == "meta":
                return
            storage = value.untyped_storage()
            key = (value.device.type, value.device.index, storage.data_ptr(), storage.nbytes())
            if key not in seen_storage:
                seen_storage.add(key)
                total += storage.nbytes()
            return
        if depth < 0 or value is None or isinstance(
            value, (str, bytes, int, float, bool, torch.dtype, torch.device, Enum)
        ):
            return
        identity = id(value)
        if identity in seen_objects:
            return
        seen_objects.add(identity)
        if is_dataclass(value) and not isinstance(value, type):
            for field in fields(value):
                walk(getattr(value, field.name), depth - 1)
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(key, depth - 1)
                walk(item, depth - 1)
        elif isinstance(value, (tuple, list, set, frozenset)):
            for item in value:
                walk(item, depth - 1)
        elif type(value).__module__.split(".", 1)[0] in {"torch", "mirai"} and hasattr(value, "__dict__"):
            for item in vars(value).values():
                walk(item, depth - 1)

    for root in roots:
        walk(root, 10)
    return total


def _direct_module_tensor_bytes(transformer: torch.nn.Module, *, exclude_layer_modules: bool) -> int:
    """Logical distinct parameter/buffer storage in selected module regions."""
    layer_ids: set[int] = set()
    for layer in transformer.block.layers:
        layer_ids.update(id(module) for module in layer.modules())
    seen: set[tuple[str, int | None, int, int]] = set()
    total = 0

    def add(tensor: torch.Tensor | None) -> None:
        nonlocal total
        if tensor is None:
            return
        storage = tensor.untyped_storage()
        key = (tensor.device.type, tensor.device.index, storage.data_ptr(), storage.nbytes())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()

    for module in transformer.modules():
        if exclude_layer_modules and id(module) in layer_ids:
            continue
        for parameter in module.parameters(recurse=False):
            add(parameter)
        for buffer in module.buffers(recurse=False):
            add(buffer)
    return total


def _post_adapter_static_indices(
    post_adapter: torch.nn.Module,
    value: torch.Tensor,
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
) -> torch.Tensor:
    """Released post adapter with masks replaced by capture-safe frozen indices."""
    config = post_adapter.config
    x_video = value.index_select(0, video_indices).to(post_adapter.final_norm_video.weight.dtype)
    x_video = post_adapter.final_norm_video(x_video)
    x_video = post_adapter.final_linear_video(x_video)
    x_audio = value.index_select(0, audio_indices).to(post_adapter.final_norm_audio.weight.dtype)
    x_audio = post_adapter.final_norm_audio(x_audio)
    x_audio = post_adapter.final_linear_audio(x_audio)
    output = torch.zeros(
        int(value.shape[0]),
        max(int(config.video_in_channels), int(config.audio_in_channels)),
        device=value.device,
        dtype=value.dtype,
    )
    output[:, : int(config.video_in_channels)].index_copy_(0, video_indices, x_video.to(output.dtype))
    output[:, : int(config.audio_in_channels)].index_copy_(0, audio_indices, x_audio.to(output.dtype))
    return output


class _ResidentGraphCapture:
    """Small serialized capture owner for a resident dense refiner branch."""

    def __init__(self, *, stream: torch.cuda.Stream, device: torch.device, validate_state: Any) -> None:
        self.stream = stream
        self.device = device
        self.validate_state = validate_state
        self.graph: torch.cuda.CUDAGraph | None = None
        self.outputs: tuple[torch.Tensor, ...] | None = None
        self.inputs: tuple[torch.Tensor, ...] | None = None
        self.input_signatures: tuple[tuple[Any, ...], ...] | None = None
        self.last_use: torch.cuda.Event | None = None
        self.closed = False

    def capture(self, compute: Any, *, inputs: tuple[torch.Tensor, ...]) -> None:
        if self.graph is not None or self.closed:
            raise RuntimeError("Resident refiner graph capture is closed or already captured.")
        if torch.cuda.current_stream(self.device).cuda_stream != self.stream.cuda_stream:
            raise RuntimeError("Resident refiner graph capture requires the owning stream.")
        if torch.cuda.is_current_stream_capturing() or torch.is_grad_enabled():
            raise RuntimeError("Resident refiner graph capture requires no-grad outside capture.")
        if any(not isinstance(value, torch.Tensor) or value.device != self.device for value in inputs):
            raise ValueError("Resident refiner graph inputs must be fixed CUDA tensors.")
        self.validate_state()
        warm = compute()
        if not isinstance(warm, tuple) or not warm or any(
            not isinstance(value, torch.Tensor) or value.device != self.device for value in warm
        ):
            raise ValueError("Resident refiner graph compute must return CUDA tensors.")
        self.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            outputs = compute()
        if (not isinstance(outputs, tuple) or len(outputs) != len(warm)
                or any(value.shape != reference.shape or value.dtype != reference.dtype
                       for value, reference in zip(outputs, warm, strict=True))):
            raise RuntimeError("Resident refiner graph output layout changed during capture.")
        self.validate_state()
        self.graph = graph
        self.outputs = outputs
        self.inputs = inputs
        self.input_signatures = tuple(_input_signature(value) for value in inputs)
        self.last_use = torch.cuda.Event()
        self.last_use.record(self.stream)

    def replay(self, *, output_stream: torch.cuda.Stream | None) -> tuple[torch.Tensor, ...]:
        self.validate_state()
        return self._replay_validated(output_stream=output_stream)

    def _replay_validated(self, *, output_stream: torch.cuda.Stream | None) -> tuple[torch.Tensor, ...]:
        if self.closed or self.graph is None or self.outputs is None or self.inputs is None:
            raise RuntimeError("Resident refiner graph has no usable capture.")
        if torch.cuda.current_stream(self.device).cuda_stream != self.stream.cuda_stream:
            raise RuntimeError("Resident refiner graph replay requires the owning stream.")
        if torch.cuda.is_current_stream_capturing() or torch.is_grad_enabled():
            raise RuntimeError("Resident refiner graph replay requires no-grad outside capture.")
        assert self.input_signatures is not None
        if any(_input_signature(value) != signature
               for value, signature in zip(self.inputs, self.input_signatures, strict=True)):
            raise RuntimeError("A resident refiner graph input changed storage or layout.")
        with torch.cuda.stream(self.stream):
            self.graph.replay()
            result = tuple(value.clone() for value in self.outputs)
            self.last_use = torch.cuda.Event()
            self.last_use.record(self.stream)
        if output_stream is not None:
            output_stream.wait_event(self.last_use)
            for value in result:
                value.record_stream(output_stream)
        return result

    def close(self) -> None:
        if self.closed:
            return
        self.stream.synchronize()
        self.graph = self.outputs = self.inputs = self.input_signatures = self.last_use = None
        self.closed = True


@dataclass
class _GraphBranchState:
    layout: Any
    static_compact: Any
    static_groups: tuple[torch.Tensor, ...]
    rope: torch.Tensor
    permute_mapping: torch.Tensor
    inv_permute_mapping: torch.Tensor
    varlen_handler: Any
    local_attn_handler: Any
    modality_dispatcher: Any
    cp_split_sizes: list[int]
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    inputs: tuple[torch.Tensor, ...]
    input_bytes: int
    metadata_bytes: int
    resident_capture: _ResidentGraphCapture | None = None
    output_bytes: int = 0


class Magi2RefinerGraph:
    """Serialized CUDA Graph owner for one loaded MAGI-2 refiner.

    ``staged`` keeps layer parameters as immutable CPU sources and captures
    pinned-host-to-fixed-device-slot copies before each layer. ``resident`` is
    an independently selectable mode for the same fixed compute with resident
    weights; it does not claim fixed-address weight staging.
    """

    def __init__(self, transformer: torch.nn.Module, *, mode: Magi2RefinerGraphMode,
                 device: torch.device, query_chunk_size: int = 0, source_epoch: int = 0,
                 host_limits: tuple[float, float] | None = None) -> None:
        from mirai.core.models.magi2_preview.refiner_fixed_attention import Magi2RefinerFixedAttentionBinding

        self.mode = parse_refiner_cuda_graph_mode(mode)
        if self.mode is Magi2RefinerGraphMode.OFF:
            raise ValueError("A MAGI-2 refiner graph owner requires staged or resident mode.")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("MAGI-2 refiner CUDA graphs require a CUDA compute device.")
        if not torch.cuda.is_available():
            raise RuntimeError("MAGI-2 refiner CUDA graphs require an available CUDA device.")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.transformer = transformer
        self.source_epoch = int(source_epoch)
        self._host_limits = host_limits
        if self.source_epoch < 0:
            raise ValueError("Refiner graph source epoch must be nonnegative.")
        self.stream = torch.cuda.Stream(device=self.device)
        self.fixed_attention = Magi2RefinerFixedAttentionBinding(transformer, query_chunk_size=int(query_chunk_size))
        self._branches: dict[int, _GraphBranchState] = {}
        self._staged_captures: dict[int, int] = {}
        self._closed = self._failed = False
        self._pool = self._planner = self._weight_staging = None
        self._resident_inspected = None
        self._resident_tensor_signatures: tuple[Any, ...] = ()
        # Weight/module structure validation must observe one stable attention
        # extension state. Keep the fixed backend attached for the owner's life;
        # the short-lived binding context then restores the same object rather
        # than alternating the module structure between capture and replay.
        self._previous_attention = tuple(
            (
                module,
                getattr(module, "_mirai_refiner_attention_backend", None),
                getattr(module, "_mirai_refiner_dense_attention_backend", None),
            )
            for module in self.fixed_attention.modules
        )
        for module, _local, _dense in self._previous_attention:
            module._mirai_refiner_attention_backend = self.fixed_attention.preparer.backend
            module._mirai_refiner_dense_attention_backend = self.fixed_attention.preparer.backend
        try:
            if self.mode is Magi2RefinerGraphMode.STAGED:
                self._initialize_staged()
            else:
                self._initialize_resident()
            self._baseline_allocated = torch.cuda.memory_allocated(self.device)
            self._baseline_reserved = torch.cuda.memory_reserved(self.device)
            self._memory = Magi2RefinerGraphMemory(
                weight_staging_pinned_bytes=self._weight_staging.host_bytes if self._weight_staging is not None else 0,
                weight_staging_device_logical_bytes=self._weight_staging.layout.slot_bytes if self._weight_staging is not None else 0,
                weight_staging_device_padded_bytes=self._weight_staging.device_bytes if self._weight_staging is not None else 0,
                resident_weight_logical_bytes=self._resident_logical_bytes,
            )
        except BaseException:
            try:
                if self._weight_staging is not None:
                    self._weight_staging.close()
                if self._pool is not None:
                    self._pool.close()
            except BaseException:
                pass
            self._pool = self._planner = self._weight_staging = None
            self._restore_attention_backend()
            raise

    def _restore_attention_backend(self) -> None:
        for module, local, dense in getattr(self, "_previous_attention", ()):
            module._mirai_refiner_attention_backend = local
            module._mirai_refiner_dense_attention_backend = dense
        self._previous_attention = ()

    def _initialize_staged(self) -> None:
        from mirai.core.models.magi2_preview.refiner_weight_staging import (
            Magi2RefinerWeightStaging, describe_refiner_weight_layout,
        )
        from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
        from mirai.core.training.residency.unified_paged_pool import UnifiedPagedPool

        capacity = 0
        layout = describe_refiner_weight_layout(self.transformer)
        from mirai.core.training.residency.memory_safety import assert_pinned_host_budget

        assert_pinned_host_budget(layout.pinned_bytes, limits=self._host_limits, context="MAGI-2 refiner CUDA graph")
        capacity = ((layout.slot_bytes + MAGI2_REFINER_GRAPH_PAGE_BYTES - 1)
                    // MAGI2_REFINER_GRAPH_PAGE_BYTES) * MAGI2_REFINER_GRAPH_PAGE_BYTES
        self._planner = DeviceResidencyPlanner(capacity)
        try:
            self._pool = UnifiedPagedPool(
                planner=self._planner, owner="magi2-refiner-cuda-graph", capacity_bytes=capacity,
                page_bytes=MAGI2_REFINER_GRAPH_PAGE_BYTES, device=self.device,
            )
            self._weight_staging = Magi2RefinerWeightStaging(
                self.transformer, self._pool, stream=self.stream, source_epoch=self.source_epoch,
                max_pinned_bytes=layout.pinned_bytes, max_captures=MAGI2_REFINER_GRAPH_MAX_BRANCHES,
            )
        except BaseException:
            if self._weight_staging is not None:
                self._weight_staging.close()
            if self._pool is not None:
                self._pool.close()
            self._pool = self._planner = self._weight_staging = None
            raise
        self._validate_staged_placement()
        self._resident_logical_bytes = _direct_module_tensor_bytes(self.transformer, exclude_layer_modules=True)

    def _initialize_resident(self) -> None:
        from mirai.core.models.magi2_preview.refiner_weight_staging import _inspect_weights

        self._resident_inspected = _inspect_weights(self.transformer, require_cpu_layers=False)
        self._validate_resident_placement()
        self._resident_tensor_signatures = self._all_tensor_signatures()
        self._resident_logical_bytes = _direct_module_tensor_bytes(self.transformer, exclude_layer_modules=False)

    def _all_tensor_signatures(self) -> tuple[Any, ...]:
        values = []
        for prefix, iterable in (
            ("parameter", self.transformer.named_parameters(remove_duplicate=False)),
            ("buffer", self.transformer.named_buffers(remove_duplicate=False)),
        ):
            for name, tensor in iterable:
                if tensor is not None:
                    values.append((prefix, name, _tensor_state_signature(tensor)))
        return tuple(values)

    def _validate_staged_placement(self) -> None:
        layer_ids = set()
        for layer in self.transformer.block.layers:
            layer_ids.update(id(module) for module in layer.modules())
        for module in self.transformer.modules():
            in_layers = id(module) in layer_ids
            for parameter in module.parameters(recurse=False):
                if in_layers and parameter.device.type != "cpu":
                    raise RuntimeError("Staged refiner graph layer parameters must remain CPU sources.")
                if not in_layers and parameter.device != self.device:
                    raise RuntimeError("Staged refiner graph adapter parameters must be CUDA resident.")
            for buffer in module.buffers(recurse=False):
                if buffer is not None and not in_layers and buffer.device != self.device:
                    raise RuntimeError("Staged refiner graph adapter buffers must be CUDA resident.")

    def _validate_resident_placement(self) -> None:
        for name, tensor in self.transformer.named_parameters(remove_duplicate=False):
            if tensor.device != self.device:
                raise RuntimeError(f"Resident refiner graph parameter {name!r} is on {tensor.device}, not {self.device}.")
        for name, tensor in self.transformer.named_buffers(remove_duplicate=False):
            if tensor is not None and tensor.device != self.device:
                raise RuntimeError(f"Resident refiner graph buffer {name!r} is on {tensor.device}, not {self.device}.")

    def _validate_resident_state(self) -> None:
        from mirai.core.models.magi2_preview.refiner_weight_staging import _inspect_weights

        if self._resident_inspected is None:
            raise RuntimeError("Resident refiner graph validation state is closed.")
        current = _inspect_weights(self.transformer, require_cpu_layers=False)
        if current.layout != self._resident_inspected.layout or current.structure != self._resident_inspected.structure:
            raise RuntimeError("Resident refiner graph module or weight structure changed.")
        if self._all_tensor_signatures() != self._resident_tensor_signatures:
            raise RuntimeError("Resident refiner graph weights or buffers changed after capture preparation.")
        self._validate_resident_placement()

    @property
    def memory(self) -> Magi2RefinerGraphMemory:
        return self._memory

    def memory_report(self) -> dict[str, int | None]:
        return self._memory.as_dict()

    def _copy_inputs(self, state: _GraphBranchState, source_compact: Any) -> None:
        if len(source_compact.groups) != len(state.static_compact.groups):
            raise RuntimeError("MAGI-2 refiner compact group count changed.")
        for (source_modality, source), (expected_modality, destination) in zip(
            source_compact.groups, state.static_compact.groups, strict=True
        ):
            if int(source_modality) != int(expected_modality):
                raise RuntimeError("MAGI-2 refiner compact group modality order changed.")
            if (tuple(source.shape) != tuple(destination.shape) or source.dtype != destination.dtype
                    or source.device != destination.device or tuple(source.stride()) != tuple(destination.stride())):
                raise RuntimeError("MAGI-2 refiner graph input tensor layout changed.")
            destination.copy_(source, non_blocking=True)
            source.record_stream(self.stream)

    def _new_branch_state(self, layout: Any, packed: tuple[Any, Any, Any, Any, Any]) -> _GraphBranchState:
        if len(self._branches) >= MAGI2_REFINER_GRAPH_MAX_BRANCHES:
            raise MemoryError("MAGI-2 refiner CUDA graph exceeds its two-layout CFG bound.")
        from mirai.core.models.magi2_preview.refiner import _prepare_refiner_branch
        from mirai.vendors.magi2_preview.model.magi2_refiner import CompactRefinerTokens

        if layout.device != self.device:
            raise RuntimeError(f"MAGI-2 refiner graph input device {layout.device} does not match {self.device}.")
        compact = packed[0]
        if type(compact) is not CompactRefinerTokens:
            raise RuntimeError("MAGI-2 refiner CUDA graphs require compact token inputs.")
        static_groups = tuple(
            torch.empty_strided(
                tuple(value.shape), tuple(value.stride()), dtype=value.dtype, device=self.device
            )
            for _modality, value in compact.groups
        )
        static_compact = CompactRefinerTokens(
            groups=tuple((int(modality), value) for (modality, _source), value in zip(compact.groups, static_groups, strict=True)),
            token_order=layout.token_order,
        )
        for (_modality, destination), (_source_modality, source) in zip(static_compact.groups, compact.groups, strict=True):
            destination.copy_(source, non_blocking=True)
            source.record_stream(self.stream)
        prepared = _prepare_refiner_branch(self.transformer, (static_compact, *packed[1:]))
        video_indices = torch.nonzero(prepared.video_mask, as_tuple=False).reshape(-1).clone()
        audio_indices = torch.nonzero(prepared.audio_mask, as_tuple=False).reshape(-1).clone()
        input_bytes = sum(value.untyped_storage().nbytes() for value in static_groups)
        metadata_bytes = _reachable_tensor_bytes(
            layout, prepared.rope, prepared.permute_mapping, prepared.inv_permute_mapping,
            prepared.modality_dispatcher, video_indices, audio_indices,
        )
        return _GraphBranchState(
            layout=layout, static_compact=static_compact, static_groups=static_groups,
            rope=prepared.rope, permute_mapping=prepared.permute_mapping,
            inv_permute_mapping=prepared.inv_permute_mapping,
            varlen_handler=prepared.varlen_handler, local_attn_handler=prepared.local_attn_handler,
            modality_dispatcher=prepared.modality_dispatcher, cp_split_sizes=list(prepared.cp_split_sizes),
            video_indices=video_indices, audio_indices=audio_indices, inputs=static_groups,
            input_bytes=input_bytes, metadata_bytes=metadata_bytes,
        )

    def _compute_branches(self, states: tuple[_GraphBranchState, ...]) -> tuple[torch.Tensor, ...]:
        from mirai.vendors.magi2_preview.model.magi2_refiner import ModalityDispatcher, embed_compact_refiner_tokens

        transformer = self.transformer
        values = tuple(
            ModalityDispatcher.permute(
                embed_compact_refiner_tokens(transformer.pre_adapter, state.static_compact)
                .to(transformer.config.params_dtype), state.permute_mapping,
            ) for state in states
        )
        metadata = tuple(dict(
            permute_mapping=state.permute_mapping, inv_permute_mapping=state.inv_permute_mapping,
            varlen_handler=state.varlen_handler, local_attn_handler=state.local_attn_handler,
            modality_dispatcher=state.modality_dispatcher, cp_split_sizes=state.cp_split_sizes,
        ) for state in states)
        for index, layer in enumerate(transformer.block.layers):
            calls = tuple(((value, state.rope), kwargs)
                          for value, state, kwargs in zip(values, states, metadata, strict=True))
            if self.mode is Magi2RefinerGraphMode.STAGED:
                assert self._weight_staging is not None
                values = self._weight_staging.stage_branches(index, calls)
            else:
                values = tuple(layer(*args, **kwargs) for args, kwargs in calls)
            del calls
        return tuple(
            _post_adapter_static_indices(
                transformer.post_adapter, ModalityDispatcher.inv_permute(value, state.inv_permute_mapping),
                state.video_indices, state.audio_indices,
            ) for value, state in zip(values, states, strict=True)
        )

    def _replay_staged(self, states: tuple[_GraphBranchState, ...], caller_stream) -> tuple[torch.Tensor, ...]:
        staging = self._weight_staging
        assert staging is not None
        # Conditional-only and paired graphs share the same immutable weight slot.
        count = len(states)
        if count not in self._staged_captures:
            index = staging.capture_shared(
                lambda: self._compute_branches(states),
                inputs=tuple(value for state in states for value in state.inputs),
                source_epoch=self.source_epoch,
            )
            self._staged_captures[count] = index
            capture = staging._staging._captures[index]
            for state, output in zip(states, capture.outputs, strict=True):
                state.output_bytes += output.untyped_storage().nbytes()
            self._update_memory_measurement()
        return staging.replay(source_epoch=self.source_epoch, output_stream=caller_stream,
                              capture_index=self._staged_captures[count])

    def _replay_resident(self, state: _GraphBranchState, caller_stream) -> torch.Tensor:
        if state.resident_capture is None:
            resident = _ResidentGraphCapture(stream=self.stream, device=self.device, validate_state=self._validate_resident_state)
            resident.capture(lambda: self._compute_branches((state,)), inputs=state.inputs)
            state.resident_capture = resident
            state.output_bytes = sum(value.untyped_storage().nbytes() for value in resident.outputs or ())
            self._update_memory_measurement()
        output, = state.resident_capture._replay_validated(output_stream=caller_stream)
        return output

    def _update_memory_measurement(self) -> None:
        allocated = torch.cuda.memory_allocated(self.device) - self._baseline_allocated
        reserved = torch.cuda.memory_reserved(self.device) - self._baseline_reserved
        input_bytes = sum(state.input_bytes for state in self._branches.values())
        metadata_bytes = sum(state.metadata_bytes for state in self._branches.values())
        output_bytes = sum(state.output_bytes for state in self._branches.values())
        exact_known = input_bytes + metadata_bytes + output_bytes
        capture_count = len(self._staged_captures) + sum(
            state.resident_capture is not None for state in self._branches.values()
        )
        self._memory = replace(
            self._memory,
            fixed_input_logical_bytes=input_bytes,
            fixed_metadata_logical_bytes=metadata_bytes,
            fixed_output_logical_bytes=output_bytes,
            measured_allocator_allocated_delta_bytes=allocated,
            measured_allocator_reserved_delta_bytes=reserved,
            estimated_workspace_bytes=max(0, reserved - exact_known),
            capture_count=capture_count,
        )

    def _execute(self, packeds: tuple[tuple[Any, Any, Any, Any, Any], ...]) -> tuple[torch.Tensor, ...]:
        if self._closed or self._failed:
            raise RuntimeError("MAGI-2 refiner CUDA graph owner is closed or failed.")
        if len(packeds) < 1 or len(packeds) > MAGI2_REFINER_GRAPH_MAX_BRANCHES:
            raise ValueError("MAGI-2 refiner CUDA graph accepts one or two B=1 branches.")
        caller_stream = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller_stream)
        try:
            with torch.inference_mode(False), torch.no_grad(), torch.cuda.stream(self.stream):
                expected = tuple(self._branches[i].layout if i in self._branches else None
                                 for i in range(len(packeds)))
                step = self.fixed_attention.preparer.freeze_step(packeds, expected)
                for index, branch in enumerate(step):
                    if index not in self._branches:
                        self._branches[index] = self._new_branch_state(branch.layout, branch.packed)
                    else:
                        self._copy_inputs(self._branches[index], branch.packed[0])
                states = tuple(self._branches[i] for i in range(len(step)))
                if self.mode is Magi2RefinerGraphMode.STAGED:
                    outputs = self._replay_staged(states, caller_stream)
                else:
                    self._validate_resident_state()
                    outputs = tuple(self._replay_resident(state, caller_stream) for state in states)
                if len(outputs) != len(step):
                    raise RuntimeError("MAGI-2 refiner graph capture returned an unexpected output count.")
                return outputs
        except BaseException:
            self._failed = True
            try:
                self.close()
            except BaseException:
                pass
            raise

    @torch.compiler.disable
    def forward(self, packed: tuple[Any, Any, Any, Any, Any]) -> torch.Tensor:
        """Replay one fixed B=1 branch; the data proxy remains outside."""
        return self._execute((packed,))[0]

    @torch.compiler.disable
    def forward_pair(self, first: tuple[Any, Any, Any, Any, Any],
                     second: tuple[Any, Any, Any, Any, Any] | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Replay the normal conditional and unconditional B=1 CFG branches."""
        if second is None:
            return self.forward(first), None
        first_out, second_out = self._execute((first, second))
        return first_out, second_out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_error = None
        for action in (
            lambda: self.stream.synchronize(),
            lambda: self._weight_staging.close() if self._weight_staging is not None else None,
            lambda: self._pool.close() if self._pool is not None else None,
        ):
            try:
                action()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        for state in self._branches.values():
            if state.resident_capture is not None:
                state.resident_capture.closed = True
                state.resident_capture.graph = state.resident_capture.outputs = state.resident_capture.inputs = None
        self._branches.clear()
        self._staged_captures.clear()
        self._restore_attention_backend()
        self._weight_staging = self._pool = self._planner = self._resident_inspected = self.transformer = None
        if first_error is not None and not self._failed:
            raise first_error


__all__ = [
    "MAGI2_REFINER_GRAPH_MAX_BRANCHES",
    "MAGI2_REFINER_GRAPH_PAGE_BYTES",
    "Magi2RefinerGraph",
    "Magi2RefinerGraphMemory",
    "Magi2RefinerGraphMode",
    "parse_refiner_cuda_graph_mode",
]
