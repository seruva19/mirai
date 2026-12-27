"""Fixed-address dense-weight staging for native MAGI-2 refiner layers.

This internal owner only stages individual layers inside a caller-owned graph.
It does not prepare refiner inputs or capture the refiner's normal entry point.
The caller must exclusively own the model and serialize source changes and
execution until the owner is closed. Source changes through ``.data`` or an
untracked alias are outside PyTorch's version-counter contract.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from types import MethodType
from typing import Any

import torch

from mirai.core.moe.runtime.graph_compatible_offload import SequentialGraphStaging
from mirai.core.training.residency.unified_paged_pool import UnifiedPagedPool


@dataclass(frozen=True)
class RefinerWeightField:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset_bytes: int
    size_bytes: int


@dataclass(frozen=True)
class RefinerLayerWeightLayout:
    fields: tuple[RefinerWeightField, ...]
    size_bytes: int


@dataclass(frozen=True)
class RefinerWeightLayout:
    layers: tuple[RefinerLayerWeightLayout, ...]
    pinned_bytes: int
    slot_bytes: int


@dataclass(frozen=True)
class _InspectedWeights:
    layout: RefinerWeightLayout
    layers: tuple[torch.nn.Module, ...]
    sources: tuple[tuple[torch.Tensor, ...], ...]
    structure: tuple[Any, ...]


def _static_value(value: Any) -> Any:
    """Record execution attributes without reading tensor values or devices."""
    if value is None or isinstance(value, (bool, int, float, str, torch.dtype, torch.device, Enum)):
        return value
    if isinstance(value, MethodType):
        return ("method", id(value.__self__), id(value.__func__))
    if is_dataclass(value) and not isinstance(value, type):
        return (type(value), tuple((field.name, _static_value(getattr(value, field.name)))
                                   for field in fields(value)))
    if isinstance(value, (tuple, list)):
        return (type(value), tuple(_static_value(item) for item in value))
    if isinstance(value, dict):
        return (type(value), tuple(sorted((repr(key), _static_value(item)) for key, item in value.items())))
    if isinstance(value, (set, frozenset)):
        return (type(value), tuple(sorted(repr(item) for item in value)))
    return (type(value), id(value))


def _check_global_hooks() -> None:
    from torch.nn.modules import module as module_state

    if any(name.startswith("_global_") and "hook" in name and isinstance(value, Mapping) and value
           for name, value in vars(module_state).items()):
        raise ValueError("Refiner weight staging does not support global module hooks.")


def _check_module_hooks(module: torch.nn.Module) -> None:
    if any("hook" in name and isinstance(value, Mapping) and value
           for name, value in vars(module).items()):
        raise ValueError("Refiner weight staging does not support module hooks.")


def _check_layer_module(module: torch.nn.Module, native: Any) -> None:
    from mirai.core.models.magi2_preview.refiner import (
        _chunked_refiner_attention_forward,
        _chunked_refiner_mlp_forward,
    )

    allowed = (native.TransformerLayer, native.Attention, native.MLP,
               native.MultiModalityRMSNorm, native.BaseLinear, native.NativeMoELinear)
    if type(module) not in allowed:
        raise ValueError("Refiner weight staging requires native dense layer modules.")
    if module.training:
        raise ValueError("Refiner weight staging requires evaluation-mode layers.")
    if any(value is not None for value in module._buffers.values()):
        raise ValueError("Refiner weight staging does not support layer buffers or packed weights.")
    if any(isinstance(value, torch.Tensor) for value in vars(module).values()):
        raise ValueError("Refiner weight staging does not support unregistered layer tensors.")
    allowed_extensions = {"_mirai_chunk_tokens"}
    if type(module) is native.Attention:
        allowed_extensions.update({"_mirai_refiner_attention_backend", "_mirai_refiner_dense_attention_backend"})
    if any(name.startswith("_mirai_") and name not in allowed_extensions and value is not None
           for name, value in vars(module).items()):
        raise ValueError("Refiner weight staging does not support other layer extensions.")
    instance_forward = vars(module).get("forward")
    if type(module) is native.MultiModalityRMSNorm:
        expected = (native.MultiModalityRMSNorm.forward_multi_experts if module.num_modality > 1
                    else native.MultiModalityRMSNorm.forward_single_expert)
        if not isinstance(instance_forward, MethodType) or instance_forward.__self__ is not module or instance_forward.__func__ is not expected:
            raise ValueError("Refiner weight staging requires native normalization forward.")
    elif instance_forward is not None:
        expected = (_chunked_refiner_attention_forward if type(module) is native.Attention
                    else _chunked_refiner_mlp_forward if type(module) is native.MLP else None)
        if (not isinstance(instance_forward, MethodType) or instance_forward.__self__ is not module
                or instance_forward.__func__ is not expected
                or type(getattr(module, "_mirai_chunk_tokens", None)) is not int
                or module._mirai_chunk_tokens <= 0):
            raise ValueError("Refiner weight staging does not support replaced layer forwards.")
    if type(module) is not native.MultiModalityRMSNorm:
        original = type(module).forward
        if original.__module__ != native.__name__ or original.__qualname__ != f"{type(module).__name__}.forward":
            raise ValueError("Refiner weight staging requires native layer forwards.")


def _inspect_weights(
    transformer: torch.nn.Module, *, require_cpu_layers: bool = True
) -> _InspectedWeights:
    from mirai.vendors.magi2_preview.model import magi2_refiner as native

    _check_global_hooks()
    if type(transformer) is not native.Transformer or transformer.training:
        raise ValueError("Refiner weight staging requires an evaluation-mode native refiner.")
    layers = tuple(transformer.block.layers)
    if not layers or any(type(layer) is not native.TransformerLayer for layer in layers):
        raise ValueError("Refiner weight staging requires native transformer layers.")
    if type(transformer.pre_adapter) is not native.Adapter or type(transformer.post_adapter) is not native.PostAdapter:
        raise ValueError("Refiner weight staging requires native pre/post adapters.")
    if vars(transformer.pre_adapter).get("forward") is not None or vars(transformer.post_adapter).get("forward") is not None:
        raise ValueError("Refiner weight staging does not support replaced adapter forwards.")
    all_modules = tuple(transformer.named_modules(remove_duplicate=False))
    if len({id(module) for _name, module in all_modules}) != len(all_modules):
        raise ValueError("Refiner weight staging does not support shared modules.")
    for name, module in all_modules:
        _check_module_hooks(module)
        if module.training:
            raise ValueError("Refiner weight staging requires evaluation-mode modules.")
        kind = type(module).__name__.lower()
        if ("lora" in name.lower()
                or any(word in kind for word in ("lora", "packed", "compressed", "quantized"))
                or any("lora" in name.lower() or name == "orig_forward" or name == "parametrizations"
                       for name in vars(module))):
            raise ValueError("Refiner weight staging does not support LoRA or packed modules.")

    # Check the whole model so a staged layer cannot share storage with adapters
    # or another layer, even when tied tensors have distinct Parameter objects.
    parameters = tuple(transformer.named_parameters(remove_duplicate=False))
    seen_storage: set[tuple[torch.device, int]] = set()
    for name, value in parameters:
        if "lora" in name.lower():
            raise ValueError("Refiner weight staging does not support LoRA parameters.")
        if (type(value) is not torch.nn.Parameter or value.requires_grad or value.is_inference()
                or value.layout != torch.strided or value.dtype not in (torch.float32, torch.bfloat16)
                or not value.is_contiguous() or not value.numel() or value.storage_offset() != 0
                or value.untyped_storage().nbytes() != value.numel() * value.element_size()):
            raise ValueError("Refiner weight staging requires frozen dense unaliased parameters.")
        key = (value.device, value.untyped_storage().data_ptr())
        if key in seen_storage:
            raise ValueError("Refiner weight staging does not support tied parameter storage.")
        seen_storage.add(key)
    for name, value in transformer.named_buffers(remove_duplicate=False):
        if "lora" in name.lower():
            raise ValueError("Refiner weight staging does not support LoRA buffers.")
        if value.numel() and (value.device, value.untyped_storage().data_ptr()) in seen_storage:
            raise ValueError("Refiner weight staging does not support parameter-buffer aliases.")

    layouts, sources, structure = [], [], []
    for layer in layers:
        modules = tuple(layer.named_modules(remove_duplicate=False))
        for _name, module in modules:
            _check_layer_module(module, native)
        named = tuple(layer.named_parameters(remove_duplicate=False))
        tensors = tuple(value for _name, value in named)
        if not tensors or (require_cpu_layers and any(value.device.type != "cpu" for value in tensors)):
            raise ValueError("Refiner staging sources must be frozen CPU layer parameters.")
        offsets, size = SequentialGraphStaging._layout(tensors)
        layout = RefinerLayerWeightLayout(
            fields=tuple(RefinerWeightField(name, tuple(value.shape), value.dtype, offset,
                                            value.numel() * value.element_size())
                         for (name, value), offset in zip(named, offsets, strict=True)),
            size_bytes=size,
        )
        layouts.append(layout)
        sources.append(tensors)
        structure.append(tuple(
            (name, id(module), type(module), tuple(sorted(
                (key, _static_value(value)) for key, value in vars(module).items()
                if key not in {"_parameters", "_buffers", "_modules"}
            ))) for name, module in modules
        ))
    layout = RefinerWeightLayout(
        layers=tuple(layouts),
        pinned_bytes=sum(field.size_bytes for item in layouts for field in item.fields),
        slot_bytes=max(item.size_bytes for item in layouts),
    )
    model_structure = tuple((name, id(module), type(module)) for name, module in all_modules)
    parameter_structure = tuple(
        (name, id(value), value.data_ptr(), value._version) for name, value in parameters
    )
    return _InspectedWeights(layout, layers, tuple(sources), (model_structure, parameter_structure, tuple(structure)))


def describe_refiner_weight_layout(transformer: torch.nn.Module) -> RefinerWeightLayout:
    """Validate the native CPU layer sources and return their bounded byte layout."""
    return _inspect_weights(transformer).layout


class Magi2RefinerWeightStaging:
    """Own one leased CUDA slot and pinned snapshots for frozen refiner layers.

    Each stage invokes the genuine layer with stateless slot views during graph
    capture. The graph replays the resulting operations and captured addresses;
    no module state is rebound on replay. The callback must enqueue every weight
    read on the owning stream and must not let slot views escape. Model access,
    metadata lifetime, graph inputs, and backend preparation remain caller-owned.
    """

    def __init__(self, transformer: torch.nn.Module, pool: UnifiedPagedPool, *, stream: Any,
                 source_epoch: int, max_pinned_bytes: int, max_captures: int = 1) -> None:
        inspected = _inspect_weights(transformer)
        self._transformer = transformer
        self._inspected = inspected
        self._layout = inspected.layout
        self._staging = SequentialGraphStaging(
            pool, inspected.sources, stream=stream, source_epoch=source_epoch,
            max_pinned_bytes=max_pinned_bytes, max_captures=max_captures,
            validate_sources=self._validate_sources, variable_layouts=True,
        )
        try:
            self._validate_sources()
        except BaseException:
            self._staging.close()
            raise

    @property
    def layout(self) -> RefinerWeightLayout:
        return self._layout

    @property
    def host_bytes(self) -> int:
        return self._staging.host_bytes

    @property
    def device_bytes(self) -> int:
        return self._staging.device_bytes

    @property
    def completion_event(self) -> Any:
        return self._staging.completion_event

    def _validate_sources(self) -> None:
        if self._inspected is None or self._transformer is None:
            raise RuntimeError("Refiner weight staging is closed.")
        try:
            current = _inspect_weights(self._transformer)
        except (ValueError, TypeError, RuntimeError) as error:
            raise RuntimeError("Refiner staging sources or module structure changed.") from error
        previous = self._inspected
        if (current.layout != previous.layout or current.structure != previous.structure
                or any(a is not b for left, right in zip(current.sources, previous.sources, strict=True)
                       for a, b in zip(left, right, strict=True))):
            raise RuntimeError("Refiner staging sources or module structure changed.")

    def stage(self, index: int, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.stage_branches(index, ((args, kwargs),))[0]

    def stage_branches(
        self, index: int, calls: tuple[tuple[tuple[Any, ...], dict[str, Any]], ...],
    ) -> tuple[torch.Tensor, ...]:
        """Consume one staged layer payload for every branch before slot reuse."""
        if self._inspected is None:
            raise RuntimeError("Refiner weight staging is closed.")
        if type(index) is not int or not 0 <= index < len(self._inspected.layers):
            raise IndexError("Refiner layer index is out of range.")
        layer = self._inspected.layers[index]
        names = tuple(field.name for field in self.layout.layers[index].fields)

        def execute(payload: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
            state = dict(zip(names, payload, strict=True))
            return tuple(
                torch.func.functional_call(layer, state, args=args, kwargs=kwargs, strict=True)
                for args, kwargs in calls
            )

        return self._staging.stage(index, execute)

    def capture(self, compute: Callable[[], tuple[torch.Tensor, ...]], *,
                inputs: tuple[torch.Tensor, ...], source_epoch: int,
                input_ready: Any | None = None) -> None:
        self._staging.capture(compute, inputs=inputs, source_epoch=source_epoch, input_ready=input_ready)

    def capture_shared(self, compute: Callable[[], tuple[torch.Tensor, ...]], *,
                       inputs: tuple[torch.Tensor, ...], source_epoch: int,
                       input_ready: Any | None = None) -> int:
        return self._staging.capture_shared(compute, inputs=inputs, source_epoch=source_epoch,
                                            input_ready=input_ready)

    def replay(self, *, source_epoch: int, input_ready: Any | None = None,
               output_stream: Any | None = None, capture_index: int | None = None) -> tuple[torch.Tensor, ...]:
        return self._staging.replay(source_epoch=source_epoch, input_ready=input_ready,
                                    output_stream=output_stream, capture_index=capture_index)

    def close(self) -> None:
        self._staging.close()
        self._transformer = None
        self._inspected = None


__all__ = ["Magi2RefinerWeightStaging", "RefinerLayerWeightLayout", "RefinerWeightField",
           "RefinerWeightLayout", "describe_refiner_weight_layout"]
