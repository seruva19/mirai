"""Fixed-layout attention preparation for the MAGI-2 refiner.

This module prepares only the refiner's attention metadata and kernels. It is
not a refiner CUDA Graph owner: input activations, dense weight residency, and
ordinary allocator workspaces remain outside its scope. Its contract is that
all data-dependent attention metadata — coordinates, modality/token order,
varlen and window handlers, range masks, block masks, and the refiner's
no-sink softmax semantics — is frozen and validated before capture. Runtime
execution then performs no host-side tensor inspection and no mask or kernel
resolution.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Iterator

import torch

from mirai.core.models.magi2_preview.flex_attention import (
    _FlexExecutionContext,
    _FlexTensorSpec,
    prepare_magi2_flex_attention,
)
from mirai.core.models.magi2_preview.refiner_attention import (
    Magi2RefinerAttentionUnsupported,
    _validate_attn_type_map,
    build_range_union_mask,
    flex_attention_function,
)


MAGI2_REFINER_FIXED_ATTENTION_ENV = "MIRAI_MAGI2_REFINER_FIXED_ATTENTION"
MAGI2_REFINER_FIXED_ATTENTION_MAX_LAYOUTS = 4


def fixed_refiner_attention_requested() -> bool:
    """Whether the private experimental fixed-attention path was explicitly armed."""
    value = os.environ.get(MAGI2_REFINER_FIXED_ATTENTION_ENV, "0").strip().lower()
    if value in {"", "0", "false", "no", "off"}:
        return False
    if value in {"1", "true", "yes", "on"}:
        return True
    raise ValueError(
        f"{MAGI2_REFINER_FIXED_ATTENTION_ENV} must be 0 or 1; got {value!r}."
    )


def _tensor_schema(tensor: torch.Tensor) -> tuple[Any, ...]:
    return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)


def _all_static(checks: list[torch.Tensor]) -> bool:
    # Offsets may be CPU tensors even when coordinates are on CUDA.
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    for check in checks:
        by_device.setdefault(check.device, []).append(check)
    return all(bool(torch.stack(group).all()) for group in by_device.values())


def _clone_metadata(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner fixed attention requires {name} to be a tensor."
        )
    return tensor.detach().clone()


def _host_int(value: Any, name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise Magi2RefinerAttentionUnsupported(
                f"MAGI-2 refiner fixed attention requires scalar {name}."
            )
        value = value.detach().cpu().item()
    if isinstance(value, bool) or int(value) != value:
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner fixed attention requires integer {name}; got {value!r}."
        )
    return int(value)


def _exact_dataclass(value: Any, expected: set[str], name: str) -> None:
    if not is_dataclass(value) or isinstance(value, type):
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner fixed attention requires a dataclass {name}."
        )
    names = {field.name for field in fields(value)}
    if names != expected or set(vars(value)) != expected:
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner fixed attention requires the exact {name} fields "
            f"{sorted(expected)}; got {sorted(set(vars(value)))}."
        )


def _reject_capture(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise Magi2RefinerAttentionUnsupported(
            "Prepare MAGI-2 refiner fixed attention before CUDA graph capture."
        )


def _snapshot_varlen_handler(
    handler: Any, *, total_tokens: int
) -> tuple[Any, tuple[int, int], tuple[int, int]]:
    """Freeze the single-document packed offsets carried beside the branch."""
    expected = {"cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"}
    _exact_dataclass(handler, expected, "refiner varlen handler")
    cu_q = _clone_metadata(handler.cu_seqlens_q, "varlen cu_seqlens_q")
    cu_k = _clone_metadata(handler.cu_seqlens_k, "varlen cu_seqlens_k")
    if cu_q.ndim != 1 or cu_k.ndim != 1 or cu_q.numel() != 2 or cu_k.numel() != 2:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention supports one packed document only."
        )
    if cu_q.dtype not in {torch.int32, torch.int64} or cu_k.dtype not in {torch.int32, torch.int64}:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner varlen offsets must be integer tensors."
        )
    query_offsets = tuple(int(value) for value in cu_q.cpu().tolist())
    key_offsets = tuple(int(value) for value in cu_k.cpu().tolist())
    expected_offsets = (0, int(total_tokens))
    if query_offsets != expected_offsets or key_offsets != expected_offsets:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires the released single-sample "
            f"varlen layout [0, {int(total_tokens)}]; got "
            f"{query_offsets} and {key_offsets}."
        )
    max_q = _host_int(handler.max_seqlen_q, "varlen max_seqlen_q")
    max_k = _host_int(handler.max_seqlen_k, "varlen max_seqlen_k")
    if max_q != total_tokens or max_k != total_tokens:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires varlen max lengths equal "
            f"to the single packed length {int(total_tokens)}; got {max_q} and {max_k}."
        )
    frozen = replace(
        handler,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
    )
    return frozen, query_offsets, key_offsets


def _integer_range_tensor(tensor: torch.Tensor, name: str, device: torch.device) -> torch.Tensor:
    if tensor.ndim != 2 or int(tensor.shape[1]) != 2:
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner fixed attention requires {name} to be [N, 2]; "
            f"got {tuple(tensor.shape)}."
        )
    if tensor.dtype not in {torch.int32, torch.int64}:
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner fixed attention requires integer {name}; got {tensor.dtype}."
        )
    if tensor.device != device:
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner fixed attention requires {name} on {device}; "
            f"got {tensor.device}."
        )
    return tensor


def _snapshot_window_handler(
    handler: Any,
    *,
    total_tokens: int,
    device: torch.device,
    query_chunk_size: int,
) -> tuple[Any, Any, tuple[tuple[int, int, Any], ...], torch.Tensor, bool, int]:
    """Freeze window metadata and build every Flex block mask before capture."""
    expected = {
        "q_ranges",
        "k_ranges",
        "max_seqlen_q",
        "max_seqlen_k",
        "attn_type_map",
        "softmax_scale",
        "auto_range_merge",
        "sparse_load",
    }
    backward = {"bwd_q_ranges", "bwd_k_ranges", "bwd_attn_type_map"}
    names = set(vars(handler)) if is_dataclass(handler) else set()
    if names != expected and names != expected | backward:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires the exact FFA/window "
            f"handler contract; got fields {sorted(names)}."
        )
    _exact_dataclass(handler, names, "refiner window handler")
    for key in vars(handler):
        if "sink" in key.lower() and getattr(handler, key) is not None:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed attention implements the released no-sink "
                f"softmax only; unexpected sink field {key!r}."
            )
    if getattr(handler, "softmax_scale", None) is not None:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention implements the operator-default "
            "1/sqrt(head_dim) scale only; custom softmax_scale is unsupported."
        )

    q_ranges = _integer_range_tensor(
        _clone_metadata(handler.q_ranges, "window q_ranges"), "window q_ranges", device
    )
    k_ranges = _integer_range_tensor(
        _clone_metadata(handler.k_ranges, "window k_ranges"), "window k_ranges", device
    )
    if tuple(q_ranges.shape) != tuple(k_ranges.shape):
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires paired q/k ranges with equal shape."
        )
    attn_type_map = _clone_metadata(handler.attn_type_map, "window attn_type_map")
    if attn_type_map.device != device or attn_type_map.dtype not in {torch.int32, torch.int64}:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires integer attention types on the compute device."
        )
    _validate_attn_type_map(attn_type_map, ranges=int(q_ranges.shape[0]))

    updates: dict[str, Any] = {}
    if names == expected | backward:
        backward_tensors = []
        for key in ("bwd_q_ranges", "bwd_k_ranges"):
            value = _integer_range_tensor(
                _clone_metadata(getattr(handler, key), key), key, device
            )
            backward_tensors.append(value)
            updates[key] = value
        backward_types = _clone_metadata(handler.bwd_attn_type_map, "bwd_attn_type_map")
        if backward_types.device != device or backward_types.dtype not in {torch.int32, torch.int64}:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed attention requires integer backward attention types."
            )
        _validate_attn_type_map(backward_types, ranges=int(backward_tensors[0].shape[0]))
        updates["bwd_attn_type_map"] = backward_types

    max_q = _host_int(handler.max_seqlen_q, "window max_seqlen_q")
    max_k = _host_int(handler.max_seqlen_k, "window max_seqlen_k")
    if q_ranges.numel():
        longest = int((q_ranges[:, 1].to(torch.int64) - q_ranges[:, 0]).max().item())
    else:
        longest = 0
    if longest > max_q:
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner window max_seqlen_q={max_q} is shorter than its "
            f"longest query range {longest}."
        )
    if max_k != total_tokens:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires window max_seqlen_k equal "
            f"to the packed token count {int(total_tokens)}; got {max_k}."
        )

    range_mask = build_range_union_mask(
        q_ranges,
        k_ranges,
        query_tokens=int(total_tokens),
        key_tokens=int(total_tokens),
    )
    size = int(query_chunk_size) or max(int(total_tokens), 1)
    chunks = tuple(
        (
            start,
            min(start + size, int(total_tokens)),
            range_mask.block_mask(
                query_start=start,
                query_tokens=min(start + size, int(total_tokens)) - start,
            ),
        )
        for start in range(0, int(total_tokens), size)
    )
    empty_rows = ~range_mask.query_has_keys
    has_empty = bool(empty_rows.any().item())

    frozen = replace(
        handler,
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        attn_type_map=attn_type_map,
        softmax_scale=None,
        auto_range_merge=bool(getattr(handler, "auto_range_merge", False)),
        sparse_load=bool(getattr(handler, "sparse_load", False)),
        **updates,
    )
    return frozen, range_mask, chunks, empty_rows, has_empty, size


@dataclass
class _RefinerBranchLayout:
    """Frozen metadata for one conditional/unconditional refiner branch."""

    signature: tuple[Any, ...]
    total_tokens: int
    device: torch.device
    coords_mapping: torch.Tensor
    modality_mapping: torch.Tensor
    token_order: torch.Tensor | None
    varlen_handler: Any
    local_attn_handler: Any | None
    query_offsets: tuple[int, int]
    key_offsets: tuple[int, int]
    range_mask: Any | None
    range_chunks: tuple[tuple[int, int, Any], ...]
    empty_rows: torch.Tensor | None
    has_empty_rows: bool
    query_chunk_size: int
    max_seqlen_q: int

    def matches(self, packed: tuple[Any, Any, Any, Any, Any]) -> bool:
        checks = []
        return self._collect_checks(packed, checks) and _all_static(checks)

    def _collect_checks(self, packed, checks: list[torch.Tensor]) -> bool:
        def same(source, frozen):
            if (source.shape != frozen.shape or source.dtype != frozen.dtype
                    or source.device != frozen.device):
                return False
            checks.append(source.eq(frozen).all())
            return True

        def equal_length(value, expected):
            if isinstance(value, torch.Tensor):
                if value.numel() != 1 or value.dtype not in {
                    torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64
                }:
                    return False
                checks.append(value.reshape(()).to(torch.int64).eq(expected))
                return True
            return _host_int(value, "max sequence length") == expected

        try:
            probe = _inspect_packed_branch(
                packed, require_window=self.local_attn_handler is not None
            )
        except (Magi2RefinerAttentionUnsupported, TypeError, AttributeError):
            return False
        if probe["signature"] != self.signature:
            return False
        x, coords, modality, varlen, local = packed
        if not same(coords, self.coords_mapping):
            return False
        if not same(modality, self.modality_mapping):
            return False
        source_order = x.token_order
        if (source_order is None) != (self.token_order is None):
            return False
        if source_order is not None and not same(source_order, self.token_order):
            return False
        if type(varlen) is not type(self.varlen_handler):
            return False
        if not same(varlen.cu_seqlens_q, self.varlen_handler.cu_seqlens_q):
            return False
        if not same(varlen.cu_seqlens_k, self.varlen_handler.cu_seqlens_k):
            return False
        if (
            not equal_length(varlen.max_seqlen_q, self.varlen_handler.max_seqlen_q)
            or not equal_length(varlen.max_seqlen_k, self.varlen_handler.max_seqlen_k)
        ):
            return False
        if self.local_attn_handler is None:
            return local is None
        if local is None or type(local) is not type(self.local_attn_handler):
            return False
        names = ("q_ranges", "k_ranges", "attn_type_map")
        if hasattr(self.local_attn_handler, "bwd_q_ranges"):
            names += ("bwd_q_ranges", "bwd_k_ranges", "bwd_attn_type_map")
        for name in names:
            if not same(getattr(local, name), getattr(self.local_attn_handler, name)):
                return False
        frozen = self.local_attn_handler
        return (
            getattr(local, "softmax_scale", None) is None
            and equal_length(local.max_seqlen_q, frozen.max_seqlen_q)
            and equal_length(local.max_seqlen_k, frozen.max_seqlen_k)
            and bool(getattr(local, "auto_range_merge", False)) == frozen.auto_range_merge
            and bool(getattr(local, "sparse_load", False)) == frozen.sparse_load
        )

    def rebind(self, packed: tuple[Any, Any, Any, Any, Any]) -> tuple[Any, Any, Any, Any, Any]:
        x = packed[0]
        frozen_x = type(x)(groups=x.groups, token_order=self.token_order)
        return (
            frozen_x,
            self.coords_mapping,
            self.modality_mapping,
            self.varlen_handler,
            self.local_attn_handler,
        )


def _inspect_packed_branch(
    packed: tuple[Any, Any, Any, Any, Any], *, require_window: bool
) -> dict[str, Any]:
    """Validate the dynamic shell of one packed branch without reading values."""
    if not isinstance(packed, tuple) or len(packed) != 5:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires the five-field packed branch contract."
        )
    from mirai.vendors.magi2_preview.infra.distributed import psm
    from mirai.vendors.magi2_preview.model.magi2_refiner import CompactRefinerTokens

    x, coords, modality, varlen, local = packed
    if type(x) is not CompactRefinerTokens:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires compact refiner tokens."
        )
    if int(psm.get_world_size("cp")) != 1:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention supports only the single-GPU release surface."
        )
    if local is None and require_window:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires window metadata for local layers."
        )
    groups = tuple(x.groups)
    if not groups:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires at least one token group."
        )
    group_schema = []
    devices = []
    total = 0
    modality_counts = [0, 0, 0]
    for modality_index, value in groups:
        if not isinstance(value, torch.Tensor) or value.ndim != 2:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner compact groups must be rank-2 tensors."
            )
        modality_index = int(modality_index)
        if modality_index not in {0, 1, 2}:
            raise Magi2RefinerAttentionUnsupported(
                f"MAGI-2 refiner compact group modality must be 0, 1, or 2; got {modality_index}."
            )
        rows = int(value.shape[0])
        total += rows
        modality_counts[modality_index] += rows
        devices.append(value.device)
        group_schema.append((modality_index, _tensor_schema(value)))
    device = devices[0]
    if any(candidate != device for candidate in devices):
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner compact groups must share one device."
        )
    if device.type not in {"cpu", "cuda"}:
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner fixed attention supports CPU and CUDA tensors, not {device}."
        )
    if not isinstance(coords, torch.Tensor) or tuple(coords.shape) != (total, 9):
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner coordinates must be [{total}, 9]; got "
            f"{tuple(coords.shape) if isinstance(coords, torch.Tensor) else type(coords)}."
        )
    if not torch.is_floating_point(coords) or coords.device != device:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner coordinates must be floating-point tensors on the token device."
        )
    if not isinstance(modality, torch.Tensor) or tuple(modality.shape) != (total,):
        raise Magi2RefinerAttentionUnsupported(
            f"MAGI-2 refiner modality mapping must be [{total}]."
        )
    if modality.device != device or modality.dtype not in {torch.int32, torch.int64}:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner modality mapping must be an integer tensor on the token device."
        )
    token_order = x.token_order
    token_schema = None
    if token_order is not None:
        if tuple(token_order.shape) != (total,) or token_order.device != device:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner token order must be a permutation on the token device."
            )
        if token_order.dtype not in {torch.int32, torch.int64}:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner token order must be an integer tensor."
            )
        token_schema = _tensor_schema(token_order)
    signature = (
        total,
        device,
        tuple(group_schema),
        _tensor_schema(coords),
        _tensor_schema(modality),
        token_schema,
    )
    return {
        "signature": signature,
        "device": device,
        "total_tokens": total,
        "modality_counts": modality_counts,
    }


def _prepare_branch_layout(
    packed: tuple[Any, Any, Any, Any, Any],
    *,
    query_chunk_size: int,
) -> _RefinerBranchLayout:
    probe = _inspect_packed_branch(packed, require_window=packed[4] is not None)
    x, coords, modality, varlen, local = packed
    device = probe["device"]
    total = int(probe["total_tokens"])
    _reject_capture(device)

    coords_values = _clone_metadata(coords, "coords_mapping")
    if not bool(torch.isfinite(coords_values).all().item()):
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires finite static coordinates."
        )
    modality_values = _clone_metadata(modality, "modality_mapping")
    observed_modalities = [int(value) for value in modality_values.cpu().tolist()]
    if any(value not in {0, 1, 2} for value in observed_modalities):
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner modality mapping contains a modality outside video/audio/text."
        )
    counts = [0, 0, 0]
    for value in observed_modalities:
        counts[value] += 1
    if counts != probe["modality_counts"]:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner compact group lengths do not match the modality mapping."
        )

    token_order = None if x.token_order is None else _clone_metadata(x.token_order, "token_order")
    if token_order is not None:
        order = [int(value) for value in token_order.cpu().tolist()]
        if sorted(order) != list(range(total)):
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner token order must be a bijective permutation."
            )

    frozen_varlen, query_offsets, key_offsets = _snapshot_varlen_handler(
        varlen, total_tokens=total
    )
    window = None
    range_mask = None
    chunks: tuple[tuple[int, int, Any], ...] = ()
    empty_rows = None
    has_empty = False
    chunk_size = 0
    max_seqlen_q = 0
    if local is not None:
        (
            window,
            range_mask,
            chunks,
            empty_rows,
            has_empty,
            chunk_size,
        ) = _snapshot_window_handler(
            local,
            total_tokens=total,
            device=device,
            query_chunk_size=query_chunk_size,
        )
        max_seqlen_q = int(window.max_seqlen_q)

    return _RefinerBranchLayout(
        signature=probe["signature"],
        total_tokens=total,
        device=device,
        coords_mapping=coords_values,
        modality_mapping=modality_values,
        token_order=token_order,
        varlen_handler=frozen_varlen,
        local_attn_handler=window,
        query_offsets=query_offsets,
        key_offsets=key_offsets,
        range_mask=range_mask,
        range_chunks=chunks,
        empty_rows=empty_rows,
        has_empty_rows=has_empty,
        query_chunk_size=chunk_size,
        max_seqlen_q=max_seqlen_q,
    )


class _PreparedWindowKernel:
    """Capture-safe execution of one frozen range-union mask."""

    def __init__(
        self,
        layout: _RefinerBranchLayout,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed window attention requires unbatched THD tensors."
            )
        if int(query.shape[0]) != layout.total_tokens or int(key.shape[0]) != layout.total_tokens:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed window attention token count changed."
            )
        if tuple(key.shape[:2]) != tuple(value.shape[:2]) or int(key.shape[2]) != int(value.shape[2]):
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed window attention key/value metadata mismatch."
            )
        heads_q = int(query.shape[1])
        heads_kv = int(key.shape[1])
        if heads_kv == 0 or heads_q % heads_kv or int(query.shape[2]) != int(key.shape[2]):
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed window attention has incompatible head metadata."
            )
        if query.device != layout.device or key.device != layout.device or value.device != layout.device:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed window attention device changed."
            )
        self.layout = layout
        self.query_spec = _FlexTensorSpec.of(query)
        self.key_spec = _FlexTensorSpec.of(key)
        self.value_spec = _FlexTensorSpec.of(value)
        self.context = _FlexExecutionContext.current(query.device.type)
        self.stream = torch.cuda.current_stream(query.device) if query.device.type == "cuda" else None
        self.flex = flex_attention_function(compiled=query.device.type == "cuda")

    def execute(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        specs = tuple(_FlexTensorSpec.of(tensor) for tensor in (query, key, value))
        if specs != (self.query_spec, self.key_spec, self.value_spec):
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed window attention tensor metadata changed."
            )
        if _FlexExecutionContext.current(query.device.type) != self.context:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed window attention execution context changed."
            )
        if self.stream is not None and torch.cuda.current_stream(query.device) != self.stream:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed window attention requires its preparation stream."
            )

        heads_q = int(query.shape[1])
        keys = key.transpose(0, 1).unsqueeze(0)
        values = value.transpose(0, 1).unsqueeze(0)
        empty = self.layout.empty_rows
        total = self.layout.total_tokens
        assembled = None
        if len(self.layout.range_chunks) > 1 and not torch.is_grad_enabled():
            assembled = (
                query.new_empty((total, heads_q, int(value.shape[-1]))),
                query.new_empty((total, heads_q), dtype=torch.float32),
            )
        outputs, logs = [], []
        for start, stop, block_mask in self.layout.range_chunks:
            attended, log_sum_exp = self.flex(
                query[start:stop].transpose(0, 1).unsqueeze(0),
                keys,
                values,
                block_mask=block_mask,
                enable_gqa=heads_q != int(key.shape[1]),
                return_lse=True,
            )
            out = attended.squeeze(0).transpose(0, 1)
            lse = log_sum_exp.squeeze(0).transpose(0, 1).float()
            if self.layout.has_empty_rows:
                invalid = empty[start:stop]
                out = torch.where(invalid.reshape(-1, 1, 1), torch.zeros_like(out), out)
                lse = torch.where(invalid.reshape(-1, 1), torch.full_like(lse, float("-inf")), lse)
            if assembled is None:
                outputs.append(out.to(query.dtype))
                logs.append(lse)
            else:
                assembled[0][start:stop].copy_(out)
                assembled[1][start:stop].copy_(lse)
        if assembled is not None:
            return assembled
        if len(outputs) == 1:
            return outputs[0], logs[0]
        return torch.cat(outputs), torch.cat(logs)


class _WindowExecution:
    def __init__(self, layout: _RefinerBranchLayout) -> None:
        self.layout = layout
        self.kernels: dict[tuple[Any, ...], _PreparedWindowKernel] = {}

    def execute(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        identity = tuple(
            (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)
            for tensor in (query, key, value)
        )
        kernel = self.kernels.get(identity)
        if kernel is None:
            _reject_capture(query.device)
            kernel = _PreparedWindowKernel(self.layout, query, key, value)
            self.kernels[identity] = kernel
        return kernel.execute(query, key, value)


class _DenseExecution:
    """Lazy fixed packed executor for full self-attention with no sink."""

    def __init__(self) -> None:
        self.prepared = None

    def execute(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        if query.ndim != 4 or int(query.shape[0]) != 1:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed dense attention requires batch-one BTHD tensors."
            )
        if self.prepared is None:
            _reject_capture(query.device)
            tokens = int(query.shape[1])
            self.prepared = prepare_magi2_flex_attention(
                query,
                key,
                value,
                query_offsets=(0, tokens),
                key_offsets=(0, tokens),
                softcap=-1.0,
                sink=None,
            )
        return self.prepared(query, key, value, sink=None)


class Magi2RefinerFixedAttentionBackend:
    """Branch-dispatching execution seam for frozen refiner attention layouts."""

    def __init__(self) -> None:
        self._windows: dict[tuple[int, int, int], _WindowExecution] = {}
        self._dense: dict[tuple[Any, ...], _DenseExecution] = {}

    def register_window(self, layout: _RefinerBranchLayout) -> None:
        handler = layout.local_attn_handler
        if handler is None:
            return
        key = (id(handler.q_ranges), id(handler.k_ranges), id(handler.attn_type_map))
        self._windows[key] = _WindowExecution(layout)

    def execute(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        q_ranges: torch.Tensor,
        k_ranges: torch.Tensor,
        attn_type_map: torch.Tensor | None,
        max_seqlen_q: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if attn_type_map is None:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed window attention requires frozen attention types."
            )
        identity = (id(q_ranges), id(k_ranges), id(attn_type_map))
        execution = self._windows.get(identity)
        if execution is None:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed attention received unfrozen window metadata. "
                "Run the normal refiner entry point so its branch layout is prepared."
            )
        if max_seqlen_q is not None and int(max_seqlen_q) != execution.layout.max_seqlen_q:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed window attention scheduling envelope changed."
            )
        return execution.execute(query, key, value)

    def execute_dense(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        identity = tuple(
            (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)
            for tensor in (query, key, value)
        )
        execution = self._dense.get(identity)
        if execution is None:
            execution = _DenseExecution()
            self._dense[identity] = execution
        return execution.execute(query, key, value)


@dataclass(frozen=True)
class _FrozenBranch:
    layout: _RefinerBranchLayout
    packed: tuple[Any, Any, Any, Any, Any]


class _FixedAttentionPreparer:
    def __init__(self, *, query_chunk_size: int, require_window: bool) -> None:
        self.query_chunk_size = int(query_chunk_size)
        self.require_window = bool(require_window)
        self.backend = Magi2RefinerFixedAttentionBackend()
        self.layouts: list[_RefinerBranchLayout] = []

    def prepare(self, packed: tuple[Any, Any, Any, Any, Any]) -> tuple[Any, Any, Any, Any, Any]:
        return self._freeze(packed).packed

    def freeze_step(self, packeds, expected) -> tuple[_FrozenBranch, ...]:
        """Validate all known branches before any graph input is updated."""
        checks = []
        branches = []
        for packed, layout in zip(packeds, expected, strict=True):
            if layout is None:
                branches.append(self._freeze(packed))
            else:
                _reject_capture(layout.device)
                if not layout._collect_checks(packed, checks):
                    raise RuntimeError("MAGI-2 refiner graph branch layout changed.")
                branches.append(_FrozenBranch(layout, layout.rebind(packed)))
        if not _all_static(checks):
            raise RuntimeError("MAGI-2 refiner graph branch layout changed.")
        return tuple(branches)

    def _freeze(self, packed) -> _FrozenBranch:
        probe = _inspect_packed_branch(packed, require_window=self.require_window)
        _reject_capture(probe["device"])
        for layout in self.layouts:
            if layout.matches(packed):
                return _FrozenBranch(layout, layout.rebind(packed))
        if len(self.layouts) >= MAGI2_REFINER_FIXED_ATTENTION_MAX_LAYOUTS:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed attention exceeded its bounded static layout set; "
                "dynamic window or coordinate layouts require a new graph owner."
            )
        layout = _prepare_branch_layout(
            packed,
            query_chunk_size=self.query_chunk_size,
        )
        self.layouts.append(layout)
        self.backend.register_window(layout)
        return _FrozenBranch(layout, layout.rebind(packed))


def _fixed_attention_modules(transformer: Any) -> tuple[list[Any], bool]:
    from mirai.vendors.magi2_preview.model.magi2_refiner import Attention, Transformer

    if type(transformer) is not Transformer:
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires the exact vendored refiner transformer."
        )
    modules = [module for module in transformer.modules() if type(module) is Attention]
    layers = list(transformer.block.layers)
    if not modules or len(modules) != len(layers):
        raise Magi2RefinerAttentionUnsupported(
            "MAGI-2 refiner fixed attention requires exactly one native attention module per layer."
        )
    from mirai.core.models.magi2_preview.refiner import _chunked_refiner_attention_forward

    uses_local = False
    for module in modules:
        config = module.config
        uses_local = uses_local or bool(config.use_local_attn)
        if (
            module._forward_hooks
            or module._forward_pre_hooks
            or module._backward_hooks
            or module._backward_pre_hooks
        ):
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed attention does not support attention hooks."
            )
        instance_forward = module.__dict__.get("forward")
        if instance_forward is not None and getattr(instance_forward, "__func__", None) is not _chunked_refiner_attention_forward:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed attention requires the original or Mirai chunked attention forward."
            )
        if instance_forward is None and Attention.forward.__qualname__ != "Attention.forward":
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed attention requires the vendored attention forward."
            )
        unexpected = {
            key
            for key, value in vars(module).items()
            if key.startswith("_mirai_")
            and key
            not in {
                "_mirai_refiner_attention_backend",
                "_mirai_refiner_dense_attention_backend",
                "_mirai_chunk_tokens",
            }
            and value is not None
        }
        if unexpected:
            raise Magi2RefinerAttentionUnsupported(
                "MAGI-2 refiner fixed attention does not support other Mirai attention extensions: "
                + ", ".join(sorted(unexpected))
            )
    return modules, uses_local


def _attach_fixed_backend(
    modules: list[Any], backend: Magi2RefinerFixedAttentionBackend
) -> list[tuple[Any, Any, Any]]:
    previous = [
        (
            module,
            getattr(module, "_mirai_refiner_attention_backend", None),
            getattr(module, "_mirai_refiner_dense_attention_backend", None),
        )
        for module in modules
    ]
    for module, _local, _dense in previous:
        module._mirai_refiner_attention_backend = backend
        module._mirai_refiner_dense_attention_backend = backend
    return previous


def _restore_backend(previous: list[tuple[Any, Any, Any]]) -> None:
    for module, local, dense in previous:
        module._mirai_refiner_attention_backend = local
        module._mirai_refiner_dense_attention_backend = dense


class Magi2RefinerFixedAttentionBinding:
    """Experimental attention-only binding for one exact refiner transformer."""

    def __init__(self, transformer: Any, *, query_chunk_size: int = 0) -> None:
        modules, uses_local = _fixed_attention_modules(transformer)
        if query_chunk_size < 0:
            raise ValueError("Refiner query chunk size must be nonnegative.")
        self.modules = modules
        self.preparer = _FixedAttentionPreparer(
            query_chunk_size=query_chunk_size,
            require_window=uses_local,
        )

    @contextmanager
    def bind(
        self, packeds: tuple[tuple[Any, Any, Any, Any, Any], ...]
    ) -> Iterator[tuple[tuple[Any, Any, Any, Any, Any], ...]]:
        frozen = tuple(self.preparer.prepare(packed) for packed in packeds)
        previous = _attach_fixed_backend(self.modules, self.preparer.backend)
        try:
            yield frozen
        finally:
            _restore_backend(previous)


__all__ = [
    "MAGI2_REFINER_FIXED_ATTENTION_ENV",
    "Magi2RefinerFixedAttentionBackend",
    "Magi2RefinerFixedAttentionBinding",
    "fixed_refiner_attention_requested",
]
