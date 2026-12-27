"""Grouped-GEMM expert execution for MAGI-2 multi-head sparse-MoE layers.

Expert numerics reproduce SandAI's Apache-2.0 reference implementation vendored
at ``mirai/vendors/magi2_preview/model/magi2_preview.py``
(``CoreMultiHeadMoE._torch_forward``), which remains the reference path.

Tensor semantics: ``x_heads`` is ``[tokens, heads, d_head]`` and the packed
expert weights are indexed by a single flattened ``head * num_experts + expert``
axis, so one sorted token-slice layout covers every head at once. Routing,
activation, and combine stay in plain autograd; only the per-group expert matmul
is a custom Function, because its weights are frozen and carry no gradient.

The ``torch_grouped`` primitive additionally requires every operand stride to be
a multiple of 16 bytes, which for BF16 experts means ``d_head`` and
``expert_intermediate_size`` must both be multiples of 8. The expert layout
decides this before any forward runs: an ``auto`` selection resolves to ``bmm``
when the layout does not satisfy it, and an explicit ``torch_grouped`` selection
raises. There is no per-call downgrade.

The flattened ``head * num_experts`` axis makes the group count of a full-size
variant exceed the primitive's 1024-group per-call cap, so every
``torch_grouped`` call goes through ``run_grouped_mm``, which splits it into
contiguous group segments. The ``bmm`` path loops per group and has no cap.

When the routed experts are stored in NF4 (see ``quantized_experts.py``) the
same routing, activation, and combine run against segments dequantized on
demand: a contiguous group range owns a contiguous sorted-token range, so a
segment can be materialized, multiplied, and released before the next one
exists. The vendored reference loop has no dense tensor to read in that mode, so
grouped execution is the only path and an explicit ``torch`` kernel backend is
rejected rather than reinterpreted.
"""

from __future__ import annotations

import atexit
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field as dataclass_field, fields
from threading import Lock
from typing import Any, Callable, ContextManager

import torch

from mirai.core.moe.runtime.gemm import (
    GROUPED_MM_ALIGNMENT_BYTES,
    BackendProbe,
    GroupedMMSegment,
    grouped_mm_op,
    grouped_mm_operand,
    grouped_mm_row_operand,
    grouped_mm_segments,
    grouped_mm_stride_violations,
    normalize_moe_gemm_backend,
    normalize_moe_gemm_role_backend,
    probe_backend,
    run_grouped_dx,
    run_grouped_mm,
)
from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import save_packed_reuse, with_packed_reuse
from mirai.core.models.compressed_weights.packed.packed_stream_cache import _moe_reconstruction
from mirai.core.models.compressed_weights.packed.packed_trace import _traffic, packed_route, trace_grouped_save
from mirai.core.models.magi2_preview.quantized_experts import (
    MAGI2_FUSED_GATE_UP,
    MAGI2_FUSED_GGUF_FORMATS,
    MAGI2_NF4_GROUP_FIELDS,
    MAGI2_ROUTED_EXPERT_TENSOR_NAMES,
    Magi2Nf4ExpertStore,
    Magi2PackedExpertStore,
    PackedExpertRangeView,
    iter_magi2_moe_layers,
    magi2_expert_store,
    observe_expert_gemm,
    overlap_before_expert_checkpoint,
)
from mirai.core.moe.runtime.specs import (
    MoEOptimizationPolicy,
    normalize_expert_weight_access_policy,
    normalize_moe_dispatch_mode,
    normalize_moe_dispatch_preprocess,
    normalize_packed_state_preload,
    normalize_packed_stream_backend,
    normalize_router_quantization_policy,
)
from mirai.core.moe.runtime.routed_gemm import normalize_routed_gemm_mode


# Grouped execution supports the two device-portable primitives only. The
# persistent Triton kernel expects the compressed-weights slice layout and
# deepgemm_fp8 expects block-scaled FP8 experts; MAGI-2 experts are plain BF16.
MAGI2_GROUPED_GEMM_BACKENDS = ("auto", "bmm", "torch_grouped")

_GROUPED_KERNEL_BACKENDS = ("grouped",)
_DEFAULT_KERNEL_BACKENDS = ("auto", "torch")


class Magi2GroupedMoEPolicyError(ValueError):
    """Raised when a requested MoE policy is not implementable for MAGI-2."""


_ready_surrogates = ContextVar("magi2_ready_surrogates", default=None)


def ready_surrogate_policy(value):
    if value is None:
        return None
    from mirai.core.moe.adaptation.cache_aware_router import ReadySurrogatePolicy

    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("inference_ready_surrogate requires [max_mass_fraction, minimum_gate_cosine].")
    return ReadySurrogatePolicy(*value)


def _stream_fields(store, view, key=None):
    keys = (MAGI2_FUSED_GATE_UP, "W_down") if store.has_fused_gate_up else ("W_gate", "W_up", "W_down")
    if key is not None:
        keys = (MAGI2_FUSED_GATE_UP if store.has_fused_gate_up and key in ("W_gate", "W_up") else key,)
    if isinstance(store, Magi2PackedExpertStore):
        return tuple(view.prefix + name for k in keys for name in store._buffer_names(k))
    return tuple(view.prefix + k + "_" + suffix for k in keys for suffix in MAGI2_NF4_GROUP_FIELDS)


@contextmanager
def ready_surrogate_scope(model, policy, report):
    """Only this sampler call can substitute a cold expert at the dispatch deadline."""
    if not torch.is_inference_mode_enabled() or model.training or _ready_surrogates.get() is not None:
        raise ValueError("Ready surrogates require a single eval-only inference scope.")
    layers = {}
    for name, module in iter_magi2_moe_layers(model):
        backend = getattr(module, "_mirai_moe_kernel_backend", None)
        store = magi2_expert_store(module)
        view = getattr(store, "_packed_range_reader", None)
        if (module.training or not isinstance(backend, Magi2QuantizedGroupedMoEBackend)
                or type(store) not in (Magi2Nf4ExpertStore, Magi2PackedExpertStore)
                or not isinstance(view, PackedExpertRangeView) or not view.reader.host_slice_cache_enabled
                or store.expert_weight_access != "active_group_dequant"
                or getattr(module, "_mirai_expert_aliases", None) is not None
                or getattr(module, "_mirai_experts_pruned", False)
                or getattr(module, "_mirai_int8_router_executor", None) is not None
                or getattr(module, "_mirai_router_lora_executor", None) is not None
                or getattr(module, "_mirai_importance_observer", None) is not None
                or module.get_expert_output_observer() is not None):
            raise ValueError("Ready surrogates require unmodified gates and cached active grouped expert slices.")
        layers[module] = (name, view.reader, _stream_fields(store, view))
    if not layers:
        raise ValueError("Ready surrogates require at least one packed MoE layer.")
    totals = {}
    token = _ready_surrogates.set((layers, policy, totals))
    try:
        yield
    finally:
        _ready_surrogates.reset(token)
    for name, values in totals.items():
        report[name] = dict(zip(("assignments", "replaced", "avoided_groups"), values.tolist(), strict=True))


def _substitute_ready(module, probs, ids, scope):
    layers, policy, totals = scope
    if module not in layers:
        return ids
    if module.training or not torch.is_inference_mode_enabled():
        raise ValueError("Ready surrogates cannot run in training.")
    name, reader, fields = layers[module]
    heads = ids.shape[0]
    experts = module.num_experts
    ready = reader.host_ready_groups(fields, range(heads * experts))
    if name not in totals:
        totals[name] = ids.new_zeros(3, dtype=torch.long)
    totals[name][0].add_(ids.numel())
    if not ready or len(ready) == heads * experts:
        return ids
    gate = module.gate.view(heads, experts, -1)
    available = torch.tensor([i in ready for i in range(heads * experts)],
                             device=ids.device, dtype=torch.bool).view(heads, experts)
    mapped, metrics = policy.substitute(gate, available, probs, ids)
    totals[name][1:].add_(metrics)
    return mapped


@dataclass(frozen=True)
class Magi2GroupedMoEPlan:
    """Resolved grouped-GEMM primitive selection for the two matmul roles."""

    forward_backend: str = "auto"
    dx_backend: str = "auto"
    routed_gemm: str = "disabled"
    moe_packed_backward: str = "reference"
    moe_activation_quant: str = "none"
    moe_packed_autotune_warmup: bool = False
    moe_capture_packed_compute_island: bool = False
    moe_packed_graph_ring_depth: int = 1

    def __post_init__(self) -> None:
        for field, value in (
            ("forward_backend", self.forward_backend),
            ("dx_backend", self.dx_backend),
        ):
            normalized = normalize_moe_gemm_backend(value)
            if field == "forward_backend" and normalized == "scaled_mm_fp4":
                object.__setattr__(self, field, normalized)
                continue
            if field == "dx_backend" and normalized in {"w4a16_triton", "sm120_fp8_dx", "sm120_nvfp4_dx"}:
                object.__setattr__(self, field, normalized)
                continue
            if normalized not in MAGI2_GROUPED_GEMM_BACKENDS:
                raise Magi2GroupedMoEPolicyError(
                    "MAGI-2 grouped MoE execution supports "
                    + ", ".join(MAGI2_GROUPED_GEMM_BACKENDS)
                    + f"; got '{normalized}' for the {field.split('_')[0]} role."
                )
            object.__setattr__(self, field, normalized)
        object.__setattr__(self, "routed_gemm", normalize_routed_gemm_mode(self.routed_gemm))


def magi2_grouped_mm_alignment_violations(
    *,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> tuple[str, ...]:
    """Stride-precondition failures for every operand ``torch_grouped`` receives.

    Packed experts are ``W_gate``/``W_up`` ``[groups, d_head, d_expert]`` and
    ``W_down`` ``[groups, d_expert, d_head]``. The forward role passes the stored
    weight together with a contiguous ``[tokens, K]`` activation; the dX role
    passes a transposed weight VIEW, whose unit stride moves to the inner
    dimension and leaves the larger dimension carrying the checked stride. Both
    roles are enumerated here from the real tensors, so the verdict is derived
    from layout rather than from a shape heuristic.
    """
    operands = [
        grouped_mm_row_operand(
            label="x_sorted forward activation rows",
            columns=int(w_gate.shape[-2]),
            element_size=int(w_gate.element_size()),
        ),
        grouped_mm_operand(w_gate, label="W_gate forward expert weight"),
        grouped_mm_operand(w_up, label="W_up forward expert weight"),
        grouped_mm_row_operand(
            label="hidden forward activation rows",
            columns=int(w_down.shape[-2]),
            element_size=int(w_down.element_size()),
        ),
        grouped_mm_operand(w_down, label="W_down forward expert weight"),
        grouped_mm_row_operand(
            label="grad_output dX rows for W_gate/W_up",
            columns=int(w_gate.shape[-1]),
            element_size=int(w_gate.element_size()),
        ),
        grouped_mm_operand(w_gate.transpose(-2, -1), label="W_gate dX transposed weight view"),
        grouped_mm_operand(w_up.transpose(-2, -1), label="W_up dX transposed weight view"),
        grouped_mm_row_operand(
            label="grad_output dX rows for W_down",
            columns=int(w_down.shape[-1]),
            element_size=int(w_down.element_size()),
        ),
        grouped_mm_operand(w_down.transpose(-2, -1), label="W_down dX transposed weight view"),
    ]
    return grouped_mm_stride_violations(operands)


def _alignment_rejection(role: str, violations: tuple[str, ...]) -> str:
    return (
        f"memory.moe_gemm_backend (or its '{role}' role override) selected "
        "'torch_grouped', which requires every operand stride to be a multiple "
        f"of {GROUPED_MM_ALIGNMENT_BYTES} bytes. This model's MAGI-2 expert "
        "layout does not satisfy it: "
        + " ".join(violations)
        + " Select 'bmm', or 'auto' to fall back to 'bmm' automatically."
    )


def select_grouped_backends(
    plan: Magi2GroupedMoEPlan,
    *,
    probe: Callable[[str], BackendProbe],
    alignment_violations: tuple[str, ...],
    device_label: str,
) -> tuple[str, str]:
    """Decide the forward/dX primitives once, from probes and the expert layout.

    ``auto`` falls back to ``bmm`` when ``torch_grouped`` is unavailable OR when
    the expert layout violates its stride precondition. An explicit
    ``torch_grouped`` raises instead of downgrading.
    """
    resolved: list[str] = []
    for role, requested in (
        ("forward", plan.forward_backend),
        ("dx", plan.dx_backend),
    ):
        if requested == "auto":
            usable = not alignment_violations and probe("torch_grouped").available
            resolved.append("torch_grouped" if usable else "bmm")
            continue
        if requested == "torch_grouped" and alignment_violations:
            raise Magi2GroupedMoEPolicyError(_alignment_rejection(role, alignment_violations))
        result = probe(requested)
        if not result.available:
            raise RuntimeError(
                f"memory.moe_gemm_backend (or its '{role}' role override) "
                f"selected '{requested}', which is unavailable for MAGI-2 "
                f"grouped MoE execution on {device_label}: {result.reason}."
            )
        resolved.append(requested)
    return resolved[0], resolved[1]


def _drain_mapped_offsets(event, host):
    # Retain the host allocation even if its table is abandoned mid-layer.
    event.synchronize()


@dataclass
class DeviceGroupOffsetTable:
    offsets: torch.Tensor
    _tile_to_expert: torch.Tensor | None = None
    _counts: torch.Tensor | None = dataclass_field(default=None, repr=False)
    _tile_size: int = dataclass_field(default=64, repr=False)
    host_sync_count: int = dataclass_field(default=0, init=False)
    _host_offsets: torch.Tensor | None = dataclass_field(default=None, init=False, repr=False)
    _host_event: torch.cuda.Event | None = dataclass_field(default=None, init=False, repr=False)
    _mapped_release: weakref.finalize | None = dataclass_field(default=None, init=False, repr=False)
    _boundaries: list[int] | None = dataclass_field(default=None, init=False, repr=False)
    _shared_copy: tuple[DeviceGroupOffsetTable, int] | None = dataclass_field(default=None, init=False, repr=False)
    _active: tuple[torch.Tensor, torch.Tensor, list[int]] | None = dataclass_field(default=None, init=False, repr=False)

    @property
    def tile_to_expert(self) -> torch.Tensor:
        if self._tile_to_expert is None:
            counts = (
                self._counts
                if self._counts is not None
                else self.offsets.diff(prepend=self.offsets.new_zeros(1)).to(torch.int64)
            )
            self._tile_to_expert = _group_tiles(counts, self._tile_size)
        return self._tile_to_expert

    @classmethod
    def from_offsets(cls, offsets: torch.Tensor, tile_size: int = 64) -> DeviceGroupOffsetTable:
        if tile_size <= 0:
            raise ValueError("Expert tile size must be positive.")
        return cls(offsets, None, _tile_size=tile_size)

    def start_host_boundary_copy(self) -> None:
        if (
            self._shared_copy is not None or not self.offsets.is_cuda
            or self._host_offsets is not None or self._boundaries is not None
        ):
            return
        with torch.cuda.device(self.offsets.device):
            host = torch.empty(self.offsets.shape, dtype=torch.int64, device="cpu", pin_memory=True)
            event = torch.cuda.Event()
            mode = os.environ.get("MIRAI_CUDA_MAPPED_OFFSETS", "0")
            if mode not in {"0", "1"}:
                raise ValueError("MIRAI_CUDA_MAPPED_OFFSETS must be 0 or 1.")
            if mode == "1":
                from .router_triton import write_mapped_offsets

                try:
                    if write_mapped_offsets(self.offsets, host):
                        event.record()
                        self._mapped_release = weakref.finalize(self, _drain_mapped_offsets, event, host)
                        self._mapped_release.atexit = False
                except BaseException:
                    torch.cuda.current_stream().synchronize()
                    raise
            if self._mapped_release is None:
                host.copy_(self.offsets.to(torch.int64), non_blocking=True)
                event.record()
        self._host_offsets = host
        self._host_event = event

    def host_boundaries(self) -> list[int]:
        if self._shared_copy is not None and self._boundaries is None:
            batch, start = self._shared_copy
            ends = batch.host_boundaries()
            self._boundaries = [0, *ends[start + 1:start + 1 + self.offsets.numel()]]
        if self._boundaries is None:
            self.start_host_boundary_copy()
            if self._host_event is not None:
                self._host_event.synchronize()
                if self._mapped_release is not None:
                    self._mapped_release.detach()
                    self._mapped_release = None
                self.host_sync_count += 1
                self._host_event = None
            source = self.offsets if self._host_offsets is None else self._host_offsets
            self._boundaries = [0, *source.to(torch.int64).tolist()]
        return self._boundaries

    def active_layout(self) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Share one physical row list and compact device vector across all projections."""
        if self._active is None:
            offsets = self.offsets
            self.start_host_boundary_copy()
            if offsets.is_cuda:
                # Fixed-size compaction avoids dynamic nonzero and a round trip
                # of the active group IDs. Slot zero absorbs leading empties.
                active = offsets.diff(prepend=offsets.new_zeros(1)).ne(0)
                slots = active.cumsum(0, dtype=torch.long)
                compact = offsets.new_zeros(offsets.numel() + 1)
                compact.scatter_add_(0, slots, offsets * active)
            boundaries = self.host_boundaries()
            groups = [i for i in range(len(boundaries) - 1) if boundaries[i] < boundaries[i + 1]]
            ids = torch.tensor(groups, dtype=torch.long, device="cpu")
            ends = compact[1:1 + len(groups)] if offsets.is_cuda else offsets.index_select(0, ids)
            self._active = ids, ends, [0, *(boundaries[i + 1] for i in groups)]
        return self._active


def _group_tiles(counts: torch.Tensor, tile_size: int) -> torch.Tensor:
    if tile_size <= 0:
        raise ValueError("Expert tile size must be positive.")
    tile_counts = (counts + tile_size - 1) // tile_size
    groups = torch.arange(counts.numel(), device=counts.device, dtype=torch.int32)
    return torch.repeat_interleave(groups, tile_counts)


def build_device_group_offsets(
    group_indices: torch.Tensor, num_groups: int, *, tile_size: int = 64
) -> DeviceGroupOffsetTable:
    if tile_size <= 0:
        raise ValueError("Expert tile size must be positive.")
    if group_indices.is_cuda:
        # CUDA bincount checks the maximum ID on the host even with minlength.
        ids = group_indices.reshape(-1).long()
        counts = ids.new_zeros(int(num_groups))
        counts.scatter_add_(0, ids, torch.ones_like(ids))
    else:
        counts = torch.bincount(group_indices.reshape(-1), minlength=int(num_groups))
    return DeviceGroupOffsetTable(counts.cumsum(0, dtype=torch.int32), None, _counts=counts, _tile_size=tile_size)


def _copy_chunk_boundaries(tables: list[DeviceGroupOffsetTable]) -> None:
    if not tables or not tables[0].offsets.is_cuda:
        return
    offsets = torch.cat([table.offsets for table in tables])
    batch = DeviceGroupOffsetTable(offsets, offsets[:0])
    start = 0
    for table in tables:
        table._shared_copy = (batch, start)
        start += table.offsets.numel()
    batch.start_host_boundary_copy()


def _grouped_boundaries(offsets: torch.Tensor) -> list[int]:
    return [int(value) for value in offsets.detach().to("cpu", torch.int64).tolist()]


def _packed_group_segments(
    offsets: torch.Tensor, *, max_groups: int, routed: bool = False,
    boundaries: list[int] | None = None,
) -> tuple[tuple[GroupedMMSegment, int], ...]:
    """Copy one row end and, for routed GEMM, one maximum per segment."""
    count = offsets.numel()
    if count == 0:
        return ()
    span = min(count, max(1, int(max_groups)))
    if boundaries is not None:
        return tuple(
            (
                segment,
                max(
                    boundaries[group + 1] - boundaries[group]
                    for group in range(segment.group_start, segment.group_stop)
                ) if routed else 0,
            )
            for segment in grouped_mm_segments(boundaries[1:], max_groups=span)
        )
    stops = list(range(span, count, span)) + [count]
    ends = torch.cat((offsets[span - 1 : count - 1 : span], offsets[-1:]))
    if routed:
        rows = offsets.diff(prepend=offsets.new_zeros(1))
        padding = (-count) % span
        maxima = torch.nn.functional.pad(rows, (0, padding)).view(-1, span).amax(dim=1)
        ends = torch.stack((ends, maxima), dim=1).flatten()
    metadata = ends.tolist()
    segments = []
    row_start = 0
    for index, stop in enumerate(stops):
        row_stop = metadata[2 * index if routed else index]
        maximum = metadata[2 * index + 1] if routed else 0
        segments.append(
            (GroupedMMSegment(index * span, stop, row_start, row_stop), maximum)
        )
        row_start = row_stop
    return tuple(segments)


def _grouped_linear(
    x_sorted: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    backend: str,
    boundaries: list[int] | None = None,
) -> torch.Tensor:
    """``y[i] = x_sorted[i] @ weight[group(i)]`` over the sorted token layout."""
    if backend == "torch_grouped":
        op = grouped_mm_op()
        if op is None:
            raise RuntimeError(
                "MAGI-2 grouped MoE requested torch grouped_mm, which this torch "
                "build does not provide."
            )
        return run_grouped_mm(op, x_sorted.contiguous(), weight, offsets)
    result = x_sorted.new_empty((int(x_sorted.shape[0]), int(weight.shape[-1])))
    start = 0
    stops = boundaries[1:] if boundaries is not None else _grouped_boundaries(offsets)
    for group, stop in enumerate(stops):
        if stop > start:
            result[start:stop] = x_sorted[start:stop] @ weight[group]
        start = stop
    return result


def _grouped_linear_dx(
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    backend: str,
    boundaries: list[int] | None = None,
) -> torch.Tensor:
    """Input gradient ``dX[i] = dY[i] @ weight[group(i)]^T``.

    The transposed weight stays a view: materializing it would copy the whole
    frozen expert tensor once per backward.
    """
    weight_t = weight.transpose(-2, -1)
    if backend == "torch_grouped":
        op = grouped_mm_op()
        if op is None:
            raise RuntimeError(
                "MAGI-2 grouped MoE requested torch grouped_mm for the dX role, "
                "which this torch build does not provide."
            )
        return run_grouped_mm(op, grad_output.contiguous(), weight_t, offsets)
    if backend == "bmm" and boundaries is not None:
        return _grouped_linear(grad_output, weight_t, offsets, backend, boundaries)
    return run_grouped_dx(grad_output, weight_t, offsets, backend=backend)


class _GroupedExpertLinear(torch.autograd.Function):
    """Per-group expert matmul against frozen packed expert weights."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_sorted: torch.Tensor,
        weight: torch.Tensor,
        offsets: torch.Tensor,
        forward_backend: str,
        dx_backend: str,
        offset_table: DeviceGroupOffsetTable | None = None,
    ) -> torch.Tensor:
        if weight.requires_grad:
            raise RuntimeError(
                "MAGI-2 grouped MoE execution requires frozen expert weights; "
                "W_gate/W_up/W_down must not require gradients. Use "
                "memory.moe_kernel_backend='auto' for a trainable-expert path."
            )
        ctx.save_for_backward(weight, offsets)
        trace_grouped_save(ctx, "grouped_linear", ("weight", "routing"), weight, offsets)
        ctx.dx_backend = dx_backend
        ctx.offset_table = offset_table
        boundaries = offset_table.host_boundaries() if offset_table is not None and forward_backend != "torch_grouped" else None
        return _grouped_linear(x_sorted, weight, offsets, forward_backend, boundaries)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):  # type: ignore[override]
        weight, offsets = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            table = ctx.offset_table
            boundaries = table.host_boundaries() if table is not None and ctx.dx_backend == "bmm" else None
            grad_x = _grouped_linear_dx(grad_output, weight, offsets, ctx.dx_backend, boundaries)
        return (grad_x, None, None, None, None, None)[:len(ctx.needs_input_grad)]


_SWIGLU7_ROW_CHUNK = 4096


def _memory_bounded_swiglu7(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    out: torch.Tensor | None = None,
    scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    from mirai.core.moe.runtime.fused_gated_moe import gated_activation

    gate_rows = gate.reshape(-1, int(gate.shape[-1]))
    up_rows = up.reshape_as(gate_rows)
    if out is None:
        output = torch.empty(gate.shape, dtype=output_dtype, device=gate.device)
    else:
        from mirai.core.models.compressed_weights.quantization.output_buffer import validate_output_buffer

        validate_output_buffer(out, shape=tuple(gate.shape), dtype=output_dtype, device=gate.device, inputs=(gate, up))
        output = out
    output_rows = output.reshape_as(gate_rows)
    if scratch is not None:
        from mirai.core.models.compressed_weights.quantization.output_buffer import validate_output_buffer

        gate_work, other_work = scratch
        scratch_shape = (min(gate_rows.shape[0], _SWIGLU7_ROW_CHUNK), gate_rows.shape[1])
        for destination, other in ((gate_work, other_work), (other_work, gate_work)):
            validate_output_buffer(destination, shape=scratch_shape, dtype=torch.float32,
                                   device=gate.device, inputs=(gate, up, output, other))
        for start in range(0, gate_rows.shape[0], _SWIGLU7_ROW_CHUNK):
            stop = min(start + _SWIGLU7_ROW_CHUNK, gate_rows.shape[0])
            g, tmp = gate_work[:stop - start], other_work[:stop - start]
            g.copy_(gate_rows[start:stop]).clamp_(max=7.0)
            tmp.copy_(g).mul_(1.702).sigmoid_()
            g.mul_(tmp)
            tmp.copy_(up_rows[start:stop]).clamp_(min=-7.0, max=7.0).add_(1.0)
            output_rows[start:stop].copy_(g.mul_(tmp))
        return output
    for start in range(0, int(gate_rows.shape[0]), _SWIGLU7_ROW_CHUNK):
        stop = min(start + _SWIGLU7_ROW_CHUNK, int(gate_rows.shape[0]))
        # ``Tensor.float()`` aliases an FP32 input. Keep the saved autograd
        # operands immutable even when the reference path itself runs in FP32.
        hidden = gated_activation(
            gate_rows[start:stop], up_rows[start:stop], "swiglu7", output_dtype=output_dtype
        )
        output_rows[start:stop].copy_(hidden)
    return output


def _memory_bounded_swiglu7_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    paired_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if paired_out is None:
        grad_gate = torch.empty_like(gate)
        grad_up = torch.empty_like(up)
    else:
        grad_gate, grad_up = paired_out.chunk(2, dim=-1)
    gate_rows = gate.reshape(-1, int(gate.shape[-1]))
    up_rows = up.reshape_as(gate_rows)
    grad_output_rows = grad_output.reshape_as(gate_rows)
    grad_gate_rows = grad_gate.reshape_as(gate_rows)
    grad_up_rows = grad_up.reshape_as(up_rows)
    for start in range(0, int(gate_rows.shape[0]), _SWIGLU7_ROW_CHUNK):
        stop = min(start + _SWIGLU7_ROW_CHUNK, int(gate_rows.shape[0]))
        raw_gate = gate_rows[start:stop].float()
        raw_up = up_rows[start:stop].float()
        gate_fp32 = raw_gate.clamp(max=7.0)
        up_fp32 = raw_up.clamp(min=-7.0, max=7.0)
        sigmoid = torch.sigmoid(1.702 * gate_fp32)
        activated_gate = gate_fp32 * sigmoid
        grad_hidden = grad_output_rows[start:stop].float()
        gate_derivative = sigmoid + (1.702 * gate_fp32 * sigmoid * (1.0 - sigmoid))
        gate_derivative.mul_(raw_gate <= 7.0)
        grad_gate_rows[start:stop].copy_(grad_hidden * gate_derivative * (up_fp32 + 1.0))
        up_derivative = (raw_up >= -7.0) & (raw_up <= 7.0)
        grad_up_rows[start:stop].copy_(grad_hidden * activated_gate * up_derivative)
    return grad_gate, grad_up


def _triton_swiglu_inputs(gate, up):
    from mirai.core.models.magi2_preview.triton_swiglu import _paired_input

    if _paired_input(gate, up):
        return gate, up
    return gate.contiguous(), up.contiguous()


def _swiglu7_forward(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    backend: str,
    out: torch.Tensor | None = None,
    scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    if out is not None:
        from mirai.core.models.compressed_weights.quantization.output_buffer import validate_output_buffer

        validate_output_buffer(out, shape=tuple(gate.shape), dtype=output_dtype, device=gate.device, inputs=(gate, up))
    if backend == "triton":
        from mirai.core.models.magi2_preview.triton_swiglu import triton_swiglu7

        return triton_swiglu7(*_triton_swiglu_inputs(gate, up), output_dtype=output_dtype, out=out)
    return _memory_bounded_swiglu7(gate, up, output_dtype=output_dtype, out=out, scratch=scratch)


def _swiglu7_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if backend == "triton":
        from mirai.core.models.magi2_preview.triton_swiglu import (
            triton_swiglu7_backward,
        )

        return triton_swiglu7_backward(*_triton_swiglu_inputs(gate, up), grad_output)
    return _memory_bounded_swiglu7_backward(gate, up, grad_output)


def _paired_swiglu7_backward(gate, up, grad_hidden, *, backend):
    """Write both derivatives in the row layout consumed by the paired dX projection."""
    if torch.is_grad_enabled():
        return torch.cat(_swiglu7_backward(gate, up, grad_hidden, backend=backend), dim=-1)
    combined = gate.new_empty((gate.shape[0], 2 * gate.shape[1]))
    if backend == "triton":
        from mirai.core.models.magi2_preview.triton_swiglu import triton_swiglu7_backward

        triton_swiglu7_backward(*_triton_swiglu_inputs(gate, up), grad_hidden, paired_out=combined)
    else:
        _memory_bounded_swiglu7_backward(gate, up, grad_hidden, paired_out=combined)
    return combined


class _MemoryBoundedSwiGlu7(torch.autograd.Function):
    """Evaluate MAGI-2's FP32 SwiGLU7 ladder without full-size FP32 copies."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        gate: torch.Tensor,
        up: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        if gate.shape != up.shape:
            raise ValueError("MAGI-2 SwiGLU7 gate/up shapes must match.")
        ctx.save_for_backward(gate, up)
        trace_grouped_save(ctx, "swiglu7", ("activation", "activation"), gate, up)
        return _memory_bounded_swiglu7(gate, up, output_dtype=output_dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):  # type: ignore[override]
        gate, up = ctx.saved_tensors
        grad_gate, grad_up = _memory_bounded_swiglu7_backward(gate, up, grad_output)
        if not ctx.needs_input_grad[0]:
            grad_gate = None
        if not ctx.needs_input_grad[1]:
            grad_up = None
        return grad_gate, grad_up, None


class _ConfiguredSwiGlu7(torch.autograd.Function):
    """Dispatch the exact SwiGLU7 contract through the configured backend."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        gate: torch.Tensor,
        up: torch.Tensor,
        output_dtype: torch.dtype,
        backend: str,
    ) -> torch.Tensor:
        if gate.shape != up.shape:
            raise ValueError("MAGI-2 SwiGLU7 gate/up shapes must match.")
        ctx.save_for_backward(gate, up)
        trace_grouped_save(ctx, "swiglu7", ("activation", "activation"), gate, up)
        ctx.backend = str(backend)
        return _swiglu7_forward(
            gate,
            up,
            output_dtype=output_dtype,
            backend=ctx.backend,
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):  # type: ignore[override]
        gate, up = ctx.saved_tensors
        grad_gate, grad_up = _swiglu7_backward(
            gate,
            up,
            grad_output,
            backend=ctx.backend,
        )
        if not ctx.needs_input_grad[0]:
            grad_gate = None
        if not ctx.needs_input_grad[1]:
            grad_up = None
        return grad_gate, grad_up, None, None


def _magi2_relay_layout(module, x_heads, topk_probs, topk_indices):
    from mirai.core.moe.runtime.routed_gemm import RoutedGroupLayout

    if x_heads.ndim != 3 or topk_indices.shape != topk_probs.shape or topk_indices.ndim != 3:
        raise ValueError("MAGI-2 relay requires inputs [tokens, heads, width] and matching [heads, tokens, top_k] routes.")
    if topk_indices.dtype not in (torch.int32, torch.int64) or topk_indices.device != x_heads.device:
        raise ValueError("MAGI-2 relay expert indices must be integers on the input device.")
    tokens, heads, _ = x_heads.shape
    if tuple(topk_indices.shape[:2]) != (heads, tokens):
        raise ValueError("MAGI-2 relay routes do not match the input heads and tokens.")
    experts = int(module.num_experts)
    if topk_indices.numel() and (int(topk_indices.min()) < 0 or int(topk_indices.max()) >= experts):
        raise ValueError("MAGI-2 relay expert index is out of range.")
    head_axis = torch.arange(heads, device=x_heads.device).view(heads, 1, 1)
    token_axis = torch.arange(tokens, device=x_heads.device).view(1, tokens, 1)
    flat_experts = (topk_indices + head_axis * experts).reshape(-1).long()
    assignment_tokens = (token_axis * heads + head_axis).expand_as(topk_indices).reshape(-1).long()
    order = flat_experts.argsort(stable=True)
    groups = heads * experts
    boundaries = Magi2GroupedMoEBackend._grouped_offsets(flat_experts, groups)
    return RoutedGroupLayout(
        boundaries, order, tokens * heads, int(topk_indices.shape[-1]), groups, ("head", "expert"),
    ), assignment_tokens


class _Magi2DenseRelayExecutor:
    def __init__(self, weights, activation_backend):
        self.weights = weights
        self.activation_backend = activation_backend

    def validate(self):
        return None

    def run(self, expert, rows, factors):
        gate_weight, up_weight, down_weight = (
            factors[id(weight)] if id(weight) in factors else weight[expert]
            for weight in self.weights
        )
        gate, up = rows @ gate_weight, rows @ up_weight
        hidden = _ConfiguredSwiGlu7.apply(gate, up, down_weight.dtype, self.activation_backend)
        return hidden @ down_weight


class Magi2GroupedMoEBackend:
    """Grouped execution seam attached to vendored ``CoreMultiHeadMoE`` layers."""

    name = "grouped"

    def __init__(
        self,
        plan: Magi2GroupedMoEPlan,
        *,
        token_chunk_size: int = 0,
        activation_backend: str = "torch",
        expert_autograd: str = "standard",
        device_group_offsets: bool = False,
    ) -> None:
        if int(token_chunk_size) < 0:
            raise ValueError("MAGI-2 MoE token chunk size must be >= 0.")
        self.plan = plan
        self.device_group_offsets = device_group_offsets
        self.token_chunk_size = int(token_chunk_size)
        self.activation_backend = str(activation_backend)
        self.expert_autograd = str(expert_autograd)
        if self.expert_autograd not in {"standard", "relay_per_expert"}:
            raise Magi2GroupedMoEPolicyError("Dense MAGI-2 supports standard or relay_per_expert autograd.")
        if self.expert_autograd == "relay_per_expert" and (
            plan.routed_gemm != "disabled" or plan.forward_backend not in {"auto", "bmm"}
            or plan.dx_backend not in {"auto", "bmm"}
        ):
            raise Magi2GroupedMoEPolicyError("Dense MAGI-2 relay requires unfused BMM execution.")
        if type(self) is Magi2GroupedMoEBackend and plan.dx_backend in {"w4a16_triton", "sm120_fp8_dx", "sm120_nvfp4_dx"}:
            raise Magi2GroupedMoEPolicyError(
                f"Dense MAGI-2 does not support memory.moe_gemm_backend_dx={plan.dx_backend!r}; use packed quantized experts."
            )
        self._resolved: dict[str, tuple[str, str]] = {}
        self._alignment: tuple[str, ...] | None = None

    @property
    def alignment_violations(self) -> tuple[str, ...]:
        """Operand layouts that fail the ``torch_grouped`` stride precondition.

        Empty until an expert layout has been inspected, and frozen once the
        first primitive selection has been resolved.
        """
        return self._alignment if self._alignment is not None else ()

    def inspect_expert_layout(self, module: Any) -> tuple[str, ...]:
        """Record ``module``'s expert-layout verdict; attach time calls this.

        Layers share one plan, so verdicts accumulate until the first resolution
        fixes the selection. This keeps the decision observable and stable rather
        than re-derived per call.
        """
        if self._resolved:
            return self.alignment_violations
        violations = magi2_grouped_mm_alignment_violations(
            w_gate=module.W_gate, w_up=module.W_up, w_down=module.W_down
        )
        merged = list(self._alignment or ())
        for reason in violations:
            if reason not in merged:
                merged.append(reason)
        self._alignment = tuple(merged)
        return self._alignment

    def validate_explicit_alignment(self) -> None:
        """Raise when an explicitly requested ``torch_grouped`` cannot be honored."""
        violations = self.alignment_violations
        if not violations:
            return
        for role, requested in (
            ("forward", self.plan.forward_backend),
            ("dx", self.plan.dx_backend),
        ):
            if requested == "torch_grouped":
                raise Magi2GroupedMoEPolicyError(_alignment_rejection(role, violations))

    def _resolve(self, device: torch.device, module: Any = None) -> tuple[str, str]:
        if module is not None and self._alignment is None:
            # Backstop for a path that never reached attach-time inspection; the
            # policy is identical, only its trigger point differs.
            self.inspect_expert_layout(module)
        key = f"{device.type}:{device.index if device.index is not None else -1}"
        cached = self._resolved.get(key)
        if cached is not None:
            return cached
        selection = select_grouped_backends(
            self.plan,
            probe=lambda name: probe_backend(name, device=device),
            alignment_violations=self.alignment_violations,
            device_label=str(device),
        )
        self._resolved[key] = selection
        return selection

    def expert_weight_dtype(self, module: Any, key: str) -> torch.dtype:
        """Storage dtype of one routed expert tensor of ``module``."""
        return getattr(module, key).dtype

    def project(
        self,
        module: Any,
        key: str,
        x_sorted: torch.Tensor,
        offsets: torch.Tensor,
        forward_backend: str,
        dx_backend: str,
        *, offset_table: DeviceGroupOffsetTable | None = None,
    ) -> torch.Tensor:
        """One grouped expert matmul against the frozen packed tensor ``key``."""
        args = (x_sorted, getattr(module, key), offsets, forward_backend, dx_backend)
        return _GroupedExpertLinear.apply(*args) if offset_table is None else _GroupedExpertLinear.apply(*args, offset_table)

    def _project_gate_up(
        self, module, x_sorted, offsets, forward_backend, dx_backend,
        *, offset_table: DeviceGroupOffsetTable | None = None,
    ):
        if offset_table is None:
            return (
                self.project(module, "W_gate", x_sorted, offsets, forward_backend, dx_backend),
                self.project(module, "W_up", x_sorted, offsets, forward_backend, dx_backend),
            )
        return (
            self.project(module, "W_gate", x_sorted, offsets, forward_backend, dx_backend, offset_table=offset_table),
            self.project(module, "W_up", x_sorted, offsets, forward_backend, dx_backend, offset_table=offset_table),
        )

    def routed_project(
        self,
        module: Any,
        key: str,
        activation: torch.Tensor,
        offsets: torch.Tensor,
        *,
        gather_rows: torch.Tensor | None = None,
        scatter_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Provider-owned entry to the generic routed Triton projection."""
        from mirai.core.moe.runtime.routed_gemm_triton import routed_projection

        return routed_projection(
            activation.contiguous(),
            getattr(module, key),
            offsets,
            gather_rows=gather_rows,
            scatter_rows=scatter_rows,
        )

    @staticmethod
    def _grouped_offsets(experts: torch.Tensor, groups: int) -> torch.Tensor:
        if experts.dtype == torch.bool or experts.is_floating_point() or experts.is_complex():
            raise TypeError("MAGI-2 expert indices must use an integer dtype.")
        counts = torch.zeros(groups, device=experts.device, dtype=torch.int64)
        counts.scatter_add_(0, experts.to(torch.int64), torch.ones_like(experts, dtype=torch.int64))
        return counts.cumsum(0).to(torch.int32)

    @staticmethod
    def _physical_expert_layout(module, flat_experts, groups):
        aliases = getattr(module, "_mirai_expert_alias_indices", None)
        if aliases is None:
            return flat_experts, groups
        return aliases.to(flat_experts.device).index_select(0, flat_experts.long()), module._mirai_physical_expert_count

    def plan_branches(
        self,
        module: Any,
        x_heads: torch.Tensor,
        topk_probs: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> "Magi2ExpertBranchPlan":
        """Routed layout of one layer visit, with no expert matmul yet run.

        This is the branch decomposition
        :mod:`mirai.core.moe.runtime.expert_feature_cache` consumes. The
        canonical slot order is ``(head, token, k)`` flattened, which is the
        order ``topk_indices`` already carries, so a slot keeps its identity
        across visits of the same layer even when its routed expert changes.
        """
        forward_backend, dx_backend = self._resolve(x_heads.device, module)
        device = x_heads.device
        tokens = int(x_heads.shape[0])
        num_heads = int(x_heads.shape[1])
        num_experts = int(module.num_experts)
        head_axis = torch.arange(num_heads, device=device).view(num_heads, 1, 1)
        token_axis = torch.arange(tokens, device=device).view(1, tokens, 1)
        flat_experts, groups = self._physical_expert_layout(
            module, (topk_indices + head_axis * num_experts).reshape(-1), num_heads * num_experts,
        )
        return Magi2ExpertBranchPlan(
            backend=self,
            module=module,
            x_heads=x_heads,
            topk_probs=topk_probs,
            flat_experts=flat_experts,
            rows=(token_axis * num_heads + head_axis).expand_as(topk_indices).reshape(-1),
            groups=groups,
            forward_backend=forward_backend,
            dx_backend=dx_backend,
        )

    def _boundary_table(
        self, offsets: torch.Tensor, table: DeviceGroupOffsetTable | None,
    ) -> DeviceGroupOffsetTable | None:
        if self.device_group_offsets:
            if table is None:
                table = DeviceGroupOffsetTable.from_offsets(offsets)
            table.start_host_boundary_copy()
        return table

    def branch_features(
        self,
        module: Any,
        x_heads: torch.Tensor,
        sorted_rows: torch.Tensor,
        offsets: torch.Tensor,
        forward_backend: str,
        dx_backend: str,
        *, offset_table: DeviceGroupOffsetTable | None = None,
    ) -> torch.Tensor:
        """Pre-combine expert output of every row of a sorted routed layout."""
        offset_table = self._boundary_table(offsets, offset_table)
        tokens = int(x_heads.shape[0])
        num_heads = int(x_heads.shape[1])
        d_head = int(x_heads.shape[2])
        x_rows = x_heads.reshape(tokens * num_heads, d_head)
        x_sorted = x_rows.index_select(0, sorted_rows)
        options = {"offset_table": offset_table} if offset_table is not None else {}
        gate, up = self._project_gate_up(module, x_sorted, offsets, forward_backend, dx_backend, **options)
        hidden = _ConfiguredSwiGlu7.apply(
            gate,
            up,
            self.expert_weight_dtype(module, "W_down"),
            self.activation_backend,
        )
        return self.project(
            module,
            "W_down",
            hidden,
            offsets,
            forward_backend,
            dx_backend,
            **options,
        )

    def execute(
        self,
        module: Any,
        x_heads: torch.Tensor,
        topk_probs: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        if (surrogates := _ready_surrogates.get()) is not None:
            topk_indices = _substitute_ready(module, topk_probs, topk_indices, surrogates)
        if (not torch.is_grad_enabled() and (scope := _moe_reconstruction.get()) is not None
                and isinstance(self, Magi2QuantizedGroupedMoEBackend)):
            cache, layer, micro, reads = scope
            with packed_route(module) if _traffic.get() is not None else nullcontext():
                return cache.execute(
                    layer, micro, reads, self._execute_groups, module, (x_heads, topk_probs, topk_indices),
                )
        if _traffic.get() is not None:
            with packed_route(module):
                return self._execute_groups(module, x_heads, topk_probs, topk_indices)
        return self._execute_groups(module, x_heads, topk_probs, topk_indices)

    def _execute_groups(self, module, x_heads, topk_probs, topk_indices):
        tokens = int(x_heads.shape[0])
        chunk_size = self.token_chunk_size
        if chunk_size <= 0 or tokens <= chunk_size:
            return self._execute_routed_chunk(module, x_heads, topk_probs, topk_indices)
        tables = {}
        if self.device_group_offsets and self.expert_autograd != "relay_per_expert":
            tables = self._chunk_offset_tables(module, topk_indices, chunk_size)
        outputs: list[torch.Tensor] = []
        for start in range(0, tokens, chunk_size):
            stop = min(start + chunk_size, tokens)
            options: dict[str, Any] = {
                "token_offset": start,
                "total_tokens": tokens,
            }
            if tables:
                options["chunk_tables"] = tables[start]
            outputs.append(
                self._execute_routed_chunk(
                    module,
                    x_heads[start:stop],
                    topk_probs[:, start:stop],
                    topk_indices[:, start:stop],
                    **options,
                )
            )
        return torch.cat(outputs, dim=0)

    def _chunk_offset_tables(
        self, module: Any, topk_indices: torch.Tensor, chunk_size: int,
    ) -> dict[int, tuple[DeviceGroupOffsetTable, DeviceGroupOffsetTable | None]]:
        heads, tokens, _ = topk_indices.shape
        experts = int(module.num_experts)
        head_axis = torch.arange(heads, device=topk_indices.device).view(heads, 1, 1)
        grouped = {}
        tables = []
        aliases = getattr(module, "_mirai_expert_alias_indices", None) is not None
        for start in range(0, tokens, chunk_size):
            indices = topk_indices[:, start:start + chunk_size]
            flat, groups = self._physical_expert_layout(
                module, (indices + head_axis * experts).reshape(-1), heads * experts,
            )
            table = build_device_group_offsets(flat, groups)
            tables.append(table)
            compact = None
            if aliases:
                token_axis = torch.arange(indices.shape[1], device=indices.device).view(1, -1, 1)
                rows = (token_axis * heads + head_axis).expand_as(indices).reshape(-1)
                row_count = indices.shape[1] * heads
                compact_ids = torch.unique(flat * row_count + rows).div(row_count, rounding_mode="floor")
                compact = build_device_group_offsets(compact_ids, groups)
                tables.append(compact)
            grouped[start] = (table, compact)
        _copy_chunk_boundaries(tables)
        return grouped

    def _execute_routed_chunk(
        self,
        module: Any,
        x_heads: torch.Tensor,
        topk_probs: torch.Tensor,
        topk_indices: torch.Tensor,
        *,
        chunk_tables: tuple[DeviceGroupOffsetTable, DeviceGroupOffsetTable | None] | None = None,
        token_offset: int = 0,
        total_tokens: int | None = None,
    ) -> torch.Tensor:
        """Execute already-computed routes for one contiguous token range."""

        pruning_observer = (
            module.get_expert_output_observer()
            if hasattr(module, "get_expert_output_observer")
            else None
        )
        if self.expert_autograd == "relay_per_expert" and pruning_observer is None:
            return self._relay_dense_routed_chunk(module, x_heads, topk_probs, topk_indices)

        forward_backend, dx_backend = self._resolve(x_heads.device, module)
        device = x_heads.device
        tokens = int(x_heads.shape[0])
        num_heads = int(x_heads.shape[1])
        d_head = int(x_heads.shape[2])
        num_experts = int(module.num_experts)
        groups = num_heads * num_experts

        # Flatten (head, expert) onto the packed weight's single expert axis and
        # (token, head) onto the row axis of the contiguous [tokens, heads, d_head]
        # activation, then sort every routed slot by its flattened expert.
        head_axis = torch.arange(num_heads, device=device).view(num_heads, 1, 1)
        token_axis = torch.arange(tokens, device=device).view(1, tokens, 1)
        flat_experts = (topk_indices + head_axis * num_experts).reshape(-1)
        flat_experts, groups = self._physical_expert_layout(module, flat_experts, groups)
        rows = (token_axis * num_heads + head_axis).expand_as(topk_indices).reshape(-1)
        order = flat_experts.argsort(stable=True)
        sorted_rows = rows[order]
        sorted_probs = topk_probs.reshape(-1)[order]
        offset_table, compact_table = chunk_tables if chunk_tables is not None else (None, None)
        if offset_table is None and self.device_group_offsets and getattr(module, "_mirai_expert_alias_indices", None) is None:
            offset_table = build_device_group_offsets(flat_experts, groups)
        offsets = offset_table.offsets if offset_table is not None else self._grouped_offsets(flat_experts, groups)

        if self.plan.routed_gemm != "disabled" and hasattr(module, "W_gate") and pruning_observer is None:
            from mirai.core.moe.runtime.routed_gemm import (
                RoutedFusionSpec,
                RoutedGroupLayout,
                RoutedOutputMode,
                routed_gemm_verdict,
            )

            layout = RoutedGroupLayout(
                boundaries=offsets,
                assignment_rows=order,
                token_count=tokens * num_heads,
                top_k=int(topk_indices.shape[-1]),
                group_count=groups,
                provider_mapping=("head", "expert"),
            )
            x_rows = x_heads.reshape(tokens * num_heads, d_head)
            verdicts = [
                routed_gemm_verdict(
                    self.plan.routed_gemm,
                    x_rows,
                    getattr(module, key),
                    RoutedFusionSpec(gather_tokens=True),
                    training=torch.is_grad_enabled(),
                    resident=True,
                    quantized=False,
                    layout=layout,
                )
                for key in ("W_gate", "W_up")
            ]
            verdicts.append(
                routed_gemm_verdict(
                    self.plan.routed_gemm,
                    x_rows.new_empty((int(order.numel()), int(module.W_down.shape[1]))),
                    module.W_down,
                    RoutedFusionSpec(output=RoutedOutputMode.WEIGHTED_TOKEN_REDUCTION),
                    training=torch.is_grad_enabled(),
                    resident=True,
                    quantized=False,
                    layout=layout,
                )
            )
            verdict = next(
                (item for item in verdicts if item.selected != "triton" or not item.supported),
                verdicts[-1],
            )
            if verdict.selected == "triton" and verdict.supported:
                gate = self.routed_project(
                    module, "W_gate", x_rows, offsets, gather_rows=sorted_rows
                )
                up = self.routed_project(
                    module, "W_up", x_rows, offsets, gather_rows=sorted_rows
                )
                hidden = _ConfiguredSwiGlu7.apply(
                    gate,
                    up,
                    self.expert_weight_dtype(module, "W_down"),
                    self.activation_backend,
                )
                # ``order`` maps grouped rows to canonical assignment slots.
                from mirai.core.moe.runtime.routed_gemm_triton import (
                    routed_weighted_projection,
                )

                output = routed_weighted_projection(
                    hidden,
                    getattr(module, "W_down"),
                    offsets,
                    grouped_to_assignment=order,
                    assignment_to_token=rows,
                    coefficients=topk_probs.reshape(-1),
                    token_rows=tokens * num_heads,
                )
                return output.view(tokens, num_heads, d_head)
            if self.plan.routed_gemm == "triton":
                raise Magi2GroupedMoEPolicyError(
                    "memory.moe_routed_gemm='triton' " + verdict.reason + "."
                )

        args = (module, x_heads, sorted_rows, flat_experts, order, offsets, forward_backend, dx_backend)
        if offset_table is None:
            expert_output = self._grouped_branch_features(*args)
        else:
            expert_output = self._grouped_branch_features(*args, offset_table=compact_table or offset_table)
        if pruning_observer is not None and order.numel():
            top_k = int(topk_indices.shape[-1])
            if total_tokens is None or (token_offset == 0 and total_tokens == tokens):
                positions = order
            else:
                # Restore the full [head, token, slot] stride and chunk origin.
                head_idx = torch.div(order, tokens * top_k, rounding_mode="floor")
                positions = order + (head_idx * (total_tokens - tokens) + token_offset) * top_k
            pruning_observer.capture_routes(expert_output, positions)
        return self._combine_routes(x_heads, topk_probs, topk_indices, order, sorted_rows, sorted_probs, expert_output)

    def _combine_routes(self, x_heads, topk_probs, topk_indices, order, sorted_rows, sorted_probs, expert_output):
        tokens, num_heads, d_head = x_heads.shape
        device = x_heads.device
        if torch.are_deterministic_algorithms_enabled() or getattr(self, "cpu_roofline_profile", None) is not None:
            # Each slot has one grouped row. Accumulate in canonical slot
            # order without having multiple routes write to the same row.
            inverse = torch.empty_like(order)
            inverse.scatter_(0, order, torch.arange(order.numel(), device=device, dtype=order.dtype))
            inverse = inverse.reshape_as(topk_indices)
            accumulator = torch.zeros((num_heads, tokens, d_head), device=device, dtype=torch.float32)
            for slot in range(topk_indices.shape[-1]):
                selected = expert_output.index_select(0, inverse[..., slot].reshape(-1))
                contribution = selected.reshape_as(accumulator).float() * topk_probs[..., slot, None].float()
                accumulator = accumulator + contribution
            return accumulator.transpose(0, 1).contiguous().to(x_heads.dtype)
        weighted = expert_output * sorted_probs.to(expert_output.dtype)[:, None]
        output = torch.zeros(
            tokens * num_heads, d_head, device=device, dtype=x_heads.dtype
        ).index_add(0, sorted_rows, weighted.to(x_heads.dtype))
        return output.view(tokens, num_heads, d_head)

    def _relay_dense_routed_chunk(self, module, x_heads, topk_probs, topk_indices):
        from mirai.core.moe.runtime.relay_recompute import relay_per_expert

        if (
            getattr(module, "_mirai_expert_alias_indices", None) is not None
            or getattr(module, "_mirai_expert_aliases", None) is not None
            or getattr(module, "_mirai_expert_lora", None) is not None
            or getattr(module, "_mirai_importance_observer", None) is not None
            or (callable(getattr(module, "get_expert_output_observer", None))
                and module.get_expert_output_observer() is not None)
        ):
            raise Magi2GroupedMoEPolicyError("Dense relay does not support expert aliases, adapters, or observers.")
        weights = tuple(getattr(module, key, None) for key in ("W_gate", "W_up", "W_down"))
        if not all(isinstance(weight, torch.nn.Parameter) and weight.requires_grad and weight.is_leaf for weight in weights):
            raise Magi2GroupedMoEPolicyError("Dense relay requires all three expert weight tensors to be trainable leaf parameters.")
        layout, assignment_tokens = _magi2_relay_layout(module, x_heads, topk_probs, topk_indices)
        tokens, heads, width = x_heads.shape
        if any(weight.ndim != 3 or weight.shape[0] != layout.group_count or weight.device != x_heads.device for weight in weights):
            raise Magi2GroupedMoEPolicyError("Dense relay expert weights must use the resident flattened group layout.")
        if (weights[0].shape != weights[1].shape or weights[0].shape[1] != width
                or weights[2].shape[1:] != (weights[0].shape[2], width)
                or any(weight.dtype != weights[0].dtype for weight in weights)):
            raise Magi2GroupedMoEPolicyError("Dense relay expert projection shapes and dtypes must agree.")
        executor = _Magi2DenseRelayExecutor(weights, self.activation_backend)
        output = relay_per_expert(
            x_heads.reshape(tokens * heads, width), topk_probs, layout, assignment_tokens, executor,
            trainable=weights, multiply_in_expert_dtype=True,
        )
        return output.view(tokens, heads, width)


    def _grouped_branch_features(
        self, module, x_heads, sorted_rows, experts, order, offsets, forward_backend, dx_backend,
        *, offset_table: DeviceGroupOffsetTable | None = None,
    ):
        if getattr(module, "_mirai_expert_alias_indices", None) is None:
            if offset_table is None:
                return self.branch_features(module, x_heads, sorted_rows, offsets, forward_backend, dx_backend)
            return self.branch_features(
                module, x_heads, sorted_rows, offsets, forward_backend, dx_backend, offset_table=offset_table,
            )
        # Zero-sync path on CUDA when no precomputed compact offset_table is supplied:
        # skip dynamic-length unique compaction (which forces a D2H sync) and run
        # fixed-[E] offsets directly with identical mathematical output.
        if sorted_rows.is_cuda and offset_table is None:
            return self.branch_features(module, x_heads, sorted_rows, offsets, forward_backend, dx_backend)
        # Stable grouping keeps token order inside each physical expert.
        # Avoid torch.unique_consecutive and torch.bincount host-sync primitives.
        row_count = max(1, x_heads.shape[0] * x_heads.shape[1])
        sorted_experts = experts.index_select(0, order).to(torch.int64)
        keys = sorted_experts * row_count + sorted_rows.to(torch.int64)
        if keys.numel() == 0:
            compact_rows = sorted_rows
            compact_offsets = offsets
            inverse = sorted_rows.new_empty((0,), dtype=torch.int64)
        else:
            is_new = torch.ones_like(keys, dtype=torch.bool)
            if keys.numel() > 1:
                is_new[1:] = keys[1:] != keys[:-1]
            inverse = is_new.to(torch.int64).cumsum(0) - 1
            counts = torch.zeros(offsets.numel(), device=keys.device, dtype=torch.int32)
            counts.index_add_(0, sorted_experts, is_new.to(torch.int32))
            compact_offsets = counts.cumsum(0, dtype=torch.int32)
            compact_rows = sorted_rows[is_new]
        if offset_table is None:
            features = self.branch_features(module, x_heads, compact_rows, compact_offsets, forward_backend, dx_backend)
        else:
            features = self.branch_features(
                module, x_heads, compact_rows, offset_table.offsets, forward_backend, dx_backend,
                offset_table=offset_table,
            )
        return features.index_select(0, inverse)


@dataclass
class Magi2ExpertBranchPlan:
    """Branch decomposition of one MAGI-2 MoE layer visit.

    Implements the family-agnostic ``ExpertBranchPlan`` contract owned by
    :mod:`mirai.core.moe.runtime.expert_feature_cache`. ``compute_branch_features``
    followed by ``combine_branch_features`` reproduces
    :meth:`Magi2GroupedMoEBackend.execute` exactly: the canonical buffer is
    filled and read back through the same sort permutation, so the operand
    values, the operand order, and the accumulation order of the combine are the
    ones the uncached path uses.
    """

    backend: Magi2GroupedMoEBackend
    module: Any
    x_heads: torch.Tensor
    topk_probs: torch.Tensor
    flat_experts: torch.Tensor
    rows: torch.Tensor
    groups: int
    forward_backend: str
    dx_backend: str

    @property
    def expert_ids(self) -> torch.Tensor:
        return self.flat_experts

    def _grouped_offsets(self, experts: torch.Tensor) -> torch.Tensor:
        return self.backend._grouped_offsets(experts, self.groups)

    def compute_branch_features(self, slot_mask: torch.Tensor | None) -> torch.Tensor:
        """Expert output of the selected routed slots, canonical order.

        Rows outside ``slot_mask`` are zero. A masked subset is sorted and
        grouped on its own, which the jagged-offset contract makes exact: a
        routed slot's expert matmul reads only that slot's row, so recomputing a
        subset yields the values a full recompute would have produced for it.
        """
        if slot_mask is None:
            selected = None
            experts = self.flat_experts
            rows = self.rows
        else:
            selected = slot_mask.reshape(-1).nonzero(as_tuple=True)[0]
            experts = self.flat_experts.index_select(0, selected)
            rows = self.rows.index_select(0, selected)
        order = experts.argsort(stable=True)
        computed = self.backend._grouped_branch_features(
            self.module,
            self.x_heads,
            rows.index_select(0, order),
            experts,
            order,
            self._grouped_offsets(experts),
            self.forward_backend,
            self.dx_backend,
        )
        target = order if selected is None else selected.index_select(0, order)
        canonical = computed.new_zeros((int(self.flat_experts.numel()), int(computed.shape[-1])))
        return canonical.index_copy(0, target, computed)

    def combine_branch_features(self, features: torch.Tensor) -> torch.Tensor:
        """Routing-weighted combine of canonical branch features."""
        if getattr(self.backend, "cpu_roofline_profile", None) is not None:
            from mirai.core.moe.runtime.hetero_cpu_gpu_balance import canonical_slot_reduce

            shaped = features.reshape(*self.topk_probs.shape, features.shape[-1])
            return canonical_slot_reduce(shaped, self.topk_probs).transpose(0, 1).contiguous()
        order = self.flat_experts.argsort(stable=True)
        sorted_rows = self.rows.index_select(0, order)
        sorted_probs = self.topk_probs.reshape(-1).index_select(0, order)
        expert_output = features.index_select(0, order)
        weighted = expert_output * sorted_probs.to(expert_output.dtype)[:, None]
        tokens = int(self.x_heads.shape[0])
        num_heads = int(self.x_heads.shape[1])
        d_head = int(self.x_heads.shape[2])
        output = torch.zeros(
            tokens * num_heads,
            d_head,
            device=self.x_heads.device,
            dtype=self.x_heads.dtype,
        ).index_add(0, sorted_rows, weighted.to(self.x_heads.dtype))
        return output.view(tokens, num_heads, d_head)


def _observe_projection(store, rows):
    observe_expert_gemm(store.store if isinstance(store, _ActiveExpertGroups) else store, rows)


def _segment_schedule(segments, store, key=None):
    """Yield original output slots and execution neighbors in bounded windows."""
    base = store.store if isinstance(store, _ActiveExpertGroups) else store
    window = getattr(base, "expert_ready_window", 0)
    if window and len(segments) > 1:
        view = getattr(base, "_packed_range_reader", None)
        if view is None or type(base) not in (Magi2Nf4ExpertStore, Magi2PackedExpertStore):
            raise Magi2GroupedMoEPolicyError("expert_ready_window requires a uniform packed range reader.")
        names = _stream_fields(base, view, key)
        ids = store.group_ids.tolist() if isinstance(store, _ActiveExpertGroups) else None
        for start in range(0, len(segments), window):
            batch = segments[start:start + window]
            groups = [
                range(s.group_start, s.group_stop) if ids is None else ids[s.group_start:s.group_stop]
                for s in batch
            ]
            order = view.reader.ready_segment_order(names, groups)
            for i, index in enumerate(order):
                upcoming = batch[order[i + 1]] if i + 1 < len(order) else None
                yield start + index, batch[index], upcoming
    else:
        for i, segment in enumerate(segments):
            yield i, segment, segments[i + 1] if i + 1 < len(segments) else None


def run_segmented_grouped_linear(
    x_sorted: torch.Tensor,
    offsets: torch.Tensor,
    *,
    boundaries: list[int] | None = None,
    materialize: Callable[[int, int], torch.Tensor],
    backend: str,
    max_groups: int,
    columns: int,
    transposed: bool = False,
    segments: tuple[GroupedMMSegment, ...] | None = None,
    prefetch: Callable[[int, int], None] | None = None,
    borrow: Callable[[int, int], ContextManager[torch.Tensor]] | None = None,
    schedule_store=None,
    projection=None,
) -> torch.Tensor:
    """Run the sorted-layout grouped matmul one contiguous group range at a time.

    ``materialize(group_start, group_stop)`` returns the dense ``[groups, K, N]``
    weight for that range. The jagged-offset contract sorts rows by group, so a
    group range owns exactly one row range and the segment outputs concatenate
    back into the original row order without a scatter. Each materialized
    segment is dropped before the next one is produced, which is what bounds the
    dense working set to ``max_groups`` weight slices instead of the whole
    packed axis.

    ``transposed`` selects the input-gradient role, which multiplies by the
    transposed weight view; ``columns`` is the output width of the selected role
    and only decides the shape of an all-empty result.
    """
    if segments is None:
        segments = (
            grouped_mm_segments(boundaries, max_groups=max(1, int(max_groups)))
            if boundaries is not None
            else tuple(segment for segment, _ in _packed_group_segments(offsets, max_groups=max_groups))
        )
    segments = tuple(segment for segment in segments if segment.row_count)
    outputs = [None] * len(segments)
    for index, segment, next_segment in _segment_schedule(segments, schedule_store, projection):
        start, stop = segment.group_start, segment.group_stop
        lease = nullcontext(materialize(start, stop)) if borrow is None else borrow(start, stop)
        with lease as weight:
            if prefetch is not None and next_segment is not None:
                prefetch(next_segment.group_start, next_segment.group_stop)
            local_offsets = (offsets[start:stop] - segment.row_start).contiguous()
            rows = x_sorted[segment.row_start : segment.row_stop]
            local_boundaries = _segment_boundaries(boundaries, segment)
            _observe_projection(schedule_store, rows)
            outputs[index] = (
                _grouped_linear_dx(rows, weight, local_offsets, backend, local_boundaries)
                if transposed
                else _grouped_linear(rows, weight, local_offsets, backend, local_boundaries)
            )
        del weight, lease
    if not outputs:
        return x_sorted.new_empty((0, int(columns)))
    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=0)


def _segment_boundaries(ends: list[int] | None, segment: GroupedMMSegment) -> list[int] | None:
    if ends is None:
        return None
    return [0, *(end - segment.row_start for end in ends[segment.group_start:segment.group_stop])]


def _projection_stream(store, rows):
    if (os.getenv("MIRAI_MAGI_OVERLAP_DEQUANT") != "1" or not rows.is_cuda
            or torch.is_grad_enabled()):
        return None
    base = store.store if isinstance(store, _ActiveExpertGroups) else store
    if type(base) not in (Magi2Nf4ExpertStore, Magi2PackedExpertStore):
        return None
    reader = getattr(base, "_packed_range_reader", None)
    if getattr(reader, "cuda_weight_slot_bytes", 0):
        # Never bypass a configured lease budget to hold a second projection.
        return None
    with torch.cuda.device(rows.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        return torch.cuda.Stream(device=rows.device)


def _project_before_down(stream, rows, weight, offsets, backend, boundaries, materialize, start, stop):
    if stream is None:
        return _grouped_linear(rows, weight, offsets, backend, boundaries), None
    # Keep packed reads, arena ownership and unpacking on the caller's stream.
    # The producer lease cannot end until the caller has joined the GEMM.
    caller = torch.cuda.current_stream(rows.device)
    stream.wait_stream(caller)
    try:
        with torch.cuda.stream(stream):
            projected = _grouped_linear(rows, weight, offsets, backend, boundaries)
            projected.record_stream(caller)
        down = materialize("W_down", start, stop)
    finally:
        caller.wait_stream(stream)
    return projected, down


def _use_pair_kernel(store, rows, activation_backend):
    return (os.getenv("MIRAI_MAGI_FUSED_SWIGLU7") == "1" and activation_backend == "triton"
            and store.has_fused_gate_up and not torch.is_grad_enabled() and rows.is_cuda
            and rows.dtype in (torch.float16, torch.bfloat16))


def run_segmented_grouped_expert_mlp(
    x_sorted: torch.Tensor,
    offsets: torch.Tensor,
    *,
    boundaries: list[int] | None = None,
    materialize: Callable[[str, int, int], torch.Tensor],
    backend: str,
    max_groups: int,
    output_columns: int,
    activation_backend: str = "torch",
    fused_gate_up: bool = False,
    pair_kernel: bool = False,
    segments: tuple[GroupedMMSegment, ...] | None = None,
    prefetch: Callable[[str, int, int], None] | None = None,
    borrow: Callable[[str, int, int], ContextManager[torch.Tensor]] | None = None,
    schedule_store=None,
) -> torch.Tensor:
    """Evaluate one frozen SwiGLU7 expert segment end-to-end.

    Segmenting each projection separately retains every gate/up result until a
    full-row concatenate. Running gate, up, activation, and down for the same
    group range before advancing keeps only the final narrow expert output while
    materializing every packed weight range exactly once.
    """

    def weight_lease(key, start, stop):
        return nullcontext(materialize(key, start, stop)) if borrow is None else borrow(key, start, stop)

    if pair_kernel:
        from .triton_swiglu import project_pair_swiglu7

        if not fused_gate_up:
            raise ValueError("The projection kernel requires paired gate/up weights.")
    stream = None if pair_kernel else _projection_stream(schedule_store, x_sorted)

    if segments is None:
        segments = (
            grouped_mm_segments(boundaries, max_groups=max(1, int(max_groups)))
            if boundaries is not None
            else tuple(segment for segment, _ in _packed_group_segments(offsets, max_groups=max_groups))
        )
    segments = tuple(segment for segment in segments if segment.row_count)
    outputs = [None] * len(segments)
    for index, segment, next_segment in _segment_schedule(segments, schedule_store):
        start, stop = segment.group_start, segment.group_stop
        local_offsets = (offsets[start:stop] - segment.row_start).contiguous()
        rows = x_sorted[segment.row_start : segment.row_stop]
        local_boundaries = _segment_boundaries(boundaries, segment)

        if fused_gate_up:
            with weight_lease(MAGI2_FUSED_GATE_UP, start, stop) as weight:
                if prefetch is not None:
                    prefetch("W_down", start, stop)
                _observe_projection(schedule_store, rows)
                if pair_kernel:
                    hidden = project_pair_swiglu7(rows, weight, local_offsets)
                    ready = None
                else:
                    projected, ready = _project_before_down(
                        stream, rows, weight, local_offsets, backend, local_boundaries,
                        materialize, start, stop,
                    )
                    gate, up = projected.chunk(2, dim=-1)
                    del projected
            del weight
        else:
            with weight_lease("W_gate", start, stop) as weight:
                if prefetch is not None:
                    prefetch("W_up", start, stop)
                _observe_projection(schedule_store, rows)
                gate = _grouped_linear(rows, weight, local_offsets, backend, local_boundaries)
            del weight
            with weight_lease("W_up", start, stop) as weight:
                if prefetch is not None:
                    prefetch("W_down", start, stop)
                up, ready = _project_before_down(
                    stream, rows, weight, local_offsets, backend, local_boundaries,
                    materialize, start, stop,
                )
            del weight

        if not pair_kernel:
            hidden = _swiglu7_forward(gate, up, output_dtype=rows.dtype, backend=activation_backend)
            del gate, up

        with (weight_lease("W_down", start, stop) if ready is None else nullcontext(ready)) as weight:
            if prefetch is not None and next_segment is not None:
                prefetch(
                    MAGI2_FUSED_GATE_UP if fused_gate_up else "W_gate",
                    next_segment.group_start, next_segment.group_stop,
                )
            outputs[index] = _grouped_linear(hidden.to(weight.dtype), weight, local_offsets, backend, local_boundaries)
        del hidden, weight, ready
    if not outputs:
        return x_sorted.new_empty((0, int(output_columns)))
    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=0)


@dataclass(frozen=True)
class _ActiveExpertGroups:
    store: Magi2Nf4ExpertStore
    group_ids: torch.Tensor
    active_boundaries: list[int] | None = None

    @property
    def has_fused_gate_up(self) -> bool:
        return self.store.has_fused_gate_up

    def segment_group_span(self) -> int:
        return self.store.segment_group_span()

    def cuda_arena_group_span(self, dtype) -> int:
        span = getattr(self.store, "cuda_arena_group_span", None)
        return self.segment_group_span() if span is None else span(dtype)

    def expert_weight_shape(self, key: str) -> tuple[int, int, int]:
        _, rows, columns = self.store.expert_weight_shape(key)
        return self.group_ids.numel(), rows, columns

    def materialize_segment(
        self, key: str, start: int, stop: int, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        return self.store.materialize_segment(
            key, start, stop, dtype=dtype, device=device, group_ids=self.group_ids
        )

    def prefetch_segment(self, key, start, stop, *, device, dtype) -> None:
        self.store.prefetch_segment(key, start, stop, device=device, dtype=dtype, group_ids=self.group_ids)

    def borrow_segment(self, key, start, stop, *, device, dtype):
        borrow = getattr(self.store, "borrow_segment", None)
        if borrow is None:
            return nullcontext(self.materialize_segment(key, start, stop, device=device, dtype=dtype))
        return borrow(key, start, stop, device=device, dtype=dtype, group_ids=self.group_ids)

    @property
    def packed_prefetch_enabled(self) -> bool:
        return self.store.packed_prefetch_enabled


class _CpuExpertRecompute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, offsets, store, output):
        ctx.save_for_backward(rows, offsets)
        trace_grouped_save(ctx, "cpu_recompute", ("activation", "routing"), rows, offsets)
        ctx.store = store
        return output

    @staticmethod
    def backward(ctx, grad_output):
        rows, offsets = ctx.saved_tensors
        with torch.enable_grad():
            rows = rows.detach().requires_grad_(True)
            output = _SegmentedQuantizedExpertMlp.apply(rows, offsets, ctx.store, "bmm", "bmm", "torch")
            (grad_rows,) = torch.autograd.grad(output, rows, grad_output)
        return grad_rows, None, None, None


_COLD_EXPERT_EXECUTOR: ThreadPoolExecutor | None = None
_COLD_EXPERT_EXECUTOR_LOCK = Lock()


def _shutdown_cold_expert_executor() -> None:
    global _COLD_EXPERT_EXECUTOR
    with _COLD_EXPERT_EXECUTOR_LOCK:
        executor, _COLD_EXPERT_EXECUTOR = _COLD_EXPERT_EXECUTOR, None
    if executor is not None:
        executor.shutdown(wait=False)


def _cold_expert_executor() -> ThreadPoolExecutor:
    global _COLD_EXPERT_EXECUTOR
    with _COLD_EXPERT_EXECUTOR_LOCK:
        if _COLD_EXPERT_EXECUTOR is None:
            from mirai.core.training.residency.worker_affinity import worker_affinity

            _COLD_EXPERT_EXECUTOR = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="mirai-magi2-cold", initializer=worker_affinity("STAGING"),
            )
            atexit.register(_shutdown_cold_expert_executor)
        return _COLD_EXPERT_EXECUTOR


def _hybrid_expert_features(
    x_sorted, offsets, store, *, cpu_max_tokens, forward_backend, dx_backend, activation_backend,
    roofline_profile=None, cpu_fp8=None, offset_table: DeviceGroupOffsetTable | None = None,
):
    if getattr(store, "rotation_mode", "off") != "off" or getattr(store, "rotation_group_size", 0) != 0:
        cpu_fp8 = None
    if cpu_fp8 is not None and torch.is_grad_enabled():
        raise Magi2GroupedMoEPolicyError("The FP8 CPU native lane is inference-only.")
    boundaries = offset_table.host_boundaries() if offset_table is not None else [0, *_grouped_boundaries(offsets)]
    cold, hot = [], []
    cpu_groups = None
    if roofline_profile is not None:
        from mirai.core.moe.runtime.hetero_cpu_gpu_balance import TrainingExpertProfile, plan_hetero_experts

        counts = tuple(stop - start for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True))
        # This store has a host cache, but does not expose a GPU expert cache.
        ready = frozenset()
        if isinstance(roofline_profile, TrainingExpertProfile):
            view = getattr(store, "_packed_range_reader", None)
            if (isinstance(view, PackedExpertRangeView) and isinstance(store, Magi2PackedExpertStore)
                    and store.quant_format == "fp8" and store.rotation_mode == "off"
                    and forward_backend == dx_backend == "bmm" and activation_backend == "torch"):
                fields = tuple(view.prefix + name for key in ("W_gate", "W_up", "W_down")
                               for name in store._buffer_names(key))
                winning = roofline_profile.winning_rows()
                ready = view.reader.host_ready_groups(fields, (i for i, count in enumerate(counts) if count in winning))
        cpu_groups = set(plan_hetero_experts(counts, (False,) * len(counts), roofline_profile, host_ready=ready).cpu)
    for group, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        if start < stop:
            use_cpu = group in cpu_groups if cpu_groups is not None else stop - start <= cpu_max_tokens
            selected = cold if use_cpu else hot
            selected.append((group, start, stop))
    if not cold:
        active_store, active_offsets = _packed_expert_layout(store, offsets, offset_table)
        return _SegmentedQuantizedExpertMlp.apply(
            x_sorted, active_offsets, active_store, forward_backend, dx_backend, activation_backend,
            _projection_boundaries(offset_table, active_store),
        )
    def subset(groups):
        group_ids = torch.tensor([group for group, _, _ in groups], dtype=torch.long)
        packed = _ActiveExpertGroups(store, group_ids)
        positions = torch.cat([torch.arange(start, stop) for _, start, stop in groups]).to(x_sorted.device)
        counts = torch.tensor([stop - start for _, start, stop in groups], dtype=offsets.dtype)
        return positions, counts.cumsum(0, dtype=offsets.dtype), packed

    cold_positions, cold_offsets, cold_store = subset(cold)
    cold_rows = x_sorted.index_select(0, cold_positions)
    copy_ready = None
    if cold_rows.device.type == "cuda":
        host_rows = torch.empty_like(cold_rows, device="cpu", pin_memory=True)
        host_rows.copy_(cold_rows, non_blocking=True)
        copy_ready = torch.cuda.Event()
        copy_ready.record(torch.cuda.current_stream(cold_rows.device))
        cold_rows = host_rows

    def execute_cold():
        if copy_ready is not None:
            copy_ready.synchronize()
        with torch.no_grad():
            if cpu_fp8 is not None:
                if not isinstance(store, Magi2PackedExpertStore) or store.quant_format != "fp8":
                    raise Magi2GroupedMoEPolicyError("The FP8 CPU native lane requires uniformly packed FP8 experts.")
                outputs = []
                cursor = 0
                for group, start, stop in cold:
                    rows = cold_rows[cursor:cursor + stop - start]
                    cursor += stop - start
                    def project(key, values, group_id=group):
                        with ExitStack() as leases:
                            codes, scales = store._packed_segment(
                                key, group_id, group_id + 1, device=torch.device("cpu"), leases=leases,
                            )
                            return cpu_fp8.matmul(values, codes[0], scales[0])

                    gate, up = project("W_gate", rows), project("W_up", rows)
                    hidden = _swiglu7_forward(gate, up, output_dtype=rows.dtype, backend="torch")
                    outputs.append(project("W_down", hidden))
                return torch.cat(outputs, dim=0)
            return _SegmentedQuantizedExpertMlp.apply(cold_rows, cold_offsets, cold_store, "bmm", "bmm", "torch")

    pending = _cold_expert_executor().submit(execute_cold)
    try:
        output = torch.empty_like(x_sorted)
        if hot:
            positions, local_offsets, active_store = subset(hot)
            hot_boundaries = None
            if offset_table is not None:
                hot_boundaries = [0]
                for _, start, stop in hot:
                    hot_boundaries.append(hot_boundaries[-1] + stop - start)
            hot_output = _SegmentedQuantizedExpertMlp.apply(
                x_sorted.index_select(0, positions), local_offsets.to(offsets.device), active_store,
                forward_backend, dx_backend, activation_backend, hot_boundaries,
            )
            output.index_copy_(0, positions, hot_output)
        cold_output = pending.result()
    except BaseException:
        if not pending.cancel():
            try:
                pending.result()
            except Exception:
                pass
        raise
    if cold_rows.requires_grad:
        cold_output = _CpuExpertRecompute.apply(cold_rows, cold_offsets, cold_store, cold_output)
    return output.index_copy_(0, cold_positions, cold_output.to(device=output.device))


def _packed_expert_layout(
    store: Magi2Nf4ExpertStore, offsets: torch.Tensor,
    offset_table: DeviceGroupOffsetTable | None = None,
) -> tuple[Magi2Nf4ExpertStore | _ActiveExpertGroups, torch.Tensor]:
    if store.expert_weight_access != "active_group_dequant":
        return store, offsets
    if offset_table is None and offsets.is_cuda and getattr(store, "_packed_range_reader", None) is not None:
        offset_table = DeviceGroupOffsetTable.from_offsets(offsets)
    if offset_table is not None:
        group_ids, ends, boundaries = offset_table.active_layout()
        return _ActiveExpertGroups(store, group_ids, boundaries), ends
    counts = offsets.diff(prepend=offsets.new_zeros(1))
    group_ids = counts.nonzero(as_tuple=True)[0]
    return _ActiveExpertGroups(store, group_ids), offsets.index_select(0, group_ids)


class _QuantizedGroupedExpertLinear(torch.autograd.Function):
    """Grouped expert matmul against a frozen NF4 payload.

    The dequantized segment buffers are produced under ``no_grad`` inside the
    store and are never saved on the context: backward re-materializes the same
    segments from the same packed payload, so the dense expert weights exist
    only for the duration of one segment matmul and never survive in autograd.
    Re-materialization is exact rather than approximate -- NF4 dequantization is
    a deterministic function of the stored payload -- so the input gradient is
    computed against the same values the forward used.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_sorted: torch.Tensor,
        offsets: torch.Tensor,
        store: Magi2Nf4ExpertStore | _ActiveExpertGroups,
        key: str,
        forward_backend: str,
        dx_backend: str,
        offset_table: DeviceGroupOffsetTable | None = None,
        local_rows: int | tuple[int, ...] | None = None,
        use_tuned: bool = False,
        on_projection_start: Callable[[], None] | None = None,
        low=None, right=None, lora_scale=None, positions=None,
    ) -> torch.Tensor:
        _groups, rows, cols = store.expert_weight_shape(key)
        if on_projection_start is not None:
            on_projection_start()
        span = _expert_group_span(store, x_sorted)
        persistent = forward_backend == "triton_persistent_packed"
        fused_packed = persistent or forward_backend == "triton_grouped_packed"
        if low is not None and not fused_packed:
            raise Magi2GroupedMoEPolicyError("A fused LoRA update requires the packed GEMM backend.")
        boundaries = None
        if persistent and not use_tuned and offsets.numel() <= span:
            metadata = ((GroupedMMSegment(0, offsets.numel(), 0, x_sorted.shape[0]), 0),)
        else:
            boundaries = [0, *local_rows] if isinstance(local_rows, tuple) else (
                [i * local_rows for i in range(offsets.numel() + 1)]
                if local_rows is not None else _projection_boundaries(offset_table, store)
            )
            metadata = _packed_group_segments(
                offsets, max_groups=span, routed=fused_packed and (not persistent or use_tuned), boundaries=boundaries,
            )
        segments = tuple(segment for segment, _ in metadata)
        tasks = None
        if persistent and offsets.is_cuda:
            from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import persistent_segment_tasks

            tasks = persistent_segment_tasks(offsets, span)
        physical = store.store if isinstance(store, _ActiveExpertGroups) else store
        orientation = getattr(physical, "_dual_orientation_cache", None)
        if orientation is not None:
            if fused_packed or forward_backend == "scaled_mm_fp4":
                raise ValueError("Dual orientation requires materialized expert segments.")
            ctx.oriented_segments = {}

            def prepare(start, stop):
                weight = store.materialize_segment(key, start, stop, dtype=x_sorted.dtype, device=x_sorted.device)
                ids = store.group_ids[start:stop].tolist() if isinstance(store, _ActiveExpertGroups) else range(start, stop)
                ctx.oriented_segments[start, stop] = orientation.prime(physical, key, weight, ids)
                return weight

        if forward_backend == "scaled_mm_fp4":
            output = _native_fp4_grouped_projection(
                x_sorted, offsets, store, key, cols, offset_table=offset_table, local_rows=local_rows,
            )
        elif fused_packed:
            output = _fused_packed_grouped_projection(
                x_sorted, offsets, store, key, cols, metadata, persistent=persistent, use_tuned=use_tuned, tasks=tasks,
                lora=(low, right, lora_scale) if low is not None else None,
            )
        else:
            output = run_segmented_grouped_linear(
                x_sorted,
                offsets,
                schedule_store=store, projection=key,
                segments=segments,
                boundaries=boundaries[1:] if boundaries is not None else None,
                materialize=prepare if orientation is not None else lambda start, stop: store.materialize_segment(
                    key, start, stop, dtype=x_sorted.dtype, device=x_sorted.device
                ),
                borrow=None if orientation is not None else (
                    (lambda start, stop: store.borrow_segment(key, start, stop, dtype=x_sorted.dtype, device=x_sorted.device))
                    if hasattr(store, "borrow_segment") else None
                ),
                prefetch=(
                    (lambda start, stop: store.prefetch_segment(key, start, stop, device=x_sorted.device, dtype=x_sorted.dtype))
                    if getattr(store, "packed_prefetch_enabled", False) else None
                ),
                backend=forward_backend,
                max_groups=span,
                columns=int(cols),
            )
        saved = (offsets, *(tasks or ()))
        ctx.lora_scale = lora_scale
        if low is not None:
            ctx.save_for_backward(*saved, low, right, positions)
            trace_grouped_save(ctx, "packed_lora", ("activation", "adapter"), low, right)
            if positions is not None:
                trace_grouped_save(ctx, "packed_lora", ("routing",), positions)
        else:
            ctx.save_for_backward(*saved)
        trace_grouped_save(ctx, "quantized_linear", ("routing",) * len(saved), *saved)
        physical_store = store.store if isinstance(store, _ActiveExpertGroups) else store
        if getattr(physical_store, "_layer_residency", None) is None:
            save_packed_reuse(ctx)
        ctx.store = store
        ctx.key = str(key)
        ctx.dx_backend = dx_backend
        ctx.segments = segments
        ctx.ends = boundaries[1:] if boundaries is not None else None
        ctx.fused_packed_metadata = metadata if fused_packed else None
        ctx.persistent_packed = persistent
        ctx.use_tuned = use_tuned
        ctx.segment_span = int(span)
        ctx.weight_rows = int(rows)
        return output

    @staticmethod
    @with_packed_reuse
    def backward(ctx: Any, grad_output: torch.Tensor):  # type: ignore[override]
        offsets, *tasks = ctx.saved_tensors
        extra = [None] * (len(ctx.needs_input_grad) - 1)
        if ctx.lora_scale is not None:
            low, right, positions = tasks[-3:]
            del tasks[-3:]
            groups, stride, _ = low.shape
            grad = grad_output
            if positions is not None:
                grad = grad.new_zeros((groups * stride, grad.shape[-1])).index_copy_(0, positions, grad)
            grad = grad.reshape(groups, stride, -1)
            if ctx.needs_input_grad[10]:
                extra[9] = torch.bmm(grad, right.transpose(1, 2)) * ctx.lora_scale
            if ctx.needs_input_grad[11]:
                extra[10] = torch.bmm(low.transpose(1, 2), grad) * ctx.lora_scale
        grad_x = None
        if ctx.needs_input_grad[0]:
            store = ctx.store
            key = ctx.key
            physical_store = store.store if isinstance(store, _ActiveExpertGroups) else store
            if hasattr(ctx, "oriented_segments"):
                grad_x = run_segmented_grouped_linear(
                    grad_output, offsets, segments=ctx.segments, boundaries=ctx.ends,
                    materialize=lambda start, stop: ctx.oriented_segments[start, stop].fetch(grad_output.device),
                    backend=ctx.dx_backend, max_groups=ctx.segment_span, columns=ctx.weight_rows,
                )
                return grad_x, *extra
            if ctx.dx_backend == "w4a16_triton":
                if getattr(physical_store, "quant_format", None) != "nvfp4" or not _supports_grouped_projection(physical_store):
                    raise Magi2GroupedMoEPolicyError(
                        "MAGI-2 memory.moe_gemm_backend_dx='w4a16_triton' requires uniform packed NVFP4 experts."
                    )
                if not grad_output.is_cuda or grad_output.dtype not in {torch.float16, torch.bfloat16}:
                    raise RuntimeError("W4A16 Triton dX backward requires CUDA FP16 or BF16 grad_output.")
                from mirai.core.moe.runtime.gemm import record_dx_kernel_call

                dx_meta = ctx.fused_packed_metadata or tuple(
                    (segment, max(1, segment.row_count)) for segment in ctx.segments
                )
                grad_x = _fused_packed_grouped_projection(
                    grad_output.contiguous(), offsets, store, key, ctx.weight_rows, dx_meta,
                    transposed=True, persistent=True, use_tuned=ctx.use_tuned, tasks=tasks or None,
                )
                record_dx_kernel_call("w4a16_triton")
                return grad_x, *extra
            if ctx.dx_backend in {"sm120_fp8_dx", "sm120_nvfp4_dx"}:
                if ctx.dx_backend == "sm120_nvfp4_dx" and getattr(physical_store, "quant_format", None) != "nvfp4":
                    raise Magi2GroupedMoEPolicyError("NVFP4 scaled backward requires packed NVFP4 experts.")
                if getattr(physical_store, "quant_format", None) not in {"nvfp4", "fp8"}:
                    raise Magi2GroupedMoEPolicyError(
                        "MAGI-2 memory.moe_gemm_backend_dx='sm120_fp8_dx' requires packed NVFP4 or FP8 experts."
                    )
                from mirai.core.models.compressed_weights.quantization.sm120_fp8_dx import (
                    sm120_grouped_fp8_dx_from_dense_weights,
                )

                active_segments = [segment for segment in ctx.segments if segment.row_count]
                grad_x = grad_output.new_empty((grad_output.shape[0], ctx.weight_rows))
                for segment in active_segments:
                    start, stop = segment.group_start, segment.group_stop
                    w_seg = store.materialize_segment(
                        key, start, stop, dtype=torch.float32, device=grad_output.device
                    )
                    local_offsets = (offsets[start:stop] - segment.row_start).contiguous()
                    grad_x[segment.row_start : segment.row_stop] = sm120_grouped_fp8_dx_from_dense_weights(
                        grad_output[segment.row_start : segment.row_stop],
                        w_seg.transpose(-2, -1),
                        local_offsets,
                        native=True, dx_backend=ctx.dx_backend,
                    )
                return grad_x, *extra
            if ctx.fused_packed_metadata is not None and not torch.is_grad_enabled():
                grad_x = _fused_packed_grouped_projection(
                    grad_output, offsets, store, key, ctx.weight_rows, ctx.fused_packed_metadata,
                    transposed=True, persistent=ctx.persistent_packed, use_tuned=ctx.use_tuned, tasks=tasks or None,
                )
                return grad_x, *extra
            grad_x = run_segmented_grouped_linear(
                grad_output,
                offsets,
                schedule_store=store, projection=key,
                segments=ctx.segments,
                boundaries=ctx.ends,
                materialize=lambda start, stop: store.materialize_segment(
                    key, start, stop, dtype=grad_output.dtype, device=grad_output.device
                ),
                borrow=(
                    (lambda start, stop: store.borrow_segment(key, start, stop, dtype=grad_output.dtype, device=grad_output.device))
                    if hasattr(store, "borrow_segment") else None
                ),
                prefetch=(
                    (lambda start, stop: store.prefetch_segment(key, start, stop, device=grad_output.device, dtype=grad_output.dtype))
                    if getattr(store, "packed_prefetch_enabled", False) else None
                ),
                backend=ctx.dx_backend,
                max_groups=ctx.segment_span,
                columns=ctx.weight_rows,
                transposed=True,
            )
        return grad_x, *extra


def _supports_grouped_projection(store):
    if type(store) is Magi2Nf4ExpertStore:
        return store.quant_format == "nf4" and store.rotation_mode == "off"
    return isinstance(store, Magi2PackedExpertStore) and store.supports_fused_packed_projection(allow_fp8=True)


def _fused_packed_grouped_projection(
    x_sorted, offsets, store, key, columns, segments, *, transposed=False, persistent=False, use_tuned=False, tasks=None,
    lora=None,
):
    physical_store = store.store if isinstance(store, _ActiveExpertGroups) else store
    if not _supports_grouped_projection(physical_store):
        raise Magi2GroupedMoEPolicyError("Fused grouped GEMM requires a supported uniform packed expert format.")
    group_ids = store.group_ids if isinstance(store, _ActiveExpertGroups) else None
    active = [(segment, maximum) for segment, maximum in segments if segment.row_count]
    if not active:
        return x_sorted.new_empty((0, columns))
    # Each nonempty segment owns contiguous rows. Write them directly into
    # the final projection so concatenation never doubles the live output.
    output = None
    if len(active) > 1:
        cursor = 0
        for segment, _ in active:
            if segment.row_start != cursor or segment.row_stop <= cursor:
                raise ValueError("Packed projection segments must partition the input rows.")
            cursor = segment.row_stop
        if cursor != x_sorted.shape[0]:
            raise ValueError("Packed projection segments must cover all input rows.")
        output = x_sorted.new_empty((cursor, columns))
    for index, (segment, maximum) in enumerate(active):
        start, stop = segment.group_start, segment.group_stop
        if index + 1 < len(active) and store.packed_prefetch_enabled:
            upcoming, _ = active[index + 1]
            store.prefetch_segment(key, upcoming.group_start, upcoming.group_stop, device=x_sorted.device, dtype=x_sorted.dtype)
        out = None if output is None else output[segment.row_start:segment.row_stop]
        if physical_store.quant_format == "nf4":
            result = physical_store.fused_nf4_projection(
                key, start, stop, x_sorted[segment.row_start:segment.row_stop], offsets[start:stop] - segment.row_start,
                max_group_rows=maximum, transposed=transposed, group_ids=group_ids, out=out,
            )
        else:
            local = offsets[start:stop] - segment.row_start if tasks is None else tasks[0][start:stop]
            result = physical_store.fused_packed_projection(
                key, start, stop, x_sorted[segment.row_start:segment.row_stop], local,
                max_group_rows=maximum, transposed=transposed, group_ids=group_ids, persistent=persistent,
                use_tuned=use_tuned, out=out, tile_ends=None if tasks is None else tasks[1][start:stop],
                lora=None if lora is None else (lora[0][start:stop], lora[1][start:stop], lora[2]),
            )
        if output is None:
            return result
    return output


def _projection_boundaries(
    offset_table: DeviceGroupOffsetTable | None, store: Magi2Nf4ExpertStore | _ActiveExpertGroups,
) -> list[int] | None:
    if isinstance(store, _ActiveExpertGroups) and store.active_boundaries is not None:
        return store.active_boundaries
    if offset_table is None:
        return None
    boundaries = offset_table.host_boundaries()
    if isinstance(store, _ActiveExpertGroups):
        return [0, *(boundaries[group + 1] for group in store.group_ids.tolist())]
    return boundaries


def _native_fp4_grouped_projection(
    x_sorted, offsets, store, key, columns, *,
    offset_table: DeviceGroupOffsetTable | None = None, local_rows: int | tuple[int, ...] | None = None,
):
    physical_store = store.store if isinstance(store, _ActiveExpertGroups) else store
    if not isinstance(physical_store, Magi2PackedExpertStore) or not physical_store.has_native_fp4_layout:
        raise Magi2GroupedMoEPolicyError("Native MAGI-2 FP4 GEMM requires uniform contraction-major FP4 weights.")
    group_ids = store.group_ids.tolist() if isinstance(store, _ActiveExpertGroups) else range(offsets.numel())
    if isinstance(local_rows, tuple):
        boundaries = [0, *local_rows]
    elif local_rows is not None:
        boundaries = [i * local_rows for i in range(offsets.numel() + 1)]
    else:
        boundaries = _projection_boundaries(offset_table, store)
    if boundaries is None:
        boundaries = [0, *_grouped_boundaries(offsets)]
    active_pairs = [
        (group, start, stop)
        for group, start, stop in zip(group_ids, boundaries[:-1], boundaries[1:], strict=True)
        if start < stop
    ]
    can_prefetch = bool(getattr(physical_store, "packed_prefetch_enabled", False))
    outputs = []
    for idx, (group, start, stop) in enumerate(active_pairs):
        if can_prefetch and idx + 1 < len(active_pairs):
            next_group = active_pairs[idx + 1][0]
            physical_store.prefetch_segment(
                key, next_group, next_group + 1, device=x_sorted.device, dtype=x_sorted.dtype
            )
        outputs.append(physical_store.native_fp4_projection(key, group, x_sorted[start:stop]))
    return torch.cat(outputs, dim=0) if outputs else x_sorted.new_empty((0, columns))


def _expert_projection_prefetch(store, x):
    if not getattr(store, "packed_prefetch_enabled", False):
        return None
    return lambda key, start, stop: store.prefetch_segment(key, start, stop, device=x.device, dtype=x.dtype)


def _expert_group_span(store, rows):
    arena_span = getattr(store, "cuda_arena_group_span", None)
    if rows.is_cuda and arena_span is not None:
        return arena_span(rows.dtype)
    return store.segment_group_span()


def _expert_weight_lease(store, key, start, stop, rows):
    borrow = getattr(store, "borrow_segment", None)
    if borrow is None:
        return nullcontext(store.materialize_segment(key, start, stop, dtype=rows.dtype, device=rows.device))
    return borrow(key, start, stop, dtype=rows.dtype, device=rows.device)


def _resolve_gather_rows(permutation: torch.Tensor, top_k: int) -> torch.Tensor:
    indices = permutation.to(torch.int64)
    if top_k > 1:
        return torch.div(indices, top_k, rounding_mode="floor")
    return indices


class _SegmentedQuantizedExpertMlp(torch.autograd.Function):
    """Rematerialize one NF4 expert segment at a time in forward and backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_sorted: torch.Tensor,
        offsets: torch.Tensor,
        store: Magi2Nf4ExpertStore | _ActiveExpertGroups,
        forward_backend: str,
        dx_backend: str,
        activation_backend: str,
        boundaries: list[int] | None = None,
        lhs_permutation: torch.Tensor | None = None,
        top_k: int = 1,
    ) -> torch.Tensor:
        has_gather_replay = lhs_permutation is not None
        if has_gather_replay:
            x_source = x_sorted
            gather_idx = _resolve_gather_rows(lhs_permutation, int(top_k))
            x_work = x_source.detach().index_select(0, gather_idx)
        else:
            x_source = x_sorted
            x_work = x_sorted
        span = _expert_group_span(store, x_work)
        segments = tuple(
            segment for segment, _ in _packed_group_segments(offsets, max_groups=span, boundaries=boundaries)
        )
        ctx.pair_kernel = _use_pair_kernel(store, x_work, activation_backend)
        output = run_segmented_grouped_expert_mlp(
            x_work,
            offsets,
            pair_kernel=ctx.pair_kernel,
            schedule_store=store,
            segments=segments,
            boundaries=boundaries[1:] if boundaries is not None else None,
            materialize=lambda key, start, stop: store.materialize_segment(
                key, start, stop, dtype=x_work.dtype, device=x_work.device
            ),
            backend=forward_backend,
            max_groups=span,
            output_columns=int(x_work.shape[-1]),
            activation_backend=str(activation_backend),
            fused_gate_up=store.has_fused_gate_up,
            prefetch=_expert_projection_prefetch(store, x_work),
            borrow=(
                (lambda key, start, stop: store.borrow_segment(key, start, stop, dtype=x_work.dtype, device=x_work.device))
                if hasattr(store, "borrow_segment") else None
            ),
        )
        if has_gather_replay:
            del x_work
            ctx.save_for_backward(x_source, offsets, lhs_permutation)
            trace_grouped_save(
                ctx, "segmented_mlp", ("activation", "routing", "routing"), x_source, offsets, lhs_permutation
            )
        else:
            ctx.save_for_backward(x_sorted, offsets)
            trace_grouped_save(ctx, "segmented_mlp", ("activation", "routing"), x_sorted, offsets)
        physical_store = store.store if isinstance(store, _ActiveExpertGroups) else store
        if getattr(physical_store, "_layer_residency", None) is None:
            save_packed_reuse(ctx)
        ctx.has_gather_replay = has_gather_replay
        ctx.gather_top_k = int(top_k)
        ctx.store = store
        ctx.forward_backend = forward_backend
        ctx.dx_backend = dx_backend
        ctx.activation_backend = str(activation_backend)
        ctx.segments = segments
        ctx.ends = boundaries[1:] if boundaries is not None else None
        return output

    @staticmethod
    @with_packed_reuse
    def backward(ctx: Any, grad_output: torch.Tensor):  # type: ignore[override]
        if ctx.has_gather_replay:
            x_source, offsets, lhs_permutation = ctx.saved_tensors
            from mirai.core.moe.runtime.routed_gemm_triton import sorted_gather_backward
        else:
            x_source, offsets = ctx.saved_tensors
            lhs_permutation = None
            sorted_gather_backward = None
        store = ctx.store
        prefetch = _expert_projection_prefetch(store, x_source)
        stream = None if ctx.pair_kernel else _projection_stream(store, x_source)

        def materialize(key, start, stop):
            return store.materialize_segment(key, start, stop, dtype=x_source.dtype, device=x_source.device)

        segments = tuple(segment for segment in ctx.segments if segment.row_count)
        grad_segments = None if ctx.has_gather_replay else [None] * len(segments)
        grad_input = x_source.new_zeros(x_source.shape) if ctx.has_gather_replay else None
        for index, segment, next_segment in _segment_schedule(segments, store):
            local_offsets = (
                offsets[segment.group_start : segment.group_stop] - segment.row_start
            ).contiguous()
            if ctx.has_gather_replay:
                local_rows = _resolve_gather_rows(
                    lhs_permutation[segment.row_start : segment.row_stop], ctx.gather_top_k
                )
                rows = x_source.detach().index_select(0, local_rows)
            else:
                local_rows = None
                rows = x_source[segment.row_start : segment.row_stop]
            grad_rows = grad_output[segment.row_start : segment.row_stop]

            start, stop = segment.group_start, segment.group_stop

            local_boundaries = _segment_boundaries(ctx.ends, segment)
            with ExitStack() as gate_lease, ExitStack() as up_lease:
                if store.has_fused_gate_up:
                    w_gate_up = gate_lease.enter_context(_expert_weight_lease(store, MAGI2_FUSED_GATE_UP, start, stop, rows))
                    if prefetch is not None:
                        prefetch("W_down", start, stop)
                    _observe_projection(store, rows)
                    if ctx.pair_kernel:
                        ready = None
                    else:
                        projected, ready = _project_before_down(
                            stream, rows, w_gate_up, local_offsets, ctx.forward_backend, local_boundaries,
                            materialize, start, stop,
                        )
                        gate, up = projected.chunk(2, dim=-1)
                        del projected
                else:
                    w_gate = gate_lease.enter_context(_expert_weight_lease(store, "W_gate", start, stop, rows))
                    if prefetch is not None:
                        prefetch("W_up", start, stop)
                    _observe_projection(store, rows)
                    gate = _grouped_linear(rows, w_gate, local_offsets, ctx.forward_backend, local_boundaries)
                    w_up = up_lease.enter_context(_expert_weight_lease(store, "W_up", start, stop, rows))
                    if prefetch is not None:
                        prefetch("W_down", start, stop)
                    up, ready = _project_before_down(
                        stream, rows, w_up, local_offsets, ctx.forward_backend, local_boundaries,
                        materialize, start, stop,
                    )
                with (_expert_weight_lease(store, "W_down", start, stop, rows)
                      if ready is None else nullcontext(ready)) as w_down:
                    if prefetch is not None and next_segment is not None:
                        prefetch(
                            MAGI2_FUSED_GATE_UP if store.has_fused_gate_up else "W_gate",
                            next_segment.group_start, next_segment.group_stop,
                        )
                    grad_hidden = _grouped_linear_dx(
                        grad_rows, w_down, local_offsets, ctx.dx_backend, boundaries=local_boundaries
                    )
                del w_down, ready
                if store.has_fused_gate_up:
                    if ctx.pair_kernel:
                        from .triton_swiglu import project_pair_swiglu7

                        combined = project_pair_swiglu7(rows, w_gate_up, local_offsets, grad_hidden=grad_hidden)
                    else:
                        combined = _paired_swiglu7_backward(gate, up, grad_hidden, backend=ctx.activation_backend)
                        del gate, up
                    del grad_hidden
                    grad_x = _grouped_linear_dx(
                        combined,
                        w_gate_up,
                        local_offsets,
                        ctx.dx_backend,
                        boundaries=local_boundaries,
                    )
                    del w_gate_up, combined
                else:
                    grad_gate, grad_up = _swiglu7_backward(gate, up, grad_hidden, backend=ctx.activation_backend)
                    del gate, up, grad_hidden
                    grad_x = _grouped_linear_dx(
                        grad_gate, w_gate, local_offsets, ctx.dx_backend, boundaries=local_boundaries
                    )
                    del w_gate, grad_gate
                    gate_lease.close()
                    grad_x.add_(
                        _grouped_linear_dx(
                            grad_up, w_up, local_offsets, ctx.dx_backend, boundaries=local_boundaries
                        )
                    )
                    del w_up, grad_up
            if ctx.has_gather_replay:
                sorted_gather_backward(grad_x, local_rows, x_source.shape[0], out=grad_input)
                del grad_x, rows
            else:
                grad_segments[index] = grad_x
        if not ctx.has_gather_replay:
            if not grad_segments:
                grad_input = torch.empty_like(x_source)
            elif len(grad_segments) == 1:
                grad_input = grad_segments[0]
            else:
                grad_input = torch.cat(grad_segments, dim=0)
        return (grad_input, None, None, None, None, None, None, None, None)[:len(ctx.needs_input_grad)]


def _segment_routed_projection(
    activation: torch.Tensor,
    weight: torch.Tensor,
    boundaries: torch.Tensor,
    *,
    gather_rows: torch.Tensor | None = None,
    max_group_rows: int | None = None,
) -> torch.Tensor:
    """Run one transient dense segment through the shared routed BF16 kernel."""
    from mirai.core.moe.runtime.routed_gemm_triton import triton_routed_grouped_mm

    return triton_routed_grouped_mm(
        activation.contiguous(),
        weight,
        boundaries,
        gather_rows=gather_rows,
        max_group_rows=max_group_rows,
    )


def _prefetch_next_routed_segment(prefetch, segments, index, fused_gate_up):
    if prefetch is not None and index + 1 < len(segments):
        next_segment, _ = segments[index + 1]
        prefetch(
            MAGI2_FUSED_GATE_UP if fused_gate_up else "W_gate",
            next_segment.group_start, next_segment.group_stop,
        )


class _SegmentedRoutedQuantizedExpertMlp(torch.autograd.Function):
    """Routed BF16 projection over one transient NF4 segment at a time."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_rows: torch.Tensor,
        offsets: torch.Tensor,
        sorted_rows: torch.Tensor,
        store: Magi2Nf4ExpertStore | _ActiveExpertGroups,
        activation_backend: str,
        boundaries: list[int] | None = None,
        top_k: int = 1,
    ) -> torch.Tensor:
        segments = _packed_group_segments(
            offsets, max_groups=_expert_group_span(store, x_rows), routed=True, boundaries=boundaries,
        )
        outputs: list[torch.Tensor] = []
        prefetch = _expert_projection_prefetch(store, x_rows)
        segments = tuple((segment, rows) for segment, rows in segments if segment.row_count)
        for index, (segment, max_group_rows) in enumerate(segments):
            local_offsets = (
                offsets[segment.group_start : segment.group_stop] - segment.row_start
            ).contiguous()
            local_rows = _resolve_gather_rows(
                sorted_rows[segment.row_start : segment.row_stop], int(top_k)
            ).contiguous()
            start, stop = segment.group_start, segment.group_stop
            if store.has_fused_gate_up:
                with _expert_weight_lease(store, MAGI2_FUSED_GATE_UP, start, stop, x_rows) as weight:
                    if prefetch is not None:
                        prefetch("W_down", start, stop)
                    _observe_projection(store, x_rows)
                    gate, up = _segment_routed_projection(
                        x_rows, weight, local_offsets, gather_rows=local_rows,
                        max_group_rows=max_group_rows,
                    ).chunk(2, dim=-1)
                del weight
            else:
                with _expert_weight_lease(store, "W_gate", start, stop, x_rows) as weight:
                    if prefetch is not None:
                        prefetch("W_up", start, stop)
                    _observe_projection(store, x_rows)
                    gate = _segment_routed_projection(
                        x_rows, weight, local_offsets, gather_rows=local_rows,
                        max_group_rows=max_group_rows,
                    )
                del weight
                with _expert_weight_lease(store, "W_up", start, stop, x_rows) as weight:
                    if prefetch is not None:
                        prefetch("W_down", start, stop)
                    up = _segment_routed_projection(
                        x_rows, weight, local_offsets, gather_rows=local_rows,
                        max_group_rows=max_group_rows,
                    )
                del weight
            hidden = _swiglu7_forward(
                gate, up, output_dtype=x_rows.dtype, backend=str(activation_backend)
            )
            del gate, up
            with _expert_weight_lease(store, "W_down", start, stop, x_rows) as weight:
                _prefetch_next_routed_segment(prefetch, segments, index, store.has_fused_gate_up)
                outputs.append(_segment_routed_projection(
                    hidden, weight, local_offsets, max_group_rows=max_group_rows
                ))
            del hidden, weight
        if not outputs:
            output = x_rows.new_empty((0, int(x_rows.shape[-1])))
        elif len(outputs) == 1:
            output = outputs[0]
        else:
            output = torch.cat(outputs, dim=0)
        ctx.save_for_backward(x_rows, offsets, sorted_rows)
        trace_grouped_save(ctx, "routed_mlp", ("activation", "routing", "routing"), x_rows, offsets, sorted_rows)
        physical_store = store.store if isinstance(store, _ActiveExpertGroups) else store
        if getattr(physical_store, "_layer_residency", None) is None:
            save_packed_reuse(ctx)
        ctx.store = store
        ctx.activation_backend = str(activation_backend)
        ctx.segments = segments
        ctx.gather_top_k = int(top_k)
        return output

    @staticmethod
    @with_packed_reuse
    def backward(ctx: Any, grad_output: torch.Tensor):  # type: ignore[override]
        from mirai.core.moe.runtime.routed_gemm_triton import sorted_gather_backward

        x_rows, offsets, sorted_rows = ctx.saved_tensors
        grad_input = torch.zeros_like(x_rows)
        store = ctx.store
        prefetch = _expert_projection_prefetch(store, x_rows)
        segments = ctx.segments
        for index, (segment, max_group_rows) in enumerate(segments):
            local_offsets = (
                offsets[segment.group_start : segment.group_stop] - segment.row_start
            ).contiguous()
            local_rows = _resolve_gather_rows(
                sorted_rows[segment.row_start : segment.row_stop], ctx.gather_top_k
            ).contiguous()
            grad_rows = grad_output[segment.row_start : segment.row_stop].contiguous()
            start, stop = segment.group_start, segment.group_stop
            with ExitStack() as gate_lease, ExitStack() as up_lease:
                if store.has_fused_gate_up:
                    w_gate_up = gate_lease.enter_context(
                        _expert_weight_lease(store, MAGI2_FUSED_GATE_UP, start, stop, x_rows)
                    )
                    if prefetch is not None:
                        prefetch("W_down", start, stop)
                    _observe_projection(store, x_rows)
                    gate, up = _segment_routed_projection(
                        x_rows, w_gate_up, local_offsets, gather_rows=local_rows,
                        max_group_rows=max_group_rows,
                    ).chunk(2, dim=-1)
                else:
                    w_gate = gate_lease.enter_context(_expert_weight_lease(store, "W_gate", start, stop, x_rows))
                    if prefetch is not None:
                        prefetch("W_up", start, stop)
                    _observe_projection(store, x_rows)
                    gate = _segment_routed_projection(
                        x_rows, w_gate, local_offsets, gather_rows=local_rows,
                        max_group_rows=max_group_rows,
                    )
                    w_up = up_lease.enter_context(_expert_weight_lease(store, "W_up", start, stop, x_rows))
                    if prefetch is not None:
                        prefetch("W_down", start, stop)
                    up = _segment_routed_projection(
                        x_rows, w_up, local_offsets, gather_rows=local_rows,
                        max_group_rows=max_group_rows,
                    )
                with _expert_weight_lease(store, "W_down", start, stop, x_rows) as w_down:
                    _prefetch_next_routed_segment(prefetch, segments, index, store.has_fused_gate_up)
                    grad_hidden = _segment_routed_projection(
                        grad_rows, w_down.transpose(-2, -1), local_offsets,
                        max_group_rows=max_group_rows,
                    )
                del w_down
                if store.has_fused_gate_up:
                    combined = _paired_swiglu7_backward(gate, up, grad_hidden, backend=ctx.activation_backend)
                    del gate, up, grad_hidden
                    grad_grouped = _segment_routed_projection(
                        combined,
                        w_gate_up.transpose(-2, -1), local_offsets,
                        max_group_rows=max_group_rows,
                    )
                    del w_gate_up, combined
                else:
                    grad_gate, grad_up = _swiglu7_backward(gate, up, grad_hidden, backend=ctx.activation_backend)
                    del gate, up, grad_hidden
                    grad_grouped = _segment_routed_projection(
                        grad_gate.contiguous(), w_gate.transpose(-2, -1), local_offsets,
                        max_group_rows=max_group_rows,
                    )
                    del w_gate, grad_gate
                    gate_lease.close()
                    grad_grouped.add_(
                        _segment_routed_projection(
                            grad_up.contiguous(), w_up.transpose(-2, -1), local_offsets,
                            max_group_rows=max_group_rows,
                        )
                    )
                    del w_up, grad_up
            sorted_gather_backward(grad_grouped, local_rows, x_rows.shape[0], out=grad_input)
            del grad_grouped
        return (grad_input, None, None, None, None, None, None)[:len(ctx.needs_input_grad)]


def _lora_runs(boundaries, selected, limit, padding_percent=0):
    """Bound extra adapter rows relative to the real rows in each run."""
    groups = []
    width = 0
    previous = None
    for group, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        if start == stop:
            continue
        if not limit:
            yield (group,), start, stop
            continue
        signature = tuple(group in ids for ids in selected.values())
        width = max(width, stop - start)
        if groups and (
            len(groups) >= limit or signature != previous
            or width * (len(groups) + 1) * 100 > (stop - boundaries[groups[0]]) * (100 + padding_percent)
        ):
            yield tuple(groups), boundaries[groups[0]], start
            groups = []
            width = stop - start
        groups.append(group)
        previous = signature
    if groups:
        yield tuple(groups), boundaries[groups[0]], boundaries[-1]


class _Magi2RelayExecutor:
    def __init__(self, store, adapters, state, forward_backend, dx_backend, activation_backend):
        self.store = store
        self.adapters = adapters
        self.state = state
        self.forward_backend = forward_backend
        self.dx_backend = dx_backend
        self.activation_backend = activation_backend

    def validate(self):
        self.state.validate()

    def run(self, expert, rows, factors):
        from mirai.core.moe.runtime.relay_recompute import relay_lora

        store = _ActiveExpertGroups(self.store, torch.tensor([expert]))
        offsets = torch.tensor([rows.shape[0]], dtype=torch.int32, device=rows.device)

        def project(key, value):
            output = _QuantizedGroupedExpertLinear.apply(
                value, offsets, store, key, self.forward_backend, self.dx_backend,
            )
            adapter = self.adapters.get(key)
            if adapter is not None:
                output = output + relay_lora(adapter, expert, value, factors)
            return output

        gate, up = project("W_gate", rows), project("W_up", rows)
        hidden = _ConfiguredSwiGlu7.apply(
            gate, up, self.store.expert_weight_dtype("W_down"), self.activation_backend,
        )
        return project("W_down", hidden)


class Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEBackend):
    """Grouped execution over NF4-packed MAGI-2 routed experts.

    The dense expert parameters no longer exist on the vendored layer, so both
    the expert-layout verdict and the matmul operands come from the layer's
    :class:`~mirai.core.models.magi2_preview.quantized_experts.Magi2Nf4ExpertStore`.
    Routing, activation, and the probability-weighted combine stay in the
    inherited native-autograd path.
    """

    name = "grouped_nf4"

    def __init__(
        self,
        plan: Magi2GroupedMoEPlan,
        *,
        token_chunk_size: int = 0,
        expert_autograd: str = "standard",
        activation_backend: str = "torch",
        cpu_expert_max_tokens: int = 0,
        cpu_roofline_profile: Any = None,
        cpu_fp8: Any = None,
        int8_expert_checkpoint: bool = False,
        int8_expert_checkpoint_offload: bool = False,
        int8_expert_checkpoint_lz4: bool = False,
        int8_expert_checkpoint_bitpack: bool = False,
        expert_lora_overlap: bool = False,
        shared_expert_overlap: bool = False,
        expert_lora_group_size: int = 0,
        expert_lora_fused_add: bool = False,
        expert_lora_padding_percent: int = 0,
        fused_fp4: bool = False,
        fused_gguf: bool = False,
        fused_int4: bool = False,
        fused_fp8: bool = False,
        fused_nf4: bool = False,
        persistent_packed: bool = False,
        packed_graph_cache_size: int = 0,
        paged_graph_provider: Any | None = None,
        device_group_offsets: bool = False,
    ) -> None:
        super().__init__(
            plan,
            token_chunk_size=token_chunk_size,
            activation_backend=activation_backend,
            device_group_offsets=device_group_offsets,
        )
        self.expert_autograd = str(expert_autograd)
        if self.expert_autograd not in {"standard", "segmented_recompute", "relay_per_expert"}:
            raise Magi2GroupedMoEPolicyError("Unsupported MAGI-2 expert autograd mode.")
        if self.expert_autograd == "relay_per_expert" and (
            plan.routed_gemm != "disabled" or cpu_expert_max_tokens or cpu_roofline_profile is not None
            or int8_expert_checkpoint or plan.forward_backend not in {"auto", "bmm", "torch_grouped"}
            or plan.dx_backend not in {"auto", "bmm", "torch_grouped"}
        ):
            raise Magi2GroupedMoEPolicyError(
                "Relay requires grouped resident packed experts without routed kernels or expert checkpoint compression."
            )
        self.cpu_expert_max_tokens = cpu_expert_max_tokens
        self.cpu_roofline_profile = cpu_roofline_profile
        self.cpu_fp8 = cpu_fp8
        self.int8_expert_checkpoint = int8_expert_checkpoint
        self.int8_expert_checkpoint_offload = int8_expert_checkpoint_offload
        self.int8_expert_checkpoint_lz4 = int8_expert_checkpoint_lz4
        self.int8_expert_checkpoint_bitpack = int8_expert_checkpoint_bitpack
        self.expert_lora_overlap = expert_lora_overlap
        self.shared_expert_overlap = shared_expert_overlap
        if type(shared_expert_overlap) is not bool or (shared_expert_overlap and (
            self.expert_autograd == "relay_per_expert" or cpu_expert_max_tokens or cpu_roofline_profile is not None
            or paged_graph_provider is not None or packed_graph_cache_size or plan.moe_capture_packed_compute_island
            or int8_expert_checkpoint
        )):
            raise Magi2GroupedMoEPolicyError("shared_expert_overlap requires streamed grouped expert execution.")
        if type(expert_lora_group_size) is not int or expert_lora_group_size not in (0, *range(2, 33)):
            raise Magi2GroupedMoEPolicyError("expert_lora_group_size must be 0 or an integer in [2, 32].")
        self.expert_lora_group_size = expert_lora_group_size
        if type(expert_lora_fused_add) is not bool or expert_lora_fused_add and (
            not expert_lora_group_size or not (fused_fp4 or fused_fp8 or fused_int4 or fused_gguf)
        ):
            raise Magi2GroupedMoEPolicyError("expert_lora_fused_add requires grouped LoRA with a fused packed kernel.")
        self.expert_lora_fused_add = expert_lora_fused_add
        if type(expert_lora_padding_percent) is not int or not 0 <= expert_lora_padding_percent <= 100:
            raise Magi2GroupedMoEPolicyError("expert_lora_padding_percent must be an integer in [0, 100].")
        if expert_lora_padding_percent and not expert_lora_group_size:
            raise Magi2GroupedMoEPolicyError("expert_lora_padding_percent requires expert_lora_group_size.")
        self.expert_lora_padding_percent = expert_lora_padding_percent
        if int8_expert_checkpoint_bitpack and (int8_expert_checkpoint_lz4 or not int8_expert_checkpoint_offload):
            raise Magi2GroupedMoEPolicyError("Bit-packed expert checkpoints require offload without LZ4.")
        if sum((fused_fp4, fused_gguf, fused_int4, fused_fp8, fused_nf4)) > 1:
            raise Magi2GroupedMoEPolicyError("Select one fused packed expert format family.")
        self.fused_formats = (
            ("nvfp4", "mxfp4") * fused_fp4 + MAGI2_FUSED_GGUF_FORMATS * fused_gguf + ("int4",) * fused_int4
            + ("fp8",) * fused_fp8 + ("nf4",) * fused_nf4
        )
        self._packed_autograd = plan.moe_packed_backward == "triton_w4a16_fused" or plan.moe_activation_quant != "none"
        if (fused_fp8 or fused_nf4) and (
            self._packed_autograd or paged_graph_provider is not None or plan.moe_capture_packed_compute_island
        ):
            raise Magi2GroupedMoEPolicyError("Fused FP8 and NF4 require ordinary grouped autograd without paged graphs.")
        if fused_nf4 and persistent_packed:
            raise Magi2GroupedMoEPolicyError("Fused NF4 does not support persistent packed execution.")
        if expert_lora_overlap and (
            self.expert_autograd == "relay_per_expert" or self._packed_autograd
            or plan.moe_capture_packed_compute_island or paged_graph_provider is not None
        ):
            raise Magi2GroupedMoEPolicyError("MAGI-2 expert_lora_overlap requires ordinary grouped projections.")
        if expert_lora_group_size and (
            self.expert_autograd == "relay_per_expert" or self._packed_autograd or int8_expert_checkpoint
            or plan.moe_capture_packed_compute_island or paged_graph_provider is not None
            or plan.forward_backend == "scaled_mm_fp4" or plan.routed_gemm != "disabled"
            or cpu_expert_max_tokens or cpu_roofline_profile is not None
        ):
            raise Magi2GroupedMoEPolicyError("expert_lora_group_size requires ordinary grouped device projections.")
        self._packed_island = None
        if plan.moe_capture_packed_compute_island:
            from .packed_mlp_graph import PackedComputeIslandGraph

            if packed_graph_cache_size or paged_graph_provider is not None:
                raise Magi2GroupedMoEPolicyError("Select one packed expert graph mode.")
            self._packed_island = PackedComputeIslandGraph(
                activation_backend=activation_backend, activation_quant=plan.moe_activation_quant,
                ring_depth=plan.moe_packed_graph_ring_depth,
            )
        if (self._packed_autograd or self._packed_island is not None) and (
            plan.routed_gemm != "disabled" or plan.forward_backend == "scaled_mm_fp4"
            or self.expert_autograd == "relay_per_expert" or cpu_expert_max_tokens
            or cpu_roofline_profile is not None or int8_expert_checkpoint
        ):
            raise Magi2GroupedMoEPolicyError("The selected packed MoE policy requires grouped device execution.")
        if self._packed_autograd and plan.dx_backend != "auto":
            raise Magi2GroupedMoEPolicyError(
                f"Explicit dx_backend={plan.dx_backend!r} cannot be combined with packed fused backward or MoE activation quantization."
            )
        if persistent_packed and not self.fused_formats:
            raise Magi2GroupedMoEPolicyError("Persistent packed GEMM requires a fused packed expert mode.")
        if plan.moe_packed_autotune_warmup and not (persistent_packed or self._packed_autograd):
            raise Magi2GroupedMoEPolicyError("Packed MoE autotune warmup requires persistent packed GEMM.")
        self.fused_backend = "triton_persistent_packed" if persistent_packed else "triton_grouped_packed"
        self._packed_graph_cache = None
        if packed_graph_cache_size:
            if not persistent_packed:
                raise Magi2GroupedMoEPolicyError("Packed expert graph caching requires persistent packed GEMM.")
            from .packed_mlp_graph import PackedMlpGraphCache

            self._packed_graph_cache = PackedMlpGraphCache(packed_graph_cache_size)
        self._paged_graph_provider = paged_graph_provider
        if paged_graph_provider is not None:
            if plan.moe_activation_quant != "none":
                raise Magi2GroupedMoEPolicyError("Paged MAGI graphs require moe_activation_quant='none'.")
            from .packed_mlp_graph import Magi2PackedPageBinding

            if (not isinstance(paged_graph_provider, Magi2PackedPageBinding) or not persistent_packed
                    or packed_graph_cache_size or expert_autograd != "standard" or plan.routed_gemm != "disabled"
                    or cpu_expert_max_tokens or cpu_roofline_profile is not None or int8_expert_checkpoint
                    or paged_graph_provider.activation_backend != activation_backend):
                raise Magi2GroupedMoEPolicyError("Paged MAGI graphs require a compatible persistent packed backend.")
        if self.fused_formats and (
            (self.expert_autograd != "standard" and not (
                self.expert_autograd == "segmented_recompute" and plan.moe_packed_backward == "triton_w4a16_fused"
            )) or plan.routed_gemm != "disabled"
            or cpu_expert_max_tokens or cpu_roofline_profile is not None or plan.forward_backend == "scaled_mm_fp4"
        ):
            raise Magi2GroupedMoEPolicyError(
                "Fused packed GEMM requires standard autograd, CUDA experts, and grouped execution without another packed kernel."
            )
        if int8_expert_checkpoint_lz4 and not int8_expert_checkpoint_offload:
            raise Magi2GroupedMoEPolicyError("LZ4 expert checkpoints require int8 checkpoint offload.")
        if int8_expert_checkpoint_offload and not int8_expert_checkpoint:
            raise Magi2GroupedMoEPolicyError("Int8 expert checkpoint offload requires int8 checkpointing.")
        if int8_expert_checkpoint and (
            self.expert_autograd != "segmented_recompute" or cpu_expert_max_tokens or cpu_roofline_profile is not None
        ):
            raise Magi2GroupedMoEPolicyError(
                "MAGI-2 INT8 expert checkpointing requires segmented_recompute with CUDA expert execution."
            )
        if (cpu_expert_max_tokens or cpu_roofline_profile is not None) and (
            plan.routed_gemm != "disabled" or plan.forward_backend == "scaled_mm_fp4"
            or self.expert_autograd != "segmented_recompute"
        ):
            raise Magi2GroupedMoEPolicyError(
                "Hybrid MAGI-2 experts require dequantizing grouped GEMM and segmented_recompute."
            )
        if plan.forward_backend == "scaled_mm_fp4" and (
            self.expert_autograd != "standard" or plan.routed_gemm != "disabled"
        ):
            raise Magi2GroupedMoEPolicyError(
                "Native MAGI-2 FP4 GEMM requires standard expert autograd and moe_routed_gemm='disabled'."
            )

    @staticmethod
    def _store(module: Any) -> Magi2Nf4ExpertStore:
        store = magi2_expert_store(module)
        if store is None:
            raise Magi2GroupedMoEPolicyError(
                "MAGI-2 quantized grouped execution requires packed NF4 experts "
                "on every multi-head MoE layer; this layer carries none."
            )
        if not store.is_fully_loaded():
            raise Magi2GroupedMoEPolicyError(
                "MAGI-2 packed experts are incomplete: "
                + ", ".join(MAGI2_ROUTED_EXPERT_TENSOR_NAMES)
                + " must all be quantized before a forward pass."
            )
        return store

    def inspect_expert_layout(self, module: Any) -> tuple[str, ...]:
        if self._resolved:
            return self.alignment_violations
        store = self._store(module)
        if self.fused_formats and (
            not _supports_grouped_projection(store) or store.quant_format not in self.fused_formats
        ):
            raise Magi2GroupedMoEPolicyError("Fused grouped GEMM requires a uniform packed expert format matching the selected mode.")
        if self.plan.forward_backend == "scaled_mm_fp4":
            if not isinstance(store, Magi2PackedExpertStore) or not store.has_native_fp4_layout:
                raise Magi2GroupedMoEPolicyError("Native MAGI-2 FP4 GEMM requires uniform contraction-major FP4 weights.")
            block_size = 32 if store.quant_format == "mxfp4" else 16
            if any(store.expert_weight_shape(key)[1] % block_size for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES):
                raise Magi2GroupedMoEPolicyError(f"Native MAGI-2 FP4 GEMM requires input widths divisible by {block_size}.")
        violations = magi2_grouped_mm_alignment_violations(
            w_gate=store.layout_probe("W_gate"),
            w_up=store.layout_probe("W_up"),
            w_down=store.layout_probe("W_down"),
        )
        merged = list(self._alignment or ())
        for reason in violations:
            if reason not in merged:
                merged.append(reason)
        self._alignment = tuple(merged)
        return self._alignment

    def expert_weight_dtype(self, module: Any, key: str) -> torch.dtype:
        return self._store(module).expert_weight_dtype(key)

    def project(
        self,
        module: Any,
        key: str,
        x_sorted: torch.Tensor,
        offsets: torch.Tensor,
        forward_backend: str,
        dx_backend: str,
        *, offset_table: DeviceGroupOffsetTable | None = None,
    ) -> torch.Tensor:
        store, offsets = _packed_expert_layout(self._store(module), offsets, offset_table)
        if self.fused_formats:
            forward_backend = self.fused_backend
        args = (x_sorted, offsets, store, key, forward_backend, dx_backend)
        if self.plan.moe_packed_autotune_warmup:
            return _QuantizedGroupedExpertLinear.apply(*args, offset_table, None, True)
        return (
            _QuantizedGroupedExpertLinear.apply(*args) if offset_table is None
            else _QuantizedGroupedExpertLinear.apply(*args, offset_table)
        )

    def _project_gate_up(
        self, module, x_sorted, offsets, forward_backend, dx_backend,
        *, offset_table: DeviceGroupOffsetTable | None = None,
    ):
        store, offsets = _packed_expert_layout(self._store(module), offsets, offset_table)
        if self.fused_formats:
            forward_backend = self.fused_backend
        keys = (MAGI2_FUSED_GATE_UP,) if store.has_fused_gate_up else ("W_gate", "W_up")
        extra = () if offset_table is None else (offset_table,)
        if self.plan.moe_packed_autotune_warmup:
            extra = (offset_table, None, True)
        projections = tuple(
            _QuantizedGroupedExpertLinear.apply(x_sorted, offsets, store, key, forward_backend, dx_backend, *extra)
            for key in keys
        )
        return projections[0].chunk(2, dim=-1) if store.has_fused_gate_up else projections

    def _routed_inference(
        self,
        module: Any,
        x_heads: torch.Tensor,
        topk_probs: torch.Tensor,
        topk_indices: torch.Tensor,
        *, offset_table: DeviceGroupOffsetTable | None = None,
    ) -> torch.Tensor:
        from mirai.core.moe.runtime.routed_gemm_triton import (
            routed_weighted_projection,
        )

        tokens, num_heads, d_head = map(int, x_heads.shape)
        num_experts = int(module.num_experts)
        groups = num_heads * num_experts
        device = x_heads.device
        head_axis = torch.arange(num_heads, device=device).view(num_heads, 1, 1)
        token_axis = torch.arange(tokens, device=device).view(1, tokens, 1)
        flat_experts = (topk_indices + head_axis * num_experts).reshape(-1)
        flat_experts, groups = self._physical_expert_layout(module, flat_experts, groups)
        assignment_to_row = (
            token_axis * num_heads + head_axis
        ).expand_as(topk_indices).reshape(-1)
        order = flat_experts.argsort(stable=True)
        sorted_rows = assignment_to_row.index_select(0, order)
        if offset_table is None and self.device_group_offsets:
            offset_table = build_device_group_offsets(flat_experts, groups)
        offsets = (
            offset_table.offsets if offset_table is not None
            else self._grouped_offsets(flat_experts, groups)
        )
        if offset_table is not None:
            offset_table.start_host_boundary_copy()
        x_rows = x_heads.reshape(tokens * num_heads, d_head)
        store, offsets = _packed_expert_layout(self._store(module), offsets, offset_table)
        output = x_rows.new_zeros((tokens * num_heads, d_head))
        segments = _packed_group_segments(
            offsets, max_groups=_expert_group_span(store, x_rows), routed=True,
            boundaries=_projection_boundaries(offset_table, store),
        )
        prefetch = _expert_projection_prefetch(store, x_rows)
        segments = tuple((segment, rows) for segment, rows in segments if segment.row_count)
        for index, (segment, max_group_rows) in enumerate(segments):
            local_offsets = (
                offsets[segment.group_start : segment.group_stop] - segment.row_start
            ).contiguous()
            local_rows = sorted_rows[segment.row_start : segment.row_stop].contiguous()
            start, stop = segment.group_start, segment.group_stop
            if store.has_fused_gate_up:
                with _expert_weight_lease(store, MAGI2_FUSED_GATE_UP, start, stop, x_rows) as w_gate_up:
                    if prefetch is not None:
                        prefetch("W_down", segment.group_start, segment.group_stop)
                    _observe_projection(store, x_rows)
                    gate, up = _segment_routed_projection(
                        x_rows, w_gate_up, local_offsets, gather_rows=local_rows,
                        max_group_rows=max_group_rows,
                    ).chunk(2, dim=-1)
                del w_gate_up
            else:
                with _expert_weight_lease(store, "W_gate", start, stop, x_rows) as w_gate:
                    if prefetch is not None:
                        prefetch("W_up", segment.group_start, segment.group_stop)
                    _observe_projection(store, x_rows)
                    gate = _segment_routed_projection(
                        x_rows, w_gate, local_offsets, gather_rows=local_rows,
                        max_group_rows=max_group_rows,
                    )
                del w_gate
                with _expert_weight_lease(store, "W_up", start, stop, x_rows) as w_up:
                    if prefetch is not None:
                        prefetch("W_down", segment.group_start, segment.group_stop)
                    up = _segment_routed_projection(
                        x_rows, w_up, local_offsets, gather_rows=local_rows,
                        max_group_rows=max_group_rows,
                    )
                del w_up
            hidden = _swiglu7_forward(
                gate, up, output_dtype=x_rows.dtype, backend=self.activation_backend
            )
            del gate, up
            with _expert_weight_lease(store, "W_down", start, stop, x_rows) as w_down:
                _prefetch_next_routed_segment(prefetch, segments, index, store.has_fused_gate_up)
                output.add_(
                    routed_weighted_projection(
                        hidden,
                        w_down,
                        local_offsets,
                        grouped_to_assignment=order[
                            segment.row_start : segment.row_stop
                        ].contiguous(),
                        assignment_to_token=assignment_to_row,
                        coefficients=topk_probs.reshape(-1),
                        token_rows=tokens * num_heads,
                        max_group_rows=max_group_rows,
                    )
                )
            del hidden, w_down
        return output.view(tokens, num_heads, d_head)

    def _execute_routed_chunk(
        self,
        module: Any,
        x_heads: torch.Tensor,
        topk_probs: torch.Tensor,
        topk_indices: torch.Tensor,
        *,
        chunk_tables: tuple[DeviceGroupOffsetTable, DeviceGroupOffsetTable | None] | None = None,
        token_offset: int = 0,
        total_tokens: int | None = None,
    ) -> torch.Tensor:
        pruning_observer = (
            module.get_expert_output_observer()
            if hasattr(module, "get_expert_output_observer")
            else None
        )
        if self.expert_autograd == "relay_per_expert" and pruning_observer is None:
            return self._relay_routed_chunk(module, x_heads, topk_probs, topk_indices)
        if getattr(module, "_mirai_expert_lora", None) is not None and (
            self.plan.routed_gemm != "disabled" or self.cpu_expert_max_tokens or self.cpu_roofline_profile is not None
        ):
            raise Magi2GroupedMoEPolicyError("MAGI-2 expert LoRA requires the grouped device execution path.")
        if self.plan.routed_gemm != "disabled" and not torch.is_grad_enabled() and pruning_observer is None:
            supported = (
                x_heads.device.type == "cuda"
                and x_heads.dtype == torch.bfloat16
                and probe_backend("persistent", device=x_heads.device).available
            )
            if supported:
                options = {"offset_table": chunk_tables[0]} if chunk_tables is not None else {}
                return self._routed_inference(
                    module, x_heads, topk_probs, topk_indices, **options,
                )
            if self.plan.routed_gemm == "triton":
                raise Magi2GroupedMoEPolicyError(
                    "memory.moe_routed_gemm='triton' with packed experts requires "
                    "BF16 CUDA activations and the routed Triton backend."
                )
        options: dict[str, Any] = {
            "token_offset": token_offset,
            "total_tokens": total_tokens,
        }
        if chunk_tables is not None:
            options["chunk_tables"] = chunk_tables
        return super()._execute_routed_chunk(module, x_heads, topk_probs, topk_indices, **options)

    def _relay_routed_chunk(self, module, x_heads, topk_probs, topk_indices):
        from mirai.core.models.magi2_preview.expert_lora import Magi2ExpertLoRA
        from mirai.core.moe.runtime.relay_recompute import (
            RelayAdapterState,
            relay_per_expert,
            snapshot_packed_buffers,
        )
        store = self._store(module)
        if type(store) not in {Magi2Nf4ExpertStore, Magi2PackedExpertStore}:
            raise Magi2GroupedMoEPolicyError("Relay requires a uniform packed expert store.")
        if getattr(store, "_layer_residency", None) is not None:
            raise Magi2GroupedMoEPolicyError("Relay requires permanently resident packed expert buffers.")
        if getattr(store, "_packed_range_reader", None) is not None:
            raise Magi2GroupedMoEPolicyError("Relay requires resident packed expert buffers, not a range reader.")
        if getattr(module, "_mirai_expert_alias_indices", None) is not None:
            raise Magi2GroupedMoEPolicyError("Relay does not support physical expert aliases.")
        layout, assignment_tokens = _magi2_relay_layout(module, x_heads, topk_probs, topk_indices)
        tokens, heads, width = x_heads.shape
        adapters = getattr(module, "_mirai_expert_lora", None)
        adapters = {} if adapters is None else dict(adapters.items())
        state = RelayAdapterState.capture(adapters.values(), allowed_types=(Magi2ExpertLoRA,))
        snapshot, packed = snapshot_packed_buffers(
            store,
            buffer_prefixes=("W_gate_", "W_up_", "W_down_", "learned_rotation_"),
            attributes=(
                "num_groups", "_blocksize", "_meta", "_shapes", "_dtypes", "expert_weight_access",
                "expert_dequant_chunk_size", "quant_format", "native_nvfp4_layout", "nvfp4_scale_rule",
                "expected_shapes", "fused_iq1", "rotation_mode", "rotation_group_size",
                "learned_rotation_fingerprint",
            ),
        )
        forward_backend, dx_backend = self._resolve(x_heads.device, module)
        executor = _Magi2RelayExecutor(
            snapshot, adapters, state, forward_backend, dx_backend, self.activation_backend,
        )
        output = relay_per_expert(
            x_heads.reshape(tokens * heads, width), topk_probs, layout, assignment_tokens, executor,
            trainable=state.parameters, frozen_state=packed + state.frozen_parameters + state.buffers,
            accumulate_float32=torch.are_deterministic_algorithms_enabled(),
            multiply_in_expert_dtype=not torch.are_deterministic_algorithms_enabled(),
        )
        return output.view(tokens, heads, width)

    def _packed_mlp(self, module, x, offsets, offset_table, adapters=None):
        from mirai.core.models.compressed_weights.quantization.packed_autograd import packed_grouped_swiglu

        store = self._store(module)
        if not isinstance(store, Magi2PackedExpertStore) or not store.supports_fused_packed_projection():
            raise Magi2GroupedMoEPolicyError("The packed MoE policy requires supported uniform packed experts.")
        if not x.shape[0]:
            return x
        if self._packed_island is not None and not torch.is_grad_enabled():
            if adapters is not None:
                raise Magi2GroupedMoEPolicyError("Packed compute-island capture requires expert adapters to be merged.")
            offset_table = self._boundary_table(offsets, offset_table)
            segments = _packed_group_segments(
                offsets, max_groups=_expert_group_span(store, x),
                boundaries=_projection_boundaries(offset_table, store),
            )
            return self._packed_island.run_segments(store, x, offsets, segments)

        activation_quant = self.plan.moe_activation_quant
        persistent = self.fused_backend == "triton_persistent_packed" or self.plan.moe_packed_autotune_warmup
        if (persistent and offsets.is_cuda and offsets.numel() and not self.plan.moe_packed_autotune_warmup and adapters is None
                and store.expert_weight_access == "full_dequant" and offsets.numel() <= _expert_group_span(store, x)):
            # The grid reads all group ranges on device. No CPU slice or
            # distribution decision needs the per-expert row counts here.
            active, ends = store, offsets
            segments = ((GroupedMMSegment(0, ends.numel(), 0, x.shape[0]), 0),)
        else:
            offset_table = self._boundary_table(offsets, offset_table)
            active, ends = _packed_expert_layout(store, offsets, offset_table)
            boundaries = _projection_boundaries(offset_table, active)
            if adapters is not None and boundaries is None:
                boundaries = [0, *_grouped_boundaries(ends)]
            segments = _packed_group_segments(
                ends, max_groups=_expert_group_span(active, x),
                routed=not persistent or self.plan.moe_packed_autotune_warmup, boundaries=boundaries,
            )
        group_ids = active.group_ids if isinstance(active, _ActiveExpertGroups) else None
        group_ids_list = group_ids.tolist() if group_ids is not None and adapters is not None else None
        selected = {name: set(adapter.active_expert_ids()) for name, adapter in adapters.items()} if adapters else {}
        compaction_active = False
        if adapters is not None:
            from mirai.core.training.objectives.backward_compaction import current_backward_compaction

            compaction_active = current_backward_compaction() is not None

        def activate(gate, up):
            return _swiglu7_forward(
                gate, up, output_dtype=store.expert_weight_dtype("W_down"), backend=self.activation_backend,
            )

        def activation_backward(gate, up, grad):
            return _swiglu7_backward(gate, up, grad, backend=self.activation_backend)

        tasks = None
        if persistent and ends.is_cuda and segments:
            from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import persistent_segment_tasks

            tasks = persistent_segment_tasks(ends, segments[0][0].group_stop)

        def execute(segment, max_rows):
            start, stop = segment.group_start, segment.group_stop
            local_ends = ends[start:stop] - segment.row_start if tasks is None else tasks[0][start:stop]
            seg_experts: list[tuple[int, int, int]] = []
            if adapters is not None and boundaries is not None:
                for local_group in range(start, stop):
                    r0 = boundaries[local_group] - segment.row_start
                    r1 = boundaries[local_group + 1] - segment.row_start
                    if r1 > r0:
                        expert_id = group_ids_list[local_group] if group_ids_list is not None else local_group
                        seg_experts.append((expert_id, r0, r1))
            seg_lora_indices: dict[Any, torch.Tensor] = {}
            seg_pack_cache: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}

            def project(values, key, *, transposed):
                return store.fused_packed_projection(
                    key, start, stop, values, local_ends, max_group_rows=max_rows,
                    transposed=transposed, group_ids=group_ids, persistent=persistent,
                    allow_cpu_reference=True, use_tuned=self.plan.moe_packed_autotune_warmup,
                    tile_ends=None if tasks is None else tasks[1][start:stop],
                )

            def native(values, key):
                return store.native_grouped_activation_projection(
                    key, start, stop, values, local_ends, group_ids=group_ids, activation_quant=activation_quant,
                )

            def lora(values, key):
                if key == MAGI2_FUSED_GATE_UP:
                    delta = [lora(values, name) for name in ("W_gate", "W_up")]
                    if all(value is None for value in delta):
                        return None
                    width = store.expert_weight_shape("W_gate")[2]
                    return torch.cat([
                        value if value is not None else values.new_zeros((values.shape[0], width)) for value in delta
                    ], dim=-1)
                key_selected = selected.get(key, ())
                active_selected = [item for item in seg_experts if item[0] in key_selected]
                if not active_selected:
                    return None
                adapter = adapters[key]
                total_rows = values.shape[0]
                if len(active_selected) == 1 and active_selected[0][1] == 0 and active_selected[0][2] == total_rows:
                    return adapter(values, expert_idx=active_selected[0][0])
                can_grouped = (
                    len(active_selected) > 1
                    and not compaction_active
                    and getattr(adapter, "supports_grouped_update", lambda: False)()
                    and hasattr(adapter, "prepare_grouped_update")
                )
                if can_grouped:
                    groups_tuple = tuple(eid for eid, _, _ in active_selected)
                    lengths = tuple(r1 - r0 for _, r0, r1 in active_selected)
                    count = len(active_selected)
                    stride = max(lengths)
                    total_sel_rows = sum(lengths)
                    if stride * count <= max(4 * total_sel_rows, 256):
                        covers_all = total_sel_rows == total_rows
                        uniform = all(length == stride for length in lengths)
                        if covers_all and uniform:
                            low, right, scale = adapter.prepare_grouped_update(values, groups_tuple, seg_lora_indices)
                            return (torch.bmm(low, right) * scale).flatten(0, 1)
                        pack_key = (groups_tuple, lengths, values.device)
                        cached_pack = seg_pack_cache.get(pack_key)
                        if cached_pack is None:
                            src_list: list[int] = []
                            dst_list: list[int] = []
                            for grp_idx, (_, r0, r1) in enumerate(active_selected):
                                src_list.extend(range(r0, r1))
                                base_pos = grp_idx * stride
                                dst_list.extend(range(base_pos, base_pos + (r1 - r0)))
                            cached_pack = (
                                torch.tensor(src_list, dtype=torch.int64, device="cpu").to(
                                    values.device, non_blocking=True
                                ),
                                torch.tensor(dst_list, dtype=torch.int64, device="cpu").to(
                                    values.device, non_blocking=True
                                ),
                            )
                            seg_pack_cache[pack_key] = cached_pack
                        src_indices, dst_indices = cached_pack
                        x_sel = values if covers_all else values.index_select(0, src_indices)
                        x_packed = x_sel.new_zeros((count * stride, values.shape[-1])).index_copy(0, dst_indices, x_sel)
                        low, right, scale = adapter.prepare_grouped_update(x_packed, groups_tuple, seg_lora_indices)
                        delta_packed = (torch.bmm(low, right) * scale).flatten(0, 1)
                        delta_sel = delta_packed.index_select(0, dst_indices)
                        if covers_all:
                            return delta_sel
                        return values.new_zeros((total_rows, right.shape[-1])).index_copy(0, src_indices, delta_sel)
                out_width = (
                    int(adapter.lora_b.shape[1])
                    if hasattr(adapter, "lora_b")
                    else int(store.expert_weight_shape(key)[2])
                )
                parts: list[torch.Tensor] = []
                cursor = 0
                for eid, r0, r1 in active_selected:
                    if r0 > cursor:
                        parts.append(values.new_zeros((r0 - cursor, out_width)))
                    parts.append(adapter(values[r0:r1], expert_idx=eid))
                    cursor = r1
                if cursor < total_rows:
                    parts.append(values.new_zeros((total_rows - cursor, out_width)))
                return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

            if activation_quant != "none" and adapters is None and torch.is_inference_mode_enabled():
                from mirai.core.models.compressed_weights.quantization.packed_autograd import PackedGroupedSwiGLU

                rows = x[segment.row_start:segment.row_stop]
                gate, up = PackedGroupedSwiGLU.gates(
                    rows, MAGI2_FUSED_GATE_UP if store.has_fused_gate_up else None, native,
                )
                return native(activate(gate, up), "W_down")

            return packed_grouped_swiglu(
                x[segment.row_start:segment.row_stop], local_ends, project,
                gate_up_key=MAGI2_FUSED_GATE_UP if store.has_fused_gate_up else None,
                activation=activate, activation_backward=activation_backward,
                segmented_recompute=self.expert_autograd == "segmented_recompute",
                lora_fn=lora if adapters is not None else None,
                forward_fn=native if activation_quant != "none" else None,
            )

        return torch.cat([execute(segment, maximum) for segment, maximum in segments if segment.row_count])

    def branch_features(
        self,
        module: Any,
        x_heads: torch.Tensor,
        sorted_rows: torch.Tensor,
        offsets: torch.Tensor,
        forward_backend: str,
        dx_backend: str,
        *, offset_table: DeviceGroupOffsetTable | None = None,
    ) -> torch.Tensor:
        adapters = getattr(module, "_mirai_expert_lora", None)
        if self._paged_graph_provider is not None:
            if adapters is not None or getattr(module, "_mirai_expert_alias_indices", None) is not None:
                raise Magi2GroupedMoEPolicyError("Paged MAGI graphs do not support expert adapters or aliases.")
            if torch.is_grad_enabled() or not x_heads.is_cuda or x_heads.device != self._paged_graph_provider.device:
                raise Magi2GroupedMoEPolicyError("Paged MAGI graphs require no-grad CUDA execution outside another capture.")
            with torch.cuda.device(x_heads.device):
                if torch.cuda.is_current_stream_capturing():
                    raise Magi2GroupedMoEPolicyError("Paged MAGI graphs cannot run inside another CUDA capture.")
            store = self._store(module)
            if (
                not isinstance(store, Magi2PackedExpertStore) or store.quant_format not in self.fused_formats
                or not store.supports_fused_packed_projection()
            ):
                raise Magi2GroupedMoEPolicyError("Paged MAGI graphs require the selected uniform packed format.")
            if not sorted_rows.numel():
                return x_heads.new_empty((0, x_heads.shape[-1]))
            x_sorted = x_heads.reshape(-1, x_heads.shape[-1]).index_select(0, sorted_rows)
            return self._paged_graph_provider.run(store, x_sorted, offsets)
        if offset_table is None and offsets.is_cuda and adapters is None:
            store = magi2_expert_store(module)
            if getattr(store, "_packed_range_reader", None) is not None and (
                store.expert_weight_access == "active_group_dequant"
                or (not self._packed_autograd and "bmm" in (forward_backend, dx_backend))
            ):
                offset_table = DeviceGroupOffsetTable.from_offsets(offsets)
                offset_table.start_host_boundary_copy()
        if self._packed_autograd or (
            self._packed_island is not None and not torch.is_grad_enabled()
        ):
            x_sorted = x_heads.flatten(0, 1).index_select(0, sorted_rows)
            return self._packed_mlp(module, x_sorted, offsets, offset_table, adapters)
        offset_table = self._boundary_table(offsets, offset_table)
        if adapters is not None:
            if self.fused_formats:
                forward_backend = self.fused_backend
            return self._expert_lora_features(
                module, x_heads, sorted_rows, offsets, forward_backend, dx_backend, adapters,
                offset_table=offset_table,
            )
        if (
            self._packed_graph_cache is not None and x_heads.is_cuda and sorted_rows.numel()
            and not torch.is_grad_enabled() and not torch.cuda.is_current_stream_capturing()
        ):
            store = self._store(module)
            weights = store.resident_graph_weights(x_heads.device) if isinstance(store, Magi2PackedExpertStore) else ()
            if weights:
                x_sorted = x_heads.reshape(-1, x_heads.shape[-1]).index_select(0, sorted_rows)

                def execute(rows, ends):
                    def project(key, values):
                        return _QuantizedGroupedExpertLinear.apply(values, ends, store, key, self.fused_backend, dx_backend)

                    gate = project("W_gate", rows)
                    up = project("W_up", rows)
                    hidden = _ConfiguredSwiGlu7.apply(
                        gate, up, store.expert_weight_dtype("W_down"), self.activation_backend,
                    )
                    return project("W_down", hidden)

                from mirai.core.models.compressed_weights.packed.packed_trace import recording_packed_graph, trace_graph_mlp

                with recording_packed_graph():
                    result = self._packed_graph_cache.run(x_sorted, offsets, weights, execute)
                trace_graph_mlp(
                    store, 0, offsets.numel(), x_sorted.dtype, ends=offsets,
                    bucket=1 << (x_sorted.shape[0] - 1).bit_length(),
                )
                return result
        if self.fused_formats or forward_backend == "scaled_mm_fp4":
            return super().branch_features(
                module, x_heads, sorted_rows, offsets, forward_backend, dx_backend, offset_table=offset_table,
            )
        if self.plan.routed_gemm != "disabled":
            supported = (
                x_heads.device.type == "cuda"
                and x_heads.dtype == torch.bfloat16
                and probe_backend("persistent", device=x_heads.device).available
            )
            if supported:
                tokens = int(x_heads.shape[0])
                num_heads = int(x_heads.shape[1])
                d_head = int(x_heads.shape[2])
                store, offsets = _packed_expert_layout(self._store(module), offsets, offset_table)
                return self._segmented_expert_apply(
                    _SegmentedRoutedQuantizedExpertMlp,
                    x_heads.reshape(tokens * num_heads, d_head),
                    offsets,
                    sorted_rows,
                    store,
                    self.activation_backend,
                    _projection_boundaries(offset_table, store),
                )
            if self.plan.routed_gemm == "triton":
                raise Magi2GroupedMoEPolicyError(
                    "memory.moe_routed_gemm='triton' with packed experts requires "
                    "BF16 CUDA activations and the routed Triton backend."
                )
        if torch.is_grad_enabled() and self.expert_autograd == "standard":
            return super().branch_features(
                module,
                x_heads,
                sorted_rows,
                offsets,
                forward_backend,
                dx_backend,
                offset_table=offset_table,
            )
        tokens = int(x_heads.shape[0])
        num_heads = int(x_heads.shape[1])
        d_head = int(x_heads.shape[2])
        x_rows = x_heads.reshape(tokens * num_heads, d_head)
        if self.cpu_roofline_profile is not None and x_heads.device.type != "cuda":
            raise Magi2GroupedMoEPolicyError("Heterogeneous expert scheduling requires CUDA execution.")
        if (self.cpu_expert_max_tokens or self.cpu_roofline_profile is not None) and x_heads.device.type == "cuda":
            x_sorted = x_rows.index_select(0, sorted_rows)
            store = self._store(module)
            if self.cpu_roofline_profile is not None:
                import platform

                profile = self.cpu_roofline_profile
                if type(store) not in {Magi2Nf4ExpertStore, Magi2PackedExpertStore}:
                    raise Magi2GroupedMoEPolicyError("Heterogeneous expert scheduling requires a uniform packed store.")
                if x_heads.dtype != torch.bfloat16 or forward_backend != "bmm":
                    raise Magi2GroupedMoEPolicyError("Heterogeneous expert profiles require BF16 inputs and the bmm backend.")
                identity = (torch.cuda.get_device_name(x_heads.device), platform.processor() or platform.machine(),
                            store.quant_format, "avx512_fp8" if self.cpu_fp8 is not None and self.cpu_fp8.available
                            else "torch_bf16", torch.get_num_threads(),
                            tuple(store.expert_weight_shape(key)[1:] for key in ("W_gate", "W_up", "W_down")))
                expected = (profile.gpu_name, profile.cpu_name, profile.expert_format,
                            profile.cpu_backend, profile.cpu_threads, profile.projection_shapes)
                if identity != expected:
                    raise Magi2GroupedMoEPolicyError("Heterogeneous expert profile does not match the execution hardware or expert layout.")
                if profile.expert_format == "fp8":
                    expected_bytes = sum(
                        rows * columns + ((rows + 127) // 128) * ((columns + 127) // 128) * 4
                        for rows, columns in profile.projection_shapes
                    )
                    if profile.expert_bytes != expected_bytes:
                        raise Magi2GroupedMoEPolicyError("Heterogeneous FP8 profile packed byte count does not match the expert layout.")
            return _hybrid_expert_features(
                x_sorted, offsets, store, cpu_max_tokens=self.cpu_expert_max_tokens,
                forward_backend=forward_backend, dx_backend=dx_backend, activation_backend=self.activation_backend,
                roofline_profile=self.cpu_roofline_profile,
                cpu_fp8=self.cpu_fp8,
                offset_table=offset_table,
            )
        store, offsets = _packed_expert_layout(self._store(module), offsets, offset_table)
        boundaries = _projection_boundaries(offset_table, store)
        if torch.is_grad_enabled():
            return self._segmented_expert_apply(
                _SegmentedQuantizedExpertMlp,
                x_rows,
                offsets,
                store,
                forward_backend,
                dx_backend,
                self.activation_backend,
                boundaries,
                sorted_rows,
            )
        x_sorted = x_rows.index_select(0, sorted_rows)
        return run_segmented_grouped_expert_mlp(
            x_sorted,
            offsets,
            pair_kernel=_use_pair_kernel(store, x_sorted, self.activation_backend),
            schedule_store=store,
            boundaries=boundaries[1:] if boundaries is not None else None,
            materialize=lambda key, start, stop: store.materialize_segment(
                key, start, stop, dtype=x_sorted.dtype, device=x_sorted.device
            ),
            backend=forward_backend,
            max_groups=_expert_group_span(store, x_sorted),
            output_columns=d_head,
            activation_backend=self.activation_backend,
            fused_gate_up=store.has_fused_gate_up,
            prefetch=_expert_projection_prefetch(store, x_sorted),
            borrow=lambda key, start, stop: _expert_weight_lease(store, key, start, stop, x_sorted),
        )

    def _segmented_expert_apply(self, operation, *args):
        if self.int8_expert_checkpoint and torch.is_grad_enabled():
            from mirai.core.training.residency.activation_compression import int8_saved_rows_context

            with int8_saved_rows_context(
                offload=self.int8_expert_checkpoint_offload, lz4=self.int8_expert_checkpoint_lz4,
                bitpack=self.int8_expert_checkpoint_bitpack,
            ):
                return operation.apply(*args)
        return operation.apply(*args)

    def _expert_lora_features(
        self, module, x_heads, sorted_rows, offsets, forward_backend, dx_backend, adapters,
        *, offset_table: DeviceGroupOffsetTable | None = None,
    ):
        from contextlib import nullcontext
        from torch.utils.checkpoint import checkpoint

        from mirai.core.training.residency.activation_compression import int8_saved_rows_context

        if self.plan.routed_gemm != "disabled" or self.cpu_expert_max_tokens or self.cpu_roofline_profile is not None:
            raise Magi2GroupedMoEPolicyError("MAGI-2 expert LoRA requires the grouped device execution path.")
        store = self._store(module)
        selected = {key: set(adapter.active_expert_ids()) for key, adapter in adapters.items()}
        if self.expert_lora_overlap and not store.packed_prefetch_enabled:
            raise Magi2GroupedMoEPolicyError("MAGI-2 expert_lora_overlap requires packed stream prefetch.")
        rows = x_heads.flatten(0, 1).index_select(0, sorted_rows)
        boundaries = offset_table.host_boundaries() if offset_table is not None else [0, *_grouped_boundaries(offsets)]
        limit = self.expert_lora_group_size
        if limit:
            from mirai.core.training.objectives.backward_compaction import current_backward_compaction

            if current_backward_compaction() is not None or not all(
                getattr(adapter, "supports_grouped_update", lambda: False)() for adapter in adapters.values()
            ):
                limit = 0
        runs = list(_lora_runs(boundaries, selected, limit, self.expert_lora_padding_percent))
        if not runs:
            return rows.new_empty((0, rows.shape[-1]))
        if (
            not self.expert_lora_overlap
            and not self.expert_lora_fused_add
            and self.expert_autograd == "standard"
            and torch.is_grad_enabled()
            and rows.requires_grad
            and len(runs) > 1
        ):
            active_groups = [g for groups, _, _ in runs for g in groups]
            active_ends = tuple(boundaries[g + 1] for g in active_groups)
            active_store = _ActiveExpertGroups(store, torch.tensor(active_groups, device="cpu"))
            active_offsets = torch.tensor(active_ends, device="cpu", dtype=offsets.dtype).to(
                offsets.device, non_blocking=True,
            )
            prepared_runs = []
            for groups, start, stop in runs:
                if not any(groups[0] in ids for ids in selected.values()):
                    continue
                count = len(groups)
                if count == 1:
                    prepared_runs.append((groups, start, stop, stop - start, None, None))
                    continue
                stride = max(boundaries[g + 1] - boundaries[g] for g in groups)
                positions = None
                if stride * count != stop - start:
                    ends = tuple(boundaries[g + 1] - start for g in groups)
                    local_offsets = torch.tensor(ends, device="cpu", dtype=offsets.dtype).to(
                        offsets.device, non_blocking=True,
                    )
                    row = torch.arange(stop - start, device=rows.device)
                    group = torch.bucketize(row, local_offsets, right=True)
                    starts = torch.nn.functional.pad(local_offsets[:-1], (1, 0))
                    positions = group * stride + row - starts.index_select(0, group)
                prepared_runs.append((groups, start, stop, stride, positions, {}))

            def project_batched(key, x):
                base = _QuantizedGroupedExpertLinear.apply(
                    x, active_offsets, active_store, key, forward_backend, dx_backend,
                    None, active_ends, self.plan.moe_packed_autotune_warmup,
                )
                key_selected = selected[key]
                segments = []
                split_sizes = []
                cursor = 0
                for groups, start, stop, stride, positions, indices in prepared_runs:
                    if groups[0] not in key_selected:
                        continue
                    if start > cursor:
                        segments.append(None)
                        split_sizes.append(start - cursor)
                    segments.append((groups, stride, positions, indices))
                    split_sizes.append(stop - start)
                    cursor = stop
                if not segments:
                    return base
                total_rows = base.shape[0]
                if cursor < total_rows:
                    segments.append(None)
                    split_sizes.append(total_rows - cursor)
                if len(split_sizes) == 1:
                    x_slices = (x,)
                    base_slices = (base,)
                else:
                    x_slices = torch.split(x, split_sizes, dim=0)
                    base_slices = torch.split(base, split_sizes, dim=0)
                parts = []
                for segment, x_slice, base_slice in zip(segments, x_slices, base_slices, strict=True):
                    if segment is None:
                        parts.append(base_slice)
                        continue
                    groups, stride, positions, indices = segment
                    if len(groups) == 1:
                        parts.append(base_slice + adapters[key](x_slice, expert_idx=groups[0]))
                    else:
                        count = len(groups)
                        x_packed = (
                            x_slice if positions is None
                            else x_slice.new_zeros((count * stride, x_slice.shape[-1])).index_copy_(0, positions, x_slice)
                        )
                        low, right, scale = adapters[key].prepare_grouped_update(x_packed, groups, indices)
                        base_packed = (
                            base_slice if positions is None
                            else base_slice.new_zeros((count * stride, base_slice.shape[-1])).index_copy_(0, positions, base_slice)
                        ).view(count, stride, base_slice.shape[-1])
                        updated = torch.baddbmm(base_packed, low, right, alpha=scale).flatten(0, 1)
                        parts.append(updated if positions is None else updated.index_select(0, positions))
                return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

            gate, up = project_batched("W_gate", rows), project_batched("W_up", rows)
            hidden = _ConfiguredSwiGlu7.apply(
                gate, up, store.expert_weight_dtype("W_down"), self.activation_backend,
            )
            return project_batched("W_down", hidden)
        outputs = []
        for groups, start, stop in runs:
            subset = _ActiveExpertGroups(store, torch.tensor(groups, device="cpu"))
            width = stop - start if len(groups) == 1 else max(boundaries[g + 1] - boundaries[g] for g in groups)
            ragged = width * len(groups) != stop - start
            if ragged:
                ends = tuple(boundaries[g + 1] - start for g in groups)
                local_offsets = torch.tensor(ends, device="cpu", dtype=offsets.dtype).to(offsets.device, non_blocking=True)
                local_rows = ends
            else:
                local_offsets = (
                    torch.full((1,), width, device=offsets.device, dtype=offsets.dtype)
                    if len(groups) == 1
                    else torch.arange(width, stop - start + 1, width, device=offsets.device, dtype=offsets.dtype)
                )
                local_rows = width

            def execute(value, experts=groups, active_store=subset, bounds=local_offsets, spans=local_rows, stride=width):
                expert = experts[0]
                count = len(experts)
                indices = {} if count > 1 else None
                positions = None
                if isinstance(spans, tuple) and any(expert in ids for ids in selected.values()):
                    # The frozen weights always see the original unpadded routes.
                    row = torch.arange(value.shape[0], device=value.device)
                    group = torch.bucketize(row, bounds, right=True)
                    starts = torch.nn.functional.pad(bounds[:-1], (1, 0))
                    positions = group * stride + row - starts.index_select(0, group)

                def pack(tensor):
                    if positions is None:
                        return tensor
                    return tensor.new_zeros((count * stride, tensor.shape[-1])).index_copy_(0, positions, tensor)

                def project(key, x):
                    delta = None
                    on_start = None

                    def adapter_projection():
                        if count > 1:
                            return adapters[key].prepare_grouped_update(pack(x), experts, indices)
                        return adapters[key](x, expert_idx=expert)

                    if self.expert_lora_overlap and expert in selected[key]:
                        # Create the base autograd node first to preserve dX accumulation
                        # order. Build the independent adapter graph during the read,
                        # restoring the caller's grad mode inside custom forward.
                        first = min(count, _expert_group_span(active_store, x)) if count > 1 else 1
                        active_store.prefetch_segment(key, 0, first, device=x.device, dtype=x.dtype)
                        grad_enabled = torch.is_grad_enabled()

                        def on_start():
                            nonlocal delta
                            with torch.set_grad_enabled(grad_enabled):
                                delta = adapter_projection()

                    if self.expert_lora_fused_add and count > 1 and expert in selected[key] and adapters[key].rank <= 256:
                        low, right, scale = adapter_projection()
                        return _QuantizedGroupedExpertLinear.apply(
                            x, bounds, active_store, key, forward_backend, dx_backend, None, spans,
                            self.plan.moe_packed_autotune_warmup, None, low, right, scale, positions,
                        )
                    result = _QuantizedGroupedExpertLinear.apply(
                        x, bounds, active_store, key, forward_backend, dx_backend,
                        None, spans,
                        self.plan.moe_packed_autotune_warmup, on_start,
                    )
                    if expert not in selected[key]:
                        return result
                    if delta is None:
                        delta = adapter_projection()
                    if count == 1:
                        return result + delta
                    low, right, scale = delta
                    base = pack(result).view(count, stride, result.shape[-1])
                    updated = torch.baddbmm(base, low, right, alpha=scale).flatten(0, 1)
                    return updated if positions is None else updated.index_select(0, positions)

                gate, up = project("W_gate", value), project("W_up", value)
                hidden = _ConfiguredSwiGlu7.apply(
                    gate, up, store.expert_weight_dtype("W_down"), self.activation_backend,
                )
                return project("W_down", hidden)

            group_rows = rows[start:stop]
            if torch.is_grad_enabled() and self.expert_autograd == "segmented_recompute":
                if self.shared_expert_overlap and not outputs:
                    first = min(len(groups), _expert_group_span(subset, group_rows))
                    overlap_before_expert_checkpoint(store, groups[:first], group_rows.device)
                context = (
                    int8_saved_rows_context(
                        offload=self.int8_expert_checkpoint_offload, lz4=self.int8_expert_checkpoint_lz4,
                        bitpack=self.int8_expert_checkpoint_bitpack,
                    )
                    if self.int8_expert_checkpoint else nullcontext()
                )
                with context:
                    outputs.append(checkpoint(execute, group_rows, use_reentrant=False))
            else:
                outputs.append(execute(group_rows))
        return torch.cat(outputs, dim=0) if outputs else rows.new_empty((0, rows.shape[-1]))


# The only MoEOptimizationPolicy fields MAGI-2 grouped execution reads. Every
# other field must still hold its dataclass default, so a field added to the
# generic policy fails closed here instead of being silently ignored.
_CONSUMED_POLICY_FIELDS = frozenset(
    {
        "kernel_backend",
        "moe_gemm_backend",
        "moe_gemm_backend_forward",
        "moe_gemm_backend_dx",
        "moe_activation_backend",
        "moe_expert_autograd",
        "moe_routed_gemm",
        "moe_routed_gemm_tuning",
        "moe_routed_gemm_cache_path",
        "moe_routed_gemm_architecture",
        "router_quantization",
    }
)

# Fields that additionally acquire a consumer once the routed experts are stored
# in a packed format: the access policy and its chunk size select the
# dequantization granularity, and the on-load flag selects the streaming
# quantized checkpoint path.
_QUANTIZED_CONSUMED_POLICY_FIELDS = _CONSUMED_POLICY_FIELDS | frozenset(
    {
        "frozen_weight_backward_precision",
        "expert_weight_access",
        "expert_dequant_chunk_size",
        "quantize_experts_on_load",
        "moe_expert_autograd",
        "moe_packed_backward",
        "moe_activation_quant",
        "moe_packed_autotune_warmup",
        "moe_capture_packed_compute_island",
        "moe_packed_graph_ring_depth",
    }
)

# Non-default values that request no behavior at all for this family.
_INERT_POLICY_VALUES: dict[str, tuple[Any, ...]] = {
    "expert_weight_access": ("disabled",),
    "moe_gemm_backend_dw": ("auto",),
}

# Alias-tolerant comparison: a duck-typed policy may carry an unnormalized
# spelling of a value that the dataclass would canonicalize on construction.
_POLICY_FIELD_NORMALIZERS: dict[str, Callable[[Any], Any]] = {
    "expert_weight_access": normalize_expert_weight_access_policy,
    "router_quantization": normalize_router_quantization_policy,
    "packed_state_preload": normalize_packed_state_preload,
    "packed_stream_backend": normalize_packed_stream_backend,
    "moe_dispatch": normalize_moe_dispatch_mode,
    "moe_dispatch_preprocess": normalize_moe_dispatch_preprocess,
    "moe_gemm_backend_dw": normalize_moe_gemm_role_backend,
}

_POLICY_FIELD_NOTES: dict[str, str] = {
    "expert_weight_access": (
        "This family keeps native BF16 experts unless "
        "memory.frozen_weight_quantization='nf4' packs them."
    ),
    "expert_dequant_chunk_size": (
        "Chunked expert access exists only for packed experts; set "
        "memory.frozen_weight_quantization='nf4'."
    ),
    "quantize_experts_on_load": (
        "On-load expert quantization requires memory.frozen_weight_quantization='nf4'."
    ),
    "expert_device_cache_gib": (
        "Packed MAGI-2 experts are layer-resident state moved by the block "
        "residency subsystem, not per-expert operands streamed on demand, so "
        "they have no second byte-bounded device cache. Use "
        "training.blocks_to_swap to choose how much of the packed model stays "
        "device-resident."
    ),
    "device_residency_budget_gib": (
        "This family has no independent expert-residency owner to account against a shared ceiling."
    ),
    "moe_dispatch": "This family owns its routed dispatch.",
    "moe_dispatch_preprocess": "This family owns its routed dispatch.",
    "moe_gemm_backend_dw": (
        "Grouped execution keeps expert weights frozen, so the weight-gradient "
        "GEMM has no consumer."
    ),
}


def _reject_unconsumed_policy_fields(
    policy: Any, *, quantized_experts: bool = False, packed_stream_bound: bool = False,
) -> None:
    """Raise for any policy field MAGI-2 neither consumes nor leaves at default.

    The consumed set is a function of the storage format: three fields acquire a
    consumer only once the routed experts are packed, and stay rejected while
    the family runs native BF16 experts.
    """
    consumed = _QUANTIZED_CONSUMED_POLICY_FIELDS if quantized_experts else _CONSUMED_POLICY_FIELDS
    if quantized_experts and packed_stream_bound:
        consumed = consumed | {
            "packed_state_preload",
            "packed_stream_cache_gib",
            "packed_stream_backend",
            "packed_stream_prefetch_depth",
            "expert_cpu_offload_policy",
            "expert_cpu_roofline_profile_path",
            "expert_cpu_fp8_library_path",
        }
    defaults = MoEOptimizationPolicy()
    for field in fields(MoEOptimizationPolicy):
        if field.name in consumed:
            continue
        default = getattr(defaults, field.name)
        value = getattr(policy, field.name, default)
        normalizer = _POLICY_FIELD_NORMALIZERS.get(field.name)
        if normalizer is not None:
            value = normalizer(value)
        if value == default or value in _INERT_POLICY_VALUES.get(field.name, ()):
            continue
        note = _POLICY_FIELD_NOTES.get(field.name, "")
        raise Magi2GroupedMoEPolicyError(
            f"MAGI-2 Preview does not implement memory.{field.name}: got "
            f"{value!r}, this family requires its default {default!r}."
            + (f" {note}" if note else "")
        )


def resolve_magi2_moe_execution(
    policy: Any, *, quantized_experts: bool = False, packed_stream_bound: bool = False,
) -> Magi2GroupedMoEPlan | None:
    """Validate a MoE optimization policy and return the grouped plan, if any.

    Returns ``None`` for the default kernel backends, which keep the vendored
    reference execution. Every policy field MAGI-2 cannot honor raises.

    Packed experts have no dense ``W_gate``/``W_up``/``W_down`` for the vendored
    reference loop to read, so ``auto`` resolves to grouped execution instead of
    leaving the reference path in place, and an explicit ``torch`` is rejected
    rather than silently reinterpreted.
    """
    kernel_backend = str(getattr(policy, "kernel_backend", "auto"))
    if kernel_backend not in _GROUPED_KERNEL_BACKENDS + _DEFAULT_KERNEL_BACKENDS:
        raise Magi2GroupedMoEPolicyError(
            "MAGI-2 Preview supports memory.moe_kernel_backend='auto', 'torch', "
            f"or 'grouped'; got '{kernel_backend}'."
        )
    _reject_unconsumed_policy_fields(
        policy, quantized_experts=quantized_experts, packed_stream_bound=packed_stream_bound,
    )
    expert_autograd = str(getattr(policy, "moe_expert_autograd", "standard"))
    if not quantized_experts and expert_autograd not in {"standard", "relay_per_expert"}:
        raise Magi2GroupedMoEPolicyError(
            f"Dense MAGI-2 does not support memory.moe_expert_autograd={expert_autograd!r}."
        )
    if quantized_experts and kernel_backend == "torch":
        raise Magi2GroupedMoEPolicyError(
            "memory.moe_kernel_backend='torch' selects the vendored per-expert "
            "reference loop, which reads the dense W_gate/W_up/W_down tensors "
            "that memory.frozen_weight_quantization='nf4' replaces with packed "
            "storage. Use 'auto' or 'grouped'."
        )
    routed_gemm = normalize_routed_gemm_mode(
        getattr(policy, "moe_routed_gemm", "disabled")
    )
    if (
        kernel_backend in _DEFAULT_KERNEL_BACKENDS
        and not quantized_experts
        and routed_gemm == "disabled"
        and expert_autograd == "standard"
    ):
        return None
    main = normalize_moe_gemm_backend(getattr(policy, "moe_gemm_backend", "auto"))
    forward = normalize_moe_gemm_role_backend(getattr(policy, "moe_gemm_backend_forward", ""))
    dx = normalize_moe_gemm_role_backend(getattr(policy, "moe_gemm_backend_dx", ""))
    if (forward or main) == "scaled_mm_fp4" and not quantized_experts:
        raise Magi2GroupedMoEPolicyError("Native MAGI-2 FP4 GEMM requires packed experts.")
    if (dx or main) in {"w4a16_triton", "sm120_fp8_dx", "sm120_nvfp4_dx"} and not quantized_experts:
        raise Magi2GroupedMoEPolicyError(
            f"MAGI-2 memory.moe_gemm_backend_dx={dx or main!r} requires packed quantized experts."
        )
    return Magi2GroupedMoEPlan(
        forward_backend=forward or main,
        dx_backend=dx or main,
        routed_gemm=routed_gemm,
        moe_packed_backward=getattr(policy, "moe_packed_backward", "reference"),
        moe_activation_quant=getattr(policy, "moe_activation_quant", "none"),
        moe_packed_autotune_warmup=getattr(policy, "moe_packed_autotune_warmup", False),
        moe_capture_packed_compute_island=getattr(policy, "moe_capture_packed_compute_island", False),
        moe_packed_graph_ring_depth=getattr(policy, "moe_packed_graph_ring_depth", 1),
    )


def validate_grouped_moe_backend_support(
    plan: Magi2GroupedMoEPlan, *, device: torch.device | None = None
) -> None:
    """Reject a grouped plan this environment cannot run, before model execution.

    Weight residency places the transformer after the MoE policy is configured,
    so a non-CUDA ``device`` means the execution device is not yet knowable: only
    the torch build capability is decided here and the per-device architecture
    gate stays with :meth:`Magi2GroupedMoEBackend._resolve`. The operand stride
    precondition needs the expert tensors and is decided by
    :meth:`Magi2GroupedMoEBackend.inspect_expert_layout` at attach time.
    """
    probe_device = device if device is not None and device.type == "cuda" else None
    if plan.moe_activation_quant != "none":
        from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import probe_sm120_native_fp4_support

        native = probe_sm120_native_fp4_support(probe_device)
        if plan.moe_activation_quant not in native.supported_activation_quants:
            raise Magi2GroupedMoEPolicyError(
                native.reason or f"No sm_120a PTX provider for {plan.moe_activation_quant}."
            )
    for role, requested in (
        ("forward", plan.forward_backend),
        ("dx", plan.dx_backend),
    ):
        if requested == "auto":
            continue
        if requested == "torch_grouped" and grouped_mm_op() is None:
            raise Magi2GroupedMoEPolicyError(
                "memory.moe_gemm_backend (or its "
                f"'{role}' role override) selected 'torch_grouped', which this "
                "torch build does not provide for MAGI-2 grouped MoE execution."
            )
        if probe_device is None:
            continue
        probe = probe_backend(requested, device=probe_device)
        if not probe.available:
            raise Magi2GroupedMoEPolicyError(
                f"memory.moe_gemm_backend (or its '{role}' role override) "
                f"selected '{requested}', which is unavailable for MAGI-2 "
                f"grouped MoE execution on {probe_device}: {probe.reason}."
            )


def attach_grouped_moe_backend(transformer: Any, backend: Magi2GroupedMoEBackend | None) -> int:
    """Bind (or clear) the grouped execution seam on every vendored MoE module."""
    from .quantized_experts import overlap_shared_experts
    from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE

    attached = 0
    for module in transformer.modules():
        if isinstance(module, CoreMultiHeadMoE):
            if backend is not None:
                backend.inspect_expert_layout(module)
            if getattr(backend, "shared_expert_overlap", False) and getattr(transformer, "_mirai_layer_residency", None) is None:
                store = magi2_expert_store(module)
                view = getattr(store, "_packed_range_reader", None)
                if not isinstance(view, PackedExpertRangeView) or not view.prefetch_enabled:
                    raise Magi2GroupedMoEPolicyError("shared_expert_overlap requires packed stream prefetch.")
                module._mirai_shared_overlap = overlap_shared_experts
            elif hasattr(module, "_mirai_shared_overlap"):
                del module._mirai_shared_overlap
            module._mirai_moe_kernel_backend = backend
            attached += 1
    if backend is not None and attached == 0:
        raise Magi2GroupedMoEPolicyError(
            "memory.moe_kernel_backend='grouped' matched no MAGI-2 multi-head MoE "
            "layer in this model."
        )
    if backend is not None:
        backend.validate_explicit_alignment()
    return attached
