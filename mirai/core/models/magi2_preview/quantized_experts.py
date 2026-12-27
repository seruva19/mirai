"""Frozen NF4 storage for MAGI-2 multi-head sparse-MoE routed experts.

The vendored ``CoreMultiHeadMoE`` (``mirai/vendors/magi2_preview/model/
magi2_preview.py``, SandAI, Apache-2.0) owns three packed BF16 parameters per
MoE layer: ``W_gate``/``W_up`` of shape ``[groups, d_head, d_expert]`` and
``W_down`` of shape ``[groups, d_expert, d_head]``, where ``groups`` is the
flattened ``head * num_experts + expert`` axis. Only those three tensors are
quantized here; the router projection, the expert bias, the shared experts, the
hyper-connection state, and every norm keep their released dtype.

Storage layout mirrors the shared grouped-expert NF4 contract in
``mirai/core/models/compressed_weights``: one NF4 quantization per group,
stacked along the group axis, with the two codebooks shared across groups.
Keeping the group axis addressable is what lets a contiguous group range be
dequantized on its own, which is the unit the grouped execution seam consumes.

Frozen weights never enter autograd: every dequantization runs under
``torch.no_grad`` and produces a transient buffer that its caller drops. The
backward pass re-materializes the same segment from the same packed payload
rather than retaining a dense copy.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
import re
from math import prod
from typing import TYPE_CHECKING, Callable, Iterator, Mapping, Sequence

import torch
from torch import nn

if TYPE_CHECKING:
    from mirai.core.models.compressed_weights.packed.layer_residency import PackedLayerPingPongResidency

from mirai.core.models.compressed_weights.packed.fixed_cuda_arena import (
    current_scoped_weight_borrow_scope,
    guard_scoped_saved_tensors,
    is_scoped_weight_borrow_active,
)
from mirai.core.models.compressed_weights.packed.packed_trace import trace_expert_decode
from mirai.core.models.compressed_weights.quantization.peak_quant import (
    PEAK_BITS, pack_peak, unpack_peak, validate_peak,
)
from mirai.core.models.compressed_weights.quantization.blockwise_fp8 import (
    BlockwiseFP8Meta,
    dequantize_blockwise_fp8_weight,
    quantize_blockwise_fp8_weight,
    validate_blockwise_fp8_payload,
)
from mirai.core.models.compressed_weights.quantization.gguf_quant import (
    dequantize_gguf,
    gguf_num_superblocks,
    quantize_gguf,
    validate_gguf_blocks,
)
from mirai.core.models.compressed_weights.quantization.int4_quant import (
    dequantize_int4,
    quantize_int4,
    validate_int4_layout,
)
from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    MicroscalingMeta,
    dequantize_microscaling,
    quantize_microscaling,
    validate_microscaling_layout,
    validate_microscaling_payload,
)

from mirai.core.models.compressed_weights.quantization.quant import (
    NF4_BLOCKSIZE,
    _Nf4Meta,
    _nf4_dequantize,
    _nf4_quantize_2d,
    nf4_dequantize_stack,
    nf4_stack_dequant_supported,
)
from mirai.core.moe.runtime.specs import normalize_expert_weight_access_policy


# The three routed tensors of one vendored MoE layer, with the expert-MLP role
# each one plays. ``W_gate``/``W_up`` feed the swiglu7 gated product and
# ``W_down`` projects back onto ``d_head``.
MAGI2_ROUTED_EXPERT_TENSORS: tuple[tuple[str, str], ...] = (
    ("W_gate", "gate"),
    ("W_up", "up"),
    ("W_down", "down"),
)
MAGI2_ROUTED_EXPERT_TENSOR_NAMES: tuple[str, ...] = tuple(
    name for name, _role in MAGI2_ROUTED_EXPERT_TENSORS
)

# Child-module name the store is attached under on a vendored MoE layer.
MAGI2_NF4_STORE_ATTR = "mirai_nf4_experts"
_pending_shared = ContextVar("magi2_pending_shared", default=None)


def overlap_shared_experts(layer, moe_input, norm_output, dispatcher):
    """Run the shared branch exactly once, falling back when no fields are borrowed."""
    store = magi2_expert_store(layer.moe_mlp)
    grad = torch.is_grad_enabled()
    shared = None

    def compute():
        nonlocal shared
        # The field borrow can occur inside the no-grad forward of an
        # autograd.Function. Preserve the enclosing layer's autograd mode.
        with torch.set_grad_enabled(grad):
            shared = layer._shared_expert_forward(norm_output, dispatcher)

    token = _pending_shared.set((store, compute))
    try:
        routed = layer.moe_mlp(moe_input)
    finally:
        _pending_shared.reset(token)
    routed = layer.merge_linear(routed)
    if shared is None:
        compute()
    return routed + shared


def _submit_before_shared(store, reader, fields, ids, device):
    pending = _pending_shared.get()
    if pending is None or pending[0] is not store:
        return
    _pending_shared.set(None)
    reader.prefetch_packed_fields(fields, ids, device=device)
    pending[1]()


def overlap_before_expert_checkpoint(store, groups, device):
    """Keep shared activations outside the routed LoRA checkpoint's save hooks."""
    if _pending_shared.get() is not None:
        key = MAGI2_FUSED_GATE_UP if store.has_fused_gate_up else "W_gate"
        names = (tuple(f"{key}_{suffix}" for suffix in MAGI2_NF4_GROUP_FIELDS)
                 if store.quant_format == "nf4" else store._buffer_names(key))
        _submit_before_shared(store, store._packed_range_reader, names, groups, device)


# Access policies the quantized MAGI-2 expert path implements. ``active_dequant``
# and ``fused_kernel`` describe per-routed-expert operations that the flattened
# head-major group axis does not expose.
MAGI2_EXPERT_ACCESS_POLICIES = ("full_dequant", "chunked_dequant", "active_group_dequant")
MAGI2_FUSED_GATE_UP = "W_gate_up"
MAGI2_NF4_GROUP_FIELDS = ("nf4", "nf4_absmax", "nf4_nabsmax", "nf4_offset")
MAGI2_NF4_CODE_FIELDS = ("nf4_code", "nf4_ncode")
MAGI2_PACKED_EXPERT_FORMATS = ("nf4", "gguf_iq1", "gguf_iq2", "gguf_iq3", "gguf_iq4", "fp8", "nvfp4", "mxfp4", "int4")
MAGI2_FUSED_GGUF_FORMATS = ("gguf_iq1", "gguf_iq2", "gguf_iq3", "gguf_iq4")
_ROTATION_PROJECTIONS = {"W_gate": "w1", "W_down": "w2", "W_up": "w3"}
_ROTATION_BUFFER_PREFIX = "learned_rotation_"


class Magi2QuantizedExpertError(ValueError):
    """Raised when quantized MAGI-2 expert storage cannot be built or served."""


@contextmanager
def _borrow_materialized_segment(store, reader, shape, key, start, stop, *, dtype, device, group_ids):
    options = {"dtype": dtype, "device": device, "group_ids": group_ids}
    borrow = getattr(reader, "borrow_cuda_weight_lease", None)
    if borrow is None:
        if torch.is_grad_enabled():
            yield store.materialize_segment(key, start, stop, **options)
        else:
            with reader.borrow_cuda_weight(shape, dtype=dtype, device=device) as out:
                yield store.materialize_segment(key, start, stop, out=out, **options)
        return

    with borrow(shape, dtype=dtype, device=device) as (out, lease):
        if lease is None:
            yield store.materialize_segment(
                key, start, stop, out=None if torch.is_grad_enabled() else out, **options
            )
            return
        scope = current_scoped_weight_borrow_scope()
        lease.assert_valid("borrow_segment.enter")
        if scope is not None:
            scope.record_generation_check()
        materialized = store.materialize_segment(key, start, stop, out=out, **options)
        with guard_scoped_saved_tensors(lease, out) if torch.is_grad_enabled() else nullcontext():
            yield materialized
        lease.assert_valid("borrow_segment.exit")
        if scope is not None:
            scope.record_generation_check()


def observe_expert_gemm(store, rows):
    view = getattr(store, "_packed_range_reader", None)
    if isinstance(view, PackedExpertRangeView) and view.gemm_observer is not None:
        view.gemm_observer(view.prefix, rows.device)


class PackedExpertRangeView:
    def __init__(self, reader, prefix, *, manifest_sha256=None, manifest_size=None):
        self.reader = reader
        self.prefix = prefix
        self.gemm_observer = getattr(reader, "backward_gemm_observer", None)
        self.manifest_sha256 = manifest_sha256
        self.manifest_size = manifest_size

    def __iter__(self):
        return (key.removeprefix(self.prefix) for key in self.reader if key.startswith(self.prefix))

    def __getitem__(self, key):
        return self.reader[self.prefix + key]

    def get_slice(self, key, index):
        return self.reader.get_slice(self.prefix + key, index)

    def get_slices_to_device(self, key, indices, **kwargs):
        return self.reader.get_slices_to_device(self.prefix + key, indices, **kwargs)

    def borrow_packed_fields(self, keys, indices, *, device):
        borrow = getattr(self.reader, "borrow_packed_fields", None)
        if borrow is None:
            return nullcontext([self.get_slices_to_device(key, indices, device=device) for key in keys])
        return borrow(tuple(self.prefix + key for key in keys), indices, device=device)

    def borrow_cuda_weight(self, shape, *, dtype, device):
        borrow = getattr(self.reader, "borrow_cuda_weight", None)
        return nullcontext() if borrow is None else borrow(shape, dtype=dtype, device=device)

    @contextmanager
    def borrow_cuda_weight_lease(self, shape, *, dtype, device):
        borrow = getattr(self.reader, "borrow_cuda_weight_lease", None)
        if borrow is None:
            with self.borrow_cuda_weight(shape, dtype=dtype, device=device) as tensor:
                yield tensor, None
        else:
            with borrow(shape, dtype=dtype, device=device) as borrowed:
                yield borrowed

    def active_cuda_arena_leases(self) -> int:
        active = getattr(self.reader, "active_cuda_arena_leases", None)
        return 0 if active is None else active()

    @property
    def cuda_weight_slot_bytes(self) -> int:
        return getattr(self.reader, "cuda_weight_slot_bytes", 0)

    def prefetch_packed_fields(self, keys, indices, *, device):
        prefetch = getattr(self.reader, "prefetch_packed_fields", None)
        if prefetch is not None:
            prefetch(tuple(self.prefix + key for key in keys), indices, device=device)
        else:
            for key in keys:
                self.prefetch_slices_to_device(key, indices, device=device)

    def prefetch_slices_to_device(self, key, indices, **kwargs):
        return self.reader.prefetch_slices_to_device(self.prefix + key, indices, **kwargs)

    @property
    def prefetch_enabled(self):
        return self.reader.prefetch_enabled

    def tensor_nbytes(self, key):
        return self.reader.tensor_nbytes(self.prefix + key)

    def snapshot(self):
        return self.reader.snapshot()


class Magi2Nf4ExpertStore(nn.Module):
    """NF4 payload for the three routed expert tensors of one MoE layer.

    Buffers are non-persistent: they are derived from the released checkpoint at
    load time and are not part of the adapter state this family saves. They are
    registered as buffers rather than kept outside the module so that block
    residency moves them exactly as it moved the BF16 parameters they replace.
    """

    dual_orientation_supported = True
    quant_format = "nf4"

    def __init__(
        self,
        *,
        num_groups: int,
        blocksize: int = NF4_BLOCKSIZE,
        expert_weight_access: str = "full_dequant",
        expert_dequant_chunk_size: int = 0,
        fused_iq1: bool = False,
        rotation_group_size: int = 0,
        rotation_mode: str = "off",
        learned_rotations: Mapping[str, torch.Tensor] | None = None,
        learned_rotation_fingerprint: str = "",
    ) -> None:
        super().__init__()
        self.num_groups = int(num_groups)
        if self.num_groups <= 0:
            raise Magi2QuantizedExpertError(
                "MAGI-2 NF4 expert storage requires a positive group count."
            )
        self._blocksize = int(blocksize)
        self._meta: _Nf4Meta | None = None
        self._shapes: dict[str, tuple[int, int, int]] = {}
        self._dtypes: dict[str, torch.dtype] = {}
        self.expert_weight_access = "full_dequant"
        self.expert_dequant_chunk_size = 0
        self.fused_iq1 = fused_iq1
        self.rotation_mode = "off"
        self.rotation_group_size = 0
        self.learned_rotation_fingerprint = ""
        if rotation_mode != "off" or rotation_group_size or learned_rotations or learned_rotation_fingerprint:
            self._configure_expert_rotation(
                rotation_mode=rotation_mode, rotation_group_size=rotation_group_size,
                learned_rotations=learned_rotations, learned_rotation_fingerprint=learned_rotation_fingerprint,
            )
        self.set_expert_weight_access_policy(
            expert_weight_access=expert_weight_access,
            expert_dequant_chunk_size=expert_dequant_chunk_size,
        )

    def _configure_expert_rotation(
        self, *, rotation_mode, rotation_group_size=0, learned_rotations=None, learned_rotation_fingerprint="",
    ):
        from .mixed_experts import (
            MAGI2_EXPERT_ROTATION_MODES, _validate_rotation_size, validate_orthogonal_rotation_matrix,
        )

        if rotation_mode not in MAGI2_EXPERT_ROTATION_MODES:
            raise ValueError(f"Unknown MAGI-2 expert rotation mode {rotation_mode!r}.")
        if rotation_mode == "off" and rotation_group_size and not learned_rotations:
            rotation_mode = "hadamard"
        matrices = {}
        if rotation_mode == "learned":
            if not learned_rotations:
                raise ValueError("Learned expert rotation requires matrices.")
            if not isinstance(learned_rotation_fingerprint, str) or not re.fullmatch(
                r"sha256:[0-9a-f]{64}", learned_rotation_fingerprint,
            ):
                raise ValueError("Invalid learned expert rotation fingerprint.")
            for key in _ROTATION_PROJECTIONS:
                if not any(name in learned_rotations for name in self._rotation_aliases(key)):
                    raise ValueError(f"Missing learned expert rotation for {key!r}.")
            if not rotation_group_size:
                first = next(iter(learned_rotations.values()))
                if not isinstance(first, torch.Tensor) or first.ndim != 2:
                    raise ValueError("Expected a square floating-point expert rotation.")
                rotation_group_size = first.shape[0]
            for key, matrix in learned_rotations.items():
                if key not in {*_ROTATION_PROJECTIONS, *_ROTATION_PROJECTIONS.values(), "in", "down"}:
                    raise ValueError(f"Unknown expert rotation projection {key!r}.")
                matrices[key] = validate_orthogonal_rotation_matrix(
                    matrix, group_size=rotation_group_size,
                ).float().clone()
        else:
            if learned_rotations or learned_rotation_fingerprint:
                raise ValueError("Learned expert rotation data requires learned mode.")
            _validate_rotation_size(rotation_group_size, rotation_group_size)
            if rotation_mode == "hadamard" and not rotation_group_size:
                raise ValueError("Hadamard expert rotation requires a group size.")
        for name in tuple(self._buffers):
            if name.startswith(_ROTATION_BUFFER_PREFIX):
                delattr(self, name)
        for key, matrix in matrices.items():
            self.register_buffer(f"{_ROTATION_BUFFER_PREFIX}{key}", matrix)
        self.rotation_mode = rotation_mode
        self.rotation_group_size = rotation_group_size
        self.learned_rotation_fingerprint = learned_rotation_fingerprint

    @staticmethod
    def _rotation_aliases(key):
        return key, _ROTATION_PROJECTIONS[key], "down" if key == "W_down" else "in"

    def _rotate_expert_weight(self, key, weight, *, inverse=False):
        if self.rotation_mode == "off":
            return weight
        from .mixed_experts import _rotate_native_projection, _validate_rotation_size, rotate_projection_with_matrix

        if self.rotation_mode == "hadamard":
            _validate_rotation_size(self.rotation_group_size, weight.shape[-2])
            return _rotate_native_projection(
                weight, group_size=self.rotation_group_size, inverse=inverse,
            ).to(weight.dtype)
        for name in self._rotation_aliases(key):
            matrix = getattr(self, f"{_ROTATION_BUFFER_PREFIX}{name}", None)
            if matrix is not None:
                return rotate_projection_with_matrix(
                    weight.transpose(-1, -2), matrix, inverse=inverse,
                ).transpose(-1, -2).contiguous()
        raise ValueError(f"Missing learned expert rotation for {key!r}.")

    def _rotation_descriptor(self):
        if self.rotation_mode == "off":
            return {}
        descriptor = {"rotation_mode": self.rotation_mode, "rotation_group_size": self.rotation_group_size}
        if self.rotation_mode != "learned":
            return descriptor
        return {
            **descriptor,
            "rotations": {
                name.removeprefix(_ROTATION_BUFFER_PREFIX): name
                for name in self._buffers if name.startswith(_ROTATION_BUFFER_PREFIX)
            },
            "learned_rotation_fingerprint": self.learned_rotation_fingerprint,
        }

    @staticmethod
    def _rotation_buffer_names(descriptor, buffers):
        rotations = descriptor.get("rotations")
        if rotations is None:
            return set()
        if not isinstance(rotations, dict) or not rotations or any(
            name != f"{_ROTATION_BUFFER_PREFIX}{key}" or name not in buffers
            for key, name in rotations.items()
        ):
            raise ValueError("Invalid learned expert rotation buffer inventory.")
        return set(rotations.values())

    @classmethod
    def _read_packed_rotation(cls, descriptor, buffers, shapes):
        names = cls._rotation_buffer_names(descriptor, buffers)
        legacy_size = descriptor.get("hadamard_input_group_size", 0)
        mode = descriptor.get("rotation_mode", "learned" if names else "hadamard" if legacy_size else "off")
        size = descriptor.get("rotation_group_size", legacy_size)
        if names and "rotation_group_size" not in descriptor:
            first = buffers[next(iter(descriptor["rotations"].values()))]
            size = first.shape[0] if first.ndim == 2 else 0
        if (
            mode not in {"off", "hadamard", "learned"} or type(size) is not int
            or (mode == "learned") != bool(names) or (mode == "off") != (size == 0)
            or size < 0 or (legacy_size and (mode != "hadamard" or legacy_size != size))
            or (size and any(shape[-2] % size for shape in shapes.values()))
            or (not names and "learned_rotation_fingerprint" in descriptor)
        ):
            raise ValueError("Invalid packed expert rotation metadata or input widths.")
        return {
            "rotation_mode": mode,
            "rotation_group_size": size,
            "learned_rotations": {key: buffers[name] for key, name in descriptor.get("rotations", {}).items()},
            "learned_rotation_fingerprint": descriptor.get("learned_rotation_fingerprint", ""),
        }, names

    def _restore_expert_rotation(self, descriptor, buffers, shapes):
        options, names = self._read_packed_rotation(descriptor, buffers, shapes)
        if self.rotation_mode == "learned" and not names:
            raise ValueError("Packed expert payload is missing learned rotation metadata.")
        if options["rotation_mode"] != "off" or self.rotation_mode != "off":
            self._configure_expert_rotation(**options)
        return names

    def supports_fused_packed_projection(self, *, allow_fp8=False) -> bool:
        return self.rotation_mode == "off" and (
            self.can_use_fused_gguf() or self.quant_format in {"nvfp4", "mxfp4", "int4"}
            or (allow_fp8 and self.quant_format == "fp8")
        )

    def can_use_fused_gguf(self) -> bool:
        return (
            self.rotation_mode == "off" and self.quant_format in MAGI2_FUSED_GGUF_FORMATS
            and (self.quant_format != "gguf_iq1" or self.fused_iq1)
        )

    # -- policy ------------------------------------------------------------
    def set_expert_weight_access_policy(
        self,
        *,
        expert_weight_access: str,
        expert_dequant_chunk_size: int = 0,
    ) -> None:
        """Bind the dequantization granularity this store serves segments at."""
        access = normalize_expert_weight_access_policy(expert_weight_access)
        if access in {"auto", "disabled"}:
            access = "full_dequant"
        if access not in MAGI2_EXPERT_ACCESS_POLICIES:
            raise Magi2QuantizedExpertError(
                "MAGI-2 quantized experts implement memory.expert_weight_access="
                + " or ".join(f"'{value}'" for value in MAGI2_EXPERT_ACCESS_POLICIES)
                + f"; got '{access}'. The flattened head-major group axis carries "
                "one weight slice per (head, expert) pair, so there is no "
                "per-routed-expert operand for 'active_dequant' or 'fused_kernel' "
                "to address."
            )
        chunk = int(expert_dequant_chunk_size)
        if access == "chunked_dequant" and chunk <= 0:
            raise Magi2QuantizedExpertError(
                "memory.expert_weight_access='chunked_dequant' requires "
                "memory.expert_dequant_chunk_size > 0."
            )
        self.expert_weight_access = access
        self.expert_dequant_chunk_size = max(0, chunk)

    def segment_group_span(self) -> int:
        """Groups dequantized per segment under the configured access policy."""
        if self.expert_weight_access != "full_dequant" and self.expert_dequant_chunk_size:
            return max(1, min(self.num_groups, int(self.expert_dequant_chunk_size)))
        return self.num_groups

    def cuda_arena_group_span(self, dtype) -> int:
        span = self.segment_group_span()
        reader = getattr(self, "_packed_range_reader", None)
        if reader is None or not reader.cuda_weight_slot_bytes:
            return span
        elements = max(rows * cols for _, rows, cols in self._shapes.values())
        if self.has_fused_gate_up:
            _, rows, cols = self.expert_weight_shape(MAGI2_FUSED_GATE_UP)
            elements = max(elements, 2 * rows * cols)
        element_bytes = torch.empty((), device="meta", dtype=dtype).element_size()
        return max(1, min(span, reader.cuda_weight_slot_bytes // (elements * element_bytes)))

    @property
    def blocksize(self) -> int:
        """NF4 block size encoded by this store."""
        return self._blocksize

    def packed_state_descriptor(self, *, keys=MAGI2_ROUTED_EXPERT_TENSOR_NAMES) -> dict[str, object]:
        """Version-independent metadata needed to restore this exact payload."""
        if not all(self.is_loaded(key) for key in keys) or self._meta is None:
            raise Magi2QuantizedExpertError(
                "MAGI-2 NF4 store must be complete before it can be persisted."
            )
        meta = self._meta
        return {
            "num_groups": self.num_groups,
            "blocksize": self._blocksize,
            "expert_shapes": {
                key: list(self.expert_weight_shape(key))
                for key in keys
            },
            "expert_dtypes": {
                key: str(self.expert_weight_dtype(key)).removeprefix("torch.")
                for key in keys
            },
            "nf4_meta": {
                "blocksize": meta.blocksize,
                "nested_blocksize": meta.nested_blocksize,
                "nested_dtype": str(meta.nested_dtype).removeprefix("torch."),
                "weight_dtype": str(meta.weight_dtype).removeprefix("torch."),
            },
            "buffers": sorted(
                set(getattr(self, "_packed_range_reader", None) or self._buffers)
                | set(self._rotation_descriptor().get("rotations", {}).values())
            ),
            **self._rotation_descriptor(),
        }

    def fused_gate_up_buffers(self) -> dict[str, torch.Tensor]:
        """Pack independently scaled projections as adjacent lanes per group."""
        if not self.is_fully_loaded():
            raise Magi2QuantizedExpertError("Fused gate/up requires a complete packed store.")
        if self.expert_weight_shape("W_gate") != self.expert_weight_shape("W_up"):
            raise Magi2QuantizedExpertError("Fused gate/up requires equal projection shapes.")
        if self.expert_weight_dtype("W_gate") != self.expert_weight_dtype("W_up"):
            raise Magi2QuantizedExpertError("Fused gate/up requires equal projection dtypes.")

        if self.quant_format == "nvfp4":
            result = {
                name: value for name, value in self._buffers.items()
                if name.startswith(("W_down_", _ROTATION_BUFFER_PREFIX))
            }
            for suffix in ("codes", "scales", "global_scale"):
                result[f"{MAGI2_FUSED_GATE_UP}_{suffix}"] = torch.stack(
                    (getattr(self, f"W_gate_{suffix}"), getattr(self, f"W_up_{suffix}")), dim=1,
                )
            return result
        result = {}
        for suffix in MAGI2_NF4_GROUP_FIELDS:
            gate = getattr(self, f"W_gate_{suffix}")
            up = getattr(self, f"W_up_{suffix}")
            result[f"{MAGI2_FUSED_GATE_UP}_{suffix}"] = torch.stack((gate, up), dim=1)
        for suffix in MAGI2_NF4_CODE_FIELDS:
            gate = getattr(self, f"W_gate_{suffix}")
            up = getattr(self, f"W_up_{suffix}")
            if not torch.equal(gate, up):
                raise Magi2QuantizedExpertError("Fused gate/up requires identical NF4 codebooks.")
            result[f"{MAGI2_FUSED_GATE_UP}_{suffix}"] = gate
        for suffix in (*MAGI2_NF4_GROUP_FIELDS, *MAGI2_NF4_CODE_FIELDS):
            result[f"W_down_{suffix}"] = getattr(self, f"W_down_{suffix}")
        result.update(
            (name, value) for name, value in self._buffers.items() if name.startswith(_ROTATION_BUFFER_PREFIX)
        )
        return result

    @property
    def has_fused_gate_up(self) -> bool:
        if self._layer_residency is not None:
            return self._fused_gate_up
        key = f"{MAGI2_FUSED_GATE_UP}_codes" if self.quant_format == "nvfp4" else f"{MAGI2_FUSED_GATE_UP}_nf4"
        reader = getattr(self, "_packed_range_reader", None)
        return key in self._buffers or (reader is not None and key in reader)

    def restore_packed_metadata_only(self, *, descriptor, handle) -> dict[str, torch.Tensor]:
        """Validate streamed layouts on meta, retaining only shard-independent constants."""
        from mirai.core.models.compressed_weights.packed.packed_stream_layout import torch_dtype

        if self.quant_format not in {"nf4", "nvfp4", "mxfp4"}:
            raise Magi2QuantizedExpertError("Unsupported metadata-only expert format.")
        buffers = {}
        rotations = self._rotation_buffer_names(descriptor, handle.keys())
        for name in handle.keys():
            view = handle.get_slice(name)
            shape = tuple(view.get_shape())
            dtype = torch_dtype(view.get_dtype())
            if name in rotations:
                size = descriptor.get("rotation_group_size", shape[0] if shape else 0)
                if shape != (size, size) or not dtype.is_floating_point:
                    raise Magi2QuantizedExpertError(f"Invalid rotation layout for '{name}'.")
                # Rotation configuration validates and clones the matrix.
                buffers[name] = handle.get_tensor(name)
            elif name.endswith(("_nf4_code", "_nf4_ncode")):
                count = 16 if name.endswith("_nf4_code") else 256
                if shape != (count,) or not dtype.is_floating_point:
                    raise Magi2QuantizedExpertError(f"Invalid codebook layout for '{name}'.")
                buffers[name] = handle.get_tensor(name).clone()
            else:
                buffers[name] = torch.empty(shape, dtype=dtype, device="meta")
        self.restore_packed_state(descriptor=descriptor, buffers=buffers, _metadata_only=True)
        return buffers

    def restore_packed_state(
        self,
        *,
        descriptor: dict[str, object],
        buffers: dict[str, torch.Tensor],
        keys=MAGI2_ROUTED_EXPERT_TENSOR_NAMES,
        _metadata_only=False,
    ) -> None:
        """Restore a validated persisted payload without dense reconstruction."""
        if int(descriptor.get("num_groups", -1)) != self.num_groups:
            raise Magi2QuantizedExpertError("Packed MAGI-2 store has incompatible groups.")
        if int(descriptor.get("blocksize", -1)) != self._blocksize:
            raise Magi2QuantizedExpertError(
                "Packed MAGI-2 store has incompatible NF4 blocksize."
            )

        def parse_dtype(value: object) -> torch.dtype:
            dtype = getattr(torch, str(value), None)
            if not isinstance(dtype, torch.dtype):
                raise Magi2QuantizedExpertError(
                    f"Packed MAGI-2 store declares unknown dtype '{value}'."
                )
            return dtype

        shapes = descriptor.get("expert_shapes")
        dtypes = descriptor.get("expert_dtypes")
        if not isinstance(shapes, dict) or not isinstance(dtypes, dict):
            raise Magi2QuantizedExpertError(
                "Packed MAGI-2 store has incomplete tensor metadata."
            )
        expected_names = set(keys)
        if set(shapes) != expected_names or set(dtypes) != expected_names:
            raise Magi2QuantizedExpertError(
                "Packed MAGI-2 store has incomplete expert metadata."
            )
        raw_meta = descriptor.get("nf4_meta")
        if not isinstance(raw_meta, dict):
            raise Magi2QuantizedExpertError("Packed MAGI-2 store has no NF4 metadata.")
        meta = _Nf4Meta(
            blocksize=int(raw_meta["blocksize"]),
            nested_blocksize=int(raw_meta["nested_blocksize"]),
            nested_dtype=parse_dtype(raw_meta["nested_dtype"]),
            weight_dtype=parse_dtype(raw_meta["weight_dtype"]),
        )
        if meta.blocksize != self._blocksize or meta.nested_blocksize <= 0:
            raise Magi2QuantizedExpertError("Packed MAGI-2 store has invalid NF4 scale block sizes.")
        restored_shapes = {
            key: tuple(int(dim) for dim in shapes[key]) for key in expected_names
        }
        restored_dtypes = {key: parse_dtype(dtypes[key]) for key in expected_names}
        for shape in restored_shapes.values():
            if len(shape) != 3 or shape[0] != self.num_groups or min(shape) <= 0:
                raise Magi2QuantizedExpertError("Packed MAGI-2 store has invalid NF4 expert shapes.")
        expected_buffers = set(descriptor.get("buffers", []))
        if expected_buffers != set(buffers):
            raise Magi2QuantizedExpertError(
                "Packed MAGI-2 store buffer inventory does not match its descriptor."
            )
        fused = descriptor.get("fused_gate_up", False)
        self._fused_gate_up = fused
        if fused:
            if restored_shapes["W_gate"] != restored_shapes["W_up"] or restored_dtypes["W_gate"] != restored_dtypes["W_up"]:
                raise Magi2QuantizedExpertError("Packed MAGI-2 fused projections have incompatible metadata.")
        for key, shape in restored_shapes.items():
            if fused and key == "W_up":
                continue
            fused_gate = fused and key == "W_gate"
            prefix = MAGI2_FUSED_GATE_UP if fused_gate else key
            leading_shape = (self.num_groups, 2) if fused_gate else (self.num_groups,)
            elements = prod(shape[1:])
            absmax = (elements + meta.blocksize - 1) // meta.blocksize
            nested = (absmax + meta.nested_blocksize - 1) // meta.nested_blocksize
            for suffix, count in zip(MAGI2_NF4_GROUP_FIELDS, ((elements + 1) // 2, absmax, nested, 1), strict=True):
                value = buffers[f"{prefix}_{suffix}"]
                valid_dtype = (
                    value.dtype == torch.uint8
                    if suffix in {"nf4", "nf4_absmax"} else value.is_floating_point()
                )
                if _metadata_only:
                    trailing = value.shape[len(leading_shape):]
                    allowed = {(count,)}
                    if suffix == "nf4":
                        allowed.add((count, 1))
                    if suffix == "nf4_offset":
                        allowed.add(())
                    valid_dtype = valid_dtype and tuple(trailing) in allowed
                if (
                    not valid_dtype or value.shape[:len(leading_shape)] != leading_shape
                    or value.numel() != count * prod(leading_shape)
                ):
                    raise Magi2QuantizedExpertError(f"Invalid packed MAGI-2 NF4 field '{prefix}_{suffix}'.")
            for suffix, count in zip(MAGI2_NF4_CODE_FIELDS, (16, 256), strict=True):
                value = buffers[f"{prefix}_{suffix}"]
                if value.shape != (count,) or not value.is_floating_point():
                    raise Magi2QuantizedExpertError(f"Invalid packed MAGI-2 NF4 codebook '{prefix}_{suffix}'.")
        rotation_names = self._restore_expert_rotation(descriptor, buffers, restored_shapes)
        self._meta = meta
        self._shapes = restored_shapes
        self._dtypes = restored_dtypes
        for name in set(self._buffers) - expected_buffers:
            delattr(self, name)
        for name, value in buffers.items():
            if name not in rotation_names and not (_metadata_only and value.is_meta):
                self._set_buffer(name, value)

    # -- storage -----------------------------------------------------------
    def _set_buffer(self, name: str, value: torch.Tensor) -> None:
        if name in self._buffers:
            self._buffers[name] = value
        else:
            self.register_buffer(name, value, persistent=False)

    def is_loaded(self, key: str) -> bool:
        return key in self._shapes

    def is_fully_loaded(self) -> bool:
        return all(key in self._shapes for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES)

    def expert_weight_shape(self, key: str) -> tuple[int, int, int]:
        if key == MAGI2_FUSED_GATE_UP and self.has_fused_gate_up:
            groups, rows, columns = self._shapes["W_gate"]
            return groups, rows, columns * 2
        self._require_loaded(key)
        return self._shapes[key]

    def expert_weight_dtype(self, key: str) -> torch.dtype:
        if key == MAGI2_FUSED_GATE_UP and self.has_fused_gate_up:
            key = "W_gate"
        self._require_loaded(key)
        return self._dtypes[key]

    def _require_loaded(self, key: str) -> None:
        if key not in self._shapes:
            raise Magi2QuantizedExpertError(
                f"MAGI-2 NF4 expert tensor '{key}' has not been quantized."
            )

    def layout_probe(self, key: str) -> torch.Tensor:
        """Zero-storage tensor carrying the layout a dequantized segment has.

        The grouped-GEMM stride precondition is decided from real sizes,
        strides, and element size; a meta tensor supplies all three without
        allocating the dense weight the store exists to avoid.
        """
        groups, out_features, in_features = self.expert_weight_shape(key)
        return torch.empty(
            (groups, out_features, in_features),
            dtype=self.expert_weight_dtype(key),
            device="meta",
        )

    _layer_residency = None

    _fused_gate_up = False

    def bind_layer_residency(self, residency: PackedLayerPingPongResidency, layer_id: int, prefix="") -> None:
        self._layer_prefix = prefix
        self._layer_residency = residency
        self._layer_residency_id = int(layer_id)
        self._packed_range_reader = None
        for name in tuple(self._buffers):
            if not name.startswith(_ROTATION_BUFFER_PREFIX):
                delattr(self, name)

    def payload_bytes(self) -> int:
        if self._layer_residency is not None:
            return 0
        reader = getattr(self, "_packed_range_reader", None)
        if reader is not None:
            return sum(reader.tensor_nbytes(key) for key in reader)
        return int(
            sum(
                int(buffer.numel()) * int(buffer.element_size())
                for buffer in self.buffers()
            )
        )

    def bind_packed_range_reader(self, reader, *, retain=()) -> None:
        self._packed_range_reader = reader
        for name in tuple(self._buffers):
            if (
                name not in retain
                and not name.endswith(("_nf4_code", "_nf4_ncode"))
                and not name.startswith("learned_rotation_")
            ):
                delattr(self, name)

    def _packed_buffer(self, name):
        if self._layer_residency is not None:
            return self._layer_residency.active_field(self._layer_residency_id, self._layer_prefix + name)
        return getattr(self, name)

    def _shared_buffer(self, name, *, device, dtype=None):
        if self._layer_residency is not None:
            return self._packed_buffer(name).to(device=device, dtype=dtype)
        from mirai.core.models.compressed_weights.packed.packed_stream import layer_shared_tensor

        view = getattr(self, "_packed_range_reader", None)
        return layer_shared_tensor(getattr(self, name), device=device, dtype=dtype, reader=getattr(view, "reader", view))

    def _select_group_buffer(self, name, start, stop, *, device, dtype, group_ids):
        reader = getattr(self, "_packed_range_reader", None)
        if reader is not None:
            ids = range(start, stop) if group_ids is None else group_ids[start:stop].tolist()
            return reader.get_slices_to_device(name, ids, device=device, dtype=dtype)
        value = self._packed_buffer(name)
        selected = value[start:stop] if group_ids is None else value.index_select(
            0, group_ids[start:stop].to(device=value.device, dtype=torch.long),
        )
        return selected.to(device=device, dtype=dtype)

    def prefetch_segment(self, key, start, stop, *, device, dtype=None, group_ids=None) -> None:
        reader = getattr(self, "_packed_range_reader", None)
        if reader is None or self.quant_format != "nf4":
            return
        storage_key = MAGI2_FUSED_GATE_UP if self.has_fused_gate_up and key in {"W_gate", "W_up"} else key
        ids = range(start, stop) if group_ids is None else group_ids[start:stop].tolist()
        keys = tuple(f"{storage_key}_{suffix}" for suffix in MAGI2_NF4_GROUP_FIELDS)
        if isinstance(reader, PackedExpertRangeView):
            reader.prefetch_packed_fields(keys, ids, device=device)
        else:
            for name in keys:
                reader.prefetch_slices_to_device(name, ids, device=device)

    @property
    def packed_prefetch_enabled(self) -> bool:
        reader = getattr(self, "_packed_range_reader", None)
        return (
            reader is not None and reader.prefetch_enabled
        )

    def quantized_numel(self) -> int:
        return int(
            sum(
                int(groups) * int(out_features) * int(in_features)
                for groups, out_features, in_features in self._shapes.values()
            )
        )

    def quantize_dense(
        self, key: str, source: torch.Tensor, *, group_ids: Sequence[int] | None = None,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """Quantize one packed ``[groups, out, in]`` expert tensor to NF4.

        The payload is stored on ``source``'s device, so a host-resident
        streaming load keeps the packed result in host RAM while the transient
        quantization workspace stays on the CUDA device bitsandbytes requires.
        """
        if key not in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            raise Magi2QuantizedExpertError(
                f"Unknown MAGI-2 routed expert tensor '{key}'."
            )
        if source.ndim != 3:
            raise Magi2QuantizedExpertError(
                f"MAGI-2 routed expert tensor {key} must be 3-D, got "
                f"{tuple(source.shape)}."
            )
        indices = range(source.shape[0]) if group_ids is None else group_ids
        groups, (out_features, in_features) = len(indices), source.shape[1:]
        if groups != self.num_groups:
            raise Magi2QuantizedExpertError(
                f"MAGI-2 routed expert tensor {key} carries {groups} groups, "
                f"expected {self.num_groups}."
            )
        storage_device = source.device
        field_names = {
            "packed": "nf4", "absmax": "nf4_absmax",
            "nested_absmax": "nf4_nabsmax", "offset": "nf4_offset",
        }
        payload: dict[str, torch.Tensor] = {}
        shared_codes: dict[str, torch.Tensor] | None = None
        with torch.no_grad():
            for row, index in enumerate(indices):
                group = source[index]
                if transform is not None:
                    group = transform(group)
                group = self._rotate_expert_weight(key, group)
                fields, codes, meta = _nf4_quantize_2d(
                    group, blocksize=self._blocksize
                )
                if shared_codes is None:
                    shared_codes = codes
                    if self._meta is not None and self._meta != meta:
                        raise Magi2QuantizedExpertError(
                            "MAGI-2 routed expert tensors were quantized with "
                            "inconsistent NF4 metadata."
                        )
                    self._meta = meta
                    payload = {
                        field: fields[field].new_empty((groups, *fields[field].shape), device=storage_device)
                        for field in field_names
                    }
                for field, output in payload.items():
                    output[row].copy_(fields[field])
            if shared_codes is None:  # pragma: no cover - groups > 0 is validated
                raise Magi2QuantizedExpertError("MAGI-2 expert tensor is empty.")
            for field, suffix in field_names.items():
                self._set_buffer(f"{key}_{suffix}", payload[field])
            self._set_buffer(
                f"{key}_nf4_code", shared_codes["code"].contiguous().to(storage_device)
            )
            self._set_buffer(
                f"{key}_nf4_ncode",
                shared_codes["nested_code"].contiguous().to(storage_device),
            )
        self._shapes[key] = (groups, out_features, in_features)
        self._dtypes[key] = self._meta.weight_dtype if self._meta is not None else source.dtype

    # -- execution ---------------------------------------------------------
    @contextmanager
    def borrow_segment(self, key, start, stop, *, dtype, device, group_ids=None):
        reader = getattr(self, "_packed_range_reader", None)
        if (
            self.quant_format == "nf4" and reader is not None
            and (not torch.is_grad_enabled() or is_scoped_weight_borrow_active())
            and torch.device(device).type == "cuda" and self._meta is not None
            and dtype == self._meta.weight_dtype
        ):
            _, rows, cols = self.expert_weight_shape(key)
            fused = key == MAGI2_FUSED_GATE_UP and self.has_fused_gate_up
            lane_columns = cols // 2 if fused else cols
            count = (stop - start) * (2 if fused else 1)
            if nf4_stack_dequant_supported(elements=rows * lane_columns, meta=self._meta):
                shape = (2, count, rows, lane_columns) if fused else (count, rows, lane_columns)
                with _borrow_materialized_segment(
                    self, reader, shape, key, start, stop, dtype=dtype, device=device, group_ids=group_ids
                ) as materialized:
                    yield materialized
                return
        yield self.materialize_segment(key, start, stop, dtype=dtype, device=device, group_ids=group_ids)

    def materialize_segment(
        self,
        key: str,
        group_start: int,
        group_stop: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
        group_ids: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dequantize a range in the native or selected group order.

        The result is a freshly allocated contiguous ``[groups, out, in]``
        tensor produced under ``no_grad``; it is never registered, saved on an
        autograd context, or cached, so it lives only as long as the matmul that
        consumes it.
        """
        if self.rotation_mode != "off":
            options = {"dtype": torch.float32, "device": device, "group_ids": group_ids}
            if key == MAGI2_FUSED_GATE_UP and self.has_fused_gate_up:
                gate, up = (
                    self.materialize_segment(lane, group_start, group_stop, **options)
                    for lane in ("W_gate", "W_up")
                )
                restored = torch.cat((gate, up), dim=-1).to(dtype)
                return out[1].view_as(restored).copy_(restored) if out is not None else restored
            with torch.no_grad():
                weight = self._materialize_nf4_segment(key, group_start, group_stop, **options)
                restored = self._rotate_expert_weight(key, weight, inverse=True).to(dtype)
                return out.copy_(restored) if out is not None else restored
        return self._materialize_nf4_segment(
            key, group_start, group_stop, dtype=dtype, device=device, group_ids=group_ids, out=out,
        )

    @contextmanager
    def _borrow_nf4_fields(self, key, start, stop, target, group_ids, *, decode_dtype=None, fused=False, ends=None):
        both = key == MAGI2_FUSED_GATE_UP and self.has_fused_gate_up
        lane = None
        storage_key = key
        if self.has_fused_gate_up and key in {"W_gate", "W_up"}:
            storage_key = MAGI2_FUSED_GATE_UP
            lane = 0 if key == "W_gate" else 1

        with torch.no_grad(), ExitStack() as leases:
            indices = None if group_ids is None else group_ids[start:stop]
            reader = getattr(self, "_packed_range_reader", None)
            ids = range(start, stop) if indices is None else (indices.tolist() if reader is not None else ())
            suffixes = ("", "_absmax", "_nabsmax", "_offset")
            code = self._shared_buffer(f"{storage_key}_nf4_code", device=target)
            nested_code = self._shared_buffer(f"{storage_key}_nf4_ncode", device=target)
            if reader is not None:
                names = tuple(f"{storage_key}_nf4{suffix}" for suffix in suffixes)
                _submit_before_shared(self, reader, names, ids, target)
                streamed = dict(zip(suffixes, leases.enter_context(
                    reader.borrow_packed_fields(names, ids, device=target)
                ), strict=True))

            def select(suffix: str) -> torch.Tensor:
                name = f"{storage_key}_nf4{suffix}"
                if reader is not None:
                    field = streamed[suffix]
                    if lane is not None:
                        field = field[:, lane]
                    if both:
                        field = field.flatten(0, 1)
                    return field.contiguous()
                field = self._packed_buffer(name)
                if lane is not None:
                    field = field[:, lane]
                if indices is None:
                    field = field[start:stop]
                else:
                    field = field.index_select(0, indices.to(device=field.device))
                if both:
                    field = field.flatten(0, 1)
                return field.to(device=target).contiguous()

            packed = select("")
            absmax = select("_absmax")
            nested = select("_nabsmax")
            offsets = select("_offset")
            if decode_dtype is not None:
                trace_expert_decode(
                    self, ("W_gate", "W_up") if both else (key,), start, stop,
                    ids if reader is not None else group_ids, decode_dtype, fused=fused, ends=ends,
                )
            yield packed, absmax, nested, offsets, code, nested_code

    def fused_nf4_projection(self, key, start, stop, x, ends, *, group_ids, max_group_rows, transposed, out=None):
        from mirai.core.models.compressed_weights.quantization.nf4_w4a16 import grouped_nf4_projection

        both = key == MAGI2_FUSED_GATE_UP and self.has_fused_gate_up
        _, rows, columns = self.expert_weight_shape("W_gate" if both else key)
        count = self.num_groups if group_ids is None else group_ids.numel()
        if self._meta is None or not 0 <= start < stop <= count or ends.numel() != stop - start:
            raise Magi2QuantizedExpertError("Invalid grouped NF4 expert segment.")
        with self._borrow_nf4_fields(
            key, start, stop, x.device, group_ids, decode_dtype=x.dtype, fused=True, ends=ends,
        ) as fields:
            observe_expert_gemm(self, x)
            return grouped_nf4_projection(
                x, fields, ends, shape=(rows, columns), lanes=2 if both else 1, meta=self._meta,
                max_group_rows=max_group_rows, transposed=transposed, out=out,
            )

    def _materialize_nf4_segment(self, key, group_start, group_stop, *, dtype, device, group_ids, out=None):
        both = key == MAGI2_FUSED_GATE_UP and self.has_fused_gate_up
        logical_key = "W_gate" if both else key
        self._require_loaded(logical_key)
        start = int(group_start)
        stop = int(group_stop)
        group_count = self.num_groups if group_ids is None else group_ids.numel()
        if not 0 <= start < stop <= group_count:
            raise Magi2QuantizedExpertError(
                f"MAGI-2 expert segment [{start}, {stop}) lies outside the "
                f"{group_count}-group axis of '{key}'."
            )
        meta = self._meta
        if meta is None:  # pragma: no cover - set by quantize_dense
            raise Magi2QuantizedExpertError("MAGI-2 NF4 metadata is missing.")
        target = torch.device(device)
        # ``rows``/``cols`` are the two dimensions of one group's weight slice as
        # the vendored matmul consumes it (``x @ W[group]``); the shared NF4
        # helpers name the same pair out/in.
        _groups, rows, cols = self._shapes[logical_key]
        out_features, in_features = rows, cols
        count = stop - start
        if both:
            count *= 2

        def projection_layout(values: torch.Tensor) -> torch.Tensor:
            if not both:
                return values
            return values.reshape(stop - start, 2, rows, cols).transpose(1, 2).reshape(
                stop - start, rows, 2 * cols
            )

        with self._borrow_nf4_fields(key, start, stop, target, group_ids, decode_dtype=dtype) as fields:
            packed, absmax, nested, offsets, code, nested_code = fields
            if (count > 1 or out is not None) and target.type == "cuda" and nf4_stack_dequant_supported(
                elements=int(out_features) * int(in_features), meta=meta
            ):
                stacked = nf4_dequantize_stack(
                    packed=packed,
                    absmax_q=absmax,
                    nested_absmax=nested,
                    offsets=offsets,
                    code=code,
                    nested_code=nested_code,
                    num_selected=count,
                    out_features=int(out_features),
                    in_features=int(in_features),
                    dtype=dtype,
                    meta=meta,
                    out=out[0] if both and out is not None else out,
                )
                if stacked is not None:
                    if both and out is not None:
                        combined = out[1].view(stop - start, rows, 2, cols)
                        combined.copy_(stacked.view(stop - start, 2, rows, cols).transpose(1, 2))
                        return combined.flatten(-2)
                    return projection_layout(stacked)
            codes = {"code": code, "nested_code": nested_code}
            return projection_layout(torch.stack(
                [
                    _nf4_dequantize(
                        {
                            "packed": packed[index],
                            "absmax": absmax[index],
                            "nested_absmax": nested[index],
                            "offset": offsets[index],
                        },
                        codes,
                        meta,
                        shape=(int(out_features), int(in_features)),
                        dtype=dtype,
                        device=target,
                    )
                    for index in range(count)
                ],
                dim=0,
            ))

    def extra_repr(self) -> str:
        return (
            f"groups={self.num_groups}, format={self.quant_format}, "
            f"blocksize={self._blocksize}, access={self.expert_weight_access}, "
            f"chunk={self.expert_dequant_chunk_size}"
        )


def _grouped_fp4_projection(*args, **kwargs):
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import grouped_fp4_projection

    return grouped_fp4_projection(*args, **kwargs)


class Magi2PackedExpertStore(Magi2Nf4ExpertStore):
    """Addressable expert groups backed by a shared non-NF4 codec."""

    def __init__(
        self, *, num_groups: int, quant_format: str, blocksize: int = NF4_BLOCKSIZE,
        native_nvfp4_layout: bool = False,
        nvfp4_scale_rule: str = "standard",
        fused_iq1: bool = False,
        rotation_group_size: int = 0,
        rotation_mode: str = "off",
        learned_rotations: Mapping[str, torch.Tensor] | None = None,
        learned_rotation_fingerprint: str = "",
    ) -> None:
        super().__init__(
            num_groups=num_groups, blocksize=blocksize, fused_iq1=fused_iq1,
            rotation_group_size=rotation_group_size, rotation_mode=rotation_mode,
            learned_rotations=learned_rotations, learned_rotation_fingerprint=learned_rotation_fingerprint,
        )
        if quant_format not in MAGI2_PACKED_EXPERT_FORMATS[1:] and quant_format not in PEAK_BITS:
            raise Magi2QuantizedExpertError(f"Unsupported MAGI-2 packed format '{quant_format}'.")
        self.quant_format = quant_format
        if native_nvfp4_layout and quant_format != "nvfp4":
            raise Magi2QuantizedExpertError("The native NVFP4 layout requires NVFP4 expert weights.")
        self.native_nvfp4_layout = native_nvfp4_layout
        from mirai.core.models.compressed_weights.quantization.microscaling_quant import normalize_nvfp4_scale_rule

        self.nvfp4_scale_rule = normalize_nvfp4_scale_rule(nvfp4_scale_rule)
        self.expected_shapes: dict[str, tuple[int, ...]] = {}

    @property
    def has_native_fp4_layout(self) -> bool:
        return self.quant_format == "mxfp4" or self.native_nvfp4_layout

    def _buffer_names(self, key: str) -> tuple[str, ...]:
        suffixes = ("codes",)
        if self.quant_format in PEAK_BITS:
            suffixes += ("affine_peak", "positions")
        elif self.quant_format in {"fp8", "int4"}:
            suffixes += ("scales",)
        elif self.quant_format in {"nvfp4", "mxfp4"}:
            suffixes += ("scales", "global_scale")
        return tuple(f"{key}_{suffix}" for suffix in suffixes)

    def resident_graph_weights(self, device):
        if self._layer_residency is not None:
            return ()
        if (
            self.expert_weight_access != "full_dequant" or getattr(self, "_packed_range_reader", None) is not None
            or self.rotation_mode != "off"
            or (self.quant_format == "gguf_iq1" and not self.fused_iq1)
        ):
            return ()
        keys = (MAGI2_FUSED_GATE_UP, "W_down") if self.has_fused_gate_up else MAGI2_ROUTED_EXPERT_TENSOR_NAMES
        weights = tuple(getattr(self, name) for key in keys for name in self._buffer_names(key))
        return weights if all(weight.device == device and weight.is_contiguous() for weight in weights) else ()

    def expected_buffers(self, *, keys=MAGI2_ROUTED_EXPERT_TENSOR_NAMES) -> set[str]:
        return {name for key in keys for name in self._buffer_names(key)}

    def _fp4_meta(self, shape):
        if self.has_native_fp4_layout:
            # Native GEMM contracts along contiguous input columns.
            shape = shape[::-1]
        block_size = 32 if self.quant_format == "mxfp4" else 16
        return MicroscalingMeta(self.quant_format, block_size, shape, (-prod(shape)) % block_size)

    @torch.no_grad()
    def quantize_dense(
        self, key: str, source: torch.Tensor, *, group_ids: Sequence[int] | None = None,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        indices = range(source.shape[0]) if source.ndim == 3 and group_ids is None else group_ids
        if key not in MAGI2_ROUTED_EXPERT_TENSOR_NAMES or source.ndim != 3 or indices is None or len(indices) != self.num_groups:
            raise Magi2QuantizedExpertError("Invalid dense MAGI-2 packed expert input.")
        payload = None
        for row, index in enumerate(indices):
            group = source[index]
            if transform is not None:
                group = transform(group)
            group = self._rotate_expert_weight(key, group)
            if self.quant_format in PEAK_BITS:
                values = pack_peak(group, PEAK_BITS[self.quant_format])
            elif self.quant_format == "fp8":
                values = quantize_blockwise_fp8_weight(group)[:2]
            elif self.quant_format == "int4":
                values = quantize_int4(group)
            elif self.quant_format in {"nvfp4", "mxfp4"}:
                values = quantize_microscaling(
                    self.quant_format, group.t() if self.has_native_fp4_layout else group,
                    nvfp4_scale_rule=self.nvfp4_scale_rule if self.quant_format == "nvfp4" else "standard",
                )[:3]
            else:
                values = (quantize_gguf(self.quant_format, group),)
            if payload is None:
                payload = tuple(value.new_empty((self.num_groups, *value.shape)) for value in values)
            for output, value in zip(payload, values, strict=True):
                output[row].copy_(value)
        if payload is None:
            raise Magi2QuantizedExpertError("MAGI-2 expert tensor is empty.")
        for name, value in zip(self._buffer_names(key), payload, strict=True):
            self._set_buffer(name, value)
        self._shapes[key] = (self.num_groups, *source.shape[1:])
        self._dtypes[key] = source.dtype

    def packed_state_descriptor(self, *, keys=MAGI2_ROUTED_EXPERT_TENSOR_NAMES) -> dict[str, object]:
        if not all(self.is_loaded(key) for key in keys):
            raise Magi2QuantizedExpertError("MAGI-2 packed store is incomplete.")
        return {
            "num_groups": self.num_groups,
            "expert_shapes": self._shapes,
            "expert_dtypes": {key: str(dtype).removeprefix("torch.") for key, dtype in self._dtypes.items()},
            "buffers": sorted(self.expected_buffers(keys=keys) | {
                name for name in self._buffers if name.startswith(_ROTATION_BUFFER_PREFIX)
            }),
            **self._rotation_descriptor(),
        }

    def restore_packed_state(
        self, *, descriptor, buffers, keys=MAGI2_ROUTED_EXPERT_TENSOR_NAMES, _metadata_only=False,
    ) -> None:
        shapes, dtypes = descriptor.get("expert_shapes"), descriptor.get("expert_dtypes")
        key_set = set(keys)
        rotation_names = self._rotation_buffer_names(descriptor, buffers)
        fused = descriptor.get("fused_gate_up", False)
        if fused and (self.quant_format != "nvfp4" or key_set != set(MAGI2_ROUTED_EXPERT_TENSOR_NAMES)):
            raise Magi2QuantizedExpertError("Invalid paired NVFP4 projections.")
        storage_keys = (MAGI2_FUSED_GATE_UP, "W_down") if fused else keys
        if (
            descriptor.get("num_groups") != self.num_groups
            or set(buffers) - rotation_names != self.expected_buffers(keys=storage_keys)
            or not isinstance(shapes, dict) or set(shapes) != key_set
            or not isinstance(dtypes, dict) or set(dtypes) != key_set
        ):
            raise Magi2QuantizedExpertError("Invalid MAGI-2 packed expert metadata or inventory.")
        restored_shapes = {}
        restored_dtypes = {}
        for key in keys:
            shape = tuple(shapes[key])
            dtype = getattr(torch, str(dtypes[key]), None)
            if (
                len(shape) != 3 or shape[0] != self.num_groups
                or any(type(dim) is not int or dim < 1 for dim in shape)
                or dtype not in {torch.float16, torch.bfloat16, torch.float32}
            ):
                raise Magi2QuantizedExpertError(f"Invalid packed shape or dtype for '{key}'.")
            group_shape = shape[1:]
            if key in self.expected_shapes and shape != self.expected_shapes[key]:
                raise Magi2QuantizedExpertError(f"Packed shape for '{key}' does not match the model.")
            if fused and key in {"W_gate", "W_up"}:
                if shapes["W_gate"] != shapes["W_up"] or dtypes["W_gate"] != dtypes["W_up"]:
                    raise Magi2QuantizedExpertError("Paired NVFP4 metadata mismatch.")
                pair = tuple(buffers[name] for name in self._buffer_names(MAGI2_FUSED_GATE_UP))
                if (pair[0].ndim != 4 or pair[2].dtype != torch.float32
                        or any(field.shape[:2] != (self.num_groups, 2) for field in pair)):
                    raise Magi2QuantizedExpertError("Invalid paired NVFP4 layout.")
                fields = tuple(field[:, int(key == "W_up")] for field in pair)
            else:
                fields = tuple(buffers[name] for name in self._buffer_names(key))
            if any(field.ndim < 1 or field.shape[0] != self.num_groups for field in fields):
                raise Magi2QuantizedExpertError(f"Invalid packed group axis for '{key}'.")
            if self.quant_format in PEAK_BITS:
                validate_peak(*fields, group_shape, PEAK_BITS[self.quant_format])
            elif self.quant_format == "fp8":
                validate_blockwise_fp8_payload(*fields, BlockwiseFP8Meta(group_shape))
            elif self.quant_format == "int4":
                validate_int4_layout(*fields, group_shape)
                if not bool((torch.isfinite(fields[1]) & (fields[1] > 0)).all()):
                    raise Magi2QuantizedExpertError("INT4 scales must be finite and positive.")
            elif self.quant_format in {"nvfp4", "mxfp4"}:
                if _metadata_only:
                    if fields[0].ndim != 3 or fields[2].dtype != torch.float32:
                        raise Magi2QuantizedExpertError(f"Invalid packed FP4 layout for '{key}'.")
                    validate_microscaling_layout(*fields, self._fp4_meta(group_shape))
                else:
                    validate_microscaling_payload(*fields, self._fp4_meta(group_shape))
            else:
                blocks = fields[0]
                if blocks.ndim != 3 or blocks.shape[1] != gguf_num_superblocks(prod(group_shape)):
                    raise Magi2QuantizedExpertError(f"Invalid GGUF block count for '{key}'.")
                validate_gguf_blocks(self.quant_format, blocks.flatten(0, 1))
            restored_shapes[key] = shape
            restored_dtypes[key] = dtype
        self._restore_expert_rotation(descriptor, buffers, restored_shapes)
        self._fused_gate_up = fused
        for name, value in buffers.items():
            if name not in rotation_names and not (_metadata_only and value.is_meta):
                self._set_buffer(name, value)
        self._shapes = restored_shapes
        self._dtypes = restored_dtypes

    @contextmanager
    def borrow_segment(self, key, start, stop, *, dtype, device, group_ids=None):
        reader = getattr(self, "_packed_range_reader", None)
        options = {"dtype": dtype, "device": device, "group_ids": group_ids}
        if reader is not None and (not torch.is_grad_enabled() or is_scoped_weight_borrow_active()):
            _, rows, cols = self.expert_weight_shape(key)
            with _borrow_materialized_segment(self, reader, (stop - start, rows, cols), key, start, stop, **options) as materialized:
                yield materialized
            return
        yield self.materialize_segment(key, start, stop, **options)

    @torch.no_grad()
    def materialize_segment(self, key, group_start, group_stop, *, dtype, device, group_ids=None, out=None):
        with ExitStack() as leases:
            fields = self._packed_segment(
                key, group_start, group_stop, device=device, group_ids=group_ids, leases=leases, decode_dtype=dtype,
            )
            return self._materialize_packed_fields(key, fields, dtype=dtype, device=device, out=out)

    @torch.no_grad()
    def _materialize_packed_fields(self, key, fields, *, dtype, device, out=None):
        if key == MAGI2_FUSED_GATE_UP:
            lanes = [
                self._materialize_packed_fields(name, tuple(field[:, i] for field in fields), dtype=dtype, device=device)
                for i, name in enumerate(("W_gate", "W_up"))
            ]
            return torch.cat(lanes, dim=-1, out=out)
        if self.rotation_mode == "off":
            return self._dequantize_segment(key, fields, dtype=dtype, device=device, out=out)
        weight = self._dequantize_segment(key, fields, dtype=torch.float32, device=device)
        restored = self._rotate_expert_weight(key, weight, inverse=True).to(dtype)
        return out.copy_(restored) if out is not None else restored

    def _dequantize_segment(self, key, fields, *, dtype, device, out=None):
        shape = self._shapes[key][1:]
        if out is not None and (
            out.shape != (len(fields[0]), *shape) or out.dtype != dtype
            or out.device != fields[0].device or not out.is_contiguous()
        ):
            raise ValueError("Packed expert output must be contiguous and match the target shape, device, and dtype.")
        if self.quant_format in PEAK_BITS:
            return unpack_peak(*fields, shape, PEAK_BITS[self.quant_format], dtype=dtype, device=device, out=out)
        if self.quant_format == "fp8":
            return dequantize_blockwise_fp8_weight(*fields, BlockwiseFP8Meta(shape), dtype=dtype, device=device, out=out)
        if self.quant_format == "int4":
            if out is None:
                return dequantize_int4(*fields, shape, dtype=dtype, device=device)
            for destination, codes, scales in zip(out, *fields, strict=True):
                destination.copy_(dequantize_int4(codes, scales, shape, dtype=dtype, device=device))
            return out
        if self.quant_format in {"nvfp4", "mxfp4"}:
            meta = self._fp4_meta(shape)
            groups = (
                dequantize_microscaling(*group, meta, dtype=dtype, device=device)
                for group in zip(*fields, strict=True)
            )
            if out is not None:
                for destination, weight in zip(out, groups, strict=True):
                    destination.copy_(weight.T if self.has_native_fp4_layout else weight)
                return out
            weights = torch.stack(list(groups))
            return weights.transpose(-2, -1).contiguous() if self.has_native_fp4_layout else weights
        groups = (
            dequantize_gguf(self.quant_format, group, shape=shape, dtype=dtype, device=device)
            for group in fields[0]
        )
        if out is not None:
            for destination, weight in zip(out, groups, strict=True):
                destination.copy_(weight)
            return out
        return torch.stack(list(groups))

    def native_fp4_projection(self, key, group, x):
        from mirai.core.models.compressed_weights.quantization.native_fp4 import native_fp4_linear

        if key == MAGI2_FUSED_GATE_UP:
            return torch.cat([self.native_fp4_projection(k, group, x) for k in ("W_gate", "W_up")], dim=-1)
        if not self.has_native_fp4_layout:
            raise Magi2QuantizedExpertError("Native MAGI-2 FP4 GEMM requires contraction-major FP4 weights.")
        if self.rotation_mode != "off":
            weight = self.materialize_segment(key, group, group + 1, dtype=x.dtype, device=x.device)
            return x @ weight[0]
        fields = self._packed_segment(key, group, group + 1, device=x.device, decode_dtype=x.dtype, fused=True)
        return native_fp4_linear(
            x, *(field[0] for field in fields), self._fp4_meta(self._shapes[key][1:]),
            nvfp4_scale_rule=self.nvfp4_scale_rule if self.quant_format == "nvfp4" else "standard",
        )

    def fused_packed_projection(self, key, start, stop, x, ends, *, max_group_rows, transposed, group_ids=None, persistent=False,
                                allow_cpu_reference=False, use_tuned=False, out=None, tile_ends=None, lora=None):
        with ExitStack() as leases:
            packed = self._packed_segment(
                key, start, stop, device=x.device, group_ids=group_ids, leases=leases, decode_dtype=x.dtype,
                fused=self._uses_fused_kernel(x, allow_cpu_reference), ends=ends,
            )
            observe_expert_gemm(self, x)
            return self.fused_packed_projection_from_fields(
                key, packed, x, ends, max_group_rows=max_group_rows, transposed=transposed, persistent=persistent,
                allow_cpu_reference=allow_cpu_reference, use_tuned=use_tuned, out=out, tile_ends=tile_ends,
                lora=lora,
            )

    def _uses_fused_kernel(self, x, allow_cpu_reference):
        return not (
            self.rotation_mode != "off" or (self.quant_format == "gguf_iq1" and not self.fused_iq1)
            or (not x.is_cuda and allow_cpu_reference and self.quant_format != "gguf_iq1")
        )

    def fused_packed_projection_from_fields(
        self, key, packed, x, ends, *, max_group_rows, transposed, persistent=False, out=None, tile_ends=None,
        allow_cpu_reference=False, use_tuned=False, lora=None,
    ):
        """Project from explicit packed fields with the store's codec and layout."""
        _, rows, columns = self.expert_weight_shape(key)
        if lora is not None and (transposed or not self._uses_fused_kernel(x, allow_cpu_reference)):
            raise Magi2QuantizedExpertError("Grouped LoRA fusion requires a packed forward kernel.")
        if not self._uses_fused_kernel(x, allow_cpu_reference):
            if out is not None:
                from mirai.core.models.compressed_weights.quantization.output_buffer import validate_output_buffer

                validate_output_buffer(
                    out, shape=(x.shape[0], rows if transposed else columns), dtype=x.dtype,
                    device=x.device, inputs=(x, *packed, ends),
                )
            weights = self._materialize_packed_fields(key, packed, dtype=x.dtype, device=x.device)
            boundaries = [0, *ends.tolist()]
            result = torch.cat([
                x[start:stop] @ (weight.T if transposed else weight)
                for weight, start, stop in zip(weights, boundaries[:-1], boundaries[1:], strict=True)
            ]) if ends.numel() else x.new_empty((0, rows if transposed else columns))
            if out is not None:
                return out.copy_(result)
            return result
        if self.quant_format in {"int4", "fp8"}:
            from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import (
                grouped_fp8_projection, grouped_int4_projection,
            )

            projection = grouped_fp8_projection if self.quant_format == "fp8" else grouped_int4_projection
            return projection(
                x, *packed, ends, columns=rows if transposed else columns,
                max_group_rows=max_group_rows, transposed=transposed, persistent=persistent, out=out,
                tile_ends=tile_ends, use_tuned=use_tuned, lora=lora,
            )
        if self.can_use_fused_gguf():
            from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import grouped_gguf_projection

            return grouped_gguf_projection(
                x, packed[0], ends, columns=rows if transposed else columns,
                max_group_rows=max_group_rows, transposed=transposed, format=self.quant_format, persistent=persistent,
                out=out, tile_ends=tile_ends, use_tuned=use_tuned, allow_cpu_reference=allow_cpu_reference, lora=lora,
            )
        if self.quant_format not in {"nvfp4", "mxfp4"}:
            raise Magi2QuantizedExpertError("The packed format has no fused projection.")
        return _grouped_fp4_projection(
            x, *packed, ends, columns=rows if transposed else columns, max_group_rows=max_group_rows,
            transposed_storage=self.has_native_fp4_layout != transposed, format=self.quant_format, persistent=persistent,
            **({"paired_transpose": transposed} if key == MAGI2_FUSED_GATE_UP else {}),
            out=out, tile_ends=tile_ends, use_tuned=use_tuned, lora=lora,
        )

    def native_grouped_activation_projection(self, key, start, stop, x, ends, *, group_ids, activation_quant):
        from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import (
            GroupedFP4Payload,
            sm120_grouped_forward_w4a16_backward,
        )

        if key == MAGI2_FUSED_GATE_UP:
            return torch.cat([
                self.native_grouped_activation_projection(
                    lane, start, stop, x, ends, group_ids=group_ids, activation_quant=activation_quant,
                ) for lane in ("W_gate", "W_up")
            ], dim=-1)
        if not self.has_native_fp4_layout or (activation_quant == "nvfp4" and self.quant_format != "nvfp4"):
            raise Magi2QuantizedExpertError("Native sm_120a activation quantization requires compatible contraction-major FP4 weights.")
        if self.rotation_mode != "off":
            raise Magi2QuantizedExpertError("Native FP4 activation quantization requires expert rotation to be off.")
        with ExitStack() as leases:
            fields = self._packed_segment(
                key, start, stop, device=x.device, group_ids=group_ids, leases=leases, decode_dtype=x.dtype, fused=True,
            )
            payload = GroupedFP4Payload(*fields, self._fp4_meta(self.expert_weight_shape(key)[1:]), self.nvfp4_scale_rule)
            observe_expert_gemm(self, x)
            return sm120_grouped_forward_w4a16_backward(x, payload, ends, activation_quant=activation_quant)

    def _packed_segment(
        self, key, group_start, group_stop, *, device, group_ids=None, leases=None, decode_dtype=None, fused=False, ends=None,
    ):
        if self.has_fused_gate_up and key in {"W_gate", "W_up"}:
            pair = self._packed_segment(
                MAGI2_FUSED_GATE_UP, group_start, group_stop, device=device, group_ids=group_ids,
                leases=leases, decode_dtype=decode_dtype, fused=fused, ends=ends,
            )
            return tuple(value[:, int(key == "W_up")] for value in pair)
        self._require_loaded("W_gate" if key == MAGI2_FUSED_GATE_UP and self.has_fused_gate_up else key)
        count = self.num_groups if group_ids is None else group_ids.numel()
        if not 0 <= group_start < group_stop <= count:
            raise Magi2QuantizedExpertError("MAGI-2 packed expert segment is out of bounds.")
        fields = []
        reader = getattr(self, "_packed_range_reader", None)
        if reader is not None:
            ids = range(group_start, group_stop) if group_ids is None else group_ids[group_start:group_stop].tolist()
        if decode_dtype is not None:
            trace_expert_decode(
                self, (key,), group_start, group_stop, ids if reader is not None else group_ids,
                decode_dtype if self.rotation_mode == "off" else torch.float32, fused=fused, ends=ends,
            )
        if reader is not None and leases is not None:
            names = self._buffer_names(key)
            _submit_before_shared(self, reader, names, ids, device)
            return leases.enter_context(reader.borrow_packed_fields(names, ids, device=device))
        for name in self._buffer_names(key):
            if reader is not None:
                fields.append(reader.get_slices_to_device(name, ids, device=device))
                continue
            value = self._packed_buffer(name)
            if group_ids is None:
                value = value[group_start:group_stop]
            else:
                value = value.index_select(0, group_ids[group_start:group_stop].to(value.device))
            fields.append(value.to(device=device))
        return fields

    def prefetch_segment(self, key, start, stop, *, device, dtype=None, group_ids=None) -> None:
        reader = getattr(self, "_packed_range_reader", None)
        if reader is None:
            return
        ids = range(start, stop) if group_ids is None else group_ids[start:stop].tolist()
        if self.has_fused_gate_up and key in {"W_gate", "W_up"}:
            key = MAGI2_FUSED_GATE_UP
        keys = self._buffer_names(key)
        if isinstance(reader, PackedExpertRangeView):
            reader.prefetch_packed_fields(keys, ids, device=device)
        else:
            for name in keys:
                reader.prefetch_slices_to_device(name, ids, device=device)



def _new_expert_store(
    *, num_groups: int, blocksize: int, quant_format: str, native_nvfp4_layout: bool = False,
    nvfp4_scale_rule: str = "standard", fused_iq1: bool = False,
    rotation_group_size: int = 0, rotation_mode: str = "off",
    learned_rotations: Mapping[str, torch.Tensor] | None = None,
    learned_rotation_fingerprint: str = "",
) -> Magi2Nf4ExpertStore:
    rotation_options = dict(
        rotation_group_size=rotation_group_size, rotation_mode=rotation_mode,
        learned_rotations=learned_rotations, learned_rotation_fingerprint=learned_rotation_fingerprint,
    )
    if quant_format == "nf4":
        if native_nvfp4_layout:
            raise Magi2QuantizedExpertError("The native NVFP4 layout requires NVFP4 expert weights.")
        return Magi2Nf4ExpertStore(
            num_groups=num_groups, blocksize=blocksize, fused_iq1=fused_iq1, **rotation_options,
        )
    return Magi2PackedExpertStore(
        num_groups=num_groups, blocksize=blocksize, quant_format=quant_format, native_nvfp4_layout=native_nvfp4_layout,
        nvfp4_scale_rule=nvfp4_scale_rule, fused_iq1=fused_iq1, **rotation_options,
    )


def iter_magi2_moe_layers(transformer: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Yield ``(module_name, module)`` for every vendored multi-head MoE layer."""
    from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE

    for name, module in transformer.named_modules():
        if isinstance(module, CoreMultiHeadMoE):
            yield name, module


def magi2_expert_store(module: nn.Module) -> Magi2Nf4ExpertStore | None:
    """The NF4 store bound to a vendored MoE layer, if its experts are packed."""
    store = getattr(module, MAGI2_NF4_STORE_ATTR, None)
    return store if isinstance(store, Magi2Nf4ExpertStore) else None


def install_magi2_nf4_expert_stores(
    transformer: nn.Module,
    *,
    blocksize: int = NF4_BLOCKSIZE,
    quant_format: str = "nf4",
    native_nvfp4_layout: bool = False,
    nvfp4_scale_rule: str = "standard",
    fused_iq1: bool = False,
) -> dict[str, Magi2Nf4ExpertStore]:
    """Replace every MoE layer's dense expert parameters with an NF4 store.

    The dense parameters are deleted before any checkpoint tensor is read, so
    the released BF16 expert stack never has to exist in host memory. A layer
    whose experts are already packed is left untouched.
    """
    stores: dict[str, Magi2Nf4ExpertStore] = {}
    for name, module in list(iter_magi2_moe_layers(transformer)):
        existing = magi2_expert_store(module)
        if existing is not None:
            if existing.quant_format != quant_format or (
                bool(getattr(existing, "native_nvfp4_layout", False)) != native_nvfp4_layout
            ) or (
                quant_format == "nvfp4" and getattr(existing, "nvfp4_scale_rule", "standard") != nvfp4_scale_rule
            ):
                raise Magi2QuantizedExpertError("MAGI-2 layer already carries a different packed format.")
            stores[name] = existing
            continue
        store = _new_expert_store(
            num_groups=int(module.local_flatten_num_experts), blocksize=blocksize, quant_format=quant_format,
            native_nvfp4_layout=native_nvfp4_layout,
            nvfp4_scale_rule=nvfp4_scale_rule, fused_iq1=fused_iq1,
        )
        if isinstance(store, Magi2PackedExpertStore):
            store.expected_shapes = {
                key: tuple(module._parameters[key].shape)
                for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES
            }
        for tensor_name in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            if tensor_name in module._parameters:
                del module._parameters[tensor_name]
        module.add_module(MAGI2_NF4_STORE_ATTR, store)
        stores[name] = store
    if not stores:
        raise Magi2QuantizedExpertError(
            "MAGI-2 NF4 expert quantization matched no multi-head MoE layer."
        )
    return stores


def quantize_magi2_experts_in_place(
    transformer: nn.Module,
    *,
    blocksize: int = NF4_BLOCKSIZE,
    quant_format: str = "nf4",
    native_nvfp4_layout: bool = False,
    nvfp4_scale_rule: str = "standard",
    fused_iq1: bool = False,
) -> dict[str, Magi2Nf4ExpertStore]:
    """Quantize already-materialized dense expert parameters, layer by layer.

    Each layer's three tensors are converted and released before the next layer
    is read, so the transient cost is one packed tensor rather than a second
    copy of the expert stack. This path still requires the dense checkpoint to
    have been loaded; ``memory.quantize_experts_on_load`` avoids that.
    """
    from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE

    stores: dict[str, Magi2Nf4ExpertStore] = {}
    for name, module in list(iter_magi2_moe_layers(transformer)):
        if not isinstance(module, CoreMultiHeadMoE):  # pragma: no cover - defensive
            continue
        if magi2_expert_store(module) is not None:
            continue
        store = _new_expert_store(
            num_groups=int(module.local_flatten_num_experts), blocksize=blocksize, quant_format=quant_format,
            native_nvfp4_layout=native_nvfp4_layout,
            nvfp4_scale_rule=nvfp4_scale_rule, fused_iq1=fused_iq1,
        )
        for tensor_name in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            parameter = module._parameters.get(tensor_name)
            if parameter is None:
                raise Magi2QuantizedExpertError(
                    f"MAGI-2 MoE layer '{name}' has no dense '{tensor_name}' to quantize."
                )
            if bool(parameter.requires_grad):
                raise Magi2QuantizedExpertError(
                    "MAGI-2 routed experts must be frozen before they are packed; "
                    f"'{name}.{tensor_name}' requires a gradient."
                )
            store.quantize_dense(tensor_name, parameter.data)
            del module._parameters[tensor_name]
        module.add_module(MAGI2_NF4_STORE_ATTR, store)
        stores[name] = store
    if not stores:
        raise Magi2QuantizedExpertError(
            "MAGI-2 NF4 expert quantization matched no multi-head MoE layer."
        )
    return stores


def stream_quantize_magi2_experts(
    transformer: nn.Module,
    *,
    checkpoint_dir: str,
    blocksize: int = NF4_BLOCKSIZE,
    quant_format: str = "nf4",
    native_nvfp4_layout: bool = False,
    nvfp4_scale_rule: str = "standard",
    fused_iq1: bool = False,
) -> dict[str, Magi2Nf4ExpertStore]:
    """Read the released expert shards one tensor at a time and pack them.

    Every routed tensor is read from its safetensors shard, quantized, and
    dropped before the next one is read, so the peak host cost is one dense
    expert tensor rather than the whole expert stack. Missing tensors fail
    explicitly: an incomplete packed layer is a lineage mismatch, not a
    degraded mode.
    """
    from safetensors import safe_open

    from mirai.vendors.magi2_preview.infra.checkpoint.magi2_checkpointing import (
        read_safetensors_weight_map,
    )

    weight_map = read_safetensors_weight_map(str(checkpoint_dir))
    stores = install_magi2_nf4_expert_stores(
        transformer, blocksize=blocksize, quant_format=quant_format, native_nvfp4_layout=native_nvfp4_layout,
        nvfp4_scale_rule=nvfp4_scale_rule, fused_iq1=fused_iq1,
    )
    pending = []
    for module_name, store in stores.items():
        for tensor_name in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            if store.is_loaded(tensor_name):
                continue
            key = f"{module_name}.{tensor_name}" if module_name else tensor_name
            shard = weight_map.get(key)
            if shard is None:
                raise Magi2QuantizedExpertError(
                    f"MAGI-2 checkpoint under '{checkpoint_dir}' has no tensor "
                    f"'{key}'; quantized expert loading requires the released "
                    "routed expert stack."
                )
            pending.append((store, tensor_name, key, shard))
    for store, tensor_name, key, shard in pending:
        with safe_open(shard, framework="pt") as handle:
            dense = handle.get_tensor(key)
        store.quantize_dense(tensor_name, dense)
        del dense
    return stores
