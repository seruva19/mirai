"""Segment materialization for MAGI-2 expert weights stored in shared bases."""

from __future__ import annotations

import hashlib
import json

import torch

from mirai.core.models.compressed_weights.factorization.shared_basis import factorize_shared_basis_blocks
from mirai.core.models.compressed_weights.factorization.mixture_basis import (
    MixtureBasisBlockSource, _activate, factorize_mixture_basis_experts,
)

from .quantized_experts import (
    MAGI2_NF4_STORE_ATTR, MAGI2_ROUTED_EXPERT_TENSOR_NAMES, Magi2Nf4ExpertStore, PackedExpertRangeView,
    _new_expert_store, iter_magi2_moe_layers,
)

MAGI2_BASIS_SOURCE_METADATA = "magi2_basis_source_sha256"


def fingerprint_magi2_basis_checkpoint(checkpoint_dir: str) -> str:
    """Identify the complete name-to-shard content mapping independently of its path."""
    from mirai.core.lineage import sha256_file
    from mirai.vendors.magi2_preview.infra.checkpoint.magi2_checkpointing import read_safetensors_weight_map

    weight_map = read_safetensors_weight_map(checkpoint_dir)
    if not weight_map:
        raise ValueError("MAGI-2 basis checkpoint has no source tensors.")
    shard_digests = {path: sha256_file(path) for path in sorted(set(weight_map.values()))}
    inventory = [(key, shard_digests[path]) for key, path in sorted(weight_map.items())]
    return hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode("utf-8")).hexdigest()


class Magi2SharedBasisExpertStore(Magi2Nf4ExpertStore):
    """Keep frozen projection factors and reconstruct only requested groups."""

    quant_format = "shared_basis"

    def bind_packed_range_reader(self, reader) -> None:
        super().bind_packed_range_reader(reader, retain={f"{key}_basis" for key in self._shapes})

    def prefetch_segment(self, key, start, stop, *, device, dtype=None, group_ids=None):
        if self.packed_prefetch_enabled:
            ids = range(start, stop) if group_ids is None else group_ids[start:stop].tolist()
            self._packed_range_reader.prefetch_slices_to_device(f"{key}_coefficients", ids, device=device, dtype=dtype)

    def __init__(self, *, num_groups: int) -> None:
        super().__init__(num_groups=num_groups)
        self._axes: dict[str, str] = {}

    @torch.no_grad()
    def factorize_projection(
        self, key: str, source: torch.Tensor, *, rank: int, factor_dtype: str = "bfloat16",
    ) -> None:
        if key not in MAGI2_ROUTED_EXPERT_TENSOR_NAMES or source.ndim != 3 or source.shape[0] != self.num_groups:
            raise ValueError("MAGI-2 shared-basis projection has incompatible shape or key.")
        self.factorize_projection_blocks(
            key, lambda start, stop: source[start:stop],
            shape=tuple(source.shape), source_dtype=source.dtype, rank=rank, factor_dtype=factor_dtype,
        )

    def factorize_projection_blocks(self, key, load_block, *, shape, source_dtype, rank, factor_dtype):
        # MAGI-2 multiplies row activations by [in, out] matrices.
        groups, inputs, outputs = shape

        def load_transposed(start, stop):
            value = load_block(start, stop)
            if not value.is_floating_point():
                raise ValueError(f"MAGI-2 shared-basis projection {key!r} requires floating-point weights.")
            return value.to(dtype=source_dtype).transpose(-1, -2)

        factors = factorize_shared_basis_blocks(
            load_transposed, shape=(groups, outputs, inputs), rank=rank, factor_dtype=factor_dtype,
        )
        self._set_buffer(f"{key}_basis", factors.basis.detach())
        self._set_buffer(f"{key}_coefficients", factors.coefficients.detach())
        self._axes[key] = factors.axis
        self._shapes[key] = shape
        self._dtypes[key] = source_dtype

    @torch.no_grad()
    def materialize_segment(self, key, group_start, group_stop, *, dtype, device, group_ids=None):
        self._require_loaded(key)
        count = self.num_groups if group_ids is None else group_ids.numel()
        if not 0 <= group_start < group_stop <= count:
            raise ValueError("MAGI-2 shared-basis segment is out of bounds.")
        selected = self._select_group_buffer(
            f"{key}_coefficients", group_start, group_stop, device=device, dtype=dtype, group_ids=group_ids,
        )
        basis = self._shared_buffer(f"{key}_basis", device=device, dtype=dtype)
        dense = selected @ basis if self._axes[key] == "right" else basis @ selected
        return dense.transpose(-1, -2).contiguous()

    def expected_buffers(self) -> set[str]:
        return {f"{key}_{part}" for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES for part in ("basis", "coefficients")}

    def packed_state_descriptor(self):
        if not self.is_fully_loaded():
            raise ValueError("MAGI-2 shared-basis store is incomplete.")
        return {
            "num_groups": self.num_groups,
            "expert_shapes": self._shapes,
            "expert_dtypes": {key: str(dtype).removeprefix("torch.") for key, dtype in self._dtypes.items()},
            "axes": self._axes,
            "buffers": sorted(self.expected_buffers()),
        }

    def restore_packed_state(self, *, descriptor, buffers, expected_rank=None):
        shapes = descriptor["expert_shapes"]
        dtypes = descriptor["expert_dtypes"]
        axes = descriptor["axes"]
        keys = set(MAGI2_ROUTED_EXPERT_TENSOR_NAMES)
        if (
            descriptor["num_groups"] != self.num_groups or set(buffers) != self.expected_buffers()
            or set(shapes) != keys or set(dtypes) != keys or set(axes) != keys
        ):
            raise ValueError("MAGI-2 shared-basis artifact has incompatible projection metadata.")
        allowed = {torch.float32, torch.float16, torch.bfloat16}
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            groups, inputs, outputs = shapes[key]
            axis = axes[key]
            basis = buffers[f"{key}_basis"]
            coefficients = buffers[f"{key}_coefficients"]
            dtype = getattr(torch, str(dtypes[key]), None)
            if basis.ndim != 2 or axis not in {"left", "right"}:
                raise ValueError(f"Invalid shared basis for {key!r}.")
            rank = basis.shape[0 if axis == "right" else 1]
            basis_shape = (rank, inputs) if axis == "right" else (outputs, rank)
            coeff_shape = (groups, outputs, rank) if axis == "right" else (groups, rank, inputs)
            if (
                groups != self.num_groups or not 0 < rank <= min(inputs, outputs)
                or (expected_rank is not None and rank != expected_rank)
                or basis.shape != basis_shape or coefficients.shape != coeff_shape
                or dtype not in allowed or basis.dtype not in allowed or coefficients.dtype != basis.dtype
                or not torch.isfinite(basis).all() or not torch.isfinite(coefficients).all()
            ):
                raise ValueError(f"Invalid shared-basis factors for {key!r}.")
        for name, value in buffers.items():
            self._set_buffer(name, value)
        self._axes = dict(axes)
        self._shapes = {key: tuple(shape) for key, shape in shapes.items()}
        self._dtypes = {key: getattr(torch, dtypes[key]) for key in keys}


class Magi2MixtureBasisExpertStore(Magi2Nf4ExpertStore):
    """Factorize gate/up and retain the ordinary packed down projection."""

    quant_format = "mixture_basis"

    def bind_packed_range_reader(self, reader) -> None:
        super().bind_packed_range_reader(reader, retain={"W_gate_bases", "W_up_bases"})
        self.down.bind_packed_range_reader(PackedExpertRangeView(reader, "down."))

    def prefetch_segment(self, key, start, stop, *, device, dtype=None, group_ids=None):
        if not self.packed_prefetch_enabled:
            return
        if key == "W_down":
            self.down.prefetch_segment(key, start, stop, device=device, dtype=dtype, group_ids=group_ids)
            return
        ids = range(start, stop) if group_ids is None else group_ids[start:stop].tolist()
        self._packed_range_reader.prefetch_slices_to_device(f"{key}_transforms", ids, device=device, dtype=dtype)
        self._packed_range_reader.prefetch_slices_to_device(f"{key}_coefficients", ids, device=device, dtype=torch.float32)

    def __init__(self, *, num_groups: int, down_format: str, blocksize: int = 64) -> None:
        super().__init__(num_groups=num_groups, blocksize=blocksize)
        self.down = _new_expert_store(num_groups=num_groups, blocksize=blocksize, quant_format=down_format)
        self._activations: dict[str, str] = {}

    def packed_state_descriptor(self):
        if not self.is_fully_loaded():
            raise ValueError("MAGI-2 mixture-basis store is incomplete.")
        return {
            "num_groups": self.num_groups, "expert_shapes": self._shapes,
            "expert_dtypes": {key: str(dtype).removeprefix("torch.") for key, dtype in self._dtypes.items()},
            "activations": self._activations, "down_format": self.down.quant_format,
            "down": self.down.packed_state_descriptor(keys=("W_down",)),
        }

    def restore_mixture_state(self, descriptor, buffers, *, expected_rank=None, expected_count=None):
        from mirai.core.models.compressed_weights.factorization.mixture_basis import MIXTURE_BASIS_ACTIVATIONS

        keys = ("W_gate", "W_up")
        shapes = descriptor["expert_shapes"]
        activations = descriptor["activations"]
        down_spec = descriptor["down"]
        names = {f"{key}_{part}" for key in keys for part in ("transforms", "bases", "coefficients")}
        if (
            descriptor["num_groups"] != self.num_groups or set(activations) != set(keys)
            or tuple(down_spec["expert_shapes"]["W_down"]) != tuple(shapes["W_down"])
            or set(buffers) != names | {f"down.{name}" for name in down_spec["buffers"]}
        ):
            raise ValueError("Invalid MAGI-2 mixture-basis inventory.")
        dtypes = {key: getattr(torch, str(descriptor["expert_dtypes"][key]), None) for key in shapes}
        allowed = {torch.float16, torch.bfloat16, torch.float32}
        if any(dtype not in allowed for dtype in dtypes.values()):
            raise ValueError("Invalid MAGI-2 mixture-basis projection dtype.")
        for key in keys:
            groups, inputs, outputs = shapes[key]
            transforms, bases, coefficients = (buffers[f"{key}_{part}"] for part in ("transforms", "bases", "coefficients"))
            count, rank, _ = bases.shape
            if (
                not 0 < count <= groups or not 0 < rank <= min(inputs, outputs)
                or (expected_rank is not None and rank != expected_rank)
                or (expected_count is not None and count != expected_count)
                or bases.shape != (count, rank, inputs)
                or transforms.shape != (groups, outputs, rank) or coefficients.shape != (groups, count)
                or activations[key] not in MIXTURE_BASIS_ACTIVATIONS
                or any(t.dtype not in allowed or not torch.isfinite(t).all() for t in (transforms, bases, coefficients))
                or (coefficients < 0).any() or (coefficients.float().sum(dim=1) <= 0).any()
            ):
                raise ValueError(f"Invalid MAGI-2 mixture-basis factors for {key!r}.")
        down_buffers = {name.removeprefix("down."): value for name, value in buffers.items() if name.startswith("down.")}
        self.down.restore_packed_state(descriptor=down_spec, buffers=down_buffers, keys=("W_down",))
        if self.down.expert_weight_dtype("W_down") != dtypes["W_down"]:
            raise ValueError("Invalid MAGI-2 mixture-basis down projection dtype.")
        for name in names:
            self._set_buffer(name, buffers[name])
        self._shapes = {key: tuple(shape) for key, shape in shapes.items()}
        self._dtypes = dtypes
        self._activations = dict(activations)

    def factorize_projection(self, key: str, source: torch.Tensor, **factor_options) -> None:
        if key not in MAGI2_ROUTED_EXPERT_TENSOR_NAMES or source.ndim != 3 or source.shape[0] != self.num_groups:
            raise ValueError("MAGI-2 mixture-basis projection has incompatible shape or key.")
        if key == "W_down":
            self.down.quantize_dense(key, source)
        else:
            self._fit_projection(key, source.detach().transpose(-1, -2), source.dtype, **factor_options)
            return
        self._shapes[key] = tuple(source.shape)
        self._dtypes[key] = self.down.expert_weight_dtype(key) if key == "W_down" else source.dtype

    def _fit_projection(self, key, source, source_dtype, **factor_options):
        with torch.enable_grad():
            factors = factorize_mixture_basis_experts(source, **factor_options)
        for name in ("transforms", "bases", "coefficients"):
            self._set_buffer(f"{key}_{name}", getattr(factors, name).detach())
        self._activations[key] = factors.activation
        groups, outputs, inputs = factors.shape
        self._shapes[key] = (groups, inputs, outputs)
        self._dtypes[key] = source_dtype

    @torch.no_grad()
    def materialize_segment(self, key, group_start, group_stop, *, dtype, device, group_ids=None):
        self._require_loaded(key)
        if key == "W_down":
            return self.down.materialize_segment(
                key, group_start, group_stop, dtype=dtype, device=device, group_ids=group_ids,
            )
        count = self.num_groups if group_ids is None else group_ids.numel()
        if not 0 <= group_start < group_stop <= count:
            raise ValueError("MAGI-2 mixture-basis segment is out of bounds.")
        transforms = self._select_group_buffer(
            f"{key}_transforms", group_start, group_stop, device=device, dtype=dtype, group_ids=group_ids,
        )
        coefficients = self._select_group_buffer(
            f"{key}_coefficients", group_start, group_stop, device=device, dtype=torch.float32, group_ids=group_ids,
        )
        coefficients = coefficients / coefficients.sum(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
        bases = self._shared_buffer(f"{key}_bases", device=device, dtype=dtype)
        mixed = torch.einsum("gk,kri->gri", coefficients.to(dtype), bases)
        dense = transforms @ _activate(mixed, self._activations[key])
        return dense.transpose(-1, -2).contiguous()


def factorize_magi2_shared_basis_experts(
    transformer: torch.nn.Module, *, rank: int, factor_dtype: str = "bfloat16",
) -> dict[str, Magi2SharedBasisExpertStore]:
    """Replace frozen native expert projections with shared-basis stores."""
    layers = dict(iter_magi2_moe_layers(transformer))
    if not layers:
        raise ValueError("MAGI-2 shared-basis factorization matched no expert layers.")
    stores = {}
    for name, layer in layers.items():
        weights = {key: layer._parameters.get(key) for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES}
        if any(weight is None or weight.requires_grad or weight.is_meta for weight in weights.values()):
            raise ValueError("MAGI-2 shared-basis factorization requires materialized frozen projections.")
        groups = weights["W_gate"].shape[0]
        store = Magi2SharedBasisExpertStore(num_groups=groups)
        for key, weight in weights.items():
            store.factorize_projection(key, weight, rank=rank, factor_dtype=factor_dtype)
        stores[name] = store
    for name, layer in layers.items():
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            del layer._parameters[key]
        layer.add_module(MAGI2_NF4_STORE_ATTR, stores[name])
    return stores


def stream_factorize_magi2_shared_basis_experts(
    transformer: torch.nn.Module, *, checkpoint_dir: str, rank: int, factor_dtype: str = "bfloat16",
) -> dict[str, Magi2SharedBasisExpertStore]:
    """Build all stores from source shards before replacing any expert parameters."""
    def read_projection(store, key, source, target, full_key):
        store.factorize_projection_blocks(
            key, lambda start, stop: source[start:stop],
            shape=tuple(target.shape), source_dtype=target.dtype, rank=rank, factor_dtype=factor_dtype,
        )

    return _stream_basis_experts(
        transformer, checkpoint_dir, Magi2SharedBasisExpertStore, read_projection,
    )


def stream_factorize_magi2_mixture_basis_experts(
    transformer: torch.nn.Module, *, checkpoint_dir: str, rank: int,
    basis_count: int, optimization_steps: int, down_format: str, blocksize: int,
) -> dict[str, Magi2MixtureBasisExpertStore]:
    def create_store(*, num_groups):
        return Magi2MixtureBasisExpertStore(num_groups=num_groups, down_format=down_format, blocksize=blocksize)

    def read_projection(store, key, source, target, full_key):
        if key != "W_down":
            groups, inputs, outputs = target.shape

            def read_block(experts, rows):
                value = source[experts, :, rows]
                if not value.is_floating_point():
                    raise ValueError(f"MAGI-2 mixture-basis projection {full_key!r} requires floating-point weights.")
                return value.to(dtype=target.dtype).transpose(-1, -2)

            store._fit_projection(
                key, MixtureBasisBlockSource((groups, outputs, inputs), read_block),
                target.dtype, rank=rank, basis_count=basis_count, optimization_steps=optimization_steps,
            )
            return
        value = source[:]
        if not value.is_floating_point():
            raise ValueError(f"MAGI-2 mixture-basis projection {full_key!r} requires floating-point weights.")
        store.factorize_projection(
            key, value.to(dtype=target.dtype), rank=rank,
            basis_count=basis_count, optimization_steps=optimization_steps,
        )

    return _stream_basis_experts(transformer, checkpoint_dir, create_store, read_projection)


def _stream_basis_experts(transformer, checkpoint_dir, create_store, read_projection):
    from safetensors import safe_open

    from mirai.vendors.magi2_preview.infra.checkpoint.magi2_checkpointing import read_safetensors_weight_map

    layers = dict(iter_magi2_moe_layers(transformer))
    if not layers:
        raise ValueError("MAGI-2 shared-basis factorization matched no expert layers.")
    weight_map = read_safetensors_weight_map(checkpoint_dir)
    stores = {}
    for name, layer in layers.items():
        store = create_store(num_groups=layer.local_flatten_num_experts)
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            full_key = f"{name}.{key}"
            if full_key not in weight_map:
                raise ValueError(f"MAGI-2 checkpoint is missing factorization projection {full_key!r}.")
            target = layer._parameters[key]
            with safe_open(weight_map[full_key], framework="pt", device="cpu") as shard:
                source = shard.get_slice(full_key)
                if tuple(source.get_shape()) != target.shape:
                    raise ValueError(f"MAGI-2 factorization projection {full_key!r} has incompatible shape.")
                read_projection(store, key, source, target, full_key)
        stores[name] = store
    for name, layer in layers.items():
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            del layer._parameters[key]
        layer.add_module(MAGI2_NF4_STORE_ATTR, stores[name])
    return stores
