"""Versioned safetensors persistence for MAGI-2 packed routed experts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
import re
from pathlib import Path
from typing import Any

import torch
from mirai.core.models.compressed_weights.packed.packed_storage_alignment import (
    GDS_STORAGE_ALIGNMENT_BYTES, read_safetensors_storage_alignment, save_safetensors_with_storage_alignment,
)
from mirai.core.models.magi2_preview.basis_experts import Magi2MixtureBasisExpertStore, Magi2SharedBasisExpertStore
from mirai.core.models.magi2_preview.mixed_experts import Magi2MixedExpertStore
from mirai.core.models.magi2_preview.quantized_experts import (
    MAGI2_NF4_STORE_ATTR,
    MAGI2_ROUTED_EXPERT_TENSOR_NAMES,
    MAGI2_FUSED_GATE_UP,
    MAGI2_NF4_GROUP_FIELDS,
    MAGI2_NF4_CODE_FIELDS,
    MAGI2_PACKED_EXPERT_FORMATS,
    Magi2Nf4ExpertStore,
    Magi2PackedExpertStore,
    PackedExpertRangeView,
    _new_expert_store,
    iter_magi2_moe_layers,
    magi2_expert_store,
)


MAGI2_PACKED_EXPERT_SCHEMA = "mirai.magi2_preview.nf4_experts"
MAGI2_PACKED_EXPERT_SCHEMA_VERSION = 3
_MULTIFORMAT_SCHEMA_VERSION = 4
_MIXED_SCHEMA_VERSION = 5
_ROTATED_MIXED_SCHEMA_VERSION = 6
_SHARED_BASIS_SCHEMA_VERSION = 7
_MIXTURE_BASIS_SCHEMA_VERSION = 8
_NATIVE_NVFP4_SCHEMA_VERSION = 9
_MANIFEST_FILE = "manifest.json"
_CHECKPOINT_PROFILE_MANIFEST_LIMIT = 4 * 1024**2
_PRUNING_DIGEST_KEY = "head_expert_pruning_digest"
_CONSOLIDATION_DIGEST_KEY = "head_expert_consolidation_digest"


class Magi2PackedExpertStateError(ValueError):
    """Raised when a packed MAGI-2 expert artifact is incompatible."""


def _validate_pruning_topology(transformer: torch.nn.Module, digest: bytes | None) -> None:
    if digest is not None and (not isinstance(digest, bytes) or len(digest) != 32):
        raise Magi2PackedExpertStateError("Packed MAGI-2 expert pruning digest must contain 32 bytes.")
    pruned = any(getattr(layer, "_mirai_experts_pruned", False) for _, layer in iter_magi2_moe_layers(transformer))
    if pruned != (digest is not None):
        raise Magi2PackedExpertStateError("Packed MAGI-2 expert pruning lineage requires a matching topology.")


def _head_layout(layer: torch.nn.Module) -> dict[str, int]:
    return {"num_heads": layer.local_num_heads, "experts_per_head": layer.num_experts}


def _consolidation_digest_hex(transformer: torch.nn.Module, digest: bytes | None) -> str | None:
    aliased = any(
        getattr(layer, "_mirai_expert_aliases", None) is not None for _, layer in iter_magi2_moe_layers(transformer)
    )
    if aliased != (digest is not None) or (
        digest is not None and (not isinstance(digest, bytes) or len(digest) != 32)
    ):
        raise Magi2PackedExpertStateError("Packed MAGI-2 consolidation requires a matching plan digest.")
    return None if digest is None else digest.hex()


def save_magi2_nf4_packed_state(
    path: str | Path,
    transformer: torch.nn.Module,
    *,
    metadata: dict[str, str] | None = None,
    fuse_gate_up: bool = False,
    pruning_digest: bytes | None = None,
    consolidation_digest: bytes | None = None,
    storage_alignment_bytes: int = 0,
) -> Path:
    """Write the already-quantized expert stores without dense reconstruction."""

    from safetensors.torch import save_file

    if type(storage_alignment_bytes) is not int or storage_alignment_bytes not in {0, GDS_STORAGE_ALIGNMENT_BYTES}:
        raise Magi2PackedExpertStateError("Packed MAGI-2 expert export requires zero or 4096-byte alignment.")
    consolidation_hex = _consolidation_digest_hex(transformer, consolidation_digest)
    _validate_pruning_topology(transformer, pruning_digest)
    target = Path(path).expanduser()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(
            f"Packed MAGI-2 export directory must be empty: {target}"
        )
    target.mkdir(parents=True, exist_ok=True)
    layers: dict[str, Any] = {}
    quant_format = None
    mixed = None
    mixed_lineage = None
    native_nvfp4_layout = False
    nvfp4_scale_rule = "standard"
    rotation_group_size = 0
    rotation_mode = "off"
    for layer_index, (module_name, module) in enumerate(
        iter_magi2_moe_layers(transformer)
    ):
        store = magi2_expert_store(module)
        if store is None or not store.is_fully_loaded():
            raise Magi2PackedExpertStateError(
                f"MAGI-2 layer '{module_name}' has no complete NF4 expert store."
            )
        if quant_format is None:
            quant_format = store.quant_format
            mixed = isinstance(store, Magi2MixedExpertStore)
            mixed_lineage = store.lineage if mixed else None
            native_nvfp4_layout = bool(getattr(store, "native_nvfp4_layout", False))
            nvfp4_scale_rule = getattr(store, "nvfp4_scale_rule", "standard")
            rotation_group_size = store.rotation_group_size if mixed else 0
            rotation_mode = store.rotation_mode if mixed else "off"
        if (
            quant_format != store.quant_format or mixed != isinstance(store, Magi2MixedExpertStore)
            or native_nvfp4_layout != bool(getattr(store, "native_nvfp4_layout", False))
            or nvfp4_scale_rule != getattr(store, "nvfp4_scale_rule", "standard")
            or (fuse_gate_up and (mixed or quant_format not in {"nf4", "nvfp4"}))
        ):
            raise Magi2PackedExpertStateError("Incompatible gate/up or packed format across expert layers.")
        if mixed and (
            store.lineage != mixed_lineage or store.rotation_group_size != rotation_group_size
            or store.rotation_mode != rotation_mode
        ):
            raise Magi2PackedExpertStateError("Mixed MAGI-2 layers must share one precision plan.")
        descriptor = store.packed_state_descriptor()
        tensors: dict[str, torch.Tensor] = {}
        reader = getattr(store, "_packed_range_reader", None)
        if reader is not None and fuse_gate_up and not store.has_fused_gate_up:
            raise Magi2PackedExpertStateError("Fuse gate/up before enabling MAGI-2 packed range reads.")
        buffers = (
            ((name, reader[name]) for name in sorted(reader))
            if reader is not None else
            store.fused_gate_up_buffers().items()
            if fuse_gate_up and not store.has_fused_gate_up
            else store.named_buffers(recurse=bool(mixed) or isinstance(store, Magi2MixtureBasisExpertStore))
        )
        for buffer_name, value in buffers:
            tensors[buffer_name] = value.detach().cpu().contiguous()
        descriptor["buffers"] = sorted(tensors)
        descriptor["fused_gate_up"] = any(name.startswith(f"{MAGI2_FUSED_GATE_UP}_") for name in tensors)
        shard_name = f"layer_{layer_index:03d}.safetensors"
        save_safetensors_with_storage_alignment(
            save_file, tensors, target / shard_name, metadata=None, alignment_bytes=storage_alignment_bytes,
        )
        layers[module_name] = {"shard": shard_name, "head_layout": _head_layout(module), **descriptor}
        aliases = getattr(module, "_mirai_expert_aliases", None)
        if aliases is not None:
            layers[module_name]["logical_to_physical"] = aliases
    if not layers:
        raise Magi2PackedExpertStateError(
            "MAGI-2 packed expert export matched no routed-expert layers."
        )
    manifest = {
        "schema": MAGI2_PACKED_EXPERT_SCHEMA,
        "schema_version": (
            _NATIVE_NVFP4_SCHEMA_VERSION if native_nvfp4_layout else
            _SHARED_BASIS_SCHEMA_VERSION if quant_format == "shared_basis" else
            _MIXTURE_BASIS_SCHEMA_VERSION if quant_format == "mixture_basis" else
            _ROTATED_MIXED_SCHEMA_VERSION if rotation_mode == "hadamard" else
            _MIXED_SCHEMA_VERSION if mixed else _MULTIFORMAT_SCHEMA_VERSION
            if quant_format != "nf4"
            else (MAGI2_PACKED_EXPERT_SCHEMA_VERSION if any(layer["fused_gate_up"] for layer in layers.values()) else 2)
        ),
        "quant_format": quant_format,
        "layers": layers,
        "metadata": dict(metadata or {}),
    }
    if quant_format == "nvfp4" and nvfp4_scale_rule != "standard":
        manifest["nvfp4_scale_rule"] = nvfp4_scale_rule
    if pruning_digest is not None:
        manifest[_PRUNING_DIGEST_KEY] = pruning_digest.hex()
    if consolidation_hex is not None:
        manifest[_CONSOLIDATION_DIGEST_KEY] = consolidation_hex
    if storage_alignment_bytes:
        manifest["storage_alignment_bytes"] = storage_alignment_bytes
    (target / _MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return target


def validate_magi2_fp8_calibration_shape(width: int, hidden: int, max_rows: int) -> None:
    if (type(width) is not int or type(hidden) is not int
            or not 1 <= width <= 4096 or not 1 <= hidden <= 16384
            or 3 * width * hidden > 8_388_608
            or max_rows * max(width, hidden) > 4_194_304):
        raise ValueError("Expert shape or row allocation exceeds the bounded calibration limit.")


def _fp8_group_payload_sha256(buffers: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(buffers):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(memoryview(buffers[name].view(torch.uint8).numpy()).cast("B"))
    return digest.hexdigest()


def load_magi2_fp8_checkpoint_group(
    path: Path, layer: str, group: int, *, max_rows: int,
) -> tuple[Magi2PackedExpertStore, dict[str, object]]:
    """Restore one physical FP8 group without loading the complete layer shard."""
    from safetensors import safe_open

    if not isinstance(layer, str) or not layer or len(layer) > 512 or type(group) is not int or group < 0:
        raise ValueError("A bounded layer name and nonnegative physical group are required.")
    manifest_path = path.expanduser() / "manifest.json"
    with manifest_path.open("rb") as manifest_file:
        manifest_bytes = manifest_file.read(_CHECKPOINT_PROFILE_MANIFEST_LIMIT + 1)
    if len(manifest_bytes) > _CHECKPOINT_PROFILE_MANIFEST_LIMIT:
        raise ValueError("Packed expert manifest exceeds the calibration limit.")
    manifest = json.loads(manifest_bytes)
    if (not isinstance(manifest, dict) or manifest.get("schema") != MAGI2_PACKED_EXPERT_SCHEMA
            or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 4
            or manifest.get("quant_format") != "fp8"
            or not isinstance(manifest.get("metadata"), dict)):
        raise ValueError("Calibration requires a uniform, unfused FP8 MAGI-2 packed artifact.")
    layers = manifest.get("layers")
    spec = layers.get(layer) if isinstance(layers, dict) else None
    if not isinstance(spec, dict) or spec.get("fused_gate_up", False) is not False:
        raise ValueError("The selected packed layer is missing or has a fused layout.")
    groups = spec.get("num_groups")
    shapes = spec.get("expert_shapes")
    keys = ("W_gate", "W_up", "W_down")
    if (type(groups) is not int or not 1 <= groups <= 65536 or group >= groups
            or not isinstance(shapes, dict) or set(shapes) != set(keys)
            or any(not isinstance(shapes[key], list) or len(shapes[key]) != 3
                   or any(type(value) is not int or value <= 0 for value in shapes[key])
                   for key in keys)):
        raise ValueError("The selected packed layer has invalid groups or projection shapes.")
    _, width, hidden = shapes["W_gate"]
    if (shapes["W_gate"] != [groups, width, hidden]
            or shapes["W_up"] != [groups, width, hidden]
            or shapes["W_down"] != [groups, hidden, width]):
        raise ValueError("The selected packed layer has incompatible projection shapes.")
    validate_magi2_fp8_calibration_shape(width, hidden, max_rows)
    store = Magi2PackedExpertStore(num_groups=1, quant_format="fp8")
    expected_buffers = store.expected_buffers()
    inventory = spec.get("buffers")
    shard = spec.get("shard")
    if (not isinstance(inventory, list) or len(inventory) != len(expected_buffers)
            or any(not isinstance(name, str) for name in inventory)
            or set(inventory) != expected_buffers or not isinstance(shard, str) or not shard
            or any(char in shard for char in "/\\:") or shard in {".", ".."}):
        raise ValueError("The selected packed layer has an invalid shard or buffer inventory.")
    buffers = {}
    with safe_open(str(manifest_path.parent / shard), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != expected_buffers:
            raise ValueError("The selected packed shard has an invalid buffer inventory.")
        for key in keys:
            _, rows, columns = shapes[key]
            for suffix, shape in (("codes", (groups, rows, columns)),
                                  ("scales", (groups, (rows + 127) // 128, (columns + 127) // 128))):
                name = f"{key}_{suffix}"
                view = handle.get_slice(name)
                if tuple(view.get_shape()) != shape:
                    raise ValueError(f"Packed buffer '{name}' does not match the declared shape.")
                buffers[name] = view[group:group + 1].clone().contiguous()
    descriptor = {
        "num_groups": 1,
        "expert_shapes": {key: [1, *shapes[key][1:]] for key in keys},
        "expert_dtypes": spec.get("expert_dtypes"),
    }
    store.restore_packed_state(descriptor=descriptor, buffers=buffers)
    return store, {
        "kind": "packed_checkpoint_group", "layer": layer, "physical_group": group,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "group_payload_sha256": _fp8_group_payload_sha256(buffers),
    }


def verify_magi2_fp8_checkpoint_group(
    transformer: torch.nn.Module, stores: dict[str, Magi2Nf4ExpertStore], *,
    layer: str, group: int, manifest_sha256: str, group_payload_sha256: str,
) -> None:
    """Verify one group through the same bound host reader used for execution."""
    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

    layers = dict(iter_magi2_moe_layers(transformer))
    if not stores or set(stores) != set(layers) or layer not in stores:
        raise ValueError("Checkpoint profile layer does not match the bound MAGI-2 stores.")
    store = stores[layer]
    view = getattr(store, "_packed_range_reader", None)
    if (type(store) is not Magi2PackedExpertStore or store.quant_format != "fp8"
            or not isinstance(view, PackedExpertRangeView)
            or not isinstance(view.reader, StreamingPackedTensorMapping)
            or view.reader.stream_backend not in {"staged", "direct_io", "io_uring"}):
        raise ValueError("Checkpoint profile requires a bound host-backed FP8 packed stream.")
    for name, candidate in stores.items():
        candidate_view = getattr(candidate, "_packed_range_reader", None)
        if (magi2_expert_store(layers[name]) is not candidate
                or not isinstance(candidate_view, PackedExpertRangeView)
                or candidate_view.reader is not view.reader or candidate_view.prefix != f"{name}:"
                or candidate_view.manifest_sha256 != view.manifest_sha256
                or candidate_view.manifest_size != view.manifest_size):
            raise ValueError("Checkpoint profile requires one bound packed artifact for all MAGI-2 layers.")
    if (type(view.manifest_size) is not int
            or not 1 <= view.manifest_size <= _CHECKPOINT_PROFILE_MANIFEST_LIMIT):
        raise ValueError("Bound packed manifest exceeds the checkpoint profile limit.")
    if view.manifest_sha256 != manifest_sha256:
        raise ValueError("Checkpoint profile manifest fingerprint mismatch.")
    if type(group) is not int or not 0 <= group < store.num_groups <= 65536:
        raise ValueError("Checkpoint profile physical group is outside the bound layer.")
    keys = ("W_gate", "W_up", "W_down")
    shapes = {key: store.expert_weight_shape(key) for key in keys}
    _, width, hidden = shapes["W_gate"]
    if (shapes["W_gate"] != (store.num_groups, width, hidden)
            or shapes["W_up"] != (store.num_groups, width, hidden)
            or shapes["W_down"] != (store.num_groups, hidden, width)):
        raise ValueError("Checkpoint profile bound projection shapes are incompatible.")
    validate_magi2_fp8_calibration_shape(width, hidden, 1)
    buffers = {}
    for key in keys:
        _, rows, columns = shapes[key]
        for suffix, shape, dtype in (
            ("codes", (store.num_groups, rows, columns), "U8"),
            ("scales", (store.num_groups, (rows + 127) // 128, (columns + 127) // 128), "F32"),
        ):
            name = f"{key}_{suffix}"
            if view.reader.tensor_shape_dtype(view.prefix + name) != (shape, dtype):
                raise ValueError(f"Checkpoint profile bound buffer '{name}' has an invalid layout.")
            buffers[name] = view.get_slice(name, group).unsqueeze(0).contiguous()
    descriptor = store.packed_state_descriptor()
    descriptor["num_groups"] = 1
    descriptor["expert_shapes"] = {key: [1, *shapes[key][1:]] for key in keys}
    selected = Magi2PackedExpertStore(num_groups=1, quant_format="fp8")
    selected.restore_packed_state(descriptor=descriptor, buffers=buffers)
    if _fp8_group_payload_sha256(buffers) != group_payload_sha256:
        raise ValueError("Checkpoint profile group payload fingerprint mismatch.")


def load_magi2_nf4_packed_state(
    path: str | Path,
    transformer: torch.nn.Module,
    *,
    blocksize: int,
    quant_format: str = "nf4",
    expected_metadata: dict[str, str] | None = None,
    expected_pruning_digest: bytes | None = None,
    expected_consolidation_digest: bytes | None = None,
    expected_shared_basis_rank: int | None = None,
    expected_mixture_basis: tuple[int, int, str] | None = None,
    retain_mapped_buffers: bool = False,
    range_read_backend: str | None = None,
    resident_layer_count: int = 0,
    pinned_host_layers: int | None = None,
    host_ring_slots: int = 2,
    disk_backend: str = "staged",
    weight_residency_strategy: str = "disabled",
    residency_device: torch.device | str | None = None,
    packed_vram_budget_gib: float = 0.0,
    validate_resident_prefix: Callable[[int, int], None] | None = None,
    stream_cache_bytes: int = 0,
    stream_staging_bytes: int | None = None,
    stream_prefetch_depth: int = 0,
    stream_overlap_telemetry: bool = False,
    stream_persistent_wave_arena: bool = False,
    stream_readv_slot_bank: bool = False,
    stream_native_victim_select: bool = False,
    stream_zero_copy_reads: bool = False,
    stream_cache_eviction: str = "lru",
    expert_read_gap_bytes: int = 0,
    stream_cache_pin_layers: int = 0,
    stream_cache_pinned_fraction: float = 0.0,
    stream_lossless_pages: bool = False,
    stream_adaptive_backward: bool = False,
    stream_cache_exclusive_vram: bool = False,
    stream_share_host_runs: bool = False,
    stream_gds_batch_depth: int = 0,
    stream_gds_vram_lookahead_slots: int = 0,
    stream_gds_allow_compat: bool = False,
    stream_io_uring_flags: tuple[str, ...] | list[str] = (),
    stream_write_combined_staging: bool = False,
    stream_cuda_batch_copy: bool = False,
    require_native_nvfp4_layout: bool = False,
    nvfp4_scale_rule: str | None = None,
    rotation_selection: str = "off",
    expected_learned_rotation_fingerprints: dict[str, str] | None = None,
    fused_iq1: bool = False,
) -> dict[str, Magi2Nf4ExpertStore]:
    """Restore expert stores in model order, optionally streaming after a resident prefix."""

    if stream_lossless_pages and range_read_backend != "staged":
        raise Magi2PackedExpertStateError("Lossless pages require a staged range reader.")

    from safetensors import safe_open

    source = Path(path).expanduser()
    if not source.is_dir():
        raise FileNotFoundError(f"Packed MAGI-2 expert state not found: {source}")
    manifest_path = source / _MANIFEST_FILE
    if not manifest_path.is_file():
        raise Magi2PackedExpertStateError(
            "Packed MAGI-2 expert state has no versioned manifest."
        )
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import normalize_nvfp4_scale_rule

    artifact_rule = normalize_nvfp4_scale_rule(manifest.get("nvfp4_scale_rule", "standard"))
    if quant_format != "nvfp4" and artifact_rule != "standard":
        raise Magi2PackedExpertStateError("NVFP4 scale rule is invalid for this packed format.")
    if quant_format == "nvfp4" and nvfp4_scale_rule is not None and artifact_rule != normalize_nvfp4_scale_rule(nvfp4_scale_rule):
        raise Magi2PackedExpertStateError("Packed MAGI-2 NVFP4 scale rule does not match the requested rule.")
    version = manifest.get("schema_version")
    alignment = manifest.get("storage_alignment_bytes", 0)
    if type(alignment) is not int or alignment not in {0, GDS_STORAGE_ALIGNMENT_BYTES}:
        raise Magi2PackedExpertStateError("Packed MAGI-2 expert state has invalid shard alignment.")
    if range_read_backend in {"gds", "direct_io", "io_uring"} and alignment != GDS_STORAGE_ALIGNMENT_BYTES:
        raise Magi2PackedExpertStateError(f"MAGI-2 {range_read_backend} requires a 4096-byte-aligned packed export.")
    if (
        manifest.get("schema") != MAGI2_PACKED_EXPERT_SCHEMA
        or type(version) is not int
        or version not in (2, MAGI2_PACKED_EXPERT_SCHEMA_VERSION, _MULTIFORMAT_SCHEMA_VERSION, _MIXED_SCHEMA_VERSION, _ROTATED_MIXED_SCHEMA_VERSION, _SHARED_BASIS_SCHEMA_VERSION, _MIXTURE_BASIS_SCHEMA_VERSION, _NATIVE_NVFP4_SCHEMA_VERSION)
    ):
        raise Magi2PackedExpertStateError(
            "Packed MAGI-2 expert state has an unsupported schema or version."
        )
    _validate_pruning_topology(transformer, expected_pruning_digest)
    expected_hex = expected_pruning_digest.hex() if expected_pruning_digest is not None else None
    if manifest.get(_PRUNING_DIGEST_KEY) != expected_hex:
        raise Magi2PackedExpertStateError("Packed MAGI-2 expert state has incompatible pruning lineage.")
    consolidation_hex = _consolidation_digest_hex(transformer, expected_consolidation_digest)
    if manifest.get(_CONSOLIDATION_DIGEST_KEY) != consolidation_hex:
        raise Magi2PackedExpertStateError("Packed MAGI-2 expert state has incompatible consolidation lineage.")
    shared_basis = version == _SHARED_BASIS_SCHEMA_VERSION
    mixture_basis = version == _MIXTURE_BASIS_SCHEMA_VERSION
    native_nvfp4_layout = version == _NATIVE_NVFP4_SCHEMA_VERSION
    if require_native_nvfp4_layout and not native_nvfp4_layout:
        raise Magi2PackedExpertStateError("Packed MAGI-2 expert state does not carry the native NVFP4 layout.")
    if (
        manifest.get("quant_format") != quant_format
        or (native_nvfp4_layout and quant_format != "nvfp4")
        or shared_basis != (quant_format == "shared_basis") or mixture_basis != (quant_format == "mixture_basis")
    ) or (
        version not in {_MIXED_SCHEMA_VERSION, _ROTATED_MIXED_SCHEMA_VERSION, _SHARED_BASIS_SCHEMA_VERSION, _MIXTURE_BASIS_SCHEMA_VERSION, _NATIVE_NVFP4_SCHEMA_VERSION}
        and (version == _MULTIFORMAT_SCHEMA_VERSION) != (quant_format != "nf4")
    ):
        raise Magi2PackedExpertStateError(
            f"Packed MAGI-2 expert state does not match requested format '{quant_format}'."
        )
    artifact_metadata = manifest.get("metadata")
    if not isinstance(artifact_metadata, dict):
        raise Magi2PackedExpertStateError(
            "Packed MAGI-2 expert state has invalid lineage metadata."
        )
    for key, value in (expected_metadata or {}).items():
        if str(artifact_metadata.get(key, "")) != str(value):
            raise Magi2PackedExpertStateError(
                f"Packed MAGI-2 expert state has incompatible {key}."
            )
    layers = dict(iter_magi2_moe_layers(transformer))
    mixed = version in {_MIXED_SCHEMA_VERSION, _ROTATED_MIXED_SCHEMA_VERSION}
    layer_specs = manifest.get("layers")
    if (
        not isinstance(layer_specs, dict) or not layers or set(layer_specs) != set(layers)
        or any(not isinstance(spec, dict) for spec in layer_specs.values())
    ):
        raise Magi2PackedExpertStateError(
            "Packed MAGI-2 expert layer inventory does not match the model."
        )
    from mirai.core.models.compressed_weights.quantization.learned_rotation import validate_learned_rotation_selection

    try:
        validate_learned_rotation_selection({"modules": layer_specs}, rotation_selection)
    except ValueError as exc:
        raise Magi2PackedExpertStateError(str(exc)) from exc
    if str(rotation_selection or "off").strip().lower() == "learned":
        for spec in layer_specs.values():
            fingerprint = spec.get("learned_rotation_fingerprint", "")
            if not spec.get("rotations") or not isinstance(fingerprint, str) or not re.fullmatch(
                r"sha256:[0-9a-f]{64}", fingerprint,
            ):
                raise Magi2PackedExpertStateError("Packed MAGI-2 learned rotation fingerprint is missing or invalid.")
    for module_name, fingerprint in (expected_learned_rotation_fingerprints or {}).items():
        if layer_specs.get(module_name, {}).get("learned_rotation_fingerprint") != fingerprint:
            raise Magi2PackedExpertStateError("Packed MAGI-2 learned rotation source lineage does not match.")
    if mixed:
        lineage = next(iter(layer_specs.values())).get("lineage")
        if any(spec.get("lineage") != lineage for spec in layer_specs.values()):
            raise Magi2PackedExpertStateError("Mixed MAGI-2 layers declare different precision plans.")
        rotations = [spec.get("hadamard_input_group_size", 0) for spec in layer_specs.values()]
        modes = [
            spec.get("rotation_mode", "learned" if spec.get("rotations") else "hadamard" if size else "off")
            for spec, size in zip(layer_specs.values(), rotations, strict=True)
        ]
        if (
            any(type(size) is not int or size != rotations[0] for size in rotations)
            or any(mode != modes[0] for mode in modes)
            or (modes[0] == "hadamard") != (version == _ROTATED_MIXED_SCHEMA_VERSION)
            or bool(rotations[0]) != (modes[0] == "hadamard")
        ):
            raise Magi2PackedExpertStateError("Mixed MAGI-2 artifact has inconsistent rotation metadata.")
    stores = {}
    tensor_aliases = {}
    if type(resident_layer_count) is not int or not 0 <= resident_layer_count <= len(layers):
        raise Magi2PackedExpertStateError("Invalid resident expert layer count.")
    if type(packed_vram_budget_gib) not in (int, float) or not 0 <= packed_vram_budget_gib < math.inf:
        raise Magi2PackedExpertStateError("packed_vram_budget_gib must be finite and nonnegative.")
    if resident_layer_count and packed_vram_budget_gib:
        raise Magi2PackedExpertStateError("resident_layer_count and packed_vram_budget_gib are mutually exclusive.")

    def layer_shard(name: str) -> Path:
        shard = str(layer_specs[name].get("shard", ""))
        if not shard or Path(shard).name != shard:
            raise Magi2PackedExpertStateError(f"Packed MAGI-2 layer '{name}' has an invalid shard path.")
        path = source / shard
        if not path.is_file():
            raise Magi2PackedExpertStateError(f"Packed MAGI-2 layer '{name}' is missing shard '{shard}'.")
        return path

    if packed_vram_budget_gib:
        numerator, denominator = packed_vram_budget_gib.as_integer_ratio()
        remaining = (numerator << 30) // denominator
        for name in layers:
            shard = layer_shard(name)
            # Each layer owns one contiguous safetensors data region. Header
            # length includes alignment padding, which consumes no VRAM.
            with shard.open("rb") as stream:
                header_size = int.from_bytes(stream.read(8), "little")
            size = shard.stat().st_size - 8 - header_size
            if size < 0:
                raise Magi2PackedExpertStateError(f"Invalid safetensors header for '{name}'.")
            if size > remaining:
                break
            remaining -= size
            resident_layer_count += 1
    if validate_resident_prefix is not None:
        validate_resident_prefix(resident_layer_count, len(layers))
    pingpong = weight_residency_strategy == "layer_pingpong"
    controller = None
    dynamic_modules = {}
    if pingpong:
        from mirai.core.models.compressed_weights.packed.layer_residency import LayerLayout, PackedLayerPingPongResidency

        if ((not mixed and quant_format not in {"nf4", "nvfp4"}) or shared_basis or mixture_basis or range_read_backend is not None
                or packed_vram_budget_gib or resident_layer_count >= len(layers)):
            raise Magi2PackedExpertStateError("layer_pingpong requires a packed NF4, NVFP4 or mixed artifact and a dynamic suffix.")
        residency_device = residency_device or ("cuda" if torch.cuda.is_available() else "cpu")

        from mirai.core.models.compressed_weights.packed.packed_stream_layout import load_packed_shard_replicas

        replicas = load_packed_shard_replicas(manifest_path, local_only=True) if pinned_host_layers is not None else {}

        def make_controller(layout):
            return PackedLayerPingPongResidency(
                layout, residency_device, resident_layer_count, pinned_host_layers=pinned_host_layers,
                host_ring_slots=host_ring_slots, variable_layouts=mixed, disk_backend=disk_backend,
                shard_replicas=replicas,
            )

        if mixed:
            from mirai.core.models.compressed_weights.packed.packed_stream_layout import torch_dtype

            def metadata(handle, key):
                view = handle.get_slice(key)
                return torch.empty(tuple(view.get_shape()), dtype=torch_dtype(view.get_dtype()), device="meta")

            lazy_buckets = tuple(
                f"buckets.{key}_{fmt}." for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES
                for fmt in ("nvfp4", "mxfp4", "bf16", "nf4", "gguf_iq1", "gguf_iq2", "gguf_iq3", "gguf_iq4")
            )

            # Bucket inventories can differ. Size both rings from headers only.
            def mixed_layout(name):
                with safe_open(str(layer_shard(name)), framework="pt", device="cpu") as handle:
                    return LayerLayout.from_tensors({key: metadata(handle, key) for key in handle.keys()})

            controller = make_controller(max(
                (mixed_layout(name) for name in list(layers)[resident_layer_count:]), key=lambda layout: layout.total_bytes,
            ))
    streamed_layers = set()
    for index, (module_name, layer) in enumerate(layers.items()):
        streamed = range_read_backend is not None and index >= resident_layer_count
        dynamic = pingpong and index >= resident_layer_count
        metadata_only = dynamic or (
            streamed and not (mixed or shared_basis or mixture_basis)
            and quant_format in {"nf4", "nvfp4", "mxfp4"}
        )
        spec = layer_specs[module_name]
        if "head_layout" in spec and spec["head_layout"] != _head_layout(layer):
            raise Magi2PackedExpertStateError(f"Packed MAGI-2 layer '{module_name}' has incompatible head topology.")
        aliases = getattr(layer, "_mirai_expert_aliases", None)
        if spec.get("logical_to_physical") != (list(aliases) if aliases is not None else None):
            raise Magi2PackedExpertStateError(f"Packed MAGI-2 layer '{module_name}' has incompatible expert aliases.")
        groups = int(getattr(layer, "_mirai_physical_expert_count", layer.local_flatten_num_experts))
        gate = (groups, int(layer.d_head), int(layer.d_expert))
        down = (groups, int(layer.d_expert), int(layer.d_head))
        shapes = {"W_gate": gate, "W_up": gate, "W_down": down}
        if spec.get("expert_shapes") != {key: list(shape) for key, shape in shapes.items()}:
            raise Magi2PackedExpertStateError(f"Packed MAGI-2 layer '{module_name}' has incompatible projection shapes.")
        if mixture_basis:
            down_format = spec.get("down_format")
            if down_format not in MAGI2_PACKED_EXPERT_FORMATS:
                raise Magi2PackedExpertStateError("Packed MAGI-2 mixture-basis down format is invalid.")
            if expected_mixture_basis is not None and down_format != expected_mixture_basis[2]:
                raise Magi2PackedExpertStateError("Packed MAGI-2 mixture-basis down format does not match the config.")
            store = Magi2MixtureBasisExpertStore(num_groups=groups, blocksize=blocksize, down_format=down_format)
        elif shared_basis:
            store = Magi2SharedBasisExpertStore(num_groups=groups)
        else:
            store = _new_expert_store(
                num_groups=groups, blocksize=blocksize, quant_format=quant_format,
                native_nvfp4_layout=native_nvfp4_layout,
                nvfp4_scale_rule=artifact_rule, fused_iq1=fused_iq1,
            )
        fused = spec.get("fused_gate_up", False)
        if not isinstance(fused, bool) or (fused and not (
            version == MAGI2_PACKED_EXPERT_SCHEMA_VERSION
            or (quant_format == "nvfp4" and version in {_MULTIFORMAT_SCHEMA_VERSION, _NATIVE_NVFP4_SCHEMA_VERSION})
        )):
            raise Magi2PackedExpertStateError("Packed MAGI-2 layer has an invalid gate/up layout.")
        shard_path = layer_shard(module_name)
        shard_name = shard_path.name
        if alignment:
            read_safetensors_storage_alignment(shard_path, required_alignment=alignment)
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            expected_buffers = set(spec.get("buffers", []))
            expected_from_keys = {
                f"{key}_{suffix}"
                for key in (
                    (MAGI2_FUSED_GATE_UP, "W_down") if fused else MAGI2_ROUTED_EXPERT_TENSOR_NAMES
                )
                for suffix in (*MAGI2_NF4_GROUP_FIELDS, *MAGI2_NF4_CODE_FIELDS)
            }
            if fused and isinstance(store, Magi2PackedExpertStore):
                expected_from_keys = store.expected_buffers(keys=(MAGI2_FUSED_GATE_UP, "W_down"))
            elif isinstance(store, (Magi2PackedExpertStore, Magi2SharedBasisExpertStore)):
                expected_from_keys = store.expected_buffers()
            if not (mixed or shared_basis or mixture_basis):
                try:
                    expected_from_keys |= store._rotation_buffer_names(spec, handle.keys())
                except ValueError as exc:
                    raise Magi2PackedExpertStateError(str(exc)) from exc
            if not mixed and not mixture_basis and expected_buffers != expected_from_keys:
                raise Magi2PackedExpertStateError(
                    f"Packed MAGI-2 layer '{module_name}' has incomplete buffers."
                )
            if set(handle.keys()) != expected_buffers:
                raise Magi2PackedExpertStateError(
                    f"Packed MAGI-2 layer '{module_name}' shard inventory is invalid."
                )
            restored_buffers: dict[str, torch.Tensor] = {}
            payload_names = () if metadata_only else sorted(expected_buffers)
            for buffer_name in payload_names:
                try:
                    value = handle.get_tensor(buffer_name)
                except KeyError as exc:
                    raise Magi2PackedExpertStateError(
                        f"Packed MAGI-2 layer '{module_name}' is missing '{buffer_name}'."
                    ) from exc
                if pingpong:
                    restored_buffers[buffer_name] = value.to(residency_device, copy=True)
                    del value
                else:
                    restored_buffers[buffer_name] = value if retain_mapped_buffers or streamed else value.clone().contiguous()
            disk_layer = dynamic and pinned_host_layers is not None and index >= resident_layer_count + pinned_host_layers
            if dynamic and not disk_layer:
                fields = {name: handle.get_tensor(name) for name in expected_buffers}
            elif disk_layer and mixed:
                # Read only constants and codecs requiring value validation.
                fields = {
                    name: metadata(handle, name) if name.startswith(lazy_buckets) else handle.get_tensor(name)
                    for name in expected_buffers
                }
            if mixed:
                try:
                    packed = Magi2MixedExpertStore.from_packed_state(
                        descriptor=spec, buffers=fields if dynamic else restored_buffers, blocksize=blocksize,
                        base_format=quant_format, group_shapes=shapes, fused_iq1=fused_iq1,
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise Magi2PackedExpertStateError(f"Invalid mixed MAGI-2 layer '{module_name}': {exc}") from exc
                store = packed
            else:
                try:
                    if metadata_only:
                        if isinstance(store, Magi2PackedExpertStore):
                            store.expected_shapes = shapes
                        metadata_fields = store.restore_packed_metadata_only(descriptor=spec, handle=handle)
                        if disk_layer:
                            fields = metadata_fields
                    elif mixture_basis:
                        rank, count = expected_mixture_basis[:2] if expected_mixture_basis is not None else (None, None)
                        store.restore_mixture_state(spec, restored_buffers, expected_rank=rank, expected_count=count)
                    elif shared_basis:
                        store.restore_packed_state(
                            descriptor=spec, buffers=restored_buffers, expected_rank=expected_shared_basis_rank,
                        )
                    else:
                        store.restore_packed_state(descriptor=spec, buffers=restored_buffers)
                except (KeyError, TypeError, ValueError) as exc:
                    raise Magi2PackedExpertStateError(f"Invalid packed MAGI-2 layer '{module_name}': {exc}") from exc
            if dynamic:
                if controller is None:
                    controller = make_controller(LayerLayout.from_tensors(fields))
                controller.register_layer(index, fields, shard_path=shard_path)
                del fields
                store.bind_layer_residency(controller, index)
                dynamic_modules[layer] = index
        if streamed:
            streamed_layers.add(module_name)
            tensor_aliases.update({f"{module_name}:{key}": (shard_name, key) for key in expected_buffers})
        stores[module_name] = store
    if controller is not None:
        from .layer_pingpong import install_layer_schedule

        install_layer_schedule(transformer, controller, dynamic_modules)
    if streamed_layers:
        from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

        reader = StreamingPackedTensorMapping(
            manifest_path, tensor_aliases=tensor_aliases, cache_capacity_bytes=stream_cache_bytes,
            staging_capacity_bytes=stream_staging_bytes,
            prefetch_depth=stream_prefetch_depth, backend=range_read_backend, cache_expert_slices=True,
            overlap_telemetry=stream_overlap_telemetry,
            persistent_wave_arena=stream_persistent_wave_arena,
            readv_slot_bank=stream_readv_slot_bank,
            native_victim_select=stream_native_victim_select,
            zero_copy_reads=stream_zero_copy_reads,
            cache_eviction=stream_cache_eviction,
            scale_fields=tuple(
                name for name in tensor_aliases
                if name.endswith(("_scales", "_global_scale", "_nf4_absmax", "_nf4_nabsmax", "_nf4_offset",
                                  "_affine_peak", "_positions"))
            ) if stream_cache_eviction == "hot_scales" else (),
            expert_read_gap_bytes=expert_read_gap_bytes,
            cache_pin_layers=stream_cache_pin_layers,
            cache_pinned_fraction=stream_cache_pinned_fraction,
            lossless_pages=stream_lossless_pages,
            adaptive_backward=stream_adaptive_backward,
            cache_exclusive_vram=stream_cache_exclusive_vram,
            share_host_runs=stream_share_host_runs,
            gds_batch_depth=stream_gds_batch_depth,
            gds_vram_lookahead_slots=stream_gds_vram_lookahead_slots,
            gds_allow_compat=stream_gds_allow_compat,
            io_uring_opt_flags=(tuple(stream_io_uring_flags) if stream_io_uring_flags else None),
            write_combined_staging=(True if stream_write_combined_staging else None),
            cuda_batch_copy=(True if stream_cuda_batch_copy else None),
        )
        manifest_sha256 = (hashlib.sha256(manifest_bytes).hexdigest()
                           if len(manifest_bytes) <= _CHECKPOINT_PROFILE_MANIFEST_LIMIT else None)
        try:
            for module_name, store in stores.items():
                if module_name not in streamed_layers:
                    continue
                store.bind_packed_range_reader(PackedExpertRangeView(
                    reader, f"{module_name}:", manifest_sha256=manifest_sha256,
                    manifest_size=len(manifest_bytes),
                ))
        except Exception:
            reader.close()
            raise
    for module_name, layer in layers.items():
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            if key in layer._parameters:
                del layer._parameters[key]
        setattr(layer, MAGI2_NF4_STORE_ATTR, stores[module_name])
    return stores


__all__ = [
    "MAGI2_PACKED_EXPERT_SCHEMA",
    "MAGI2_PACKED_EXPERT_SCHEMA_VERSION",
    "Magi2PackedExpertStateError",
    "load_magi2_fp8_checkpoint_group",
    "load_magi2_nf4_packed_state",
    "save_magi2_nf4_packed_state",
    "validate_magi2_fp8_calibration_shape",
    "verify_magi2_fp8_checkpoint_group",
]
