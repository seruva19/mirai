"""Checkpoint validation, published key mapping, TP4 de-sharding, and streaming disk offload for Vidu-S3."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .backbone import ViduS3BackboneConfig, ViduS3MoEBackbone
from .ops import (
    _SharedSmoothing,
    deshard_tp4_column,
    deshard_tp4_expert_fc1,
    deshard_tp4_expert_fc2,
    deshard_tp4_qkv,
    deshard_tp4_row,
)
from .refiner import ViduS3EditingRefiner, ViduS3RefinerConfig


class ViduS3CheckpointError(ValueError):
    """Raised when a Vidu-S3 checkpoint layout, manifest, or tensor contract is invalid."""


@dataclass(frozen=True)
class ViduS3CheckpointSpec:
    """Validated on-disk layout for a Vidu-S3 Editing-Pro or Refiner checkpoint."""

    root: Path
    config: dict[str, Any]
    export_manifest: dict[str, Any]
    weight_map: dict[str, str]
    shard_paths: tuple[Path, ...]


_RE_SHARD_W4 = re.compile(r"^(.*)\.shards\.(\d+)\.(qweight|group_scale|channel_scale|inv_smooth|bias)$")
_RE_EXPERT_SHARD_W4 = re.compile(
    r"^(.*\.x_mlp\.experts)\.shards\.(\d+)\.(fc1|fc2)\.(qweight|group_scale|channel_scale|inv_smooth|bias)$"
)
_RE_ROUTER_PROJ = re.compile(r"^(.*\.x_mlp\.router)\.proj_r\.(\d+)\.weight$")
_RE_ROUTER_GATE = re.compile(r"^(.*\.x_mlp\.router)\.gate_r\.(\d+)$")


def _read_json(path: Path, *, required: bool = True) -> dict[str, Any]:
    if not path.is_file():
        if required:
            raise ViduS3CheckpointError(f"Required Vidu-S3 metadata file is missing: {path}")
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ViduS3CheckpointError(f"Failed to parse JSON metadata at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ViduS3CheckpointError(f"Metadata file {path} must contain a JSON object.")
    return payload


def inspect_vidu_s3_checkpoint(checkpoint_dir: str | Path) -> ViduS3CheckpointSpec:
    """Validate config.json, export_manifest.json, and safetensors index without loading weights."""
    root = Path(checkpoint_dir).expanduser()
    if not root.is_dir():
        raise ViduS3CheckpointError(f"Vidu-S3 checkpoint directory does not exist: {root}")

    config = _read_json(root / "config.json", required=True)
    export_manifest = _read_json(root / "export_manifest.json", required=False)

    index_path = root / "model.safetensors.index.json"
    single_path = root / "model.safetensors"
    if index_path.is_file():
        index_data = _read_json(index_path, required=True)
        raw_map = index_data.get("weight_map")
        if not isinstance(raw_map, dict) or not raw_map:
            raise ViduS3CheckpointError(
                f"Vidu-S3 index {index_path} must contain a non-empty 'weight_map'."
            )
        weight_map = {str(k): str(v) for k, v in raw_map.items()}
        shard_names = sorted(set(weight_map.values()))
        shard_paths: list[Path] = []
        for shard_name in shard_names:
            shard_path = root / shard_name
            if not shard_path.is_file():
                raise ViduS3CheckpointError(f"Missing safetensors shard referenced by index: {shard_path}")
            shard_paths.append(shard_path)
    elif single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as handle:
            weight_map = {key: single_path.name for key in handle.keys()}
        if not weight_map:
            raise ViduS3CheckpointError(f"Safetensors file is empty: {single_path}")
        shard_paths = [single_path]
    else:
        raise ViduS3CheckpointError(
            f"Expected 'model.safetensors.index.json' or 'model.safetensors' under {root}."
        )

    return ViduS3CheckpointSpec(
        root=root,
        config=config,
        export_manifest=export_manifest,
        weight_map=weight_map,
        shard_paths=tuple(shard_paths),
    )


def backbone_config_from_checkpoint_dict(
    payload: Mapping[str, Any],
    *,
    gemm_backend: str | None = None,
    attention_backend: str = "auto",
    sink_frames: int | None = None,
    cache_frames: int | None = None,
    kv_cache_quantization: str | None = None,
) -> ViduS3BackboneConfig:
    """Build a validated ViduS3BackboneConfig from published or native config.json fields."""
    resolved_backend = str(gemm_backend or payload.get("gemm_backend", "w4a8")).strip().lower()
    resolved_kv_quant = str(
        payload.get("kv_cache_quantization", "disabled")
        if kv_cache_quantization is None
        else kv_cache_quantization
    ).strip().lower()
    hidden_size = int(payload.get("hidden_size", 4096))
    num_heads = int(payload.get("num_attention_heads", payload.get("num_heads", 32)))
    head_dim = int(payload.get("head_dim", hidden_size // max(num_heads, 1)))
    dense_ffn = int(payload.get("ffn_hidden_size", payload.get("dense_ffn_dim", 24576)))
    cond_ffn_raw = payload.get("condition_ffn_hidden_size")
    cond_ffn = None if cond_ffn_raw is None else int(cond_ffn_raw)
    raw_patch = payload.get("patch_size", (1, 1, 1))
    patch_size = (int(raw_patch[0]), int(raw_patch[1]), int(raw_patch[2]))
    raw_euler = payload.get("euler_timesteps", (1.0, 0.75, 0.0))
    euler_timesteps = tuple(float(t) for t in raw_euler)
    router_hidden = payload.get("router_hidden")
    caption_length_raw = payload.get("caption_length")
    caption_length = None if caption_length_raw is None else int(caption_length_raw)
    resolved_sink = int(payload.get("sink_frames", 1)) if sink_frames is None else int(sink_frames)
    resolved_cache = int(payload.get("cache_frames", 7)) if cache_frames is None else int(cache_frames)
    kwargs: dict[str, Any] = dict(
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_dim=head_dim,
        num_layers=int(payload.get("num_layers", 29)),
        dense_ffn_dim=dense_ffn,
        condition_ffn_hidden_size=cond_ffn,
        num_experts=int(payload.get("num_experts", 256)),
        top_k=int(payload.get("top_k", 8)),
        expert_hidden_dim=int(payload.get("expert_hidden_size", payload.get("expert_hidden_dim", 1920))),
        caption_dim=int(payload.get("text_dim", payload.get("caption_dim", 3584))),
        latent_channels=int(payload.get("video_channels", payload.get("latent_channels", 48))),
        patch_size=patch_size,
        tp_size=int(payload.get("tp_size", 4)),
        gemm_backend=resolved_backend,
        nvfp4_scale_rule=str(payload.get("nvfp4_scale_rule", "standard")),
        sink_frames=resolved_sink,
        cache_frames=resolved_cache,
        kv_cache_quantization=resolved_kv_quant,
        euler_timesteps=euler_timesteps,
        attention_backend=str(attention_backend),
        router_hidden=None if router_hidden is None else int(router_hidden),
    )
    if caption_length is not None and "caption_length" in ViduS3BackboneConfig.__dataclass_fields__:
        kwargs["caption_length"] = caption_length
    return ViduS3BackboneConfig(**kwargs)


def refiner_config_from_checkpoint_dict(
    payload: Mapping[str, Any],
    *,
    gemm_backend: str | None = None,
    attention_backend: str = "auto",
) -> ViduS3RefinerConfig:
    """Build a validated ViduS3RefinerConfig from published or native config.json fields."""
    resolved_backend = str(gemm_backend or payload.get("gemm_backend", "int8")).strip().lower()
    hidden_size = int(payload.get("hidden_size", 4096))
    num_heads = int(payload.get("num_attention_heads", payload.get("num_heads", 32)))
    head_dim = int(payload.get("head_dim", hidden_size // max(num_heads, 1)))
    raw_patch = payload.get("patch_size", (1, 1, 1))
    patch_size = (int(raw_patch[0]), int(raw_patch[1]), int(raw_patch[2]))
    kwargs: dict[str, Any] = dict(
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_dim=head_dim,
        num_layers=int(payload.get("num_layers", 24)),
        ffn_dim=int(payload.get("ffn_hidden_size", payload.get("ffn_dim", 10880))),
        latent_channels=int(payload.get("video_channels", payload.get("latent_channels", 48))),
        patch_size=patch_size,
        upscaler_channels=int(payload.get("upscaler_channels", 256)),
        upscaler_blocks=int(payload.get("upscaler_blocks", 4)),
        gemm_backend=resolved_backend,
        int8_group_size=int(payload.get("int8_group_size", 64)),
        attention_backend=str(attention_backend),
    )
    if "mlp_fc1_int8_group_size" in ViduS3RefinerConfig.__dataclass_fields__:
        kwargs["mlp_fc1_int8_group_size"] = int(payload.get("mlp_fc1_int8_group_size", 128))
    return ViduS3RefinerConfig(**kwargs)


def resolve_published_source_key(model_key: str) -> tuple[str, int | None]:
    """Map an internal model state_dict key to its published safetensors key and optional TP rank."""
    match = _RE_EXPERT_SHARD_W4.match(model_key)
    if match:
        prefix, rank, branch, field = match.groups()
        pub_field = "weight" if field == "qweight" else field
        return f"{prefix}.linear_{branch}.{pub_field}", int(rank)

    match = _RE_SHARD_W4.match(model_key)
    if match:
        prefix, rank, field = match.groups()
        pub_field = "weight" if field == "qweight" else field
        return f"{prefix}.{pub_field}", int(rank)

    match = _RE_ROUTER_PROJ.match(model_key)
    if match:
        prefix, rank = match.groups()
        return f"{prefix}.proj.weight", int(rank)

    match = _RE_ROUTER_GATE.match(model_key)
    if match:
        prefix, rank = match.groups()
        return f"{prefix}.gate.weight", int(rank)

    if model_key.endswith(".qweight"):
        return f"{model_key[:-len('.qweight')]}.weight", None

    return model_key, None


def _is_fused_qkv_key(key: str) -> bool:
    return (
        key.endswith(".x_qkv.weight")
        or key.endswith(".c_qkv.weight")
        or key.endswith(".x_qkv.bias")
        or key.endswith(".c_qkv.bias")
    )


def _deshard_if_needed(key: str, tensor: torch.Tensor, expected_shape: tuple[int, ...]) -> torch.Tensor:
    """Convert TP-sharded BF16/FP32 tensors [tp, ...] into unsharded weights with semantic QKV handling."""
    if tuple(tensor.shape) == expected_shape:
        return tensor
    if tensor.ndim == len(expected_shape) + 1:
        if _is_fused_qkv_key(key):
            desharded = deshard_tp4_qkv(tensor)
            if tuple(desharded.shape) == expected_shape:
                return desharded
        if tensor.ndim == 3:
            if tensor.shape[0] * tensor.shape[1] == expected_shape[0] and tensor.shape[2] == expected_shape[1]:
                return deshard_tp4_column(tensor)
            if tensor.shape[1] == expected_shape[0] and tensor.shape[0] * tensor.shape[2] == expected_shape[1]:
                return deshard_tp4_row(tensor)
        elif tensor.ndim == 4:
            if (
                tensor.shape[1] == expected_shape[0]
                and tensor.shape[0] * tensor.shape[2] == expected_shape[1]
                and tensor.shape[3] == expected_shape[2]
            ):
                return deshard_tp4_expert_fc1(tensor)
            if (
                tensor.shape[1] == expected_shape[0]
                and tensor.shape[2] == expected_shape[1]
                and tensor.shape[0] * tensor.shape[3] == expected_shape[2]
            ):
                return deshard_tp4_expert_fc2(tensor)
    raise ViduS3CheckpointError(
        f"Tensor '{key}' has incompatible shape {tuple(tensor.shape)}; expected {expected_shape}."
    )


def _validate_and_assign_state(
    module: torch.nn.Module,
    tensors: Mapping[str, torch.Tensor],
    *,
    prefix: str = "",
    allow_tp_deshard: bool = False,
    preserve_mmap: bool = False,
) -> list[str]:
    """Validate tensor shapes/dtypes (supporting direct or published TP keys) and assign onto module."""
    expected_state = module.state_dict()
    loaded: list[str] = []
    missing: list[str] = []
    for rel_key, target in expected_state.items():
        full_key = f"{prefix}{rel_key}"
        if full_key in tensors:
            source = tensors[full_key]
        else:
            pub_key, rank = resolve_published_source_key(full_key)
            if pub_key not in tensors:
                missing.append(full_key)
                continue
            source = tensors[pub_key]
            if rank is not None:
                if source.ndim == len(target.shape) + 1 and rank < source.shape[0]:
                    source = source[rank]
                # Published column-split projections can share one unsharded inv_smooth.
                elif not (pub_key.endswith(".inv_smooth") and source.shape == target.shape):
                    raise ViduS3CheckpointError(
                        f"Published TP tensor '{pub_key}' shape {tuple(source.shape)} "
                        f"cannot supply rank {rank} for '{full_key}' ({tuple(target.shape)})."
                    )
        if allow_tp_deshard:
            if preserve_mmap and tuple(source.shape) != tuple(target.shape):
                raise ViduS3CheckpointError(
                    f"Direct shard binding cannot deshard '{full_key}' "
                    f"from {tuple(source.shape)} to {tuple(target.shape)} without copying."
                )
            source = _deshard_if_needed(full_key, source, tuple(target.shape))
        elif tuple(source.shape) != tuple(target.shape):
            raise ViduS3CheckpointError(
                f"Tensor '{full_key}' shape mismatch: got {tuple(source.shape)}, expected {tuple(target.shape)}."
            )
        if target.dtype in {torch.uint8, torch.int8, torch.int32, torch.int64}:
            if source.dtype != target.dtype:
                raise ViduS3CheckpointError(
                    f"Quantized tensor '{full_key}' dtype mismatch: got {source.dtype}, expected {target.dtype}."
                )
        elif preserve_mmap:
            if source.dtype != target.dtype:
                raise ViduS3CheckpointError(
                    f"Direct shard binding requires exact dtype match for '{full_key}': "
                    f"got {source.dtype}, expected {target.dtype}."
                )
        else:
            source = source.to(dtype=target.dtype)

        if preserve_mmap and not source.is_contiguous():
            raise ViduS3CheckpointError(
                f"Direct shard binding requires a contiguous view for '{full_key}'."
            )

        bound = source.detach() if preserve_mmap else source.detach().contiguous()
        parts = rel_key.split(".")
        owner: Any = module
        for part in parts[:-1]:
            owner = getattr(owner, part)
        leaf = parts[-1]
        if leaf in owner._parameters:
            owner._parameters[leaf] = torch.nn.Parameter(bound, requires_grad=False)
        elif leaf in owner._buffers:
            owner._buffers[leaf] = bound
        else:
            raise ViduS3CheckpointError(f"Unexpected state key '{full_key}' on {type(module).__name__}.")
        loaded.append(full_key)
    if missing:
        sample = ", ".join(missing[:6])
        raise ViduS3CheckpointError(
            f"Checkpoint is missing {len(missing)} required tensor(s) (first: {sample})."
        )
    _intern_smoothing(module)
    return loaded


def _intern_smoothing(module: torch.nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, _SharedSmoothing):
            child.intern_smoothing()


def _export_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
    # Safetensors requires disjoint storage for separately named rank buffers.
    return tensor.detach().to(device="cpu", copy=name.endswith("inv_smooth")).contiguous()


def _load_keys_from_spec(
    spec: ViduS3CheckpointSpec,
    model_keys: list[str],
    *,
    shard_stack: ExitStack | None = None,
    shard_handles: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Read only the requested model keys (or their published equivalents) from safetensors shards."""
    by_shard: dict[str, set[str]] = {}
    for key in model_keys:
        if key in spec.weight_map:
            source_key = key
        else:
            source_key, _ = resolve_published_source_key(key)
        shard_name = spec.weight_map.get(source_key)
        if shard_name is None:
            continue
        by_shard.setdefault(shard_name, set()).add(source_key)

    loaded: dict[str, torch.Tensor] = {}
    for shard_name, shard_keys in by_shard.items():
        shard_path = spec.root / shard_name
        if shard_stack is not None and shard_handles is not None:
            if shard_name not in shard_handles:
                shard_handles[shard_name] = shard_stack.enter_context(
                    safe_open(str(shard_path), framework="pt", device="cpu")
                )
            handle = shard_handles[shard_name]
            for key in sorted(shard_keys):
                loaded[key] = handle.get_tensor(key)
            continue
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            for key in sorted(shard_keys):
                loaded[key] = handle.get_tensor(key)
    return loaded


def _iter_residency_tensors(module: torch.nn.Module) -> list[tuple[torch.nn.Module, str, bool, torch.Tensor]]:
    """Mirror ImmutableModuleResidency's exact deterministic tensor ordering for block safetensors."""
    entries: list[tuple[torch.nn.Module, str, bool, torch.Tensor]] = []
    for owner in module.modules():
        for name, param in owner._parameters.items():
            if param is not None and not param.requires_grad:
                entries.append((owner, name, True, param))
        for name, buf in owner._buffers.items():
            if buf is not None:
                entries.append((owner, name, False, buf))
    return entries


def _stream_source_digest(spec: ViduS3CheckpointSpec, config: ViduS3BackboneConfig) -> str:
    manifest = {
        "schema": 1, "config": spec.config, "export": spec.export_manifest,
        "weight_map": spec.weight_map, "tp_size": config.tp_size,
        "gemm_backend": config.gemm_backend,
    }
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    for shard in spec.shard_paths:
        content = hashlib.sha256()
        with shard.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                content.update(chunk)
        digest.update(content.digest())
    return digest.hexdigest()


def _block_digest(block: torch.nn.Module, prefix: str, source: str) -> str:
    paths = {owner: name for name, owner in block.named_modules()}
    layout = [
        (prefix + ".".join(filter(None, (paths[owner], name))), parameter,
         list(tensor.shape), str(tensor.dtype))
        for owner, name, parameter, tensor in _iter_residency_tensors(block)
    ]
    return hashlib.sha256(json.dumps([source, layout]).encode()).hexdigest()


def materialize_block_to_disk_shard(
    block: torch.nn.Module, shard_path: Path, *, fingerprint: str | None = None,
) -> Path:
    """Write a single block's immutable tensors to block_{idx:04d}.safetensors and rebind as mmap."""
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    entries = _iter_residency_tensors(block)
    payload = {
        f"tensor_{index:06d}": _export_tensor(name, tensor)
        for index, (_, name, _, tensor) in enumerate(entries)
    }
    tmp_path = shard_path.with_name(f".{shard_path.name}.tmp-{os.getpid()}")
    try:
        metadata = {"fingerprint": fingerprint} if fingerprint else None
        save_file(payload, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, shard_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    del payload
    mapped = load_file(str(shard_path), device="cpu")
    for index, (owner, name, is_param, _) in enumerate(entries):
        tensor = mapped[f"tensor_{index:06d}"]
        if is_param:
            owner._parameters[name] = torch.nn.Parameter(tensor, requires_grad=False)
        else:
            owner._buffers[name] = tensor
    _intern_smoothing(block)
    gc.collect()
    return shard_path


def load_vidu_s3_backbone(
    checkpoint_dir: str | Path,
    *,
    gemm_backend: str | None = None,
    attention_backend: str = "auto",
    sink_frames: int | None = None,
    cache_frames: int | None = None,
    kv_cache_quantization: str | None = None,
    stream_disk_dir: str | Path | None = None,
    stream_disk_direct_shards: bool = False,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> ViduS3MoEBackbone:
    """Load ViduS3MoEBackbone from validated shards, optionally streaming blocks to disk one by one."""
    spec = inspect_vidu_s3_checkpoint(checkpoint_dir)
    config = backbone_config_from_checkpoint_dict(
        spec.config,
        gemm_backend=gemm_backend,
        attention_backend=attention_backend,
        sink_frames=sink_frames,
        cache_frames=cache_frames,
        kv_cache_quantization=kv_cache_quantization,
    )
    allow_deshard = config.gemm_backend == "bf16"

    with torch.device("meta"):
        model = ViduS3MoEBackbone(config, dtype=dtype)
        model.requires_grad_(False)

    with ExitStack() as stack:
        shard_stack = stack if stream_disk_direct_shards else None
        shard_handles: dict[str, Any] = {}
        block_prefix_base = "vidu_blocks."
        non_block_keys = [k for k in model.state_dict().keys() if not k.startswith(block_prefix_base)]
        non_block_tensors = _load_keys_from_spec(spec, non_block_keys, shard_stack=shard_stack, shard_handles=shard_handles)

        for top_name in ("patch_embed", "c_embed", "timestep_embed", "final_layer"):
            sub = getattr(model, top_name)
            _validate_and_assign_state(
                sub, non_block_tensors, prefix=f"{top_name}.", allow_tp_deshard=allow_deshard,
                preserve_mmap=stream_disk_direct_shards,
            )

        offload_root = (
            Path(stream_disk_dir).expanduser()
            if stream_disk_dir is not None and not stream_disk_direct_shards
            else None
        )
        source_digest = _stream_source_digest(spec, config) if offload_root is not None else None
        for block_idx, block in enumerate(model.vidu_blocks):
            prefix = f"{block_prefix_base}{block_idx}."
            fingerprint = _block_digest(block, prefix, source_digest) if source_digest else None
            shard_path = offload_root / f"block_{block_idx:04d}.safetensors" if offload_root is not None else None
            if shard_path is not None and shard_path.is_file():
                entries = _iter_residency_tensors(block)
                try:
                    with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                        valid = (handle.metadata() or {}).get("fingerprint") == fingerprint
                        mapped = {key: handle.get_tensor(key) for key in handle.keys()} if valid else None
                except Exception:
                    mapped = None
                if (
                    mapped is not None
                    and len(mapped) == len(entries)
                    and all(
                        f"tensor_{idx:06d}" in mapped
                        and tuple(mapped[f"tensor_{idx:06d}"].shape) == tuple(ref.shape)
                        and mapped[f"tensor_{idx:06d}"].dtype == ref.dtype
                        for idx, (_, _, _, ref) in enumerate(entries)
                    )
                ):
                    for idx, (owner, name, is_param, _) in enumerate(entries):
                        tensor = mapped[f"tensor_{idx:06d}"]
                        if is_param:
                            owner._parameters[name] = torch.nn.Parameter(tensor, requires_grad=False)
                        else:
                            owner._buffers[name] = tensor
                    _intern_smoothing(block)
                    continue
            block_keys = [f"{prefix}{rel}" for rel in block.state_dict().keys()]
            block_tensors = _load_keys_from_spec(spec, block_keys, shard_stack=shard_stack, shard_handles=shard_handles)
            _validate_and_assign_state(
                block, block_tensors, prefix=prefix, allow_tp_deshard=allow_deshard,
                preserve_mmap=stream_disk_direct_shards,
            )
            del block_tensors
            if shard_path is not None:
                materialize_block_to_disk_shard(block, shard_path, fingerprint=fingerprint)

    if offload_root is None and not stream_disk_direct_shards and torch.device(device).type != "cpu":
        model.to(device=device)
    model.eval()
    return model


def load_vidu_s3_refiner(
    checkpoint_dir: str | Path,
    *,
    gemm_backend: str | None = None,
    attention_backend: str = "auto",
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> ViduS3EditingRefiner:
    """Load ViduS3EditingRefiner from validated INT8 G64 or BF16 safetensors shards."""
    spec = inspect_vidu_s3_checkpoint(checkpoint_dir)
    config = refiner_config_from_checkpoint_dict(
        spec.config, gemm_backend=gemm_backend, attention_backend=attention_backend
    )
    with torch.device("meta"):
        refiner = ViduS3EditingRefiner(config, dtype=dtype)
    all_keys = list(refiner.state_dict().keys())
    tensors = _load_keys_from_spec(spec, all_keys)
    _validate_and_assign_state(refiner, tensors, prefix="", allow_tp_deshard=False)
    if torch.device(device).type != "cpu":
        refiner.to(device=device)
    refiner.eval()
    return refiner


def save_vidu_s3_checkpoint(
    model: ViduS3MoEBackbone | ViduS3EditingRefiner,
    output_dir: str | Path,
    *,
    sharded: bool = True,
) -> Path:
    """Save a Vidu-S3 backbone or refiner into the validated checkpoint layout (for tests/export)."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    cfg = model.config
    cfg_dict = {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.__dict__.items()}
    if cfg.gemm_backend != "nvfp4":
        cfg_dict.pop("nvfp4_scale_rule", None)
    (root / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    (root / "export_manifest.json").write_text(
        json.dumps({"format": "vidu_s3_native", "gemm_backend": cfg.gemm_backend}, indent=2),
        encoding="utf-8",
    )

    state = {k: _export_tensor(k, v) for k, v in model.state_dict().items()}
    if not sharded:
        save_file(state, str(root / "model.safetensors"))
        return root

    buckets: dict[str, dict[str, torch.Tensor]] = {}
    weight_map: dict[str, str] = {}
    for key, tensor in state.items():
        if key.startswith("vidu_blocks."):
            parts = key.split(".")
            shard_name = f"model-block-{int(parts[1]):04d}.safetensors"
        else:
            shard_name = "model-base.safetensors"
        buckets.setdefault(shard_name, {})[key] = tensor
        weight_map[key] = shard_name
    for shard_name, shard_tensors in buckets.items():
        save_file(shard_tensors, str(root / shard_name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_shards": len(buckets)}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root
