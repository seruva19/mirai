"""Validated byte-region inventory for safetensors packed-state streaming."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


_MAX_HEADER_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class PackedTensorRegion:
    shard: str
    dtype_name: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int


def parse_shard_roots(
    spec: str | Sequence[tuple[Path | str, int]],
) -> tuple[tuple[Path, int], ...]:
    """Parse ``path:weight,path2:weight2`` multi-SSD shard-root specifications."""
    roots: list[tuple[Path, int]] = []
    if isinstance(spec, str):
        items = [part.strip() for part in spec.split(",") if part.strip()]
        if not items:
            raise ValueError("shard_roots specification cannot be empty.")
        for item in items:
            weight = 1
            raw_path = item
            # Split on the final ':' only when the suffix is an integer weight so
            # Windows drive prefixes like 'F:/data:2' parse cleanly.
            if ":" in item:
                head, tail = item.rsplit(":", 1)
                if head and tail.lstrip("+-").isdigit():
                    raw_path = head.strip()
                    weight = int(tail)
            if not raw_path:
                raise ValueError(f"Invalid shard_roots entry {item!r}: empty path.")
            if weight < 1:
                raise ValueError(f"shard_roots weight must be >= 1, got {weight} for {raw_path!r}.")
            roots.append((Path(raw_path), weight))
    else:
        for raw_path, raw_weight in spec:
            path_obj = Path(raw_path)
            weight = int(raw_weight)
            if not str(path_obj).strip():
                raise ValueError("shard_roots entry path cannot be empty.")
            if weight < 1:
                raise ValueError(f"shard_roots weight must be >= 1, got {weight} for {raw_path!r}.")
            roots.append((path_obj, weight))
    if not roots:
        raise ValueError("shard_roots must contain at least one root directory.")
    return tuple(roots)


def plan_asymmetric_shard_roots(
    shard_names: Sequence[str],
    shard_roots: Sequence[tuple[Path | str, int]],
) -> dict[str, Path]:
    """Assign shard filenames to roots using smooth weighted round-robin (e.g. 2:1)."""
    parsed = parse_shard_roots(shard_roots)
    if not shard_names:
        return {}
    total_weight = sum(weight for _root, weight in parsed)
    current_weights = [0] * len(parsed)
    assignment: dict[str, Path] = {}
    for name in shard_names:
        best_idx = 0
        best_score = -10**18
        for idx, (_root, weight) in enumerate(parsed):
            current_weights[idx] += weight
            if current_weights[idx] > best_score:
                best_score = current_weights[idx]
                best_idx = idx
        current_weights[best_idx] -= total_weight
        assignment[str(name)] = parsed[best_idx][0] / str(name)
    return assignment


def resolve_indexed_shard_path(
    index_parent: Path,
    shard_name: str,
    shard_locations: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a shard filename from an index directory with optional shard_locations fallback."""
    if Path(shard_name).name != shard_name or shard_name in {".", ".."}:
        raise ValueError("Packed-state shard names must be local filenames.")
    local_candidate = index_parent / shard_name
    if local_candidate.is_file():
        return local_candidate
    mapped = shard_locations.get(shard_name) if isinstance(shard_locations, Mapping) else None
    if mapped is not None:
        mapped_path = Path(str(mapped))
        if not mapped_path.is_absolute():
            mapped_path = index_parent / mapped_path
        if mapped_path.name != shard_name:
            raise ValueError(
                f"Packed-state shard_locations entry for {shard_name!r} must end with {shard_name!r}."
            )
        return mapped_path
    return local_candidate


def load_packed_regions(
    path: Path,
    *, tensor_aliases: Mapping[str, tuple[str, str]] | None = None,
    metadata_read: Callable[[int], None] | None = None,
) -> tuple[dict[str, PackedTensorRegion], dict[str, Path]]:
    if not path.is_file():
        raise FileNotFoundError(f"Packed-state artifact {str(path)!r} was not found.")
    shard_locations: dict[str, str] = {}
    if tensor_aliases is not None:
        if not tensor_aliases:
            raise ValueError("Packed tensor alias map cannot be empty.")
        weight_map = {alias: shard for alias, (shard, _) in tensor_aliases.items()}
    elif path.name.endswith(".index.json"):
        if path.stat().st_size > _MAX_HEADER_BYTES:
            raise ValueError("Packed-state index exceeds the metadata size limit.")
        raw_index = path.read_bytes()
        if metadata_read is not None:
            metadata_read(len(raw_index))
        payload = json.loads(raw_index.decode("utf-8"))
        raw_map = payload.get("weight_map", {})
        if not isinstance(raw_map, dict) or not raw_map:
            raise ValueError("Packed compressed_weights index has no weight_map.")
        weight_map = {str(key): str(value) for key, value in raw_map.items()}
        raw_locations = payload.get("shard_locations")
        if isinstance(raw_locations, dict):
            shard_locations = {str(k): str(v) for k, v in raw_locations.items()}
    else:
        weight_map = {}

    shard_names = sorted(set(weight_map.values())) if weight_map else [path.name]
    shard_paths: dict[str, Path] = {
        name: resolve_indexed_shard_path(path.parent, name, shard_locations)
        for name in shard_names
    }
    shard_regions = {
        name: _parse_safetensors_header(shard_path, name, metadata_read=metadata_read)
        for name, shard_path in shard_paths.items()
    }
    if not weight_map:
        weight_map = {key: path.name for key in shard_regions[path.name]}

    regions: dict[str, PackedTensorRegion] = {}
    for key, shard_name in weight_map.items():
        try:
            storage_key = key if tensor_aliases is None else tensor_aliases[key][1]
            regions[key] = shard_regions[shard_name][storage_key]
        except KeyError as exc:
            raise ValueError(
                f"Packed-state index maps {key!r} to {shard_name!r}, "
                "but that tensor is absent from the shard."
            ) from exc
    return regions, shard_paths


def torch_dtype(name: str) -> Any:
    attributes = {
        "BOOL": "bool",
        "U8": "uint8",
        "I8": "int8",
        "F8_E4M3": "float8_e4m3fn",
        "F8_E4M3FN": "float8_e4m3fn",
        "F8_E5M2": "float8_e5m2",
        "I16": "int16",
        "U16": "uint16",
        "F16": "float16",
        "BF16": "bfloat16",
        "I32": "int32",
        "U32": "uint32",
        "F32": "float32",
        "I64": "int64",
        "U64": "uint64",
        "F64": "float64",
    }
    attribute = attributes.get(str(name).upper())
    dtype = getattr(torch, attribute, None) if attribute is not None else None
    if dtype is None:
        raise ValueError(
            f"Current torch build cannot materialize safetensors dtype {name!r}."
        )
    return dtype


def _parse_safetensors_header(
    path: Path, shard_name: str, *, metadata_read: Callable[[int], None] | None = None,
) -> dict[str, PackedTensorRegion]:
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if metadata_read is not None:
            metadata_read(len(prefix))
        if len(prefix) != 8:
            raise ValueError(f"Packed safetensors shard {path.name!r} has no header.")
        header_size = int(struct.unpack("<Q", prefix)[0])
        if header_size <= 0 or header_size > min(_MAX_HEADER_BYTES, size - 8):
            raise ValueError(
                f"Packed safetensors shard {path.name!r} has an invalid header size."
            )
        raw_header = handle.read(header_size)
        if metadata_read is not None:
            metadata_read(len(raw_header))
        if len(raw_header) != header_size:
            raise EOFError(f"Packed safetensors shard {path.name!r} has a short header.")
        header = json.loads(raw_header.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"Packed safetensors shard {path.name!r} has an invalid header.")
    data_start = 8 + header_size
    regions: dict[str, PackedTensorRegion] = {}
    for key, raw in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(raw, dict):
            raise ValueError(f"Packed tensor metadata for {key!r} is invalid.")
        dtype_name = str(raw.get("dtype", ""))
        shape = tuple(int(dim) for dim in raw.get("shape", ()))
        offsets = raw.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or int(offsets[0]) < 0
            or int(offsets[1]) < int(offsets[0])
        ):
            raise ValueError(f"Packed tensor offsets for {key!r} are invalid.")
        start, end = (int(offsets[0]), int(offsets[1]))
        nbytes = end - start
        expected = _shape_elements(shape) * _dtype_nbytes(dtype_name)
        if nbytes != expected or data_start + end > size:
            raise ValueError(
                f"Packed tensor region for {key!r} does not match its shape/dtype."
            )
        regions[str(key)] = PackedTensorRegion(
            shard=str(shard_name),
            dtype_name=dtype_name,
            shape=shape,
            offset=data_start + start,
            nbytes=nbytes,
        )
    intervals = sorted((region.offset, region.offset + region.nbytes) for region in regions.values() if region.nbytes)
    if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError("Packed safetensors tensor regions overlap.")
    return regions


def _shape_elements(shape: Sequence[int]) -> int:
    count = 1
    for dim in shape:
        if int(dim) < 0:
            raise ValueError("Packed tensor shapes cannot contain negative dimensions.")
        count *= int(dim)
    return count


def _dtype_nbytes(name: str) -> int:
    sizes = {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "F8_E4M3": 1,
        "F8_E4M3FN": 1,
        "F8_E5M2": 1,
        "I16": 2,
        "U16": 2,
        "F16": 2,
        "BF16": 2,
        "I32": 4,
        "U32": 4,
        "F32": 4,
        "I64": 8,
        "U64": 8,
        "F64": 8,
    }
    try:
        return sizes[str(name).upper()]
    except KeyError as exc:
        raise ValueError(f"Unsupported packed safetensors dtype {name!r}.") from exc
