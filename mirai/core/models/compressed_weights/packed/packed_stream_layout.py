"""Validated byte-region inventory for safetensors packed-state streaming."""

from __future__ import annotations

import json
import math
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


def plan_straggler_replicas(
    shard_names: Sequence[str],
    primary_assignments: Mapping[str, Path],
    shard_roots: Sequence[tuple[Path | str, int]] | str,
    *,
    replica_budget_fraction: float = 0.05,
    straggler_scores: Mapping[str, float] | None = None,
) -> dict[str, Path]:
    """Select up to 1-5% immutable straggler shards for secondary-root replication.

    Shards placed on lower-weight (slower) roots or with higher explicit
    ``straggler_scores`` are prioritized and replicated onto the highest-weight
    alternate root so the dispatcher can route reads away from a busy drive.
    """
    fraction = float(replica_budget_fraction)
    if fraction < 0.0 or fraction > 0.05:
        raise ValueError(
            f"straggler replica_budget_fraction must be in [0.0, 0.05], got {fraction}."
        )
    if fraction == 0.0 or not shard_names:
        return {}
    parsed = parse_shard_roots(shard_roots)
    if len(parsed) < 2:
        return {}
    root_weights = {root.resolve(): weight for root, weight in parsed}
    sorted_roots = sorted(parsed, key=lambda item: (-item[1], str(item[0])))
    limit = int(len(shard_names) * fraction)
    if limit < 1:
        return {}
    scores = straggler_scores or {}

    def _rank_key(name: str) -> tuple[float, int, str]:
        primary = primary_assignments.get(name)
        primary_weight = root_weights.get(primary.parent.resolve(), 1) if primary is not None else 1
        return (-float(scores.get(name, 0.0)), int(primary_weight), str(name))

    ranked = sorted((str(name) for name in shard_names if str(name) in primary_assignments), key=_rank_key)
    replicas: dict[str, Path] = {}
    for name in ranked:
        if len(replicas) >= limit:
            break
        primary_parent = primary_assignments[name].parent.resolve()
        alternate = next(
            (root for root, _weight in sorted_roots if root.resolve() != primary_parent),
            None,
        )
        if alternate is not None:
            replicas[name] = alternate / name
    return replicas


def local_shard_layout_path(index_path: Path) -> Path:
    """Return the machine-local sidecar path storing multi-root shard placement and replicas."""
    if index_path.name.endswith(".index.json"):
        stem = index_path.name[: -len(".index.json")]
        return index_path.with_name(stem + ".local_layout.json")
    return index_path.with_name(index_path.name + ".local_layout.json")


def load_local_shard_locations(
    index_path: Path,
    index_payload: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Load optional per-shard physical locations from the local layout sidecar or index."""
    locations: dict[str, str] = {}
    if isinstance(index_payload, Mapping):
        raw_index_locs = index_payload.get("shard_locations")
        if isinstance(raw_index_locs, Mapping):
            locations.update({str(k): str(v) for k, v in raw_index_locs.items()})
    sidecar = local_shard_layout_path(index_path)
    if sidecar.is_file():
        sidecar_payload = json.loads(sidecar.read_text(encoding="utf-8"))
        if isinstance(sidecar_payload, Mapping):
            raw_sidecar_locs = sidecar_payload.get("shard_locations")
            if isinstance(raw_sidecar_locs, Mapping):
                locations.update({str(k): str(v) for k, v in raw_sidecar_locs.items()})
    return locations


@dataclass(frozen=True)
class ReplicaLane:
    bandwidth_gbps: float
    latency_us: float
    controller: str
    controller_gbps: float


@dataclass(frozen=True)
class ReplicaIOPlan:
    extent_bytes: int
    roots: dict[Path, int]
    lanes: dict[int, ReplicaLane]

    def lane_id(self, path: Path) -> int:
        root = path.resolve().parent
        if root not in self.roots:
            raise ValueError("Missing replica_io profile for a shard directory.")
        return self.roots[root]


def load_replica_io_plan(index_path: Path) -> ReplicaIOPlan | None:
    """Only machine-local sidecars may opt in to profiled striping."""
    sidecar = local_shard_layout_path(index_path)
    if not sidecar.is_file():
        return None
    layout = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(layout, dict) or "replica_io" not in layout:
        return None
    profile = layout["replica_io"]
    if not isinstance(profile, dict) or set(profile) != {"extent_bytes", "roots"}:
        raise ValueError("replica_io requires extent_bytes and roots.")
    extent, entries = profile["extent_bytes"], profile["roots"]
    if type(extent) is not int or not 65536 <= extent <= 32 << 20 or extent % 4096:
        raise ValueError("replica_io extent_bytes must be 4 KiB aligned between 64 KiB and 32 MiB.")
    if not isinstance(entries, dict) or len(entries) < 2:
        raise ValueError("replica_io requires at least two directory profiles.")
    roots, lanes, controllers = {}, {}, {}
    for i, (name, entry) in enumerate(entries.items()):
        root = (index_path.parent / name).resolve()
        if not name or root in roots or not isinstance(entry, dict) or set(entry) != {
            "bandwidth_gbps", "latency_us", "controller", "controller_gbps",
        }:
            raise ValueError("Invalid or duplicate replica_io root.")
        lane = ReplicaLane(**entry)
        if not isinstance(lane.controller, str) or not lane.controller.strip() or any(
            type(x) not in (int, float) or not math.isfinite(x) or x < 0
            for x in (lane.bandwidth_gbps, lane.latency_us, lane.controller_gbps)
        ) or not lane.bandwidth_gbps or not lane.controller_gbps:
            raise ValueError("Invalid replica_io bandwidth, controller or latency.")
        if controllers.setdefault(lane.controller, lane.controller_gbps) != lane.controller_gbps:
            raise ValueError("Inconsistent replica_io controller bandwidth.")
        roots[root], lanes[i] = i, lane
    return ReplicaIOPlan(extent, roots, lanes)


def load_packed_shard_replicas(path: Path, *, local_only: bool = False) -> dict[str, tuple[Path, ...]]:
    """Read optional secondary shard replica paths from the local layout sidecar or index."""
    if not path.is_file() or (not local_only and not path.name.endswith(".index.json")):
        return {}
    raw_replicas: Mapping[str, Any] | None = None
    sidecar = local_shard_layout_path(path)
    if sidecar.is_file():
        sidecar_payload = json.loads(sidecar.read_text(encoding="utf-8"))
        if isinstance(sidecar_payload, Mapping) and isinstance(sidecar_payload.get("shard_replicas"), Mapping):
            raw_replicas = sidecar_payload["shard_replicas"]
    if raw_replicas is None and not local_only:
        payload = json.loads(path.read_text(encoding="utf-8"))
        candidate_raw = payload.get("shard_replicas")
        if isinstance(candidate_raw, Mapping):
            raw_replicas = candidate_raw
    if raw_replicas is None:
        return {}
    result: dict[str, tuple[Path, ...]] = {}
    for raw_name, raw_paths in raw_replicas.items():
        name = str(raw_name)
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Packed-state shard replica names must be local filenames.")
        if isinstance(raw_paths, (str, Path)):
            entries = (raw_paths,)
        elif isinstance(raw_paths, Sequence):
            entries = tuple(raw_paths)
        else:
            continue
        resolved: list[Path] = []
        for entry in entries:
            candidate = Path(str(entry))
            if not candidate.is_absolute():
                candidate = path.parent / candidate
            if candidate.name != name:
                raise ValueError(
                    f"Packed-state shard_replicas entry for {name!r} must end with {name!r}."
                )
            resolved.append(candidate)
        if resolved:
            result[name] = tuple(resolved)
    return result


def resolve_indexed_shard_path(
    index_parent: Path,
    shard_name: str,
    shard_locations: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a shard filename from an index directory, preferring explicit shard_locations."""
    if Path(shard_name).name != shard_name or shard_name in {".", ".."}:
        raise ValueError("Packed-state shard names must be local filenames.")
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
    return index_parent / shard_name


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
        shard_locations = load_local_shard_locations(path, payload)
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
