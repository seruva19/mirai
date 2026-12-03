"""Identity of the immutable LingBot base used by VSQA adapters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from mirai.core.models.compressed_weights import packed_artifact_fingerprint


_CHUNK_BYTES = 16 * 1024 * 1024
_DOMAIN = b"mirai.lingbot.vsqa.base.v2\0"


def _encoded(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def materialized_base_fingerprint(module: torch.nn.Module) -> str:
    """Hash the loaded base before adapters, gates and mutable routing state."""
    digest = hashlib.sha256(_DOMAIN + b"materialized\0")
    count = 0
    for name, value in sorted(module.state_dict().items()):
        if name.endswith(".e_score_correction_bias"):
            continue
        if (not isinstance(value, torch.Tensor) or value.device.type == "meta"
                or value.layout != torch.strided or not value.is_contiguous()):
            raise ValueError("VSQA base lineage requires materialized contiguous tensors.")
        digest.update(_encoded([name, str(value.dtype), list(value.shape)]))
        digest.update(b"\0")
        raw = value.detach().reshape(-1).view(torch.uint8)
        for start in range(0, raw.numel(), _CHUNK_BYTES):
            digest.update(raw[start:start + _CHUNK_BYTES].to("cpu").numpy().tobytes())
        count += 1
    if not count:
        raise ValueError("VSQA base lineage requires nonempty model weights.")
    return "sha256:" + digest.hexdigest()


def _packed_files(path: Path) -> tuple[Path, ...]:
    if not path.name.endswith(".index.json"):
        return (path,)
    payload = json.loads(path.read_text(encoding="utf-8"))
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, Mapping) or not weight_map:
        raise ValueError("VSQA packed base index has no weight map.")
    names = sorted({str(value) for value in weight_map.values()})
    if any(Path(name).name != name for name in names):
        raise ValueError("VSQA packed base shard names must be local filenames.")
    return (path, *(path.with_name(name) for name in names))


def _file_versions(paths: tuple[Path, ...]) -> tuple[tuple[int, int, int, int, int], ...]:
    versions = []
    for path in paths:
        stat = path.stat()
        if not path.is_file():
            raise ValueError("VSQA packed base requires regular files.")
        versions.append((stat.st_dev, stat.st_ino, stat.st_size,
                         stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(versions)


class PackedBaseIdentity:
    """Verify a resident packed source did not change across its load."""

    def __init__(self, path: str, representation: Mapping[str, Any]) -> None:
        self._paths = _packed_files(Path(path))
        before = _file_versions(self._paths)
        source = packed_artifact_fingerprint(path)
        self._versions = _file_versions(self._paths)
        if before != self._versions:
            raise ValueError("VSQA packed base changed while hashing.")
        digest = hashlib.sha256(_DOMAIN + b"packed\0")
        digest.update(_encoded({"source": source, "representation": representation}))
        self.fingerprint = "sha256:" + digest.hexdigest()

    def validate_loaded(self) -> None:
        if _file_versions(self._paths) != self._versions:
            raise ValueError("VSQA packed base changed while loading.")
