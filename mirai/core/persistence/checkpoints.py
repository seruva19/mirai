"""Checkpoint save/load helpers for the thin vertical slice."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from mirai.core.persistence.io_priority import CheckpointDelay, background_save, checkpoint_delay_ms, yield_to_reads
from mirai.core.persistence.migrations import migrate_checkpoint_payload

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover
    raise RuntimeError(f"Torch is required for checkpointing: {exc}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    delay = background_save.get()
    with path.open("rb") as f:
        while True:
            if delay is not None and f.tell() % (16 << 20) == 0:
                delay.before_io(path)
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _checksum_path(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


SHARDED_CHECKPOINT_SCHEMA_VERSION = 1
DEFAULT_SHARD_THRESHOLD_BYTES = 512 * 1024 * 1024
DEFAULT_SHARD_SIZE_BYTES = 512 * 1024 * 1024
_TENSOR_REF_KEY = "__mirai_tensor_ref__"
_SHARDED_STUB_KEY = "__mirai_sharded_checkpoint__"


@dataclass(frozen=True)
class CheckpointPolicy:
    """When/where/how a periodic training checkpoint is written.

    Owns the save interval, ``step_{N}.pt`` naming,
    and the sharded-write byte thresholds. Built from existing config keys
    (``logging.save_every_n_steps`` plus the module shard-size defaults); it
    introduces no new config surface.
    """

    save_every_n_steps: int = 1
    shard_threshold_bytes: int = DEFAULT_SHARD_THRESHOLD_BYTES
    shard_size_bytes: int = DEFAULT_SHARD_SIZE_BYTES

    @classmethod
    def from_save_interval(cls, save_every_n_steps: int) -> "CheckpointPolicy":
        return cls(save_every_n_steps=max(1, int(save_every_n_steps)))

    def should_save(self, step: int) -> bool:
        return int(step) % self.save_every_n_steps == 0

    def checkpoint_path(self, output_dir: str | Path, step: int) -> Path:
        return Path(output_dir) / f"step_{step}.pt"

    def save(self, path: str | Path, payload: dict[str, Any]) -> Path:
        return save_checkpoint(
            path,
            payload,
            shard_threshold_bytes=self.shard_threshold_bytes,
            shard_size_bytes=self.shard_size_bytes,
        )


def _immutable_cpu_snapshot(value: Any, streams: set[torch.cuda.Stream] | None = None) -> Any:
    if isinstance(value, torch.Tensor):
        if streams is not None and value.is_cuda and value.layout == torch.strided:
            # Queue on the producer stream, before subsequent in-place optimizer updates.
            stream = torch.cuda.current_stream(value.device)
            streams.add(stream)
            target = torch.empty(value.shape, dtype=value.dtype, device="cpu", pin_memory=True)
            target.copy_(value.detach(), non_blocking=True)
            value.record_stream(stream)
            return target
        return value.detach().to(device="cpu", copy=True).contiguous()
    if isinstance(value, dict):
        return {key: _immutable_cpu_snapshot(item, streams) for key, item in value.items()}
    if isinstance(value, list):
        return [_immutable_cpu_snapshot(item, streams) for item in value]
    if isinstance(value, tuple):
        return tuple(_immutable_cpu_snapshot(item, streams) for item in value)
    return deepcopy(value)


class AsyncCheckpointWriter:
    """Single-flight checkpoint serialization from an immutable CPU snapshot."""

    def __init__(self, *, max_snapshot_bytes: int = 0, pinned_snapshot: bool = False) -> None:
        if int(max_snapshot_bytes) < 0:
            raise ValueError("max_snapshot_bytes must be >= 0.")
        self.max_snapshot_bytes = int(max_snapshot_bytes)
        if pinned_snapshot and not self.max_snapshot_bytes:
            raise ValueError("Pinned snapshots require a positive byte limit.")
        self.pinned_snapshot = pinned_snapshot
        self._yield_ms = checkpoint_delay_ms()
        self.io_wait_seconds = 0.0
        self.io_pauses = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mirai-ckpt")
        self._pending: Future[Path] | None = None

    def wait(self) -> Path | None:
        pending = self._pending
        if pending is None:
            return None
        result = pending.result()
        self._pending = None
        return result

    def submit(
        self,
        policy: CheckpointPolicy,
        path: str | Path,
        payload: dict[str, Any],
        *,
        reserve_snapshot: Callable[[int], Callable[[], None]] | None = None,
    ) -> None:
        self.wait()
        tensor_bytes = _payload_tensor_bytes(payload)
        if self.max_snapshot_bytes and tensor_bytes > self.max_snapshot_bytes:
            raise MemoryError(
                "Checkpoint snapshot requires "
                f"{tensor_bytes} bytes, exceeding the configured "
                f"{self.max_snapshot_bytes}-byte bound."
            )
        release = reserve_snapshot(tensor_bytes) if reserve_snapshot is not None else None
        try:
            streams = set() if self.pinned_snapshot else None
            snapshot = _immutable_cpu_snapshot(payload, streams)
            ready = [stream.record_event() for stream in streams] if streams else []

            def serialize() -> Path:
                nonlocal snapshot
                try:
                    for event in ready:
                        event.synchronize()
                    if not self._yield_ms:
                        return policy.save(path, snapshot)
                    delay = CheckpointDelay(self._yield_ms / 1000)
                    token = background_save.set(delay)
                    try:
                        return policy.save(path, snapshot)
                    finally:
                        background_save.reset(token)
                        self.io_wait_seconds += delay.waited
                        self.io_pauses += delay.pauses
                finally:
                    snapshot = None
                    if release is not None:
                        release()

            self._pending = self._executor.submit(serialize)
        except BaseException:
            if release is not None:
                release()
            raise

    def close(self) -> Path | None:
        try:
            return self.wait()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=False)


def save_checkpoint(
    path: str | Path,
    payload: dict[str, Any],
    *,
    shard_threshold_bytes: int = DEFAULT_SHARD_THRESHOLD_BYTES,
    shard_size_bytes: int = DEFAULT_SHARD_SIZE_BYTES,
) -> Path:
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if _payload_tensor_bytes(payload) >= int(shard_threshold_bytes):
        return _save_sharded_checkpoint(
            ckpt_path,
            payload,
            shard_size_bytes=max(1, int(shard_size_bytes)),
        )
    tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")
    # Flat residency pools can share one backing allocation across dtypes.
    # Isolate views without duplicating already owned async CPU snapshots.
    storage_types = {}

    def isolate_views(value):
        if isinstance(value, torch.Tensor) and value.layout == torch.strided:
            storage = value.untyped_storage()
            if (storage.nbytes() != value.numel() * value.element_size()
                    or storage_types.setdefault(storage, value.dtype) != value.dtype):
                return value.detach().to(device="cpu", copy=True).contiguous()
        if isinstance(value, dict):
            return {key: isolate_views(item) for key, item in value.items()}
        if isinstance(value, list):
            return [isolate_views(item) for item in value]
        if isinstance(value, tuple):
            return tuple(isolate_views(item) for item in value)
        return value

    isolated = isolate_views(payload)
    yield_to_reads(tmp_path)
    torch.save(isolated, tmp_path)
    os.replace(tmp_path, ckpt_path)
    digest = _sha256_file(ckpt_path)
    _checksum_path(ckpt_path).write_text(digest + "\n", encoding="utf-8")
    return ckpt_path


def load_checkpoint(path: str | Path, verify_checksum: bool = True) -> dict[str, Any]:
    ckpt_path = Path(path)
    checksum = _checksum_path(ckpt_path)
    if verify_checksum and checksum.exists():
        expected = checksum.read_text(encoding="utf-8").strip()
        observed = _sha256_file(ckpt_path)
        if expected != observed:
            raise ValueError(
                "Checkpoint checksum mismatch for "
                f"{ckpt_path} (expected {expected}, got {observed})."
            )
    payload = torch.load(ckpt_path, map_location="cpu")
    if isinstance(payload, dict) and _SHARDED_STUB_KEY in payload:
        payload = _load_sharded_checkpoint(
            ckpt_path,
            payload,
            verify_checksum=verify_checksum,
        )
    return migrate_checkpoint_payload(payload)


def alias_checkpoint(source: str | Path, destination: str | Path) -> Path:
    source_path = Path(source)
    destination_path = Path(destination)
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination_path.with_name(destination_path.name + ".tmp-link")
    if temp_path.exists():
        temp_path.unlink()
    try:
        os.link(source_path, temp_path)
    except OSError:
        shutil.copyfile(source_path, temp_path)
    os.replace(temp_path, destination_path)
    source_checksum = _checksum_path(source_path)
    digest = (
        source_checksum.read_text(encoding="utf-8").strip()
        if source_checksum.exists()
        else _sha256_file(source_path)
    )
    _checksum_path(destination_path).write_text(digest + "\n", encoding="utf-8")
    return destination_path


def _payload_tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.numel()) * int(value.element_size())
    if isinstance(value, dict):
        return sum(_payload_tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_payload_tensor_bytes(item) for item in value)
    return 0


def _extract_tensors(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        key = f"tensor_{len(tensors):08d}"
        tensors[key] = value
        return {_TENSOR_REF_KEY: key}
    if isinstance(value, dict):
        return {key: _extract_tensors(item, tensors) for key, item in value.items()}
    if isinstance(value, list):
        return [_extract_tensors(item, tensors) for item in value]
    if isinstance(value, tuple):
        return tuple(_extract_tensors(item, tensors) for item in value)
    return value


def _restore_tensors(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(value, dict):
        if set(value) == {_TENSOR_REF_KEY}:
            key = str(value[_TENSOR_REF_KEY])
            if key not in tensors:
                raise ValueError(f"Sharded checkpoint is missing tensor {key!r}.")
            return tensors[key]
        return {key: _restore_tensors(item, tensors) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_tensors(item, tensors) for item in value]
    if isinstance(value, tuple):
        return tuple(_restore_tensors(item, tensors) for item in value)
    return value


def _write_tensor_shard(path: Path, tensors: dict[str, torch.Tensor]) -> str:
    try:
        from safetensors.torch import save as serialize_header
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("safetensors is required for sharded checkpoints.") from exc

    # Ask safetensors for its canonical dtype names and ordering using only
    # zero-length descriptors. No checkpoint data enters the bytes serializer.
    dtypes = {tensor.dtype for tensor in tensors.values()}
    template = serialize_header({str(dt): torch.empty(0, dtype=dt, device="cpu") for dt in dtypes})
    formats = json.loads(template[8:])
    order = {name: i for i, name in enumerate(formats)}
    header = {}
    offset = 0
    for key in sorted(tensors, key=lambda k: (order[str(tensors[k].dtype)], k)):
        tensor = tensors[key]
        end = offset + tensor.nbytes
        header[key] = {"dtype": formats[str(tensor.dtype)]["dtype"], "shape": list(tensor.shape),
                       "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    digest = hashlib.sha256()
    with path.open("wb") as output:
        def write(chunk):
            if output.write(chunk) != len(chunk):
                raise OSError("Short checkpoint shard write.")
            digest.update(chunk)

        write(len(encoded).to_bytes(8, "little"))
        write(encoded)
        # Each logical view gets a distinct file extent, even for identical
        # storage. Byte views require materialized conjugate and negative bits.
        for key in header:
            tensor = (
                tensors[key].detach().resolve_conj().resolve_neg()
                .to(device="cpu", memory_format=torch.contiguous_format).contiguous()
            )
            if not tensor.nbytes:
                continue
            flat = tensor.as_strided((tensor.numel(),), (1,))
            data = memoryview(flat.view(torch.uint8).numpy())
            for start in range(0, len(data), 1 << 20):
                if start and start % (16 << 20) == 0:
                    yield_to_reads(path)
                write(data[start:start + (1 << 20)])
            del data, flat, tensor
    return digest.hexdigest()


def _save_sharded_checkpoint(
    ckpt_path: Path,
    payload: dict[str, Any],
    *,
    shard_size_bytes: int,
) -> Path:
    old_bundle = _read_existing_bundle_path(ckpt_path)
    bundle_name = f"{ckpt_path.name}.bundle-{uuid.uuid4().hex}"
    temp_dir = Path(
        tempfile.mkdtemp(prefix=bundle_name + ".tmp-", dir=str(ckpt_path.parent))
    )
    final_dir = ckpt_path.parent / bundle_name
    published = False
    tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")
    try:
        tensors: dict[str, torch.Tensor] = {}
        skeleton = _extract_tensors(payload, tensors)
        metadata_path = temp_dir / "metadata.pt"
        yield_to_reads(metadata_path)
        torch.save(skeleton, metadata_path)
        shard_records: list[dict[str, Any]] = []
        pending: dict[str, torch.Tensor] = {}
        pending_bytes = 0

        def flush() -> None:
            nonlocal pending, pending_bytes
            if not pending:
                return
            shard_name = f"tensors-{len(shard_records) + 1:05d}.safetensors"
            shard_path = temp_dir / shard_name
            yield_to_reads(shard_path)
            checksum = _write_tensor_shard(shard_path, pending)
            shard_records.append(
                {
                    "file": shard_name,
                    "sha256": checksum,
                    "tensor_keys": list(pending),
                }
            )
            pending = {}
            pending_bytes = 0

        for key, tensor in tensors.items():
            tensor_bytes = tensor.nbytes
            if pending and pending_bytes + tensor_bytes > shard_size_bytes:
                flush()
            pending[key] = tensor
            pending_bytes += tensor_bytes
            if pending_bytes >= shard_size_bytes:
                flush()
        flush()
        manifest = {
            "schema_version": SHARDED_CHECKPOINT_SCHEMA_VERSION,
            "format": "mirai.sharded_checkpoint",
            "metadata_file": metadata_path.name,
            "metadata_sha256": _sha256_file(metadata_path),
            "tensor_count": len(tensors),
            "total_tensor_bytes": _payload_tensor_bytes(payload),
            "shards": shard_records,
        }
        manifest_path = temp_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temp_dir, final_dir)
        stub = {
            _SHARDED_STUB_KEY: SHARDED_CHECKPOINT_SCHEMA_VERSION,
            "bundle": bundle_name,
            "manifest_sha256": _sha256_file(final_dir / "manifest.json"),
        }
        torch.save(stub, tmp_path)
        os.replace(tmp_path, ckpt_path)
        published = True
        _checksum_path(ckpt_path).write_text(
            _sha256_file(ckpt_path) + "\n", encoding="utf-8"
        )
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        if final_dir.exists() and not published:
            _remove_owned_bundle(final_dir, checkpoint_parent=ckpt_path.parent)
        raise
    if old_bundle is not None and old_bundle != final_dir:
        _remove_owned_bundle(old_bundle, checkpoint_parent=ckpt_path.parent)
    return ckpt_path


def _load_sharded_checkpoint(
    ckpt_path: Path,
    stub: dict[str, Any],
    *,
    verify_checksum: bool,
) -> dict[str, Any]:
    try:
        from safetensors.torch import load_file
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("safetensors is required for sharded checkpoints.") from exc
    bundle = _resolve_bundle_path(ckpt_path, str(stub.get("bundle", "")))
    manifest_path = bundle / "manifest.json"
    if verify_checksum:
        expected_manifest = str(stub.get("manifest_sha256", ""))
        observed_manifest = _sha256_file(manifest_path)
        if expected_manifest != observed_manifest:
            raise ValueError("Sharded checkpoint manifest checksum mismatch.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("format") != "mirai.sharded_checkpoint"
        or int(manifest.get("schema_version", 0)) != SHARDED_CHECKPOINT_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported sharded checkpoint manifest.")
    metadata_path = bundle / str(manifest["metadata_file"])
    if verify_checksum and _sha256_file(metadata_path) != str(manifest["metadata_sha256"]):
        raise ValueError("Sharded checkpoint metadata checksum mismatch.")
    skeleton = torch.load(metadata_path, map_location="cpu")
    tensors: dict[str, torch.Tensor] = {}
    for record in manifest.get("shards", []):
        shard_path = bundle / str(record["file"])
        if verify_checksum and _sha256_file(shard_path) != str(record["sha256"]):
            raise ValueError(f"Sharded checkpoint tensor checksum mismatch: {shard_path.name}.")
        tensors.update(load_file(str(shard_path), device="cpu"))
    restored = _restore_tensors(skeleton, tensors)
    if not isinstance(restored, dict):
        raise ValueError("Sharded checkpoint root payload must be a dictionary.")
    return restored


def _read_existing_bundle_path(ckpt_path: Path) -> Path | None:
    if not ckpt_path.exists():
        return None
    try:
        payload = torch.load(ckpt_path, map_location="cpu")
    except Exception:
        return None
    if not isinstance(payload, dict) or _SHARDED_STUB_KEY not in payload:
        return None
    try:
        return _resolve_bundle_path(ckpt_path, str(payload.get("bundle", "")))
    except ValueError:
        return None


def _resolve_bundle_path(ckpt_path: Path, bundle_name: str) -> Path:
    if not bundle_name or Path(bundle_name).name != bundle_name:
        raise ValueError("Invalid sharded checkpoint bundle path.")
    bundle = (ckpt_path.parent / bundle_name).resolve()
    if bundle.parent != ckpt_path.parent.resolve():
        raise ValueError("Sharded checkpoint bundle escapes checkpoint directory.")
    if not bundle.is_dir():
        raise FileNotFoundError(bundle)
    return bundle


def _remove_owned_bundle(path: Path, *, checkpoint_parent: Path) -> None:
    resolved = path.resolve()
    parent = checkpoint_parent.resolve()
    if resolved.parent != parent or ".bundle-" not in resolved.name:
        raise ValueError(f"Refusing to remove unowned checkpoint bundle: {resolved}")
    shutil.rmtree(resolved)
