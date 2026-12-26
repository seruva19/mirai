"""Single-compute-stream leases for immutable packed layer slabs."""

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class FieldSpec:
    name: str
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class LayerLayout:
    fields: dict[str, FieldSpec]
    total_bytes: int
    alignment: int = 256

    @classmethod
    def from_tensors(cls, tensors):
        fields = {}
        offset = 0
        for name, value in sorted(tensors.items()):
            size = value.numel() * value.element_size()
            fields[name] = FieldSpec(name, offset, size, tuple(value.shape), value.dtype)
            offset = (offset + size + 255) // 256 * 256
        if not offset:
            raise ValueError("Empty packed layer")
        return cls(fields, offset)

    def views(self, flat):
        if flat.dtype != torch.uint8 or flat.shape != (self.total_bytes,) or not flat.is_contiguous():
            raise ValueError("Invalid packed slab")
        return {name: flat.narrow(0, spec.offset, spec.nbytes).view(spec.dtype).view(spec.shape)
                for name, spec in self.fields.items()}


@dataclass(frozen=True)
class LayerLease:
    layer_id: int
    slot_id: int
    generation: int
    phase: str


@dataclass
class LayerSlot:
    slot_id: int
    flat: torch.Tensor
    field_views: dict[str, torch.Tensor]
    ready: Any
    consumed: Any
    state: str = "EMPTY"
    owner_layer_id: int | None = None
    generation: int = 0
    was_used: bool = False


class _CpuStream:
    def wait_event(self, event):
        pass

    def record(self, stream):
        pass


@dataclass
class _HostSlot:
    flat: torch.Tensor
    copied: Any
    owner: int | None = None
    read: Future | None = None


class _DiskRing:
    """One reader writes directly into reusable slabs after their last DMA."""

    def __init__(self, count, size, cuda, backend):
        if backend not in {"auto", "staged", "io_uring", "direct_io"}:
            raise ValueError("Packed layer disk reads require a host-backed stream backend")
        self.backend = backend
        self.readers = {}
        self.resources = ExitStack()
        self.slots = [
            _HostSlot(torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=cuda),
                      torch.cuda.Event() if cuda else None)
            for _ in range(count)
        ]
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="packed-layer")
        self.sources = {}
        self.cursor = 0
        self.reset_telemetry()

    def register(self, layer_id, layout, path: Path, replicas):
        from .packed_stream_layout import _parse_safetensors_header, torch_dtype

        regions = _parse_safetensors_header(path, path.name)
        for replica in replicas:
            if _parse_safetensors_header(replica, path.name) != regions:
                raise ValueError(f"Incompatible packed replica layout for {path.name}")
        spans = []
        for name, field in layout.fields.items():
            region = regions[name]
            if (region.shape, torch_dtype(region.dtype_name), region.nbytes) != (field.shape, field.dtype, field.nbytes):
                raise ValueError(f"Incompatible packed region {name}")
            spans.append((region.offset, field.offset, field.nbytes))
        self.sources[layer_id] = (path, *replicas), sorted(spans)

    def _reader(self, path):
        from .packed_stream_io import DirectPackedShardReader, IoUringPackedShardReader, PackedShardReader

        if path not in self.readers:
            if self.backend == "io_uring":
                # The single worker can share one queue and scratch arena.
                reader = IoUringPackedShardReader(
                    path, shared=next(iter(self.readers.values()), None),
                    persistent_wave_arena=True, zero_copy_reads=True,
                )
            elif self.backend == "direct_io":
                reader = DirectPackedShardReader(path, persistent_wave_arena=True, zero_copy_reads=True)
            else:
                reader = PackedShardReader(path)
            self.resources.callback(reader.close)
            self.readers[path] = reader
        return self.readers[path]

    def _fill(self, slot, path, spans):
        if slot.copied is not None:
            slot.copied.synchronize()
        data = memoryview(slot.flat.numpy())
        reader = self._reader(path)
        if self.backend in {"io_uring", "direct_io"}:
            # Bound bounce storage even for multi-GiB, unaligned projections.
            chunk = 2 << 20
            for offset, start, size in spans:
                for pos in range(0, size, chunk):
                    reader.readinto(data[start + pos:start + min(size, pos + chunk)], offset + pos)
        else:
            reader.readinto_batch([(data[start:start + size], offset) for offset, start, size in spans])
            with suppress(OSError):
                reader.evict_file_cache()

    def request(self, layer_id):
        for slot in self.slots:
            if slot.owner == layer_id:
                return slot
        slot = self.slots[self.cursor]
        self.cursor = (self.cursor + 1) % len(self.slots)
        paths, spans = self.sources[layer_id]
        path = paths[self.submissions % len(paths)]
        if path != paths[0]:
            key = str(path)
            self.replica_hits[key] = self.replica_hits.get(key, 0) + 1
        slot.owner = layer_id
        slot.read = self.pool.submit(self._fill, slot, path, spans)
        self.submissions += 1
        self.nbytes += sum(size for _, _, size in spans)
        return slot

    def acquire(self, layer_id):
        slot = self.request(layer_id)
        start = perf_counter()
        slot.read.result()
        self.wait_seconds += perf_counter() - start
        return slot

    def reset_telemetry(self):
        self.replica_hits = {}
        self.submissions = self.nbytes = 0
        self.wait_seconds = 0.0

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.resources.close()
        self.readers.clear()
        self.slots.clear()
        self.sources.clear()


class PackedLayerPingPongResidency:
    def __init__(self, layout: LayerLayout, device, resident_layers=0, *,
                 pinned_host_layers=None, host_ring_slots=2, variable_layouts=False, disk_backend="staged",
                 shard_replicas=None):
        if pinned_host_layers is not None and (type(pinned_host_layers) is not int or pinned_host_layers < 0):
            raise ValueError("Invalid pinned host layer count")
        if type(host_ring_slots) is not int or host_ring_slots < 1:
            raise ValueError("Invalid host ring size")
        self.pinned_host_layers = pinned_host_layers
        self.host_ring_slots = host_ring_slots
        self.disk_backend = disk_backend
        self.shard_replicas = shard_replicas or {}
        self.disk = None
        self.layer_views = {} if variable_layouts else None
        self.layout = layout
        self.device = torch.device(device)
        self.resident_layers = resident_layers
        self.cuda = self.device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(device=self.device) if self.cuda else _CpuStream()
        event = torch.cuda.Event if self.cuda else _CpuStream
        self.host_slabs: dict[int, torch.Tensor] = {}
        self.slots = []
        # Allocate on the writer stream so allocator reuse precedes the first copy.
        with self._copy_context():
            for i in range(2):
                flat = torch.empty(layout.total_bytes, device=self.device, dtype=torch.uint8)
                if self.cuda and flat.data_ptr() % 256:
                    raise RuntimeError("Misaligned packed CUDA slot")
                self.slots.append(LayerSlot(i, flat, layout.views(flat), event(), event()))
        self.active: LayerLease | None = None
        self.poisoned = False
        self.reset_telemetry()

    def _copy_context(self):
        return torch.cuda.stream(self.copy_stream) if self.cuda else nullcontext()

    def _compute(self):
        return torch.cuda.current_stream(self.device) if self.cuda else self.copy_stream

    def register_layer(self, layer_id, tensors, *, shard_path=None):
        self._check()
        layout = LayerLayout.from_tensors(tensors)
        if (layer_id in self.host_slabs or (self.disk and layer_id in self.disk.sources)
                or (self.layer_views is None and layout != self.layout) or layout.total_bytes > self.layout.total_bytes):
            raise ValueError("Duplicate or non-uniform packed layer")
        if self.layer_views is not None:
            self.layer_views[layer_id] = [layout.views(s.flat[:layout.total_bytes]) for s in self.slots]
        if self.pinned_host_layers is not None and layer_id >= self.resident_layers + self.pinned_host_layers:
            if shard_path is None:
                raise ValueError("Disk layers require a packed shard")
            if self.disk is None:
                self.disk = _DiskRing(self.host_ring_slots, self.layout.total_bytes, self.cuda, self.disk_backend)
            path = Path(shard_path)
            self.disk.register(layer_id, layout, path, self.shard_replicas.get(path.name, ()))
            return
        flat = torch.empty(layout.total_bytes, dtype=torch.uint8, device="cpu", pin_memory=self.cuda)
        for name, view in layout.views(flat).items():
            view.copy_(tensors[name])
        self.host_slabs[layer_id] = flat

    def _check(self):
        if self.poisoned or not self.slots:
            raise RuntimeError("Packed layer residency poisoned or closed")
        if torch.compiler.is_compiling() or (self.cuda and torch.cuda.is_current_stream_capturing()):
            raise RuntimeError("layer_pingpong does not support torch.compile or CUDA graph capture")

    def submit(self, slot, layer_id):
        self._check()
        if slot.state not in {"EMPTY", "RELEASED", "READY"} or self.slots[slot.slot_id] is not slot:
            raise RuntimeError("Unavailable packed slot")
        slot.state = "COPYING"
        try:
            host = self.disk.acquire(layer_id) if self.disk and layer_id in self.disk.sources else None
            slab = host.flat if host else self.host_slabs[layer_id]
            if self.layer_views is not None:
                slot.field_views = self.layer_views[layer_id][slot.slot_id]
            with self._copy_context():
                if slot.was_used:
                    self.copy_stream.wait_event(slot.consumed)
                if self.layer_views is None:
                    slot.flat.copy_(slab, non_blocking=True)
                else:
                    slot.flat[:slab.numel()].copy_(slab, non_blocking=True)
                if host and self.cuda:
                    host.copied.record(self.copy_stream)
                slot.ready.record(self.copy_stream)
        except BaseException:
            self.abort()
            raise
        self.h2d_submissions += 1
        self.h2d_bytes += slab.numel()
        slot.owner_layer_id = layer_id
        slot.state = "READY"

    def prime(self, first):
        """Start the first disk read during the resident or static prefix."""
        if self.disk:
            tail = next(iter(self.disk.sources))
            if all(slot.owner_layer_id != tail for slot in self.slots):
                self.disk.request(tail)
            if first == tail:
                return
        self.prefetch(first)

    def prefetch(self, layer_id):
        self._check()
        for slot in self.slots:
            if slot.owner_layer_id == layer_id and slot.state in {"READY", "IN_USE", "RELEASED"}:
                self.layer_hits += 1
                return slot
        for state in ("EMPTY", "RELEASED", "READY"):
            for slot in self.slots:
                if slot.state == state:
                    self.submit(slot, layer_id)
                    return slot
        raise RuntimeError("No free packed slot")

    def _begin(self, layer_id, next_layer_id, phase):
        self._check()
        if self.active is not None:
            raise RuntimeError("Packed layer already active")
        slot = self.prefetch(layer_id)
        try:
            compute = self._compute()
            compute.wait_event(slot.ready)
            if slot.was_used:
                compute.wait_event(slot.consumed)
            slot.generation += 1
            slot.state = "IN_USE"
            self.layer_entries[phase] += 1
            self.active = LayerLease(layer_id, slot.slot_id, slot.generation, phase)
            if next_layer_id is not None:
                self.prefetch(next_layer_id)
                if self.disk:
                    ahead = next_layer_id + (1 if phase == "forward" else -1)
                    if ahead in self.disk.sources and all(s.owner_layer_id != ahead for s in self.slots):
                        self.disk.request(ahead)
            return self.active
        except BaseException:
            self.abort()
            raise

    def begin_forward(self, layer_id, next_layer_id=None):
        return self._begin(layer_id, next_layer_id, "forward")

    def begin_backward(self, layer_id, next_layer_id=None):
        return self._begin(layer_id, next_layer_id, "backward")

    def assert_active(self, layer_id):
        self._check()
        lease = self.active
        if lease is None or lease.layer_id != layer_id:
            raise RuntimeError("Wrong or inactive packed layer")
        slot = self.slots[lease.slot_id]
        if (slot.state, slot.owner_layer_id, slot.generation) != ("IN_USE", layer_id, lease.generation):
            raise RuntimeError("Stale packed layer lease")
        return slot

    def active_field(self, layer_id, field_name):
        return self.assert_active(layer_id).field_views[field_name]

    def _release(self, lease):
        if lease is None or self.active != lease:
            raise RuntimeError("Stale packed layer release")
        slot = self.assert_active(lease.layer_id)
        slot.consumed.record(self._compute())
        slot.was_used = True
        slot.state = "RELEASED"
        self.active = None

    def end_forward(self, lease):
        if lease.phase != "forward":
            raise RuntimeError("Expected forward lease")
        self._release(lease)

    def end_backward(self, layer_id):
        self.assert_active(layer_id)
        if self.active.phase != "backward":
            raise RuntimeError("Expected backward lease")
        self._release(self.active)

    @contextmanager
    def forward_layer(self, layer_id, next_layer_id=None):
        lease = self.begin_forward(layer_id, next_layer_id)
        try:
            yield lease
            self.end_forward(lease)
        except BaseException:
            self.abort()
            raise

    def _drain(self):
        if self.cuda and self.slots:
            torch.cuda.synchronize(self.device)

    def abort(self):
        self.poisoned = True
        self.active = None
        for slot in self.slots:
            slot.state = "POISONED"
        with suppress(Exception):
            self._drain()

    def reset(self):
        self._drain()
        if self.disk:
            for host in self.disk.slots:
                host.owner = None
        self.active = None
        for slot in self.slots:
            slot.state = "EMPTY"
            slot.owner_layer_id = None
            slot.was_used = False
        self.poisoned = False

    def close(self):
        self._drain()
        self.active = None
        if self.disk:
            self.disk.close()
            self.disk = None
        if self.layer_views is not None:
            self.layer_views.clear()
        self.slots.clear()
        self.host_slabs.clear()
        self.copy_stream = None

    def reset_telemetry(self):
        if self.disk:
            self.disk.reset_telemetry()
        self.layer_entries = {"forward": 0, "backward": 0}
        self.h2d_submissions = self.h2d_bytes = self.layer_hits = 0

    def telemetry_snapshot(self):
        disk = self.disk
        count = len(disk.slots) if disk else 0
        tail = len(disk.sources) if disk else 0
        ring_bytes = count * self.layout.total_bytes
        host_bytes = sum(s.numel() for s in self.host_slabs.values()) + ring_bytes
        return dict(h2d_submissions=self.h2d_submissions, h2d_bytes=self.h2d_bytes, layer_hits=self.layer_hits,
                    pinned_host_bytes=host_bytes if self.cuda else 0,
                    host_ring_slots=count, host_ring_bytes=ring_bytes, disk_tail_layers=tail,
                    forward_layers=self.layer_entries["forward"], backward_layers=self.layer_entries["backward"],
                    replica_hits=sum(disk.replica_hits.values()) if disk else 0,
                    replica_paths=dict(disk.replica_hits) if disk else {},
                    nvme_submissions=disk.submissions if disk else 0, nvme_bytes=disk.nbytes if disk else 0,
                    nvme_wait_seconds=disk.wait_seconds if disk else 0.0,
                    vram_slot_bytes=len(self.slots) * self.layout.total_bytes,
                    resident_layers=self.resident_layers, streaming_layers=len(self.host_slabs) + tail,
                    active_layer_id=self.active.layer_id if self.active else None, poisoned=self.poisoned)

    snapshot = telemetry_snapshot
