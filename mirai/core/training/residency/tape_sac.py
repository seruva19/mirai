"""Bounded eager producer-tape activation rematerialization.

The tape follows the producer-closure approach in https://arxiv.org/abs/2611.04897.
Only explicitly replay-safe dispatcher operations are replayed; opaque operations
are boundaries and their saved tensors remain owned by autograd.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode


_PURE_OPS = frozenset({
    "aten.add.Tensor", "aten.sub.Tensor", "aten.mul.Tensor", "aten.div.Tensor",
    "aten.add.Scalar", "aten.sub.Scalar", "aten.mul.Scalar", "aten.div.Scalar",
    "aten.mm.default", "aten.bmm.default", "aten.addmm.default",
    "aten.sin.default", "aten.cos.default", "aten.tanh.default",
    "aten.sigmoid.default", "aten.exp.default", "aten.neg.default",
    "aten.relu.default", "aten.silu.default", "aten.pow.Tensor_Scalar",
    "aten.clone.default", "aten.view.default", "aten._unsafe_view.default",
    "aten.t.default", "aten.transpose.int", "aten.permute.default",
    "aten.slice.Tensor", "aten.select.int", "aten.unsqueeze.default",
    "aten.squeeze.dim", "aten.detach.default", "aten.alias.default",
    "aten.rand_like.default", "aten.randn_like.default",
})
_MOE_ACT_PURE_OPS = frozenset(
    f"aten.{packet}.{overload}"
    for packet, overload in (
        ("native_layer_norm", "default"), ("layer_norm", "default"),
        ("rms_norm", "default"), ("rsqrt", "default"),
        ("mean", "default"), ("mean", "dim"),
        ("var_mean", "correction"), ("var_mean", "dim"),
        ("sum", "default"), ("sum", "dim_IntList"), ("sqrt", "default"),
        ("clamp", "default"), ("clamp", "Tensor"),
        ("clamp_min", "default"), ("clamp_max", "default"),
    )
    if getattr(getattr(torch.ops.aten, packet, None), overload, None) is not None
)
_RANDOM_OPS = frozenset({"aten.rand_like.default", "aten.randn_like.default"})
_MAX_NODES = 50000
_MAX_SLOTS = 4096
_MAX_CANDIDATES = 64
_MAX_FRONTIER = 256
_MAX_BUDGET_BYTES = (1 << 63) - 1


def _leaves(value: Any):
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _leaves(value[key])
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _leaves(item)
    elif isinstance(value, torch.Tensor):
        yield value


def _validate_tree(value: Any) -> None:
    if isinstance(value, torch.Tensor):
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _validate_tree(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _validate_tree(item)
        return
    if value is None or isinstance(value, (bool, int, float, str, torch.dtype,
                                           torch.device, torch.layout, torch.memory_format)):
        return
    raise RuntimeError("TapeSAC input and output containers must expose their tensors explicitly.")


def _metadata(tensor: torch.Tensor) -> tuple[Any, ...]:
    if tensor.layout != torch.strided or tensor.device.type not in {"cpu", "cuda"}:
        raise RuntimeError("TapeSAC requires strided CPU or CUDA tensors.")
    return (str(tensor.dtype), str(tensor.device), tuple(tensor.shape),
            tuple(tensor.stride()), int(tensor.storage_offset()))


def _storage(tensor: torch.Tensor) -> tuple[tuple[str, int], int]:
    _metadata(tensor)
    storage = tensor.untyped_storage()
    return (str(tensor.device), int(storage._cdata)), int(storage.nbytes())


def _bucket(inputs: Any) -> str:
    data = [_metadata(t) for t in _leaves(inputs)]
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class _Edge:
    node: int
    output: int


@dataclass
class _Root:
    ref: Any
    version: int
    strong: bool
    storage: tuple[str, int]
    nbytes: int

    def get(self) -> torch.Tensor:
        tensor = self.ref if self.strong else self.ref()
        if tensor is None or tensor._version != self.version:
            raise RuntimeError("TapeSAC replay root expired or was modified in place.")
        return tensor


@dataclass
class _Node:
    func: Any
    args: Any
    kwargs: Any
    dependencies: tuple[int, ...]
    edges: tuple[_Edge, ...]
    safe: bool
    signatures: tuple[Any, ...]
    storages: tuple[tuple[str, int], ...]
    sizes: tuple[int, ...]
    time_ns: int
    event_pair: Any = None
    rng: Any = None


@dataclass
class _Slot:
    edge: _Edge | None
    metadata: tuple[Any, ...]
    storage: tuple[str, int]
    nbytes: int
    version: int
    tensor_ref: Any


@dataclass
class _Saved:
    tensor: torch.Tensor
    version: int


@dataclass
class _Frozen:
    root: _Root
    metadata: tuple[Any, ...]

    def get(self) -> torch.Tensor:
        owner = self.root.get()
        dtype, device, shape, stride, offset = self.metadata
        if str(owner.dtype) != dtype or str(owner.device) != device:
            raise RuntimeError("TapeSAC cannot reconstruct a frozen weight alias with changed dtype or device.")
        if _metadata(owner) == self.metadata:
            return owner
        with torch.no_grad():
            return torch.as_strided(owner, shape, stride, offset)


@dataclass
class _Ticket:
    tape: Any
    slot: int


@dataclass(frozen=True)
class TapeSACPlan:
    fingerprint: str
    recompute_slots: tuple[int, ...]
    mandatory_bytes: int
    retained_bytes: int
    transient_bytes: int
    estimated_replay_ns: int

    def state_dict(self) -> dict[str, Any]:
        return {"fingerprint": self.fingerprint, "recompute_slots": list(self.recompute_slots),
                "mandatory_bytes": self.mandatory_bytes, "retained_bytes": self.retained_bytes,
                "transient_bytes": self.transient_bytes,
                "estimated_replay_ns": self.estimated_replay_ns}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "TapeSACPlan":
        if not isinstance(state, dict) or set(state) != {
            "fingerprint", "recompute_slots", "mandatory_bytes", "retained_bytes",
            "transient_bytes", "estimated_replay_ns",
        }:
            raise ValueError("Invalid TapeSAC plan.")
        fingerprint = state["fingerprint"]
        slots = state["recompute_slots"]
        if not isinstance(fingerprint, str) or len(fingerprint) != 64 or not isinstance(slots, list):
            raise ValueError("Invalid TapeSAC plan fingerprint or slots.")
        if any(type(x) is not int or x < 0 for x in slots) or slots != sorted(set(slots)):
            raise ValueError("Invalid TapeSAC plan slots.")
        numbers = [state[k] for k in ("mandatory_bytes", "retained_bytes", "transient_bytes", "estimated_replay_ns")]
        if any(type(x) is not int or x < 0 for x in numbers):
            raise ValueError("Invalid TapeSAC plan costs.")
        return cls(fingerprint, tuple(slots), *numbers)


class _Tape(TorchDispatchMode):
    def __init__(self, controller: "TapeSACController", inputs: Any, model: Any,
                 plan: TapeSACPlan | None, bucket: str = ""):
        super().__init__()
        self.controller = controller
        self._pure_ops = _PURE_OPS | _MOE_ACT_PURE_OPS if controller.recompute_moe_act else _PURE_OPS
        self.plan = plan
        self.bucket = bucket
        self.nodes: list[_Node] = []
        self.slots: list[_Slot] = []
        self._outputs: dict[int, tuple[Any, _Edge]] = {}
        self._roots: dict[int, _Root] = {}
        self._frozen: dict[tuple[str, int], _Root] = {}
        self._mutated: set[tuple[str, int]] = set()
        self._escaped: set[tuple[str, int]] = set()
        self._devices: set[int] = set()
        self._fingerprint = ""
        self._complete = False
        self._retained: dict[_Edge, _Saved | _Frozen] = {}
        self._live_storages: dict[tuple[str, int], tuple[int, Any]] = {}
        self._slot_groups: list[int] = []
        self._next_group = 0
        self._in_pack = False
        for tensor in _leaves(inputs):
            self._add_root(tensor, strong=not isinstance(tensor, torch.nn.Parameter))
        if isinstance(model, torch.nn.Module):
            for tensor in (*model.parameters(), *model.buffers()):
                self._add_root(tensor, strong=False)

    def _add_root(self, tensor: torch.Tensor, *, strong: bool) -> None:
        key, size = _storage(tensor)
        root = _Root(tensor if strong else weakref.ref(tensor), tensor._version,
                     strong, key, size)
        self._roots[id(tensor)] = root
        if not strong and tensor.dtype == torch.bfloat16 and not tensor.requires_grad:
            self._frozen.setdefault(key, root)

    def _edge(self, tensor: torch.Tensor) -> _Edge | None:
        item = self._outputs.get(id(tensor))
        return item[1] if item is not None and item[0]() is tensor else None

    def _encode(self, value: Any, dependencies: set[_Edge], unsafe: list[bool]) -> Any:
        if isinstance(value, torch.Tensor):
            edge = self._edge(value)
            if edge is not None:
                dependencies.add(edge)
                return edge
            root = self._roots.get(id(value))
            if root is not None and (root.ref is value if root.strong else root.ref() is value):
                return root
            unsafe[0] = True
            return None
        if isinstance(value, tuple):
            return tuple(self._encode(v, dependencies, unsafe) for v in value)
        if isinstance(value, list):
            return [self._encode(v, dependencies, unsafe) for v in value]
        if isinstance(value, dict) and all(isinstance(k, str) for k in value):
            return {k: self._encode(v, dependencies, unsafe) for k, v in value.items()}
        if value is None or isinstance(value, (bool, int, float, str, torch.dtype,
                                                torch.device, torch.layout, torch.memory_format)):
            return value
        unsafe[0] = True
        return None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self._in_pack:
            return func(*args, **kwargs)
        if len(self.nodes) >= _MAX_NODES:
            raise RuntimeError("TapeSAC producer tape exceeds its bounded node limit.")
        name = str(func)
        deps: set[_Edge] = set()
        unsafe = [False]
        encoded_args = self._encode(args, deps, unsafe)
        encoded_kwargs = self._encode(kwargs, deps, unsafe)
        mutable = bool(func._schema.is_mutable)
        if mutable:
            self._mutated.update(_storage(t)[0] for t in _leaves((args, kwargs)))
        safe = (name in self._pure_ops and not mutable and not unsafe[0]
                and torch.is_grad_enabled() and all(self.nodes[e.node].safe for e in deps))
        tensors = list(_leaves((args, kwargs)))
        cuda_devices = {t.device.index if t.device.index is not None else torch.cuda.current_device()
                        for t in tensors if t.device.type == "cuda"}
        if cuda_devices and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("TapeSAC does not support CUDA graph capture.")
        if any(type(t) not in {torch.Tensor, torch.nn.Parameter} for t in tensors):
            raise RuntimeError("TapeSAC does not support tensor subclasses.")
        if len(cuda_devices) > 1:
            safe = False
        random_op = name in _RANDOM_OPS and safe
        if random_op and kwargs.get("generator") is not None:
            safe = False
            random_op = False
        rng = None
        if random_op:
            device_list = sorted(cuda_devices)
            rng = (torch.get_rng_state(), [(i, torch.cuda.get_rng_state(i)) for i in device_list])
        pair = None
        if safe and self.plan is None and cuda_devices:
            device = next(iter(cuda_devices))
            self._devices.add(device)
            with torch.cuda.device(device):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(torch.cuda.current_stream(device))
                pair = (start, end, device)
        before = time.perf_counter_ns()
        result = func(*args, **kwargs)
        elapsed = max(1, time.perf_counter_ns() - before)
        if pair:
            pair[1].record(torch.cuda.current_stream(pair[2]))
        outputs = list(_leaves(result))
        signatures, storages, sizes = [], [], []
        for tensor in outputs:
            signatures.append(_metadata(tensor))
            key, size = _storage(tensor)
            storages.append(key)
            sizes.append(size)
        index = len(self.nodes)
        edges = tuple(sorted(deps, key=lambda edge: (edge.node, edge.output)))
        self.nodes.append(_Node(func, encoded_args, encoded_kwargs,
                                tuple(sorted({edge.node for edge in deps})), edges, safe,
                                tuple(signatures), tuple(storages), tuple(sizes), elapsed, pair, rng))
        for position, tensor in enumerate(outputs):
            self._outputs[id(tensor)] = (weakref.ref(tensor), _Edge(index, position))
        return result

    def pack(self, tensor: torch.Tensor):
        if len(self.slots) >= _MAX_SLOTS:
            raise RuntimeError("TapeSAC exceeds its bounded saved-tensor limit.")
        key, size = _storage(tensor)
        slot = _Slot(self._edge(tensor), _metadata(tensor), key, size,
                     tensor._version, weakref.ref(tensor))
        index = len(self.slots)
        self.slots.append(slot)
        entry = self._live_storages.get(key)
        if entry is not None and entry[1]() is not None:
            gid = entry[0]
        else:
            gid = self._next_group
            self._next_group += 1
            self._live_storages[key] = (gid, slot.tensor_ref)
        self._slot_groups.append(gid)
        if self.plan is not None and index in self.plan.recompute_slots:
            return _Ticket(self, index)
        frozen = self._frozen.get(key)
        if frozen is not None:
            owner = frozen.get()
            if owner.dtype != tensor.dtype:
                raise RuntimeError("TapeSAC cannot save a reinterpreted frozen BF16 weight alias.")
        if frozen is not None:
            saved = _Frozen(frozen, slot.metadata)
        else:
            self._in_pack = True
            try:
                detached = tensor.detach()
            finally:
                self._in_pack = False
            saved = _Saved(detached, tensor._version)
        if slot.edge is not None:
            self._retained[slot.edge] = saved
        return saved

    @staticmethod
    def unpack(value):
        if isinstance(value, _Frozen):
            return value.get()
        if isinstance(value, _Saved):
            if value.tensor._version != value.version:
                raise RuntimeError("TapeSAC saved tensor was modified in place.")
            return value.tensor
        if not isinstance(value, _Ticket) or not value.tape._complete:
            raise RuntimeError("TapeSAC replay requested before tape validation.")
        return value.tape._replay(value.slot)

    def set_output(self, output: Any) -> None:
        _validate_tree(output)
        self._escaped.update(_storage(t)[0] for t in _leaves(output))

    def _closure(self, edge: _Edge, anchors: set[_Edge] | None = None) -> set[int]:
        pending, seen = [edge], set()
        anchors = anchors or set()
        while pending:
            current = pending.pop()
            if current in anchors:
                continue
            index = current.node
            if index not in seen:
                seen.add(index)
                pending.extend(self.nodes[index].edges)
        return seen

    def _eligible(self, slot: _Slot) -> bool:
        if slot.edge is None or (slot.tensor_ref() is not None and slot.storage in self._escaped):
            return False
        for index in self._closure(slot.edge):
            node = self.nodes[index]
            if not node.safe or any(key in self._mutated for key in node.storages):
                return False
        return True

    def _signature(self, eligible: list[bool], groups: list[int]) -> str:
        nodes = [(str(n.func), [(e.node, e.output) for e in n.edges], n.safe, n.signatures)
                 for n in self.nodes]
        slots = [(None if s.edge is None else (s.edge.node, s.edge.output), s.metadata,
                  s.nbytes, eligible[i], groups[i]) for i, s in enumerate(self.slots)]
        return hashlib.sha256(json.dumps((nodes, slots), separators=(",", ":")).encode()).hexdigest()

    def finish(self) -> None:
        if self.plan is None:
            for device in sorted(self._devices):
                torch.cuda.synchronize(device)
            for node in self.nodes:
                if node.event_pair:
                    node.time_ns = max(1, round(node.event_pair[0].elapsed_time(node.event_pair[1]) * 1_000_000))
                    node.event_pair = None
        groups = list(self._slot_groups)
        self._live_storages.clear()
        eligible = [self._eligible(slot) for slot in self.slots]
        fingerprint = self._signature(eligible, groups)
        if self.plan is None:
            self.plan = self._solve(fingerprint, eligible, groups)
            self.controller.plans[self.bucket] = self.plan
        elif fingerprint != self.plan.fingerprint or any(
            i >= len(self.slots) or not eligible[i] for i in self.plan.recompute_slots
        ):
            raise RuntimeError("TapeSAC graph or saved-tensor contract changed within a bucket.")
        dropped = set(self.plan.recompute_slots)
        for group in set(groups):
            members = {i for i, current in enumerate(groups) if current == group}
            if members & dropped and not members <= dropped:
                raise RuntimeError("TapeSAC cannot partially discard an aliased saved storage.")
        root_sizes = {r.storage: r.nbytes for r in self._roots.values() if r.strong}
        saved_sizes = {slot.storage: slot.nbytes for i, slot in enumerate(self.slots)
                       if i not in dropped}
        anchors = {slot.edge for i, slot in enumerate(self.slots)
                   if i not in dropped and slot.edge is not None}
        if not dropped:
            self._retained.clear()
        else:
            needed_edges: set[_Edge] = set()
            for i in dropped:
                for node_idx in self._closure(self.slots[i].edge, anchors):
                    for edge in self.nodes[node_idx].edges:
                        if edge in anchors:
                            needed_edges.add(edge)
            self._retained = {e: v for e, v in self._retained.items() if e in needed_edges}
        transient = max((sum(sum(self.nodes[n].sizes)
                             for n in self._closure(self.slots[i].edge, anchors))
                         for i in dropped), default=0)
        modeled = (sum(root_sizes.values()) + sum(size for key, size in saved_sizes.items()
                                                  if key not in root_sizes) + transient)
        if modeled > self.controller.budget_bytes:
            raise RuntimeError("TapeSAC active tape exceeds its modeled memory budget.")
        self._fingerprint = fingerprint
        self._complete = True

    def _solve(self, fingerprint: str, eligible: list[bool], groups: list[int]) -> TapeSACPlan:
        by_group: dict[int, list[int]] = {}
        for index, group in enumerate(groups):
            by_group.setdefault(group, []).append(index)
        optional = [g for g, slots in by_group.items() if all(eligible[i] for i in slots)]
        closures = {i: self._closure(s.edge) for i, s in enumerate(self.slots)
                    if eligible[i] and s.edge is not None}
        benefit = {
            g: sum(self.nodes[n].time_ns for n in {n for i in by_group[g] for n in closures[i]})
            for g in optional
        }
        optional.sort(key=lambda g: (benefit[g] / max(1, self.slots[by_group[g][0]].nbytes), g))
        optional = optional[:_MAX_CANDIDATES]
        frontier: list[tuple[int, int, tuple[int, ...]]] = [(0, 0, ())]
        for group in optional:
            size = self.slots[by_group[group][0]].nbytes
            expanded = frontier + [(size + b, v + benefit[group], (*selected, group))
                                   for b, v, selected in frontier]
            # Checkmate/Rockmate (arXiv:1910.02653, 2307.01236): a shared
            # ancestor can dominate several individually expensive descendants.
            if self.controller.dependency_search and len(optional) <= 10:
                frontier = expanded
                continue
            expanded.sort(key=lambda item: (item[0], -item[1], item[2]))
            frontier = []
            best = -1
            for item in expanded:
                if item[1] > best:
                    frontier.append(item)
                    best = item[1]
            if len(frontier) > _MAX_FRONTIER:
                frontier = [frontier[(i * (len(frontier) - 1)) // (_MAX_FRONTIER - 1)]
                            for i in range(_MAX_FRONTIER)]
        if self.controller.dependency_search and len(optional) > 10:
            # Keep the bounded frontier and also evaluate shared producer anchors.
            uses: dict[int, int] = {}
            for closure in closures.values():
                for node in closure:
                    uses[node] = uses.get(node, 0) + 1
            existing = {selected for _, _, selected in frontier}
            for group in optional:
                edge = self.slots[by_group[group][0]].edge
                if edge is not None and uses.get(edge.node, 0) > 1 and (group,) not in existing:
                    frontier.append((0, 0, (group,)))
        root_sizes = {r.storage: r.nbytes for r in self._roots.values() if r.strong}
        group_sizes = {g: self.slots[slots[0]].nbytes for g, slots in by_group.items()}
        fixed_groups = set(by_group) - set(optional)
        candidates = []
        for _, _, selected in frontier:
            keep = fixed_groups | set(selected)
            dropped = tuple(i for i, g in enumerate(groups) if g not in keep)
            saved_storages = {self.slots[by_group[g][0]].storage: group_sizes[g] for g in keep}
            mandatory = sum(root_sizes.values()) + sum(
                group_sizes[g] for g in fixed_groups
                if self.slots[by_group[g][0]].storage not in root_sizes)
            retained = sum(size for key, size in saved_storages.items() if key not in root_sizes) - (mandatory - sum(root_sizes.values()))
            anchors = {self.slots[i].edge for g in keep for i in by_group[g]
                       if self.slots[i].edge is not None}
            actual_closures = [self._closure(self.slots[i].edge, anchors) for i in dropped]
            transient = max((sum(sum(self.nodes[n].sizes) for n in closure)
                             for closure in actual_closures), default=0)
            replay = sum(sum(self.nodes[n].time_ns for n in closure) for closure in actual_closures)
            if mandatory + retained + transient <= self.controller.budget_bytes:
                candidates.append((replay, mandatory + retained + transient, dropped,
                                   mandatory, retained, transient))
        if not candidates:
            raise RuntimeError("TapeSAC found no plan within its bounded tape-memory budget.")
        replay, _, dropped, mandatory, retained, transient = min(candidates)
        return TapeSACPlan(fingerprint, dropped, mandatory, retained, transient, replay)

    def _replay(self, slot_index: int) -> torch.Tensor:
        slot = self.slots[slot_index]
        original = slot.tensor_ref()
        if original is not None and original._version != slot.version:
            raise RuntimeError("TapeSAC rematerialized tensor was modified in place.")
        if slot.edge is None:
            raise RuntimeError("TapeSAC cannot replay an opaque saved tensor.")
        cache: dict[int, list[torch.Tensor]] = {}

        def decode(value):
            if isinstance(value, _Root):
                return value.get()
            if isinstance(value, _Edge):
                saved = self._retained.get(value)
                if saved is not None:
                    return self.unpack(saved)
                return produce(value.node)[value.output]
            if isinstance(value, tuple):
                return tuple(decode(v) for v in value)
            if isinstance(value, list):
                return [decode(v) for v in value]
            if isinstance(value, dict):
                return {k: decode(v) for k, v in value.items()}
            return value

        def produce(index: int) -> list[torch.Tensor]:
            if index not in cache:
                node = self.nodes[index]
                if not node.safe:
                    raise RuntimeError("TapeSAC encountered an opaque producer during replay.")
                args, kwargs = decode(node.args), decode(node.kwargs)
                if node.rng is None:
                    result = node.func(*args, **kwargs)
                else:
                    cpu_rng, cuda_rng = node.rng
                    with torch.random.fork_rng(devices=[i for i, _ in cuda_rng]):
                        torch.set_rng_state(cpu_rng)
                        for device, state in cuda_rng:
                            torch.cuda.set_rng_state(state, device)
                        result = node.func(*args, **kwargs)
                values = list(_leaves(result))
                if tuple(_metadata(t) for t in values) != node.signatures:
                    raise RuntimeError("TapeSAC replay changed producer tensor metadata.")
                cache[index] = values
            return cache[index]

        try:
            with torch.no_grad():
                result = produce(slot.edge.node)[slot.edge.output]
        finally:
            cache.clear()
        if _metadata(result) != slot.metadata:
            raise RuntimeError("TapeSAC replay changed saved tensor metadata.")
        return result


class TapeSACController:
    """One profiled plan per tensor shape, dtype and device bucket."""

    def __init__(self, budget_bytes: int, recompute_moe_act: bool = False, *, dependency_search: bool = False):
        if type(budget_bytes) is not int or not 0 < budget_bytes <= _MAX_BUDGET_BYTES:
            raise ValueError("TapeSAC requires a positive, bounded byte budget.")
        self.budget_bytes = budget_bytes
        self.recompute_moe_act = recompute_moe_act
        if type(dependency_search) is not bool:
            raise ValueError("TapeSAC dependency_search must be boolean.")
        self.dependency_search = dependency_search
        self.plans: dict[str, TapeSACPlan] = {}

    @contextmanager
    def context(self, inputs: Any, model: Any = None):
        _validate_tree(inputs)
        bucket = _bucket(inputs)
        tape = _Tape(self, inputs, model, self.plans.get(bucket), bucket)
        autograd = torch._C._autograd
        message = "TapeSAC cannot be nested with other saved-tensor hooks."
        if autograd._saved_tensors_hooks_get_disabled_error_message() is not None:
            raise RuntimeError("TapeSAC cannot run while saved-tensor hooks are disabled.")
        # Reject pre-existing hooks, then prevent replacement until our scope ends.
        try:
            autograd._saved_tensors_hooks_disable(message)
        finally:
            autograd._saved_tensors_hooks_enable()
        with torch.autograd.graph.saved_tensors_hooks(tape.pack, tape.unpack):
            with tape:
                yield tape
            tape.finish()

    def state_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": 1,
            "budget_bytes": self.budget_bytes,
            "plans": {k: v.state_dict() for k, v in sorted(self.plans.items())},
        }
        if self.recompute_moe_act:
            payload["recompute_moe_act"] = True
        if self.dependency_search:
            payload["dependency_search"] = True
        return payload

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise ValueError("TapeSAC checkpoint policy or budget mismatch.")
        allowed_keys = {"version", "budget_bytes", "plans", "recompute_moe_act", "dependency_search"}
        required_keys = {"version", "budget_bytes", "plans"}
        if (
            not required_keys.issubset(state)
            or not set(state).issubset(allowed_keys)
            or state["version"] != 1
            or state["budget_bytes"] != self.budget_bytes
            or state.get("dependency_search", False) is not self.dependency_search
            or not isinstance(state["plans"], dict)
        ):
            raise ValueError("TapeSAC checkpoint policy or budget mismatch.")
        checkpoint_recompute_moe_act = state.get("recompute_moe_act", False)
        if type(checkpoint_recompute_moe_act) is not bool or checkpoint_recompute_moe_act != self.recompute_moe_act:
            raise ValueError("TapeSAC checkpoint policy or budget mismatch.")
        plans = {}
        for bucket, value in state["plans"].items():
            if not isinstance(bucket, str) or len(bucket) != 64:
                raise ValueError("Invalid TapeSAC bucket.")
            plan = TapeSACPlan.from_state_dict(value)
            if plan.mandatory_bytes + plan.retained_bytes + plan.transient_bytes > self.budget_bytes:
                raise ValueError("TapeSAC checkpoint plan exceeds its budget.")
            plans[bucket] = plan
        self.plans = plans


def make_tape_sac_controller(
    budget_gib: float, recompute_moe_act: bool = False, *, dependency_search: bool = False,
) -> TapeSACController:
    budget = float(budget_gib)
    if not math.isfinite(budget) or not 0 < budget <= _MAX_BUDGET_BYTES / 1024**3:
        raise ValueError("memory.tape_sac_budget_gib must be finite, positive, and within the supported byte range.")
    return TapeSACController(
        int(budget * 1024**3), recompute_moe_act=recompute_moe_act, dependency_search=dependency_search
    )
