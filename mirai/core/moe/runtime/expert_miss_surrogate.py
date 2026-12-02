"""Bounded request-local recovery for offloaded packed expert misses.

Surrogate-assisted heterogeneous execution is motivated by SPICE
(https://arxiv.org/abs/2608.21240) and Edge0 (https://arxiv.org/abs/2609.18063).
The linear recovery maps here are an independent inference-only implementation.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import math
from typing import Any, Callable

import torch

from .dynamic_expert_folding import _sha256_fingerprint


_MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
_MAX_ROWS = 64
_MAX_ROWS_PER_EXPERT = 10
_POLICY = "one-worker:64-rows:10-per-expert:ready-only:v1"


def _encoded(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _tensor_hash(digest: Any, name: str, tensor: torch.Tensor) -> None:
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError("Surrogate artifact tensors must be contiguous CPU tensors.")
    digest.update(_encoded([name, str(tensor.dtype), list(tensor.shape)]))
    data = tensor.detach().reshape(-1).view(torch.uint8)
    for start in range(0, data.numel(), 16 * 1024 * 1024):
        digest.update(data[start:start + 16 * 1024 * 1024].numpy().tobytes())


@dataclass(frozen=True)
class RecoveryLayer:
    """Expert-indexed input and output factors, [E,R,Din] and [E,Dout,R]."""

    down: torch.Tensor
    up: torch.Tensor


def fit_recovery_layer(inputs: tuple[torch.Tensor, ...], outputs: tuple[torch.Tensor, ...], *,
                       rank: int, ridge: float, max_samples: int) -> RecoveryLayer:
    """Fit per-expert reduced-rank ridge maps from paired CPU calibration rows."""
    if (not isinstance(inputs, tuple) or not isinstance(outputs, tuple) or not inputs
            or len(inputs) != len(outputs) or len(inputs) > 512
            or type(rank) is not int or not 1 <= rank <= 64
            or type(max_samples) is not int or not 1 <= max_samples <= 512
            or type(ridge) not in (int, float) or not math.isfinite(ridge) or ridge <= 0):
        raise ValueError("Invalid recovery calibration bounds.")
    first_x, first_y = inputs[0], outputs[0]
    if not isinstance(first_x, torch.Tensor) or not isinstance(first_y, torch.Tensor):
        raise ValueError("Recovery calibration requires CPU tensors.")
    if first_x.ndim != 2 or first_y.ndim != 2:
        raise ValueError("Recovery calibration requires [samples, width] tensors.")
    width_in, width_out = int(first_x.shape[1]), int(first_y.shape[1])
    if (not 1 <= width_in <= 16384 or not 1 <= width_out <= 16384
            or rank > min(width_in, width_out)):
        raise ValueError("Recovery calibration dimensions or rank are invalid.")
    k = min(width_in, max_samples)
    workspace = 8 * (4 * max_samples * (width_in + width_out)
                     + 6 * k * k + 6 * k * (width_in + width_out))
    factors = len(inputs) * rank * (width_in + width_out) * 4
    if workspace > 512 * 1024 * 1024 or factors > _MAX_ARTIFACT_BYTES:
        raise MemoryError("Recovery calibration exceeds its workspace or artifact bound.")
    downs, ups = [], []
    for x, y in zip(inputs, outputs):
        if (not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor)
                or x.device.type != "cpu" or y.device.type != "cpu"
                or not x.is_floating_point() or not y.is_floating_point()
                or x.ndim != 2 or y.ndim != 2 or x.shape[1] != width_in or y.shape[1] != width_out
                or x.shape[0] != y.shape[0] or not rank <= x.shape[0] <= max_samples
                or not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all())):
            raise ValueError("Recovery calibration rows are invalid or exceed the sample bound.")
        x64, y64 = x.detach().to(torch.float64), y.detach().to(torch.float64)
        u, singular, vh = torch.linalg.svd(x64, full_matrices=False)
        denom = (singular.square() + float(ridge)).sqrt()
        whitened = (singular / denom)[:, None] * (u.T @ y64)
        left, values, right = torch.linalg.svd(whitened, full_matrices=False)
        root = values[:rank].sqrt()
        first = (vh.T @ (left[:, :rank] / denom[:, None])) * root
        downs.append(first.T.to(torch.float32).contiguous())
        ups.append((root[:, None] * right[:rank, :]).T.to(torch.float32).contiguous())
    return RecoveryLayer(torch.stack(downs), torch.stack(ups))


@dataclass(frozen=True)
class RecoveryBundle:
    """Versioned recovery factors bound to a complete model and route layout."""

    baseline: str
    calibration: str
    layout: dict[str, dict[str, Any]]
    layers: dict[str, RecoveryLayer]

    def validate(self, *, baseline: str, layout: dict[str, dict[str, Any]]) -> None:
        if (not _sha256_fingerprint(self.baseline) or self.baseline != baseline
                or not _sha256_fingerprint(self.calibration) or self.layout != layout
                or not layout or set(self.layers) != set(layout) or len(layout) > 256):
            raise ValueError("Recovery bundle model, calibration or route layout mismatch.")
        total = 0
        for name, row in layout.items():
            if (not isinstance(name, str) or not name or not isinstance(row, dict)
                    or any(type(row.get(key)) is not int for key in ("experts", "input_width", "output_width"))
                    or not 1 <= row["experts"] <= 512
                    or not 1 <= row["input_width"] <= 16384 or not 1 <= row["output_width"] <= 16384):
                raise ValueError("Invalid recovery route layout.")
            layer = self.layers[name]
            if not isinstance(layer, RecoveryLayer):
                raise ValueError("Invalid recovery layer.")
            down, up = layer.down, layer.up
            experts, width_in, width_out = row["experts"], row["input_width"], row["output_width"]
            if (not isinstance(down, torch.Tensor) or not isinstance(up, torch.Tensor)
                    or down.ndim != 3 or up.ndim != 3 or down.device.type != "cpu"
                    or up.device.type != "cpu" or not down.is_contiguous() or not up.is_contiguous()
                    or down.dtype not in (torch.float32, torch.bfloat16) or up.dtype != down.dtype
                    or not 1 <= int(down.shape[1]) <= 64
                    or tuple(down.shape) != (experts, down.shape[1], width_in)
                    or tuple(up.shape) != (experts, width_out, down.shape[1])
                    or not bool(torch.isfinite(down).all()) or not bool(torch.isfinite(up).all())
                    or bool((down.abs() > torch.finfo(torch.bfloat16).max).any())
                    or bool((up.abs() > torch.finfo(torch.bfloat16).max).any())):
                raise ValueError("Recovery factors have invalid shapes, dtype or values.")
            total += sum(t.numel() * t.element_size() for t in (down, up))
        if total > _MAX_ARTIFACT_BYTES:
            raise ValueError("Recovery factors exceed the 256 MiB bound.")

    def manifest(self) -> dict[str, Any]:
        return {"schema_version": 1, "baseline": self.baseline,
                "calibration": self.calibration, "layout": self.layout}

    def fingerprint(self) -> str:
        digest = hashlib.sha256(_encoded(self.manifest()))
        for name, layer in sorted(self.layers.items()):
            _tensor_hash(digest, name + ":down", layer.down)
            _tensor_hash(digest, name + ":up", layer.up)
        return "sha256:" + digest.hexdigest()

    def save(self, path: str | Path) -> None:
        from safetensors.torch import save_file

        self.validate(baseline=self.baseline, layout=self.layout)
        tensors = {}
        for index, name in enumerate(sorted(self.layers)):
            tensors[f"{index}.down"] = self.layers[name].down
            tensors[f"{index}.up"] = self.layers[name].up
        save_file(tensors, str(path), metadata={"manifest": _encoded(self.manifest()).decode()})

    @classmethod
    def load(cls, path: str | Path, *, baseline: str, layout: dict[str, dict[str, Any]]) -> RecoveryBundle:
        from safetensors import safe_open

        source = Path(path)
        if source.stat().st_size > _MAX_ARTIFACT_BYTES + 1024 * 1024:
            raise ValueError("Recovery bundle exceeds the artifact size bound.")
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            if not isinstance(metadata, dict) or set(metadata) != {"manifest"}:
                raise ValueError("Recovery bundle metadata is invalid.")
            def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                result = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError("Recovery bundle contains duplicate metadata keys.")
                    result[key] = value
                return result

            manifest = json.loads(metadata["manifest"], object_pairs_hook=unique_object)
            if (not isinstance(manifest, dict) or set(manifest) != {"schema_version", "baseline", "calibration", "layout"}
                    or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
                    or manifest["baseline"] != baseline or manifest["layout"] != layout):
                raise ValueError("Recovery bundle schema or lineage mismatch.")
            names = sorted(layout)
            keys = {f"{index}.{kind}" for index in range(len(names)) for kind in ("down", "up")}
            if set(handle.keys()) != keys:
                raise ValueError("Recovery bundle tensor keys do not match its layout.")
            layers = {name: RecoveryLayer(handle.get_tensor(f"{index}.down").clone(),
                                          handle.get_tensor(f"{index}.up").clone())
                      for index, name in enumerate(names)}
        bundle = cls(baseline, manifest["calibration"], layout, layers)
        bundle.validate(baseline=baseline, layout=layout)
        return bundle


def recovery_candidate_fingerprint(bundle: RecoveryBundle) -> str:
    return "sha256:" + hashlib.sha256((_POLICY + "\0" + bundle.fingerprint()).encode()).hexdigest()


def require_recovery_evidence(bundle: RecoveryBundle) -> None:
    from mirai.core.features import load_routing_topology_evidence

    path = Path(__file__).resolve().parents[4] / "agent/evidence/expert_miss_surrogate.json"
    if not path.is_file():
        raise RuntimeError("Expert miss recovery requires registered paired held-out quality evidence.")
    evidence = load_routing_topology_evidence(path)
    if (evidence.feature != "expert_miss_surrogate" or evidence.mean_quality_delta < 0
            or not _sha256_fingerprint(evidence.held_out_split_fingerprint)
            or evidence.held_out_split_fingerprint == bundle.calibration
            or evidence.baseline_artifact_fingerprint != bundle.baseline
            or evidence.candidate_artifact_fingerprint != recovery_candidate_fingerprint(bundle)):
        raise ValueError("Recovery evidence does not match the model and policy or shows a quality regression.")


@dataclass(frozen=True)
class RecoveryRequest:
    clip: str
    generation: int
    layer: str
    branch: str
    step: int
    visit: int


@dataclass(frozen=True)
class RecoveryCompletion:
    request: RecoveryRequest
    rows: tuple[tuple[int, torch.Tensor], ...]


class RecoveryWorker:
    """One running CPU job, with no queue and no cross-request publication."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="expert-recovery")
        self._future: Future[RecoveryCompletion] | None = None
        self._closed = False
        self.submitted = 0
        self.approximate = 0
        self.exact = 0
        self.cuda_experts = 0
        self.cpu_failures = 0
        self.discarded = 0

    def available(self) -> bool:
        if self._closed:
            raise RuntimeError("Recovery worker is closed.")
        if self._future is not None and self._future.done():
            if not self._future.cancelled():
                try:
                    self._future.result()
                except Exception as exc:
                    raise RuntimeError("Asynchronous expert recovery failed after the visit returned.") from exc
                self.discarded += 1
            self._future = None
        return self._future is None

    def finish(self, future: Future[RecoveryCompletion]) -> None:
        if future is not self._future or not future.done():
            raise RuntimeError("Recovery completion is not the active request.")
        self._future = None

    def submit(self, request: RecoveryRequest, compute: Callable[[], tuple[tuple[int, torch.Tensor], ...]]) -> Future[RecoveryCompletion] | None:
        if self._closed:
            raise RuntimeError("Recovery worker is closed.")
        if not self.available():
            return None

        def run() -> RecoveryCompletion:
            with torch.inference_mode():
                return RecoveryCompletion(request, compute())

        self._future = self._pool.submit(run)
        self.submitted += 1
        return self._future

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=True)
            if self._future is not None and not self._future.cancelled():
                try:
                    self._future.result()
                except Exception as exc:
                    self._future = None
                    raise RuntimeError("Asynchronous expert recovery failed before teardown.") from exc
                self.discarded += 1
            self._future = None


def recovery_model_fingerprint(module: torch.nn.Module, *, runtime: str,
                               layout: dict[str, dict[str, Any]],
                               sources: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]]) -> str:
    """Include model state, native routing and the actual pinned packed tensors."""
    from .dynamic_expert_folding import model_state_fingerprint

    digest = hashlib.sha256(_encoded(["mirai.expert_recovery_model.v1", runtime, layout,
                                      model_state_fingerprint(module)]))
    for (layer, projection), pair in sorted(sources.items()):
        for suffix, value in zip(("int8", "scale"), pair):
            _tensor_hash(digest, f"{layer}:{projection}:{suffix}", value)
    return "sha256:" + digest.hexdigest()


def compute_recovery_misses(*, executor: Any, inputs: torch.Tensor, expert_ids: torch.Tensor,
                            layer: RecoveryLayer, request: RecoveryRequest,
                            worker: RecoveryWorker) -> torch.Tensor:
    """Return this visit's features; late exact results have no publication target."""
    from mirai.core.models.compressed_weights.quantization.quant import _dequantize_weight

    del expert_ids
    owner, plan = executor.owner, executor.plan
    cache = owner._expert_device_cache
    generation, available = cache.availability_snapshot()
    if generation != request.generation:
        raise RuntimeError("Expert cache generation changed before recovery.")
    counts = [int(value) for value in plan.counts.tolist()]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    if starts[-1] != int(inputs.shape[0]) or len(counts) != int(owner.num_experts):
        raise ValueError("Recovery dispatch counts do not match routed slots.")
    if cache.availability_snapshot()[0] != generation:
        raise RuntimeError("Expert cache generation changed during dispatch.")
    names = tuple(owner.expert_mlp_spec.tensor_names)
    active = [expert for expert, count in enumerate(counts) if count]
    selected = []
    rows = 0
    if worker.available():
        for expert in active:
            keys = [cache.key(f"{owner._expert_device_cache_namespace}:{name}", expert, inputs.device)
                    for name in names]
            count = counts[expert]
            if (not all(key in available for key in keys) and count <= _MAX_ROWS_PER_EXPERT
                    and rows + count <= _MAX_ROWS):
                selected.append(expert)
                rows += count
    sorted_inputs = inputs.index_select(0, plan.sort_positions).contiguous()
    mask = torch.ones(sorted_inputs.shape[0], dtype=torch.bool, device=inputs.device)
    gpu_experts = [expert for expert in active if expert not in selected]
    future = None
    signatures = {name: tuple((id(t), t._version, t.data_ptr()) for t in executor.host_sources[name])
                  for name in names}
    if selected:
        output_width = int(owner.expert_weight_shape(owner.projection_for_role("down"))[1])
        staging = rows * (int(inputs.shape[1]) + output_width) * inputs.element_size()
        weights = sum(int(owner.expert_weight_shape(name)[1]) * int(owner.expert_weight_shape(name)[2])
                      for name in names) * 8
        if staging > 64 * 1024 * 1024 or weights > 512 * 1024 * 1024:
            gpu_experts, selected = active, []
        else:
            hosts = []
            for expert in selected:
                host = torch.empty((counts[expert], inputs.shape[1]), dtype=inputs.dtype,
                                   device="cpu", pin_memory=True)
                host.copy_(sorted_inputs[starts[expert]:starts[expert + 1]], non_blocking=True)
                hosts.append((expert, host))
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(inputs.device))
            sources = executor.host_sources
            groups = {name: int(getattr(owner, f"{name}_group_size")) for name in names}
            roles = {role: owner.projection_for_role(role) for role in ("gate", "up", "down")}

            def compute() -> tuple[tuple[int, torch.Tensor], ...]:
                event.synchronize()
                result = []
                for expert, x in hosts:
                    def project(role: str, values: torch.Tensor, expert_index: int = expert) -> torch.Tensor:
                        name = roles[role]
                        pair = sources[name]
                        weight = _dequantize_weight(pair[0][expert_index], pair[1][expert_index],
                                                    group_size=groups[name], dtype=values.dtype,
                                                    device=torch.device("cpu"))
                        return torch.nn.functional.linear(values, weight)

                    gate, up = project("gate", x), project("up", x)
                    hidden = torch.nn.functional.silu(gate) * up
                    result.append((expert, project("down", hidden)))
                if any(tuple((id(t), t._version, t.data_ptr()) for t in sources[name]) != signatures[name]
                       for name in names):
                    raise RuntimeError("Packed expert source changed during CPU recovery.")
                return tuple(result)

            try:
                future = worker.submit(request, compute)
            except BaseException:
                event.synchronize()
                raise
            if future is None:
                event.synchronize()
                gpu_experts, selected = active, []

    def gpu_exact(experts: list[int]) -> torch.Tensor:
        gate = executor._project(sorted_inputs, mask, owner.projection_for_role("gate"), experts)
        up = executor._project(sorted_inputs, mask, owner.projection_for_role("up"), experts)
        hidden = owner._combine_expert_inputs(gate, up).contiguous()
        return executor._project(hidden, mask, owner.projection_for_role("down"), experts)

    result = gpu_exact(gpu_experts)
    worker.cuda_experts += len(gpu_experts)
    for expert in selected:
        down = layer.down[expert].to(device=inputs.device, dtype=inputs.dtype)
        up = layer.up[expert].to(device=inputs.device, dtype=inputs.dtype)
        x = sorted_inputs[starts[expert]:starts[expert + 1]]
        result[starts[expert]:starts[expert + 1]] = torch.nn.functional.linear(
            torch.nn.functional.linear(x, down), up
        )
    if future is not None and future.done():
        try:
            completion = future.result()
        except Exception as exc:
            if (cache.availability_snapshot()[0] != generation
                    or any(tuple((id(t), t._version, t.data_ptr()) for t in executor.host_sources[name])
                           != signatures[name] for name in names)):
                raise RuntimeError("Stale expert recovery work.") from exc
            worker.cpu_failures += 1
            worker.cuda_experts += len(selected)
            fallback = gpu_exact(selected)
            for expert in selected:
                result[starts[expert]:starts[expert + 1]] = fallback[starts[expert]:starts[expert + 1]]
        else:
            if (completion.request != request or cache.availability_snapshot()[0] != generation
                    or any(tuple((id(t), t._version, t.data_ptr()) for t in executor.host_sources[name])
                           != signatures[name] for name in names)):
                raise RuntimeError("Stale expert recovery completion.")
            for expert, value in completion.rows:
                result[starts[expert]:starts[expert + 1]] = value.to(inputs.device)
            worker.exact += len(selected)
        worker.finish(future)
    elif future is not None:
        worker.approximate += len(selected)
    if cache.availability_snapshot()[0] != generation:
        raise RuntimeError("Expert cache generation changed during recovery.")
    return result.index_select(0, plan.inverse_order)


__all__ = ["RecoveryBundle", "RecoveryCompletion", "RecoveryLayer", "RecoveryRequest", "RecoveryWorker",
           "compute_recovery_misses", "fit_recovery_layer", "recovery_candidate_fingerprint", "recovery_model_fingerprint",
           "require_recovery_evidence"]
