"""MAGI-2 adapter for layer-wise microbatch gradient accumulation."""

from __future__ import annotations

import sys
from collections import defaultdict, deque
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

import torch

from mirai.core.models.compressed_weights.packed.packed_trace import _route_counts, layer_route_ids, new_route_id
from mirai.core.training.objectives.engine import compute_training_loss
from mirai.core.training.objectives.flow_loss import apply_noise_offset
from mirai.core.training.runtime.layerwise_microbatch import BackwardOraclePlan, RoutingRecord, route_capture_reservation


@dataclass
class _Magi2PrologueState:
    prepared_inputs: Any
    scheduler: Any
    rope: torch.Tensor
    varlen: Any
    dispatcher: Any
    cp_split_sizes: torch.Tensor
    video_idx: torch.Tensor
    audio_idx: torch.Tensor
    audio_tensor: torch.Tensor
    timestep_tensor: torch.Tensor
    routing_signatures: dict[str, Any] = field(default_factory=dict)
    probe_context: tuple[torch.Tensor, torch.Tensor] | None = None
    probe_samples: dict[int, tuple[torch.Tensor, int | torch.Tensor]] = field(default_factory=dict)


class _PreparedStrategyProxy:
    """Reuse already-prepared TrainingInputs during deferred loss evaluation."""

    def __init__(self, strategy: Any, prepared_inputs: Any) -> None:
        self._strategy = strategy
        self._prepared_inputs = prepared_inputs

    def prepare_inputs(self, **_kwargs: Any) -> Any:
        return self._prepared_inputs

    def __getattr__(self, name: str) -> Any:
        return getattr(self._strategy, name)


def _route_dtype(width: int) -> torch.dtype:
    return torch.uint8 if width <= 256 else torch.int16 if width <= 32768 else torch.int32


def _encode_route(indices: torch.Tensor, num_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Validate local IDs before narrowing. A head offset must never be added in uint8.
    present = torch.zeros((indices.shape[0], num_experts), dtype=torch.bool, device="cpu")
    present.scatter_(1, indices.flatten(1).long(), True)
    return indices.to(dtype=_route_dtype(num_experts)), present.flatten().nonzero().flatten()


def _route_capture_bytes(indices, width, compact, aliases, history):
    """Conservative host tensor bound through staging, validation and replay encoding."""
    count = indices.numel()
    heads = indices.shape[0]
    groups = heads * width
    encoded = count * _route_dtype(width).itemsize
    active = min(count, groups) * 8
    if indices.is_cuda and compact:
        # Pinned IDs and sentinel mask, plus a contiguous mask without the sentinel.
        staging = encoded + heads * (width + 1) + groups
    else:
        # CPU clone or pinned int32 staging, presence mask and scatter indices.
        staging = count * (4 if indices.is_cuda else indices.element_size()) + groups + count * 8
        if not indices.is_cuda and not indices.is_contiguous():
            staging += indices.nbytes  # Flattening a strided clone may need a second buffer.
    extra = 0
    if aliases is not None:
        extra += active + (aliases.nbytes if aliases.is_cuda else 0)
    if history:
        # WindowRouteHistory counts in bounded int64 chunks, optionally remapping aliases.
        extra += 8 * (groups + width + min(count, 65536))
        if aliases is not None:
            extra += 8 * (groups + aliases.numel())
    return staging + encoded + active + extra


@dataclass
class _RouteCapture:
    indices: torch.Tensor
    ready: torch.cuda.Event | None = None
    presence: torch.Tensor | None = None

    @classmethod
    def stage(cls, indices: torch.Tensor, width: int, compact: bool, *, aliases=None, history=False) -> _RouteCapture:
        if (reserve := route_capture_reservation.get()) is not None:
            reserve(_route_capture_bytes(indices, width, compact, aliases, history))
        ids = indices.detach()
        if not ids.is_cuda:
            return cls(ids.clone())
        dtype = _route_dtype(width) if compact else torch.int32
        presence = None
        if compact:
            # The sentinel column catches invalid IDs before narrowing without
            # a synchronous GPU scalar read or an invalid scatter.
            local = ids.flatten(1).long()
            safe = torch.where((local >= 0) & (local < width), local, width)
            mask = torch.zeros((ids.shape[0], width + 1), dtype=torch.bool, device=ids.device)
            mask.scatter_(1, safe, True)
            presence = torch.empty_like(mask, device="cpu", pin_memory=True)
            presence.copy_(mask, non_blocking=True)
        staging = torch.empty(ids.shape, dtype=dtype, device="cpu", pin_memory=True)
        staging.copy_(ids.to(dtype), non_blocking=True)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(ids.device))
        return cls(staging, ready, presence)

    def resolve(self, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.ready is not None:
            self.ready.synchronize()
        if self.presence is None:
            return _encode_route(self.indices, width)
        if self.presence[:, -1].any():
            raise RuntimeError("Invalid head-local expert ID in layerwise routing.")
        active = self.presence[:, :-1].reshape(-1).nonzero().flatten()
        # Return pageable storage so pinned scratch expires after the layer.
        ordered = torch.empty_like(self.indices, device="cpu", pin_memory=False)
        return ordered.copy_(self.indices), active


@dataclass
class _SegmentResult:
    output: torch.Tensor | None = None


class Magi2SegmentWindow:
    """Hold routed rows only during one layer's RNG-free forward pass."""

    def __init__(self, layer, store, budget, metrics):
        self.layer = layer
        self.core = layer.mlp.moe_mlp
        self.backend = self.core._mirai_moe_kernel_backend
        self.store = store
        self.budget = budget
        self.metrics = metrics
        self.pending = []
        self.reserved = 0

    def submit(self, state, post, residual, inputs, dispatcher):
        if torch.is_grad_enabled():
            raise RuntimeError("Segment windows require no-grad layerwise forward.")
        mlp = self.layer.mlp
        norm = mlp.pre_norm(inputs, modality_dispatcher=dispatcher)
        x = mlp.split_linear(norm).view(-1, self.core.num_heads, self.core.d_head)
        probs, ids = self.core._route(x)
        shared = mlp._shared_expert_forward(norm, dispatcher)
        result = _SegmentResult()
        tail = (result, state, post, residual, shared)
        # Charge backing storage even for views. Reserve sorted rows, permutation,
        # output slots and worst-case gate/up activations for a single hot group.
        retained = sum(t.untyped_storage().nbytes() for t in (*tail[1:], x, probs, ids))
        width = self.store.expert_weight_shape("W_gate")[2]
        cost = retained + ids.numel() * (32 + (2 * x.size(-1) + 3 * width) * x.element_size())
        if self.reserved + cost > self.budget:
            self.flush()
        if cost > self.budget:
            self._complete(tail, self.backend.execute(self.core, x, probs, ids))
            return result
        self.pending.append((tail, x, probs, ids))
        self.reserved += cost
        key = "segment_window_peak_reserved_bytes"
        self.metrics[key] = max(self.metrics.get(key, 0), self.reserved)
        return result

    def _complete(self, tail, routed):
        result, state, post, residual, shared = tail
        out = self.layer.mlp.merge_linear(routed.flatten(1)) + shared
        hidden = self.layer._forward_mhc_post_mlp(state, out, post, residual)
        result.output = hidden.reshape(hidden.shape[0], -1)

    def flush(self):
        if not self.pending:
            return
        if len(self.pending) == 1:
            tail, x, probs, ids = self.pending.pop()
            self._complete(tail, self.backend.execute(self.core, x, probs, ids))
        else:
            self._execute_segments()
            self.pending.clear()
        self.reserved = 0

    def _execute_segments(self):
        from .grouped_moe import MAGI2_FUSED_GATE_UP, _expert_weight_lease, _swiglu7_forward

        layouts = []
        groups = defaultdict(list)
        for tail, x, probs, ids in self.pending:
            tokens, heads, dim = x.shape
            head = torch.arange(heads, device=x.device)[:, None, None]
            flat = (ids + head * self.core.num_experts).reshape(-1)
            order = flat.argsort(stable=True)
            rows = torch.arange(tokens, device=x.device)[None, :, None] * heads + head
            rows = rows.expand_as(ids).reshape(-1)[order]
            output = x.new_empty((order.numel(), dim))
            layouts.append((tail, x, probs, ids, order, rows, output))
            ends = self.backend._grouped_offsets(flat, heads * self.core.num_experts)
            start = 0
            for group, stop in enumerate(ends.tolist()):
                if stop > start:
                    groups[group].append((x.flatten(0, 1), rows[start:stop], output[start:stop]))
                start = stop

        def project(key, values, group):
            with _expert_weight_lease(self.store, key, group, group + 1, values[0]) as weight:
                return [value @ weight[0] for value in values]

        for group in sorted(groups):
            members = groups[group]
            rows = [source.index_select(0, indices) for source, indices, _ in members]
            if self.store.has_fused_gate_up:
                pairs = [value.chunk(2, dim=-1) for value in project(MAGI2_FUSED_GATE_UP, rows, group)]
            else:
                pairs = list(zip(project("W_gate", rows, group), project("W_up", rows, group), strict=True))
            hidden = [_swiglu7_forward(gate, up, output_dtype=rows[0].dtype, backend="torch") for gate, up in pairs]
            del pairs, rows
            with _expert_weight_lease(self.store, "W_down", group, group + 1, hidden[0]) as weight:
                for value, (_, _, target) in zip(hidden, members, strict=True):
                    target.copy_(value @ weight[0])
            del hidden, value, weight
            self.metrics["segment_window_reused_groups"] = (
                self.metrics.get("segment_window_reused_groups", 0) + len(members) - 1
            )

        for tail, x, probs, ids, order, rows, output in layouts:
            routed = self.backend._combine_routes(x, probs, ids, order, rows, probs.reshape(-1)[order], output)
            self._complete(tail, routed)

    def finish(self, results):
        from mirai.vendors.magi2_preview.model.magi2_preview import layerwise_training_math

        with layerwise_training_math():
            self.flush()
        return [result.output.detach() for result in results]


class Magi2LayerwiseAdapter:
    """LayerwiseMicrobatchAdapter implementation for Magi2PreviewPipeline."""

    def __init__(self, pipeline: Any, trainer: Any) -> None:
        self.pipeline = pipeline
        self._segment_metrics = {}
        self.trainer = trainer
        self.layerwise_dataset_storage = getattr(trainer, "layerwise_dataset_storage", None)
        self._scoped_weight_borrow = bool(
            getattr(getattr(trainer.config, "training", None), "layerwise_scoped_weight_borrow", False)
        )
        self._prologue_states: dict[int, deque[_Magi2PrologueState]] = defaultdict(deque)
        self._layer_devices: dict[int, torch.device] = {}
        self._packed_prefetches: dict[int, list[tuple[Any, Any]]] = defaultdict(list)
        self._scheduled_caches: list[Any] = []
        self._turnaround: dict[int, tuple[Any, dict[int, list]]] = {}
        self._head_depth = int(getattr(trainer.config.training, "layerwise_host_head_layers", 0))
        self._head_routes: dict[int, frozenset[int]] = {}
        self._head_start = -1
        self._oracle_depth = int(getattr(pipeline, "_packed_stream_backward_oracle_depth", 0))
        self._reuse_bytes = int(getattr(getattr(trainer.config, "training", None), "layerwise_packed_reuse_mib", 0)) << 20
        self._prefer_device = bool(getattr(getattr(trainer.config, "training", None), "layerwise_prefer_device_rows", False))
        self._return_costs = tuple(getattr(getattr(trainer.config, "training", None), "layerwise_device_return_costs", ()))
        self._calibrate_device_reuse = bool(
            getattr(getattr(trainer.config, "training", None), "layerwise_device_reuse_calibrate", False)
        )
        self._chunked_layer_union_experts = int(
            getattr(getattr(trainer.config, "training", None), "layerwise_chunked_layer_union_experts", 0)
        )
        self._exclusive_vram_ram = bool(
            getattr(getattr(trainer.config, "memory", None), "residency_exclusive_vram_ram", False)
        )
        self._exclusive_vram_keys: dict[int, dict[int, tuple[Any, list[Any]]]] = {}
        self._observed_layer_reuse_bytes: dict[int, int] = {}
        self._calibrated_reuse_bytes = self._reuse_bytes
        self.packed_reuse_hits = self.packed_reuse_bytes = 0
        self._window_budget = int(getattr(trainer.config.training, "layerwise_window_prefetch_mib", 0)) << 20
        self._history = None
        self._collect_window = True
        if self._window_budget:
            from mirai.core.moe.runtime.training_prefetch import WindowRouteHistory

            self._history = WindowRouteHistory(
                getattr(trainer.config.training, "layerwise_window_prefetch_policy", "first_use"),
                getattr(trainer.config.training, "layerwise_window_page_costs", ()),
            )
        self._first_replay_layer = 0
        self._oracle_plan: BackwardOraclePlan | None = None
        self.prologue_device = next(pipeline.transformer.pre_adapter.parameters(), torch.empty(0)).device
        self._loss_config = trainer.config
        if float(trainer.config.training.noise_offset) != 0.0:
            self._loss_config = copy(trainer.config)
            self._loss_config.training = copy(trainer.config.training)
            self._loss_config.training.noise_offset = 0.0

    def num_layers(self) -> int:
        return len(self.pipeline.transformer.block.layers)

    def first_backward_layer(self, params) -> int:
        """Only prune a prefix if every trainable tensor is owned by a block."""
        self._first_replay_layer = 0
        pending = {id(p) for p in params if getattr(p, "requires_grad", False)}
        if not pending or self.has_trainable_prologue():
            return 0
        first = None
        for index, layer in enumerate(self.pipeline.transformer.block.layers):
            for param in layer.parameters():
                if param.requires_grad:
                    if first is None:
                        first = index
                    pending.discard(id(param))
        if not pending and first is not None:
            self._first_replay_layer = first
        return self._first_replay_layer

    def _protect_routes(self, routes: dict[int, frozenset[int]]) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import packed_stream_cache_key

        manager = getattr(self.pipeline, "_block_swap_manager", None)
        plan = getattr(manager, "plan", None) if manager is not None else None
        for index, active in routes.items():
            if self._exclusive_vram_ram and plan is not None and not plan.block_in_ram_cache(index):
                # Hot VRAM-resident layer: mark exclusive via unified _exclusive_vram_keys registry.
                self._sync_layer_exclusive_vram(index, active)
                continue
            for view, field_name, ids in self._layer_fields(index, active):
                reader = getattr(view, "reader", view)
                if not callable(getattr(reader, "set_tail_protected_keys", None)):
                    continue
                _, layers = self._turnaround.setdefault(id(reader), (reader, defaultdict(list)))
                name = getattr(view, "prefix", "") + field_name
                layers[index].extend(packed_stream_cache_key(name, (i,), access="slice") for i in ids)
        for reader, layers in self._turnaround.values():
            reader.set_tail_protected_keys([key for group in layers.values() for key in group])

    def _sync_layer_exclusive_vram(
        self, layer_idx: int, active_experts: frozenset[int] | None = None
    ) -> None:
        if not self._exclusive_vram_ram:
            return
        from mirai.core.models.compressed_weights.packed.packed_stream_cache import packed_stream_cache_key

        manager = getattr(self.pipeline, "_block_swap_manager", None)
        plan = getattr(manager, "plan", None) if manager is not None else None
        if plan is None:
            return
        tracked = getattr(self, "_exclusive_vram_keys", None)
        if tracked is None:
            tracked = {}
            self._exclusive_vram_keys = tracked
        if not plan.block_in_ram_cache(layer_idx):
            by_reader: dict[int, tuple[Any, list[Any]]] = tracked.setdefault(layer_idx, {})
            if active_experts:
                field_iter = self._layer_fields(layer_idx, active_experts)
            else:
                layer_prefix = f"block.layers.{layer_idx}."
                stores = getattr(self.pipeline, "_expert_stores", {})
                all_ids = frozenset(
                    idx
                    for name, store in stores.items()
                    if name.startswith(layer_prefix)
                    for idx in range(int(getattr(store, "num_groups", 0)))
                )
                field_iter = self._layer_fields(layer_idx, all_ids) if all_ids else ()
            for view, field_name, ids in field_iter:
                reader = getattr(view, "reader", view)
                mark = getattr(reader, "mark_vram_resident", None)
                if not callable(mark) or not ids:
                    continue
                name = getattr(view, "prefix", "") + field_name
                keys = [packed_stream_cache_key(name, (i,), access="slice") for i in ids]
                mark(keys)
                _, stored = by_reader.setdefault(id(reader), (reader, set()))
                stored.update(keys)
        else:
            previous = tracked.pop(layer_idx, None)
            if previous:
                for reader, keys in previous.values():
                    unmark = getattr(reader, "unmark_vram_resident", None)
                    if callable(unmark) and keys:
                        unmark(tuple(keys))

    def _estimate_layer_expert_bytes(
        self, layer_idx: int, active_experts: frozenset[int] | None = None
    ) -> int:
        total = 0
        for view, field_name, _ in self._layer_fields(layer_idx, active_experts):
            reader = getattr(view, "reader", view)
            regions = getattr(reader, "_regions", None)
            if not isinstance(regions, Mapping):
                continue
            region = regions.get(getattr(view, "prefix", "") + field_name)
            if region is not None and getattr(region, "shape", ()) and int(region.shape[0]) > 0:
                total += int(region.nbytes) // int(region.shape[0])
        return total

    def _calibrate_reuse_for_layer(
        self, layer_idx: int, active_experts: frozenset[int] | None = None
    ) -> int:
        if not self._calibrate_device_reuse or self._reuse_bytes <= 0:
            return self._reuse_bytes
        bytes_per_expert = self._estimate_layer_expert_bytes(layer_idx, active_experts)
        if active_experts:
            active_count = len(active_experts)
        else:
            observed = getattr(self, "_observed_layer_reuse_bytes", {}).get(layer_idx, 0)
            if observed > 0:
                active_count = 1
                bytes_per_expert = observed
            else:
                active_count = 0
        vram_free_bytes = None
        device = getattr(self, "_layer_devices", {}).get(layer_idx, getattr(self, "prologue_device", None))
        if (
            device is not None
            and getattr(device, "type", None) == "cuda"
            and torch.cuda.is_available()
        ):
            try:
                free_bytes, _ = torch.cuda.mem_get_info(device)
                vram_free_bytes = int(free_bytes)
            except RuntimeError:
                vram_free_bytes = None
        return self.calibrate_device_reuse_budget(
            active_expert_count=active_count,
            bytes_per_expert=bytes_per_expert,
            vram_free_bytes=vram_free_bytes,
        )

    def calibrate_device_reuse_budget(
        self,
        *,
        active_expert_count: int,
        bytes_per_expert: int,
        vram_free_bytes: int | None = None,
        headroom_fraction: float = 0.25,
    ) -> int:
        """Calibrate packed device-reuse budget when opt-in calibration is enabled."""
        if not self._calibrate_device_reuse or self._reuse_bytes <= 0:
            return self._reuse_bytes
        demand = max(0, int(active_expert_count)) * max(0, int(bytes_per_expert))
        cap = self._reuse_bytes
        if vram_free_bytes is not None and int(vram_free_bytes) >= 0:
            safe_cap = int(max(0.0, min(1.0, float(headroom_fraction))) * int(vram_free_bytes))
            cap = min(cap, safe_cap)
        calibrated = min(cap, demand) if demand > 0 else cap
        self._calibrated_reuse_bytes = max(0, int(calibrated))
        return self._calibrated_reuse_bytes

    def chunk_layer_union(self, experts: frozenset[int] | Sequence[int]) -> tuple[frozenset[int], ...]:
        """Split a layer expert union into deterministic bounded chunks when configured."""
        ordered = sorted({int(e) for e in experts})
        if not ordered:
            return ()
        limit = self._chunked_layer_union_experts
        if limit <= 0 or len(ordered) <= limit:
            return (frozenset(ordered),)
        return tuple(
            frozenset(ordered[start:start + limit])
            for start in range(0, len(ordered), limit)
        )

    def set_backward_oracle_plan(self, plan: BackwardOraclePlan) -> None:
        if getattr(self.pipeline, "_packed_stream_cache_eviction", "lru") == "scan_resistant":
            self._protect_routes({
                layer.layer_idx: layer.active_experts for layer in plan.layers
                if layer.is_tail_layer and layer.layer_idx >= self._first_replay_layer and layer.active_experts
            })
            if self._head_depth:
                self._head_routes = {
                    layer.layer_idx: layer.active_experts for layer in plan.layers
                    if self._first_replay_layer <= layer.layer_idx < self._head_depth and layer.active_experts
                }
                self._head_start = max(self._head_routes, default=-1)
        if getattr(self.pipeline, "_packed_stream_cache_eviction", "lru") == "schedule_opt":
            schedules = defaultdict(dict)
            for rank, layer in enumerate(plan.layers):
                if not layer.active_experts:
                    continue
                for view, field_name, _ in self._layer_fields(layer.layer_idx, layer.active_experts):
                    reader = getattr(view, "reader", view)
                    cache = getattr(reader, "layer_schedule_cache", None)
                    if cache is not None:
                        name = getattr(view, "prefix", "") + field_name
                        schedules[cache][name] = (rank, layer.active_experts)
            for cache, fields in schedules.items():
                self._scheduled_caches.append(cache)
                cache.set_layer_schedule(fields)
        if self._oracle_depth:
            self._oracle_plan = plan
            self._warm_upcoming(plan.num_layers)

    def begin_window_forward(self, has_next: bool) -> None:
        self._collect_window = has_next
        if self._head_depth:
            previous = getattr(self.pipeline, "_host_head_routes", None)
            self.pipeline._host_head_routes = None
            if previous and not self._turnaround:
                # A new step has a new adapter. Never retain readers or leases between steps.
                self._protect_routes({i: ids for i, ids in previous.items() if i < self._head_depth})
            self._head_routes = {}
            self._head_start = -1

    def finish_window_forward(self, has_next: bool) -> None:
        if self._history is not None:
            self._history.advance(has_next)

    def _offer_window_layer(self, layer_idx: int) -> None:
        if self._history is None or self._history.first_layer() != layer_idx:
            return
        readers = {id(view.reader): view.reader for view, _, _ in self._layer_fields(layer_idx, None)}
        if len(readers) == 1:
            self._history.offer(layer_idx, next(iter(readers.values())), self._window_budget)

    def prefetch_next_window(self) -> None:
        if self._history is not None and (first := self._history.first_layer()) is not None:
            self._offer_window_layer(first)

    @contextmanager
    def forward_segment_window(self, layer_idx):
        budget = getattr(self.pipeline, "_expert_segment_window_mib", 0)
        if not budget or torch.is_grad_enabled():
            yield None
            return
        from .grouped_moe import Magi2QuantizedGroupedMoEBackend, _traffic
        from .quantized_experts import Magi2Nf4ExpertStore, magi2_expert_store

        layer = self.pipeline.transformer.block.layers[layer_idx]
        mlp = getattr(layer, "mlp", None)
        core = getattr(mlp, "moe_mlp", None)
        backend = getattr(core, "_mirai_moe_kernel_backend", None)
        if (
            type(backend) is not Magi2QuantizedGroupedMoEBackend or _traffic.get() is not None
            or backend.plan.forward_backend != "bmm" or backend.plan.routed_gemm != "disabled"
            or backend.token_chunk_size or backend.activation_backend != "torch"
            or backend.fused_formats or backend.cpu_expert_max_tokens or backend.cpu_roofline_profile is not None
            or backend._packed_autograd or backend._packed_island is not None or backend._paged_graph_provider is not None
            or backend.expert_autograd == "relay_per_expert" or backend.int8_expert_checkpoint
            or core.ep_size != 1 or core.ep_pad_heads or not core.has_real_moe_heads
            or getattr(mlp, "_mirai_diet_callbacks", None) or getattr(core, "_mirai_prototype_callbacks", None)
            or any(getattr(core, key, None) is not None for key in (
                "_mirai_expert_lora", "_mirai_shared_overlap", "_mirai_perft_e", "_mirai_expert_alias_indices",
                "_mirai_importance_observer", "_mirai_pruning_observer",
            ))
            or any(mod._forward_hooks or mod._forward_pre_hooks for mod in (layer, mlp, core))
            or hasattr(layer, "_mirai_segment_submit")
        ):
            yield None
            return
        store = magi2_expert_store(core)
        if (not isinstance(store, Magi2Nf4ExpertStore) or store.quant_format not in {"nf4", "fp8"}
                or store.rotation_mode != "off" or getattr(store, "_packed_range_reader", None) is None):
            yield None
            return
        window = Magi2SegmentWindow(layer, store, budget << 20, self._segment_metrics)
        layer._mirai_segment_submit = window.submit
        try:
            yield window
        finally:
            del layer._mirai_segment_submit
            window.pending.clear()

    def window_prefetch_metrics(self) -> dict[str, int]:
        if self._history is None:
            return dict(self._segment_metrics)
        return {
            **self._segment_metrics,
            "window_prefetch_offered_groups": self._history.offered,
            "window_prefetch_matched_groups": self._history.matched,
            "window_prefetch_first_microbatch_groups": self._history.first_hits,
        }

    @property
    def track_backward_first_use(self) -> bool:
        return bool(self._oracle_depth and getattr(self.pipeline, "_packed_backward_bytes", 0))

    def _warm_upcoming(self, layer_idx: int) -> None:
        if self._oracle_plan is None:
            return
        by_reader = {}
        for layer in self._oracle_plan.lookahead_layers(layer_idx, self._oracle_depth):
            if not layer.active_experts:
                continue
            order = layer.first_use if self.track_backward_first_use else ()
            for expert_chunk in self.chunk_layer_union(layer.active_experts):
                chunk_order = tuple(i for i in order if i in expert_chunk) if order else ()
                bundles = {}
                for view, field_name, ids in self._layer_fields(layer.layer_idx, expert_chunk, order=chunk_order):
                    reader = getattr(view, "reader", view)
                    warm = getattr(reader, "warm_backward_layers", None)
                    if callable(warm):
                        _, layers = by_reader.setdefault(id(reader), (warm, []))
                        if id(view) not in bundles:
                            bundles[id(view)] = {}
                            layers.append(bundles[id(view)])
                        bundles[id(view)][getattr(view, "prefix", "") + field_name] = ids
        for warm, layers in by_reader.values():
            warm(layers, budget_bytes=getattr(self.pipeline, "_packed_backward_bytes", 0))

    def _clear_layer_schedules(self) -> None:
        while self._scheduled_caches:
            self._scheduled_caches.pop().set_layer_schedule({})

    def _joint_host_reader(self):
        readers = {}
        for store in self.pipeline._expert_stores.values():
            view = getattr(store, "_packed_range_reader", None)
            if view is not None:
                reader = getattr(view, "reader", view)
                readers[id(reader)] = reader
        reader = next(iter(readers.values())) if len(readers) == 1 else None
        setter = getattr(reader, "limit_weight_cache", None)
        if not callable(setter):
            raise ValueError("Joint host budgeting requires a single shared packed expert cache.")
        return reader

    def weight_cache_budget_setter(self):
        return self._joint_host_reader().limit_weight_cache

    def reserved_host_io_bytes(self):
        return self._joint_host_reader().reserved_host_io_bytes() + self._transfer_bytes()

    def _transfer_bytes(self):
        from .quantized_experts import Magi2Nf4ExpertStore

        # A streamed model can still have a CPU prologue before its first window.
        if (self.prologue_device.type == "cuda" or any(d.type == "cuda" for d in self._layer_devices.values())
                or any(isinstance(store, Magi2Nf4ExpertStore) for store in self.pipeline._expert_stores.values())):
            return self._joint_host_reader().reserve_host_transfer_waves()
        return 0

    def reserved_host_warm_bytes(self):
        if self._oracle_depth or self._window_budget or any(getattr(self.pipeline, key, 0) for key in (
            "_packed_stream_timestep_warmup_bins", "_packed_stream_online_lookahead_rank",
            "_expert_prefetch_lookahead", "_expert_ready_window",
        )):
            reader = self._joint_host_reader()
            prefix = self._window_budget if self._history is not None and self._history.policy == "page_prefix" else 0
            return reader.reserved_warm_bytes() + prefix
        return 0

    def pending_snapshot_bytes(self):
        return self._joint_host_reader().pending_snapshot_bytes()

    def reserve_checkpoint_snapshot(self, size: int):
        budget = int(self.trainer.config.training.layerwise_joint_host_budget_gib * 1024**3)
        if self.layerwise_dataset_storage is not None:
            budget -= self.layerwise_dataset_storage.size
        budget -= self.reserved_host_warm_bytes() + self._transfer_bytes()
        return self._joint_host_reader().reserve_snapshot(size, budget)

    def has_trainable_prologue(self) -> bool:
        pre = getattr(self.pipeline.transformer, "pre_adapter", None)
        if pre is None:
            return False
        return any(p.requires_grad for p in pre.parameters())

    def _prepare_inputs_once(self, batch: dict[str, Any]) -> Any:
        trainer = self.trainer
        trainer._validate_input_batch(batch)
        trainer.training_policies.before_forward(self.pipeline, batch, training=True)
        prepare_kwargs: dict[str, Any] = {
            "batch": batch,
            "pipeline": self.pipeline,
            "timestep_sampler": trainer.timestep_sampler,
            "noise_generator": trainer.noise_generator,
        }
        if getattr(trainer, "_strategy_prepare_accepts_training", False):
            prepare_kwargs["training"] = True
        if getattr(trainer, "_strategy_prepare_accepts_objective", False):
            prepare_kwargs["objective"] = trainer.objective
        inputs = trainer.strategy.prepare_inputs(**prepare_kwargs)
        offset = float(trainer.config.training.noise_offset)
        if offset != 0.0:
            inputs.noise = apply_noise_offset(inputs.noise, offset)
            inputs.noisy_latents = trainer.objective.corrupt(
                pipeline=self.pipeline, clean_latents=inputs.clean_latents, noise=inputs.noise,
                timesteps=inputs.timestep if inputs.objective_timestep is None else inputs.objective_timestep,
            )
        return inputs

    def grad_cond_tensors(self, condition: _Magi2PrologueState) -> list[torch.Tensor]:
        return [condition.rope] if condition.rope.is_floating_point() else []

    def prologue(self, batch: dict[str, Any], *, requires_grad: bool) -> tuple[torch.Tensor, Any]:
        from mirai.core.models.magi2_preview.pipeline import resolve_magi2_audio_tokens
        from mirai.vendors.magi2_preview.model.magi2_preview import UlyssesScheduler, layerwise_training_math
        from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import ModelInput

        if requires_grad:
            states = self._prologue_states[id(batch)]
            cached_state = states.popleft()
            if not states:
                del self._prologue_states[id(batch)]
            inputs = cached_state.prepared_inputs
            latents = torch.as_tensor(inputs.noisy_latents).float()
            batch_size = int(latents.shape[0])
            text, text_lengths = self.pipeline._text_features(
                inputs.text_embeds, batch=batch_size, like=latents
            )
            audio = cached_state.audio_tensor
            timestep = cached_state.timestep_tensor
            audio_tokens = int(audio.shape[1])
        else:
            inputs = self._prepare_inputs_once(batch)
            latents = torch.as_tensor(inputs.noisy_latents).float()
            if latents.ndim != 5 or latents.shape[1] != 48:
                raise ValueError("MAGI-2 noisy_latents must have shape [B, 48, T, H, W].")
            batch_size = int(latents.shape[0])
            text, text_lengths = self.pipeline._text_features(
                inputs.text_embeds, batch=batch_size, like=latents
            )
            audio_tokens = resolve_magi2_audio_tokens(
                self.pipeline.options.audio_tokens, int(latents.shape[2])
            )
            audio = torch.randn(
                batch_size,
                audio_tokens,
                64,
                generator=self.pipeline._audio_noise_generator,
                dtype=latents.dtype,
            ).to(device=latents.device)
            timestep = torch.as_tensor(inputs.timestep, device=latents.device).reshape(batch_size)

        model_input = ModelInput(
            x_t=latents,
            audio_x_t=audio,
            audio_feat_len=torch.full(
                (batch_size,), audio_tokens, device=latents.device, dtype=torch.long
            ),
            txt_feat=text,
            txt_feat_len=text_lengths,
            t=timestep,
            per_token_video_t=timestep.to(latents.dtype)
            .view(batch_size, 1, 1, 1, 1)
            .expand(batch_size, 1, *latents.shape[2:]),
            per_token_audio_t=timestep.to(latents.dtype)
            .view(batch_size, 1, 1)
            .expand(batch_size, audio_tokens, 1),
        )
        packed = self.pipeline.data_proxy.process_input(model_input)
        scheduler = UlyssesScheduler()
        with layerwise_training_math():
            branch, video_idx, audio_idx = self.pipeline.transformer._prepare_forward(scheduler, *packed)
        x, rope, varlen, dispatcher, cp_split_sizes = branch
        x = x.to(torch.bfloat16)
        x = dispatcher._permute(x)
        state = _Magi2PrologueState(
            prepared_inputs=inputs,
            scheduler=scheduler,
            rope=rope,
            varlen=varlen,
            dispatcher=dispatcher,
            cp_split_sizes=cp_split_sizes,
            video_idx=video_idx,
            audio_idx=audio_idx,
            audio_tensor=audio,
            timestep_tensor=timestep,
        )
        if not requires_grad and getattr(self.pipeline, "_expert_contextual_lookahead", False):
            from .expert_lookahead import _sample_context

            state.probe_context = _sample_context(dispatcher, packed[1], packed[2], timestep, varlen.cu_seqlens_q)
        if not requires_grad and self.has_trainable_prologue():
            self._prologue_states[id(batch)].append(state)
        return x, state

    def _find_moe_submodules(self, layer: Any) -> list[Any]:
        from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE

        return [m for m in layer.modules() if isinstance(m, CoreMultiHeadMoE)]

    def forward_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        cond_state: _Magi2PrologueState,
        *,
        record_routing: bool = False,
        replay_routing: RoutingRecord | None = None,
    ) -> tuple[torch.Tensor, RoutingRecord | None]:
        from mirai.vendors.magi2_preview.model.magi2_preview import layerwise_training_math

        layer = self.pipeline.transformer.block.layers[layer_idx]
        moe_modules = self._find_moe_submodules(layer)
        self._layer_devices[layer_idx] = hidden.device
        captured: dict[Any, _RouteCapture] = {}
        saved_observers: list[tuple[Any, Any]] = []
        saved_replays: list[tuple[Any, Any]] = []
        saved_logits_observers: list[tuple[Any, Any]] = []
        collapse = getattr(self.pipeline, "_routing_collapse", None)
        observer = collapse.observer if collapse is not None else None
        silence = observer is not None and observer.enabled and not record_routing
        if silence:
            observer.set_enabled(False)
        try:
            if record_routing and getattr(self.pipeline, "_expert_contextual_lookahead", False):
                runtime = self.pipeline._training_prefetch_runtime
                samples = cond_state.probe_samples
                early = samples.pop(layer_idx, None)
                runtime.forecast(layer_idx, hidden, cond_state.probe_context, samples)
                if early is not None:
                    experts = layer.mlp.moe_mlp
                    prior = getattr(experts, "_mirai_router_logits_observer", None)
                    saved_logits_observers.append((experts, prior))

                    def observe_probe(logits):
                        if prior is not None:
                            prior(logits)
                        if experts.training:
                            runtime.update_probe(layer_idx, early, logits)

                    experts._mirai_router_logits_observer = observe_probe
                if layer_idx + 1 == len(self.pipeline.transformer.block.layers):
                    cond_state.probe_context = None
            if record_routing and moe_modules:
                for mod in moe_modules:
                    prev_obs = getattr(mod, "_mirai_expert_selection_observer", None)
                    saved_observers.append((mod, prev_obs))

                    def _capture(indices: torch.Tensor, _prev: Any = prev_obs, module: Any = mod) -> None:
                        if module in captured:
                            raise RuntimeError("Layer-wise MAGI-2 requires one routing decision per MoE module.")
                        captured[module] = _RouteCapture.stage(
                            indices, module.num_experts, self._scoped_weight_borrow,
                            aliases=getattr(module, "_mirai_expert_alias_indices", None), history=self._history is not None,
                        )
                        if decisions is not None:
                            decisions[module] = new_route_id()
                        if _prev is not None:
                            _prev(indices)

                    mod._mirai_expert_selection_observer = _capture

            if replay_routing is not None and replay_routing.expert_indices and moe_modules:
                for module_idx, saved_idx in zip(replay_routing.aux, replay_routing.expert_indices):
                    mod = moe_modules[module_idx]
                    saved_replays.append((mod, getattr(mod, "_mirai_routing_replay_override", None)))
                    saved_observers.append((mod, getattr(mod, "_mirai_expert_selection_observer", None)))
                    saved_logits_observers.append((mod, getattr(mod, "_mirai_router_logits_observer", None)))
                    mod._mirai_routing_replay_override = saved_idx
                    mod._mirai_expert_selection_observer = None
                    mod._mirai_router_logits_observer = None

            runtime_scope = getattr(self.pipeline, "_runtime_forward_scope", None)
            with layerwise_training_math(), layer_route_ids() as decisions, (
                runtime_scope() if callable(runtime_scope) else nullcontext()
            ):
                if decisions is not None and replay_routing is not None and replay_routing.trace_route_ids:
                    for idx, decision in zip(replay_routing.aux, replay_routing.trace_route_ids, strict=True):
                        decisions[moe_modules[idx]] = decision
                out = layer(
                    hidden,
                    cond_state.rope,
                    cond_state.varlen,
                    cond_state.dispatcher,
                    cond_state.cp_split_sizes,
                )
        finally:
            for mod, prev_obs in saved_observers:
                mod._mirai_expert_selection_observer = prev_obs
            for mod, prev_rep in saved_replays:
                mod._mirai_routing_replay_override = prev_rep
            for mod, prev_observer in saved_logits_observers:
                mod._mirai_router_logits_observer = prev_observer
            if silence:
                observer.set_enabled(True)

        if record_routing:
            if observer is not None:
                cond_state.routing_signatures.update(observer.take())
            experts: set[int] = set()
            indices = []
            module_indices = []
            for mod_idx, mod in enumerate(moe_modules):
                capture = captured.get(mod)
                if capture is None:
                    if mod.has_real_moe_heads:
                        raise RuntimeError(f"No routing decision was captured for MAGI-2 layer {layer_idx}.")
                    continue
                idx_t, flat_ids = capture.resolve(mod.num_experts)
                if (observe_counts := _route_counts.get()) is not None:
                    observe_counts(layer_idx, mod_idx, idx_t, mod.num_experts, cond_state.timestep_tensor)
                aliases = getattr(mod, "_mirai_expert_alias_indices", None)
                if aliases is not None:
                    aliases = aliases.detach().cpu()
                    flat_ids = aliases.index_select(0, flat_ids)
                if self._history is not None and (self._collect_window or self._history.has_offer(layer_idx)):
                    from mirai.core.models.magi2_preview.quantized_experts import magi2_expert_store

                    view = getattr(magi2_expert_store(mod), "_packed_range_reader", None)
                    if view is not None:
                        fields = tuple(
                            view.prefix + name for candidate, name, _ in self._layer_fields(layer_idx, None)
                            if candidate is view
                        )
                        if fields:
                            self._history.observe(
                                layer_idx, fields, view.reader.prediction_epoch, idx_t, mod.num_experts, aliases,
                            )
                experts.update(flat_ids.tolist())
                module_indices.append(mod_idx)
                indices.append(idx_t)
            rec = RoutingRecord(
                layer_idx=layer_idx,
                microbatch_idx=0,
                expert_indices=tuple(indices),
                union_experts=frozenset(experts),
                aux=tuple(module_indices),
                trace_route_ids=tuple(decisions[moe_modules[i]] for i in module_indices) if decisions is not None else (),
            )
            return out, rec
        return out, None

    def epilogue_and_loss(
        self,
        hidden_last: torch.Tensor,
        cond_state: _Magi2PrologueState,
        batch: dict[str, Any],
        *,
        grad_accum: int,
    ) -> Any:
        x = cond_state.dispatcher._inv_permute(hidden_last)
        prediction = self.pipeline.transformer._finish_forward(
            cond_state.scheduler, x, cond_state.video_idx, cond_state.audio_idx
        )
        video, audio_prediction = self.pipeline.data_proxy.process_output(prediction)
        self.pipeline._last_audio_prediction = audio_prediction
        collapse = getattr(self.pipeline, "_routing_collapse", None)
        if collapse is not None:
            collapse.observer._signatures.update(cond_state.routing_signatures)
        self.pipeline._collect_routing_diagnostics()
        trainer = self.trainer

        def predict(inputs: Any) -> Any:
            if inputs is not cond_state.prepared_inputs:
                raise ValueError("Layer-wise MAGI-2 requires prediction from the prepared microbatch.")
            return video

        return compute_training_loss(
            config=self._loss_config,
            batch=batch,
            pipeline=self.pipeline,
            strategy=_PreparedStrategyProxy(trainer.strategy, cond_state.prepared_inputs),
            objective=trainer.objective,
            loss_fn=trainer.loss_fn,
            timestep_sampler=trainer.timestep_sampler,
            noise_generator=trainer.noise_generator,
            predict=lambda inputs: trainer.training_policies.predict(
                pipeline=self.pipeline, inputs=inputs, predict=predict, training=True
            ),
            strategy_prepare_accepts_training=False,
            strategy_prepare_accepts_objective=False,
            training=True,
            gradient_accumulation=int(grad_accum),
            prediction_auxiliary_losses=trainer.training_policies.prediction_auxiliary_losses,
            prepared_loss=trainer.training_policies.prepared_loss,
        )

    @contextmanager
    def _packed_layer_scope(self, layer_idx, *, backward=False, reconstruct=False):
        block = getattr(getattr(self.pipeline, "transformer", None), "block", None)
        residency = getattr(block, "_mirai_layer_residency", None)
        if residency is None:
            yield
            return
        if not backward and not reconstruct and layer_idx == 0:
            residency.prime(block._pingpong_order[0])
        layer_id = block._pingpong_ids.get(layer_idx)
        if layer_id is None:
            yield
            return
        previous, following = block._pingpong_neighbors[layer_id]
        if not backward:
            with residency.forward_layer(layer_id, None if reconstruct else following):
                yield
            return
        if previous is not None and previous not in {
            value for index, value in block._pingpong_ids.items() if index >= self._first_replay_layer
        }:
            previous = None
        residency.begin_backward(layer_id, previous)
        try:
            yield
            residency.end_backward(layer_id)
        except BaseException:
            residency.abort()
            raise

    @contextmanager
    def reconstruct_layer_residency(self, layer_idx: int) -> Iterator[None]:
        """Replay a checkpoint segment without advancing the backward oracle."""
        manager = getattr(self.pipeline, "_block_swap_manager", None)
        scope = nullcontext() if manager is None else manager.hold_layer_residency(layer_idx)
        try:
            with scope, self._packed_layer_scope(layer_idx, reconstruct=True):
                yield
        finally:
            self._release_overlap_scopes()

    @contextmanager
    def enter_layer_residency(
        self, layer_idx: int, active_experts: frozenset[int] | None = None
    ) -> Iterator[None]:
        manager = getattr(self.pipeline, "_block_swap_manager", None)
        scope = nullcontext() if manager is None else manager.hold_layer_residency(layer_idx)
        try:
            with scope, ExitStack() as leases:
                leases.enter_context(self._packed_layer_scope(layer_idx, backward=active_experts is not None))
                if layer_idx == self._head_start:
                    # The tail already covers any overlap. Delay head priority
                    # until backward reaches it so intervening layers can use RAM.
                    self._protect_routes({
                        i: ids for i, ids in self._head_routes.items()
                        if not any(i in layers for _, layers in self._turnaround.values())
                    })
                requests = self._packed_prefetches.get(layer_idx)
                self._sync_layer_exclusive_vram(layer_idx, active_experts)
                rows = None
                active_reuse_bytes = 0
                if self._reuse_bytes:
                    from mirai.core.models.compressed_weights.packed.packed_stream import reuse_packed_rows

                    active_reuse_bytes = (
                        self._calibrate_reuse_for_layer(layer_idx, active_experts)
                        if self._calibrate_device_reuse
                        else self._reuse_bytes
                    )
                    rows = leases.enter_context(reuse_packed_rows(
                        active_reuse_bytes, prefer_device=self._prefer_device, return_costs=self._return_costs,
                    ))
                if self._scoped_weight_borrow and active_experts is None:
                    forward_fields = {}
                    for view, name, _ in self._layer_fields(layer_idx, None):
                        reader = getattr(view, "reader", view)
                        protect = getattr(reader, "protect_forward_fields", None)
                        if callable(protect):
                            _, names = forward_fields.setdefault(id(reader), (protect, []))
                            names.append(getattr(view, "prefix", "") + name)
                    for protect, names in forward_fields.values():
                        leases.enter_context(protect(names))
                if self._scoped_weight_borrow and active_experts:
                    from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import (
                        reuse_layer_prefetches,
                    )

                    if requests:
                        leases.enter_context(reuse_layer_prefetches(requests))
                    by_reader: dict[int, tuple[Any, dict[str, list[int]]]] = {}
                    for view, field_name, ids in self._layer_fields(layer_idx, active_experts):
                        reader = getattr(view, "reader", view)
                        if callable(getattr(reader, "hold_expert_slices", None)):
                            _, fields = by_reader.setdefault(id(reader), (reader, {}))
                            fields[getattr(view, "prefix", "") + field_name] = ids
                    for reader, fields in by_reader.values():
                        leases.enter_context(reader.hold_expert_slices(fields))
                if self._oracle_plan is not None:
                    self._warm_upcoming(layer_idx)
                if self._history is not None and active_experts is None:
                    self._offer_window_layer(layer_idx + 1)
                yield
                if rows is not None:
                    self.packed_reuse_hits += rows.hits
                    self.packed_reuse_bytes += rows.saved_bytes
                    if self._calibrate_device_reuse and active_reuse_bytes > 0:
                        used_bytes = max(0, int(active_reuse_bytes) - int(getattr(rows, "remaining", 0)))
                        if used_bytes > 0:
                            observed = getattr(self, "_observed_layer_reuse_bytes", None)
                            if observed is not None:
                                observed[layer_idx] = used_bytes
        finally:
            try:
                if self._history is not None and active_experts is None:
                    self._history.finish_layer(layer_idx)
                self._release_packed_prefetches(layer_idx)
            finally:
                self._release_overlap_scopes()
        if layer_idx == self._first_replay_layer:
            self._oracle_plan = None
            if self._head_routes:
                self.pipeline._host_head_routes = self._head_routes
        for token, (reader, layers) in tuple(self._turnaround.items()):
            if layer_idx in self._head_routes:
                continue
            keys = layers.pop(layer_idx, None)
            if keys is not None:
                reader.finish_tail_keys(keys)
                if not layers:
                    del self._turnaround[token]
        if self._scheduled_caches:
            rank = self.num_layers() - 1 - layer_idx
            for cache in self._scheduled_caches:
                cache.finish_layer(rank)
            if layer_idx == self._first_replay_layer:
                self._clear_layer_schedules()
        if self._scoped_weight_borrow:
            self._assert_no_arena_leaks(f"layerwise.layer_{layer_idx}")

    def _assert_no_arena_leaks(self, context: str) -> None:
        for name, store in getattr(self.pipeline, "_expert_stores", {}).items():
            reader = getattr(store, "_packed_range_reader", None)
            active_leases = getattr(reader, "active_cuda_arena_leases", None)
            if active_leases is not None and (count := active_leases()):
                raise RuntimeError(f"{context}: {name} has {count} outstanding CUDA arena leases.")

    def _layer_fields(
        self, layer_idx: int, active_experts: frozenset[int] | None, *,
        prefetch: bool = False, order: tuple[int, ...] = (),
    ):
        from mirai.core.models.magi2_preview.quantized_experts import (
            MAGI2_FUSED_GATE_UP, MAGI2_NF4_GROUP_FIELDS, Magi2PackedExpertStore,
        )

        layer_prefix = f"block.layers.{layer_idx}."
        indices = order or sorted(active_experts or ())
        for name, store in getattr(self.pipeline, "_expert_stores", {}).items():
            if not name.startswith(layer_prefix) or (prefetch and not store.packed_prefetch_enabled):
                continue
            view = getattr(store, "_packed_range_reader", None)
            if view is None:
                continue
            group_ids = [index for index in indices if index < store.num_groups]
            if active_experts is not None and not group_ids:
                continue
            keys = (MAGI2_FUSED_GATE_UP, "W_down") if store.has_fused_gate_up else ("W_gate", "W_up", "W_down")
            if isinstance(store, Magi2PackedExpertStore):
                fields = [buf_name for key in keys for buf_name in store._buffer_names(key)]
            elif store.quant_format == "nf4":
                fields = [f"{key}_{suffix}" for key in keys for suffix in MAGI2_NF4_GROUP_FIELDS]
            else:
                continue
            for field_name in fields:
                yield view, field_name, group_ids

    def prefetch_layer(
        self,
        layer_idx: int,
        active_experts: frozenset[int] | None = None,
        *,
        lookahead_distance: int | None = None,
    ) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import (
            PackedStreamPrefetchRing, packed_prefetch_identity,
        )

        manager = getattr(self.pipeline, "_block_swap_manager", None)
        if manager is not None:
            manager.prefetch_block(layer_idx)
        if not active_experts:
            return
        device = self._layer_devices.get(layer_idx, self.prologue_device)
        for expert_chunk in self.chunk_layer_union(active_experts):
            for view, field_name, group_ids in self._layer_fields(layer_idx, expert_chunk, prefetch=True):
                reader = getattr(view, "reader", view)
                key = getattr(view, "prefix", "") + field_name
                fits = getattr(reader, "layer_prefetch_fits", None)
                if self._scoped_weight_borrow and callable(fits) and not fits(key, len(group_ids)):
                    continue
                ring = getattr(reader, "_prefetch", None)
                # Scoped mode submits the current layer. Otherwise the oracle offers future layers only.
                future = not self._scoped_weight_borrow and isinstance(ring, PackedStreamPrefetchRing)
                if future:
                    if lookahead_distance is not None and lookahead_distance >= 2 and getattr(ring, "_depth", 0) > 2:
                        options: dict[str, Any] = {"lookahead_distance": 2}
                    else:
                        options = {"lookahead": True}
                else:
                    options = {}
                if view.prefetch_slices_to_device(field_name, group_ids, device=device, **options) and ring is not None:
                    identity = packed_prefetch_identity(key, group_ids, device=device, dtype=None)
                    self._packed_prefetches[layer_idx].append((ring, identity))

    def _release_packed_prefetches(self, layer_idx: int | None = None) -> None:
        layers = tuple(self._packed_prefetches) if layer_idx is None else (layer_idx,)
        by_ring = defaultdict(list)
        for layer in layers:
            for ring, identity in self._packed_prefetches.pop(layer, ()):
                by_ring[ring].append(identity)
        with ExitStack() as cleanup:
            for ring, identities in by_ring.items():
                cleanup.callback(ring.discard_many, identities)

    def _release_overlap_scopes(self) -> None:
        drain_scopes = getattr(self.pipeline, "_drain_active_overlap_scopes", None)
        if callable(drain_scopes):
            drain_scopes()
        else:
            scopes = getattr(self.pipeline, "_active_overlap_scopes", None)
            while scopes:
                entry = scopes.pop()
                scope = entry[1] if isinstance(entry, tuple) else entry
                if scope is not None:
                    scope.__exit__(None, None, None)
        drain_swaps = getattr(self.pipeline, "_drain_active_block_swap_indices", None)
        if callable(drain_swaps):
            drain_swaps()

    def release_step_leases(self) -> None:
        if self._head_depth:
            self._head_routes = {}
            self._head_start = -1
            if sys.exc_info()[0] is not None:
                self.pipeline._host_head_routes = None
        if self._history is not None:
            self._history.advance(False)
        self._first_replay_layer = 0
        while self._turnaround:
            _, (reader, _) = self._turnaround.popitem()
            reader.clear_tail_protected_keys()
        if getattr(self, "_exclusive_vram_keys", None):
            while self._exclusive_vram_keys:
                _, by_reader = self._exclusive_vram_keys.popitem()
                for reader, keys in by_reader.values():
                    unmark = getattr(reader, "unmark_vram_resident", None)
                    if callable(unmark) and keys:
                        unmark(keys)
        self._oracle_plan = None
        self._clear_layer_schedules()
        self._prologue_states.clear()
        self._layer_devices.clear()
        collapse = getattr(self.pipeline, "_routing_collapse", None)
        if collapse is not None:
            collapse.observer.clear()
        with ExitStack() as cleanup:
            cleanup.callback(self._release_overlap_scopes)
            if getattr(self.pipeline, "_block_swap_manager", None) is not None:
                cleanup.callback(self.pipeline.flush_runtime_offloads)
            cleanup.callback(self._release_packed_prefetches)
        if self._scoped_weight_borrow and sys.exc_info()[0] is None:
            self._assert_no_arena_leaks("layerwise.release_step_leases")
