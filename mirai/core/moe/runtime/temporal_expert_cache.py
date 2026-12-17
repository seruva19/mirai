"""Per-branch temporal expert reuse and previous-visit residency planning.

Mechanisms: https://arxiv.org/abs/2611.36634 and
https://arxiv.org/abs/2609.33385.  CUDA reuse requires a native executor
that consumes a fixed-size device mask and skips the masked expert rows.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable
import uuid

import torch

from mirai.core.models.compressed_weights.execution.expert_device_cache import (
    ExpertDeviceCache,
    ExpertDeviceCacheKey,
    ExpertDeviceCacheValue,
)
from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchHost
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
from mirai.core.moe.storage.physical_weights import PhysicalExpertPairSource


class _PackedInt8PairSource:
    """Expose existing row-wise INT8 storage through the physical pair contract."""

    representation = "int8_row_scale.v1"

    def __init__(self, owner: Any) -> None:
        self.owner = owner

    def physical_tensors(self, key: str) -> tuple[Any, Any]:
        owner = self.owner
        cached = getattr(owner._packed_source, "cached_tensor", None)
        return tuple(
            cached(owner._packed_tensor_names[name])
            if callable(cached) and name in owner._packed_tensor_names else getattr(owner, name, None)
            for name in (f"{key}_int8", f"{key}_scale")
        )  # type: ignore[return-value]

    def physical_pair(self, key: str, expert_index: int) -> tuple[Any, Any]:
        pair = self.physical_tensors(key)
        return pair[0][expert_index], pair[1][expert_index]


@dataclass(frozen=True)
class TemporalExpertLineage:
    """Identity of one clip, layer, CFG trajectory, weight and routed layout."""

    clip: str
    model: str
    layer: str
    branch: str
    device: str
    weight_version: str
    route_identity: str

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.clip, self.model, self.layer, self.device, self.weight_version, self.route_identity
        )):
            raise ValueError("Temporal cache lineage fields must be non-empty strings.")
        if self.branch not in {"cond", "uncond"}:
            raise ValueError("Temporal cache requires a sequential cond or uncond branch.")


def _validate_lookahead(layers: int) -> None:
    if type(layers) is not int or layers not in (1, 2):
        raise ValueError("lookahead_layers must be 1 or 2.")


class TemporalRouteHistory:
    """Bounded host-known route counts, isolated by lineage and clip."""

    def __init__(self, *, max_layers: int, max_experts: int, lookahead_layers: int = 1) -> None:
        _validate_lookahead(lookahead_layers)
        self.lookahead_layers = lookahead_layers
        if type(max_layers) is not int or type(max_experts) is not int or max_layers < 1 or max_experts < 1:
            raise ValueError("Temporal route history bounds must be positive.")
        self.max_layers = int(max_layers)
        self.max_experts = int(max_experts)
        self._clip = ""
        self._visits: dict[TemporalExpertLineage, tuple[int, tuple[int, ...], tuple[int, ...]]] = {}

    def begin_clip(self, clip: str) -> None:
        if not str(clip).strip():
            raise ValueError("A non-empty clip identity is required.")
        self._clip = str(clip)
        self._visits.clear()

    def observe(self, lineage: TemporalExpertLineage, step: int, counts: tuple[int, ...]) -> None:
        if lineage.clip != self._clip:
            raise ValueError("Temporal route history clip lineage does not match.")
        if not isinstance(counts, tuple) or not counts or len(counts) > self.max_experts:
            raise ValueError("Route counts must be a bounded host tuple.")
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("Route counts must be non-negative host integers.")
        if type(step) is not int or step < 0:
            raise ValueError("Temporal step must be a non-negative integer.")
        previous = self._visits.get(lineage)
        if previous is None and len(self._visits) >= self.max_layers:
            raise MemoryError("Temporal route history exceeds its configured lineage bound.")
        if previous is not None and step <= previous[0]:
            raise ValueError("Temporal route visits must advance strictly by step.")
        older = previous[1] if previous is not None and previous[0] == step - 1 else ()
        self._visits[lineage] = (step, counts, older)

    def predict(
        self, *, step: int, branch: str, current_layer: str | None = None,
        layer_order: tuple[str, ...] | list[str] | None = None,
    ) -> dict[TemporalExpertLineage, tuple[tuple[int, int], ...]]:
        """Predict demand from the immediately preceding visit of each layer."""
        if branch not in {"cond", "uncond"} or type(step) is not int or step < 0:
            raise ValueError("Invalid temporal prediction step or CFG branch.")
        window = None
        if self.lookahead_layers == 2:
            if (not isinstance(layer_order, (tuple, list)) or not layer_order
                    or any(not isinstance(name, str) or not name.strip() for name in layer_order)
                    or len(set(layer_order)) != len(layer_order)
                    or (current_layer is not None and current_layer not in layer_order)):
                raise ValueError("Two-layer prediction requires a unique layer order and known current layer.")
            start = 0 if current_layer is None else layer_order.index(current_layer) + 1
            window = layer_order[start:start + 2]
        result = {}
        for lineage, (last_step, counts, older) in self._visits.items():
            if lineage.branch != branch or last_step != step - 1:
                continue
            if window is not None and lineage.layer not in window:
                continue
            scores = tuple(
                (expert, count * (2 if expert < len(older) and older[expert] else 1))
                for expert, count in enumerate(counts) if count
            )
            result[lineage] = tuple(sorted(scores, key=lambda item: (-item[1], item[0])))
        if window is not None:
            return dict(sorted(result.items(), key=lambda item: window.index(item[0].layer)))
        return result


def rank_temporal_weight_requests(
    predictions: dict[TemporalExpertLineage, tuple[tuple[int, int], ...]],
    *,
    projections: tuple[str, ...],
    key_for: Callable[[TemporalExpertLineage, int, str], ExpertDeviceCacheKey],
    known_lineage: dict[ExpertDeviceCacheKey, tuple[str, str, str, str]],
    limit: int | None = None,
    layer_priority: bool = False,
) -> tuple[
    list[tuple[ExpertDeviceCacheKey, tuple[int, TemporalExpertLineage, int, str]]],
    dict[ExpertDeviceCacheKey, tuple[str, str, str, str]],
]:
    """Deduplicate and order temporal predictions by physical key and demand."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Temporal prefetch bound must be positive.")
    if not projections or any(not name for name in projections):
        raise ValueError("Temporal prefetch needs explicit projection identities.")
    candidates: dict[ExpertDeviceCacheKey, tuple[int, TemporalExpertLineage, int, str]] = {}
    candidate_lineage: dict[ExpertDeviceCacheKey, tuple[str, str, str, str]] = {}
    for lineage, experts in predictions.items():
        for expert, score in experts:
            for projection in projections:
                key = key_for(lineage, expert, projection)
                identity = (lineage.model, lineage.layer, lineage.weight_version, projection)
                known = candidate_lineage.get(key, known_lineage.get(key, identity))
                if key[1] != expert or key[2] != lineage.device or known != identity:
                    raise ValueError("Temporal prefetch physical key has incompatible weight lineage.")
                candidate_lineage[key] = identity
                prior = candidates.get(key)
                if prior is None or score > prior[0]:
                    candidates[key] = (score, lineage, expert, projection)
    if layer_priority:
        order = {lineage: index for index, lineage in enumerate(predictions)}
        selected = sorted(candidates.items(), key=lambda item: (
            order[item[1][1]], -item[1][0], item[1][2],
        ))[:limit]
    else:
        selected = sorted(candidates.items(), key=lambda item: -item[1][0])[:limit]
    return selected, candidate_lineage


class TemporalWeightPrefetcher:
    """Schedule bounded, deduplicated H2D transfers through the shared cache."""

    def __init__(self, cache: ExpertDeviceCache, planner: DeviceResidencyPlanner, *,
                 reservation: str = "expert_device_cache", max_prefetch: int,
                 lookahead_layers: int = 1) -> None:
        _validate_lookahead(lookahead_layers)
        if lookahead_layers == 2 and cache.admission_policy != "oled_temporal":
            raise ValueError("Two-layer prediction requires oled_temporal admission.")
        self.lookahead_layers = lookahead_layers
        self._packed: dict[str, tuple[PackedStreamPrefetchHost, dict[str, str]]] = {}
        if type(max_prefetch) is not int or max_prefetch < 1:
            raise ValueError("Temporal prefetch bound must be positive.")
        if not cache.enabled or cache.admission_policy not in {"oled_temporal", "mira_hot_stage"}:
            raise ValueError("Temporal prefetch requires an enabled temporal expert cache.")
        self.cache = cache
        self.max_prefetch = int(max_prefetch)
        self._clip = ""
        self._weight_lineage: dict[ExpertDeviceCacheKey, tuple[str, str, str, str]] = {}
        self._tier_profile = None
        planner.replace(reservation, int(cache.snapshot()["capacity_bytes"]))

    def bind_packed_layer(self, layer: str, owner: Any) -> None:
        mapping = owner._packed_source
        if self.lookahead_layers == 2 and isinstance(mapping, PackedStreamPrefetchHost):
            self._packed[layer] = mapping, owner._packed_tensor_names

    def configure_tier_profile(self, profile: Any) -> None:
        from .expert_tier_cache import ExpertTierCostProfile

        if not isinstance(profile, ExpertTierCostProfile) or self.cache.admission_policy != "mira_hot_stage":
            raise ValueError("HOT/STAGE requires a validated measured-cost profile.")
        self.cache.configure_mira_layout({key: cost.bytes for key, cost in profile.costs.items()})
        self._tier_profile = profile

    def begin_clip(self, clip: str) -> None:
        if not str(clip).strip():
            raise ValueError("A non-empty clip identity is required.")
        self.cache.clear()
        self._weight_lineage.clear()
        self._tier_profile = None
        self._clip = str(clip)

    def end_branch(self) -> None:
        if self.lookahead_layers == 2:
            with ExitStack() as cleanup:
                for mapping in {id(m): m for m, _ in self._packed.values()}.values():
                    cleanup.callback(mapping.cancel_lookahead, minimum_distance=1)
                self.cache.set_temporal_demand({})

    def schedule(
        self,
        predictions: dict[TemporalExpertLineage, tuple[tuple[int, int], ...]],
        *,
        projections: tuple[str, ...],
        key_for: Callable[[TemporalExpertLineage, int, str], ExpertDeviceCacheKey],
        source: Callable[[TemporalExpertLineage, int, str], ExpertDeviceCacheValue],
        stream: object,
        protected_projections: tuple[str, ...] = (),
    ) -> int:
        """Use the owning cache's physical keys so CFG branches share weights."""
        if not projections or any(not name for name in projections):
            raise ValueError("Temporal prefetch needs explicit projection identities.")
        if not self._clip or any(lineage.clip != self._clip for lineage in predictions):
            raise ValueError("Temporal prefetch clip lineage does not match.")
        if self.lookahead_layers == 2 and (
            len(predictions) > 2 or len({lineage.branch for lineage in predictions}) > 1
        ):
            raise ValueError("Two-layer prefetch requires one ordered branch window.")
        self._weight_lineage = {
            key: value for key, value in self._weight_lineage.items() if self.cache.contains(key)
        }
        if self.cache.admission_policy == "mira_hot_stage" and self._tier_profile is None:
            raise RuntimeError("HOT/STAGE measured-cost profile is not configured.")
        selected, candidate_lineage = rank_temporal_weight_requests(
            predictions, projections=projections, key_for=key_for,
            known_lineage=self._weight_lineage, layer_priority=self.lookahead_layers == 2,
        )
        if self.cache.admission_policy == "mira_hot_stage":
            scores = self._tier_profile.savings({key: value[0] for key, value in selected})
            self.cache.set_mira_savings(scores)
            selected.sort(key=lambda item: (-scores[item[0]], item[0]))
        else:
            # Predicted victims need their own scores even beyond the transfer window.
            if len(selected) > self.cache.frequency_capacity:
                residents = {key for key, _ in selected if self.cache.contains(key)}
                if len(residents) > self.cache.frequency_capacity:
                    raise ValueError("Predicted resident rows exceed temporal metadata capacity.")
                selected.sort(key=lambda item: item[0] not in residents)
                del selected[self.cache.frequency_capacity:]
            scores = {key: value[0] for key, value in selected}
            distances = None
            if self.lookahead_layers == 2:
                layers = {lineage: i for i, lineage in enumerate(predictions, 1)}
                distances = {key: layers[value[1]] for key, value in selected}
            self.cache.set_temporal_demand(
                scores, protected_projections=protected_projections, distances=distances,
            )
        for key, _value in selected:
            if self.cache.contains(key):
                self._weight_lineage[key] = candidate_lineage[key]
        queued = 0
        for key, (_score, lineage, expert, projection) in selected:
            if queued >= self.max_prefetch:
                break
            load = partial(source, lineage, expert, projection)
            if self.lookahead_layers == 2 and lineage.layer in self._packed:
                mapping, names = self._packed[lineage.layer]
                transfer = partial(
                    mapping.temporal_pair, names, projection, expert, device=lineage.device, distance=distances[key],
                )
                added = self.cache.prefetch(key, load, device=lineage.device, stream=stream, transfer=transfer)
            else:
                added = self.cache.prefetch(key, load, device=lineage.device, stream=stream)
            if added:
                queued += 1
            elif self.lookahead_layers == 2 and not self.cache.contains(key):
                break
            if self.cache.contains(key):
                self._weight_lineage[key] = candidate_lineage[key]
        return queued


@dataclass(frozen=True)
class TemporalExpertLayer:
    """One fixed expert host and its stable model-local identity."""

    name: str
    owner: Any


class TemporalExpertRun:
    """Per-generation owner of branch feature state and route-count transfers."""

    PREFETCH_LIMIT = 64

    def __init__(
        self,
        layers: tuple[TemporalExpertLayer, ...],
        *,
        model: str,
        device: torch.device,
        planner: DeviceResidencyPlanner,
        feature_threshold: float | None,
        feature_span: int,
        feature_capacity_bytes: int,
        prefetch_cache: ExpertDeviceCache | None,
        cpu_max_misses: int = 0,
        warmup_pruning: bool = False,
        version_module: torch.nn.Module | None = None,
        route_history: bool = True,
        tier_profile_path: str = "",
        lookahead_layers: int = 1,
    ) -> None:
        _validate_lookahead(lookahead_layers)
        if lookahead_layers == 2 and (not route_history or prefetch_cache is None
                                      or prefetch_cache.admission_policy != "oled_temporal"):
            raise ValueError("Two-layer prediction requires oled_temporal route history.")
        self.lookahead_layers = lookahead_layers
        if not layers or len({layer.name for layer in layers}) != len(layers):
            raise ValueError("Temporal execution requires uniquely named expert layers.")
        if (type(cpu_max_misses) is not int or not 0 <= cpu_max_misses <= 10
                or (cpu_max_misses and (prefetch_cache is None or feature_threshold is None))):
            raise ValueError("CPU temporal misses require feature reuse and offloaded temporal weights.")
        self.layers = layers
        self._cpu_max_misses = cpu_max_misses
        self._planner = planner
        self._route_reservation = f"temporal_route_tables:{id(self)}"
        self._pruning_reservation = f"video_warmup_pruning:{id(self)}"
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Temporal expert execution requires a concrete CUDA device.")
        self._compute_stream = torch.cuda.current_stream(self.device)
        self.clip = uuid.uuid4().hex
        self.model = str(model)
        self._indices = {id(layer.owner): index for index, layer in enumerate(layers)}
        if len(self._indices) != len(layers):
            raise ValueError("Temporal expert layers may not share a host.")
        self._layer_by_name = {layer.name: layer for layer in layers}
        self._step = -1
        self._branch = ""
        self._visited: set[int] = set()
        self._feature_cache = None
        if feature_threshold is not None:
            from .expert_feature_cache import TemporalExpertFeatureCache

            self._feature_cache = TemporalExpertFeatureCache(
                threshold=feature_threshold,
                max_reuse_span=feature_span,
                max_entries=2 * len(layers),
                max_bytes=feature_capacity_bytes,
                planner=planner,
            )
            self._feature_cache.reset(self.clip)
        self._history = None
        self._prefetcher = None
        self._host_sources: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self._physical_sources: dict[tuple[str, str], PhysicalExpertPairSource] = {}
        self._tier_provider_bindings: dict[str, Any] = {}
        self._tier_source_versions: dict[tuple[str, str], tuple[tuple[int, int, int], ...]] = {}
        self._pending: dict[str, tuple[int, torch.Tensor, torch.cuda.Event]] = {}
        self._tables: dict[str, torch.Tensor] = {}
        self._hosts: dict[str, torch.Tensor] = {}
        self._prefetch_stream = None
        self._pruner = None
        self._recovery_bundle = None
        self._recovery_worker = None
        self._recovery_version = None
        self._recovery_module = None
        self._recovery_runtime = None
        self._recovery_identity = None
        self._recovery_layout = None
        self._recovery_visit = 0
        self._version_module = version_module
        self._version_signature = None
        if warmup_pruning:
            if version_module is None or feature_threshold is not None:
                raise ValueError("Warmup pruning needs a versioned model and excludes feature reuse.")
            from .dynamic_expert_folding import VideoWarmupPruner, module_version_signature

            self._pruner = VideoWarmupPruner()
            self._version_signature = module_version_signature(version_module)
        if prefetch_cache is not None:
            max_experts = max(int(layer.owner.num_experts) for layer in layers)
            if route_history:
                self._history = TemporalRouteHistory(
                    max_layers=2 * len(layers), max_experts=max_experts, lookahead_layers=lookahead_layers,
                )
                self._history.begin_clip(self.clip)
            self._prefetcher = TemporalWeightPrefetcher(
                prefetch_cache, planner, max_prefetch=self.PREFETCH_LIMIT, lookahead_layers=lookahead_layers,
            )
            self._prefetcher.begin_clip(self.clip)
            for layer in layers:
                owner = layer.owner
                provider = getattr(owner, "_physical_weight_provider", None)
                if provider is not None:
                    if (prefetch_cache.admission_policy != "mira_hot_stage"
                            or not isinstance(provider, PhysicalExpertPairSource)
                            or provider.representation != "svd_u_vt.v1"):
                        raise ValueError("Temporal weight prefetch does not support this physical provider.")
                    pair_source = provider
                    self._tier_provider_bindings[layer.name] = provider
                else:
                    pair_source = _PackedInt8PairSource(owner)
                    self._prefetcher.bind_packed_layer(layer.name, owner)
                for projection in owner.expert_mlp_spec.tensor_names:
                    pair = pair_source.physical_tensors(projection)
                    for value in pair:
                        if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or not value.is_pinned():
                            raise ValueError("Temporal weight prefetch requires pinned CPU expert tensors.")
                    self._host_sources[(layer.name, projection)] = (pair[0], pair[1])
                    self._physical_sources[(layer.name, projection)] = pair_source
            if prefetch_cache.admission_policy == "mira_hot_stage":
                from .expert_tier_cache import ExpertTierCostProfile, ExpertTierTensorLayout

                if not tier_profile_path or not route_history or feature_threshold is not None or cpu_max_misses:
                    raise ValueError("HOT/STAGE requires a profile and previous-route history without feature reuse.")
                layout = {}
                representations = {}
                for layer in layers:
                    for projection in layer.owner.expert_mlp_spec.tensor_names:
                        pair_source = self._physical_sources[(layer.name, projection)]
                        pair = pair_source.physical_tensors(projection)
                        if (pair_source.representation == "int8_row_scale.v1"
                                and any(tensor.shape[0] != int(layer.owner.num_experts) for tensor in pair)):
                            raise ValueError("HOT/STAGE physical expert dimensions do not match the host.")
                        for expert in range(int(layer.owner.num_experts)):
                            key = prefetch_cache.key(
                                f"{layer.owner._expert_device_cache_namespace}:{projection}", expert, self.device
                            )
                            if key in layout:
                                raise ValueError("HOT/STAGE physical cache keys must be unique.")
                            layout[key] = tuple(ExpertTierTensorLayout.from_tensor(tensor)
                                                for tensor in pair_source.physical_pair(projection, expert))
                            representations[key] = pair_source.representation
                profile = ExpertTierCostProfile.load(
                    tier_profile_path, device=str(self.device), device_name=torch.cuda.get_device_name(self.device),
                    capability=torch.cuda.get_device_capability(self.device), layout=layout,
                    representations=(representations if self._tier_provider_bindings else None),
                )
                self._prefetcher.configure_tier_profile(profile)
                self._tier_source_versions = {
                    key: tuple((id(value), value._version, value.data_ptr()) for value in pair)
                    for key, pair in self._host_sources.items()
                }
            try:
                self._prefetch_stream = torch.cuda.Stream(device=self.device)
                if route_history:
                    planner.replace(self._route_reservation, 2 * len(layers) * max_experts * 8)
                    for branch in ("cond", "uncond"):
                        self._tables[branch] = torch.zeros(
                            (len(layers), max_experts), dtype=torch.int64, device=self.device
                        )
                        self._hosts[branch] = torch.empty(
                            (len(layers), max_experts), dtype=torch.int64, pin_memory=True
                        )
            except BaseException:
                planner.release(self._route_reservation)
                raise
        if self._pruner is not None:
            try:
                planner.replace(self._pruning_reservation,
                                2 * sum(int(layer.owner.num_experts) for layer in layers) * 9)
            except BaseException:
                planner.release(self._route_reservation)
                raise

    def _check_pruning_version(self) -> None:
        if self._pruner is not None:
            from .dynamic_expert_folding import module_version_signature

            if module_version_signature(self._version_module) != self._version_signature:
                raise RuntimeError("Model state changed during video warmup pruning.")

    def recovery_lineage(self, *, module: torch.nn.Module, runtime, layout) -> dict[str, Any]:
        """Describe the model and routes for offline recovery calibration."""
        from .dynamic_expert_folding import module_version_signature
        from .expert_miss_surrogate import recovery_model_fingerprint

        if (self._feature_cache is not None or self._pruner is not None or self._prefetcher is None
                or self._cpu_max_misses
                or self._prefetcher.cache.admission_policy != "oled_temporal"):
            raise ValueError("Recovery requires pinned temporal weights without feature reuse or pruning.")
        version, identity, expected = module_version_signature(module), runtime(), layout()
        source_versions = {
            key: tuple((id(value), value._version, value.data_ptr()) for value in pair)
            for key, pair in self._host_sources.items()
        }
        baseline = recovery_model_fingerprint(module, runtime=identity, layout=expected, sources=self._host_sources)
        if (version != module_version_signature(module) or identity != runtime() or expected != layout()
                or source_versions != {
                    key: tuple((id(value), value._version, value.data_ptr()) for value in pair)
                    for key, pair in self._host_sources.items()
                }):
            raise RuntimeError("Model or routing changed while identifying expert recovery.")
        return {"baseline": baseline, "layout": expected, "version": version,
                "runtime": identity, "source_versions": source_versions}

    def configure_recovery(self, path: str, *, module: torch.nn.Module, runtime, layout,
                           require_evidence: bool = True) -> None:
        """Attach recovery; controlled held-out evaluators may omit the evidence gate."""
        from .dynamic_expert_folding import module_version_signature
        from .expert_miss_surrogate import RecoveryBundle, RecoveryWorker, require_recovery_evidence

        if self._recovery_worker is not None or self._branch:
            raise RuntimeError("Recovery is already configured or a branch is active.")
        lineage = self.recovery_lineage(module=module, runtime=runtime, layout=layout)
        version, identity, expected = lineage["version"], lineage["runtime"], lineage["layout"]
        source_versions = lineage["source_versions"]
        bundle = RecoveryBundle.load(path, baseline=lineage["baseline"], layout=expected)
        if require_evidence:
            require_recovery_evidence(bundle)
        if (version != module_version_signature(module) or identity != runtime() or expected != layout()
                or source_versions != {
                    key: tuple((id(value), value._version, value.data_ptr()) for value in pair)
                    for key, pair in self._host_sources.items()
                }):
            raise RuntimeError("Model or routing changed while loading recovery evidence.")
        self._tier_source_versions = source_versions
        self._recovery_bundle, self._recovery_worker = bundle, RecoveryWorker()
        self._recovery_version, self._recovery_module = version, module
        self._recovery_runtime, self._recovery_identity = runtime, identity
        self._recovery_layout = layout

    def _check_recovery_version(self) -> None:
        if self._recovery_worker is not None:
            from .dynamic_expert_folding import module_version_signature

            if (module_version_signature(self._recovery_module) != self._recovery_version
                    or self._recovery_runtime() != self._recovery_identity
                    or self._recovery_layout() != self._recovery_bundle.layout
                    or any(layer.owner._expert_device_cache is not self._prefetcher.cache for layer in self.layers)):
                raise RuntimeError("Model or routing changed during expert recovery.")

    def recovery_telemetry(self) -> dict[str, int]:
        """Return request-local job and expert-group counters for evaluation."""
        worker = self._recovery_worker
        if worker is None:
            return {}
        return {"submitted_jobs": worker.submitted, "approximate_expert_groups": worker.approximate,
                "ready_cpu_expert_groups": worker.exact, "cuda_expert_groups": worker.cuda_experts,
                "cpu_failures": worker.cpu_failures, "discarded_completions": worker.discarded}

    def _check_tier_source_versions(self, layer_name: str | None = None) -> None:
        for (name, projection), signature in self._tier_source_versions.items():
            if layer_name is not None and name != layer_name:
                continue
            owner = self._layer_by_name[name].owner
            binding = self._tier_provider_bindings.get(name)
            if binding is not None and owner._physical_weight_provider is not binding:
                raise RuntimeError("HOT/STAGE physical provider changed during the generation.")
            values = self._physical_sources[(name, projection)].physical_tensors(projection)
            if any(not isinstance(value, torch.Tensor) for value in values) or tuple(
                (id(value), value._version, value.data_ptr()) for value in values
            ) != signature:
                raise RuntimeError("HOT/STAGE source tensors changed during the generation.")

    def _lineage(self, layer: TemporalExpertLayer, branch: str) -> TemporalExpertLineage:
        return TemporalExpertLineage(
            clip=self.clip,
            model=self.model,
            layer=layer.name,
            branch=branch,
            device=str(self.device),
            weight_version=str(id(layer.owner)),
            route_identity="token-major-top-k",
        )

    @property
    def prefetch_limit(self) -> int:
        return 0 if self._prefetcher is None else self._prefetcher.max_prefetch

    def prediction_generation(self) -> int:
        """Return the physical cache generation used by prediction state."""
        if self._prefetcher is None:
            raise RuntimeError("Expert weight prefetch is not active.")
        return self._prefetcher.cache.generation()

    def active_lineage(self, layer_name: str) -> TemporalExpertLineage:
        if not self._branch or layer_name not in self._layer_by_name:
            raise RuntimeError("Expert prediction requires an active branch and known layer.")
        return self._lineage(self._layer_by_name[layer_name], self._branch)

    def _consume_counts(self, branch: str) -> None:
        pending = self._pending.pop(branch, None)
        if pending is None:
            return
        step, host, event = pending
        event.synchronize()
        assert self._history is not None
        for index, layer in enumerate(self.layers):
            counts = tuple(int(value) for value in host[index, :int(layer.owner.num_experts)].tolist())
            self._history.observe(self._lineage(layer, branch), step, counts)

    def schedule_predictions(
        self, predictions: dict[TemporalExpertLineage, tuple[tuple[int, int], ...]],
        *, current_layer: str | None = None,
    ) -> int:
        """Schedule physical projections for the active generation and branch."""
        if self._prefetcher is None or self._prefetch_stream is None:
            raise RuntimeError("Expert weight prefetch is not active.")
        if any(lineage.clip != self.clip or lineage.model != self.model
               or lineage.layer not in self._layer_by_name or lineage.device != str(self.device)
               or lineage.branch not in {"cond", "uncond"}
               or (self._branch and lineage.branch != self._branch)
               or lineage != self._lineage(self._layer_by_name[lineage.layer], lineage.branch)
               for lineage in predictions):
            raise ValueError("Expert prediction lineage does not match the active generation.")
        if any(type(expert) is not int or not 0 <= expert < int(self._layer_by_name[lineage.layer].owner.num_experts)
               or type(score) is not int or score < 0
               for lineage, values in predictions.items() for expert, score in values):
            raise ValueError("Expert predictions contain an invalid id or score.")
        projections = tuple(self.layers[0].owner.expert_mlp_spec.tensor_names)

        def key_for(lineage: TemporalExpertLineage, expert: int, projection: str):
            owner = self._layer_by_name[lineage.layer].owner
            return self._prefetcher.cache.key(
                f"{owner._expert_device_cache_namespace}:{projection}", expert, self.device
            )

        def source(lineage: TemporalExpertLineage, expert: int, projection: str):
            return self._physical_sources[(lineage.layer, projection)].physical_pair(projection, expert)

        return self._prefetcher.schedule(
            predictions, projections=projections, key_for=key_for,
            source=source, stream=self._prefetch_stream,
            protected_projections=tuple(
                f"{self._layer_by_name[current_layer].owner._expert_device_cache_namespace}:{name}"
                for name in projections
            ) if current_layer is not None else (),
        )

    def schedule_speculative(self, layer_name: str, experts: tuple[int, ...], window: Any) -> int:
        """Queue budgeted next-layer transfers without replacing temporal demand."""
        from .spec_prefetch import TransferCandidate, TransferWindow, plan_window

        if (not self._branch or self._prefetcher is None or self._prefetch_stream is None
                or self._prefetcher.cache.admission_policy != "oled_temporal"
                or layer_name not in self._layer_by_name or not isinstance(window, TransferWindow)):
            raise RuntimeError("Speculative prefetch requires an active OLED temporal branch.")
        owner = self._layer_by_name[layer_name].owner
        if (not isinstance(experts, tuple) or len(experts) > int(owner.num_experts)
                or len(set(experts)) != len(experts)
                or any(type(expert) is not int or not 0 <= expert < int(owner.num_experts)
                       for expert in experts)):
            raise ValueError("Invalid speculative expert ranking.")
        names = tuple(owner.expert_mlp_spec.tensor_names)
        keys = {}
        sources = {}
        candidates = []
        for expert in experts:
            sizes = []
            for name in names:
                key = self._prefetcher.cache.key(
                    f"{owner._expert_device_cache_namespace}:{name}", expert, self.device
                )
                keys[(expert, name)] = key
                if self._prefetcher.cache.contains(key):
                    sizes.append(0)
                else:
                    pair = self._physical_sources[(layer_name, name)].physical_pair(name, expert)
                    sources[(expert, name)] = pair
                    sizes.append(sum(value.numel() * value.element_size() for value in pair))
            candidates.append(TransferCandidate(expert, tuple(sizes)))
        selected = plan_window(tuple(candidates), window, projection_limit=self.prefetch_limit)
        queued = 0
        for candidate in selected:
            for name, size in zip(names, candidate.sizes):
                if size and self._prefetcher.cache.prefetch(
                    keys[(candidate.expert, name)],
                    lambda pair=sources[(candidate.expert, name)]: pair,
                    device=self.device, stream=self._prefetch_stream,
                ):
                    queued += 1
        return queued

    def begin_branch(self, step: int, branch: str) -> None:
        if self._branch or branch not in {"cond", "uncond"} or type(step) is not int or step < 0:
            raise ValueError("Temporal branch boundaries are invalid or nested.")
        if torch.cuda.current_stream(self.device) != self._compute_stream:
            raise RuntimeError("Temporal expert execution requires one compute stream per generation.")
        self._check_pruning_version()
        self._check_recovery_version()
        self._check_tier_source_versions()
        if self._history is not None:
            self._consume_counts(branch)
            assert self._prefetcher is not None and self._prefetch_stream is not None
            predictions = self._history.predict(
                step=step, branch=branch, layer_order=tuple(self._layer_by_name) if self.lookahead_layers == 2 else None,
            )
            if predictions:
                self.schedule_predictions(predictions)
            self._tables[branch].zero_()
        self._step, self._branch = step, branch
        self._visited.clear()

    def end_branch(self) -> None:
        if not self._branch:
            raise RuntimeError("No temporal branch is active.")
        if torch.cuda.current_stream(self.device) != self._compute_stream:
            raise RuntimeError("Temporal expert execution changed compute streams.")
        if len(self._visited) != len(self.layers):
            raise RuntimeError("Temporal execution requires exactly one visit per expert layer and branch.")
        self._check_pruning_version()
        self._check_recovery_version()
        self._check_tier_source_versions()
        if self._history is not None:
            if self.lookahead_layers == 2:
                self._prefetcher.end_branch()
            branch = self._branch
            host = self._hosts[branch]
            host.copy_(self._tables[branch], non_blocking=True)
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.device))
            self._pending[branch] = (self._step, host, event)
        self._branch = ""

    def execute(self, owner: Any, tokens: torch.Tensor, scores: torch.Tensor,
                indices: torch.Tensor) -> torch.Tensor | None:
        index = self._indices.get(id(owner))
        if index is None or not self._branch or index in self._visited:
            raise RuntimeError("Unexpected temporal expert visit outside the active branch.")
        if self._tier_source_versions:
            self._check_tier_source_versions(self.layers[index].name)
        if self._recovery_worker is not None and owner._expert_device_cache is not self._prefetcher.cache:
            raise RuntimeError("Expert cache binding changed during recovery.")
        if torch.is_grad_enabled():
            raise RuntimeError("Temporal expert execution is inference-only.")
        if torch.cuda.current_stream(self.device) != self._compute_stream:
            raise RuntimeError("Temporal expert execution changed compute streams.")
        if tokens.device != self.device or tokens.dtype != torch.bfloat16:
            raise ValueError("Temporal expert execution requires BF16 tokens on its configured CUDA device.")
        if (tokens.ndim != 2 or indices.ndim != 2 or scores.shape != indices.shape
                or indices.shape[0] != tokens.shape[0] or indices.shape[1] < 1):
            raise ValueError("Temporal execution requires matching token-major route tensors.")
        if self.lookahead_layers == 2:
            if index != len(self._visited):
                raise RuntimeError("Two-layer prediction requires sequential layer visits.")
            current = self.layers[index].name
            predictions = self._history.predict(
                step=self._step, branch=self._branch, current_layer=current, layer_order=tuple(self._layer_by_name),
            )
            self.schedule_predictions(predictions, current_layer=current)
        self._visited.add(index)
        retained = None
        if self._pruner is not None:
            retained = self._pruner.observe(
                self.layers[index].name, self._branch, self._step, indices, int(owner.num_experts)
            )
        plan = None
        if self._feature_cache is not None or self._recovery_worker is not None:
            from mirai.core.models.compressed_weights.execution.dispatch_preprocess import build_dispatch_plan

            plan = build_dispatch_plan(indices, scores, int(owner.num_experts), backend="counting_sort")
        if self._history is not None:
            counts = self._tables[self._branch][index, :int(owner.num_experts)]
            if plan is not None:
                counts.copy_(plan.counts)
            else:
                flat = indices.reshape(-1).to(torch.int64)
                counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=counts.dtype))
        if self._feature_cache is None and self._recovery_worker is None:
            if retained is not None:
                from .dynamic_expert_folding import run_pruned_reference

                return run_pruned_reference(owner, tokens, scores, indices, retained)
            return None
        assert plan is not None
        from mirai.core.models.compressed_weights.execution.temporal import PackedTemporalExpertExecutor

        top_k = int(indices.shape[1])
        canonical_inputs = tokens.repeat_interleave(top_k, dim=0)
        executor = PackedTemporalExpertExecutor(
            owner, plan,
            host_sources=({
                key: self._host_sources[(self.layers[index].name, key)]
                for key in owner.expert_mlp_spec.tensor_names
            } if self._prefetcher is not None else None),
            cpu_max_misses=self._cpu_max_misses,
        )
        if self._recovery_worker is not None:
            from .expert_miss_surrogate import RecoveryRequest, compute_recovery_misses

            self._recovery_visit += 1
            generation, _keys = self._prefetcher.cache.availability_snapshot()
            request = RecoveryRequest(self.clip, generation, self.layers[index].name,
                                      self._branch, self._step, self._recovery_visit)
            features = compute_recovery_misses(
                executor=executor, inputs=canonical_inputs, expert_ids=indices.reshape(-1),
                layer=self._recovery_bundle.layers[self.layers[index].name], request=request,
                worker=self._recovery_worker,
            )
            return (features.reshape(tokens.shape[0], top_k, features.shape[1]).float()
                    * scores.float().unsqueeze(-1)).sum(dim=1).to(tokens.dtype)
        assert self._feature_cache is not None
        features = self._feature_cache.execute(
            self._lineage(self.layers[index], self._branch), step=self._step,
            inputs=canonical_inputs, expert_ids=indices.reshape(-1),
            executor=executor,
        )
        return (features.reshape(tokens.shape[0], top_k, features.shape[1]).float()
                * scores.float().unsqueeze(-1)).sum(dim=1).to(tokens.dtype)

    def close(self) -> None:
        try:
            try:
                if self._recovery_worker is not None:
                    self._recovery_worker.close()
            finally:
                with ExitStack() as cleanup:
                    if self._prefetcher is not None:
                        cleanup.callback(self._prefetcher.cache.clear)
                        cleanup.callback(self._prefetcher.end_branch)
                    for _step, _host, event in self._pending.values():
                        event.synchronize()
                    self._pending.clear()
        finally:
            if self._feature_cache is not None:
                self._feature_cache.reset(self.clip)
            self._planner.release(self._route_reservation)
            self._planner.release(self._pruning_reservation)


__all__ = ["TemporalExpertLayer", "TemporalExpertLineage", "TemporalExpertRun", "TemporalRouteHistory", "TemporalWeightPrefetcher", "rank_temporal_weight_requests"]
