"""Speculative host reads for future MAGI-2 routed expert layers."""

from __future__ import annotations

import torch

from .quantized_experts import (
    MAGI2_NF4_GROUP_FIELDS,
    Magi2PackedExpertStore,
    magi2_expert_store,
)


def _warm_residual_experts(hidden, streams, future_layers, max_experts):
    if hidden.shape[0] == 0:
        return
    stride = max(1, (hidden.shape[0] + 31) // 32)
    sampled = hidden[::stride].reshape(-1, streams, hidden.shape[-1] // streams)
    residual = sampled.mean(dim=1)
    requests = {}
    reader = None
    for layer in future_layers:
        experts = getattr(layer.mlp, "moe_mlp", None)
        if experts is None or experts.router.expert_bias.device != hidden.device:
            continue
        store = magi2_expert_store(experts)
        view = getattr(store, "_packed_range_reader", None)
        if view is None:
            continue
        if reader is not None and reader is not view.reader:
            raise RuntimeError("MAGI-2 expert lookahead requires a shared range reader.")
        reader = view.reader
        _, indices = experts._route(residual.reshape(-1, experts.num_heads, experts.d_head), observe=False)
        heads = torch.arange(indices.shape[0], device=indices.device)[:, None, None]
        groups = (indices + heads * experts.num_experts).flatten()
        aliases = getattr(experts, "_mirai_expert_alias_indices", None)
        if aliases is not None:
            groups = aliases.to(groups.device).index_select(0, groups)
        ids, counts = groups.unique(sorted=True, return_counts=True)
        ids = ids[counts.argsort(descending=True, stable=True)[:max_experts]]
        keys = tuple(view)
        if not isinstance(store, Magi2PackedExpertStore):
            keys = tuple(key for key in keys if key.endswith(tuple(f"_{suffix}" for suffix in MAGI2_NF4_GROUP_FIELDS)))
        requests.update({view.prefix + key: ids for key in keys})
    if reader is not None:
        async_ids = getattr(reader, "warm_expert_cache_async_ids", None)
        if async_ids is not None:
            async_ids(requests)
        else:
            reader.warm_expert_cache({
                key: tuple(int(value) for value in ids.cpu().tolist())
                for key, ids in requests.items()
            })


def attach_magi2_expert_lookahead(transformer, *, depth: int, max_experts: int):
    layers = tuple(transformer.block.layers)

    @torch.no_grad()
    def prefetch(index, hidden):
        future = layers[index + 1:index + 1 + depth]
        if future:
            _warm_residual_experts(hidden, layers[index].config_mhc.num_stream, future, max_experts)

    if getattr(transformer.block, "_mirai_expert_lookahead", None) is not None:
        raise RuntimeError("Expert lookahead already attached.")
    transformer.block._mirai_expert_lookahead = prefetch


def _flatten_magi2_expert_ids(experts, indices, *, unique=True):
    heads = torch.arange(indices.shape[0], device=indices.device)[:, None, None]
    groups = (indices + heads * experts.num_experts).flatten()
    aliases = getattr(experts, "_mirai_expert_alias_indices", None)
    if aliases is not None:
        groups = aliases.to(groups.device).index_select(0, groups)
    return torch.unique(groups, sorted=True) if unique else groups


def _bounded_head_ids(ids: tuple[int, ...], width: int, limit: int) -> tuple[int, ...]:
    """Share a bounded warm-up across active physical heads in storage order."""
    if len(ids) <= limit:
        return ids
    by_head: dict[int, list[int]] = {}
    for group in ids:
        by_head.setdefault(group // width, []).append(group)
    remaining = limit
    selected = []
    for count, groups in enumerate(sorted(by_head.values(), key=len)):
        heads_left = len(by_head) - count
        take = min(len(groups), (remaining + heads_left - 1) // heads_left)
        selected.extend(groups[:take])
        remaining -= take
        if not remaining:
            break
    return tuple(sorted(selected))


def _stream_sample(hidden, streams):
    stride = max(1, (hidden.shape[0] + 31) // 32)
    sampled = hidden[::stride].reshape(-1, streams, hidden.shape[-1] // streams)
    return sampled.mean(dim=1), stride


@torch.no_grad()
def _sample_context(dispatcher, coords, modalities, timesteps, offsets):
    """Map a stratified probe sample to native router rows and per-clip coordinates."""
    perm = dispatcher.permute_mapping
    if perm.numel() != coords.shape[0] or len(dispatcher.group_size_cpu) != 3:
        raise ValueError("Contextual lookahead requires the full MAGI-2 token layout.")
    rows = []
    start = 0
    for size, limit in zip(dispatcher.group_size_cpu, (24, 4, 4), strict=True):
        count = min(limit, size)
        if count:
            rows.extend(start + (2 * i + 1) * size // (2 * count) for i in range(count))
        start += size
    selected = torch.tensor(rows, device=perm.device, dtype=torch.long)
    original = perm.index_select(0, selected)
    ends = offsets[1:timesteps.numel() + 1].long().contiguous()
    if offsets.numel() > timesteps.numel() + 1:
        # A trailing alignment sequence has no diffusion timestep. Redirect
        # those samples to real tokens before gathering either side of the probe.
        original = original.remainder(ends[-1])
        selected = dispatcher.inv_permute_mapping.index_select(0, original)
    clips = torch.bucketize(original, ends, right=True)
    time = timesteps.flatten().float().index_select(0, clips).unsqueeze(1)
    grid = coords.index_select(0, original).float()
    spatial = grid[:, :3] / grid[:, 3:6].clamp_min(1)
    kinds = modalities.index_select(0, original)[:, None] == torch.arange(4, device=perm.device)
    return selected, torch.cat((time, kinds.float(), spatial), dim=1)


class Magi2TrainingPrefetchRuntime:
    """Family adapter for the model-agnostic packed-stream training prefetchers."""

    def __init__(self, transformer, *, oracle_depth: int, timestep_bins: int, online_rank: int,
                 oracle_bytes: int = 0, contextual: bool = False, grouter: bool = False) -> None:
        from mirai.core.moe.runtime.training_prefetch import (
            BackwardExpertOraclePrefetcher,
            OnlineLookaheadRouterProbe,
            TimestepExpertWarmupPlanner,
        )

        if getattr(transformer.block, "_mirai_training_prefetch", None) is not None:
            raise RuntimeError("Training prefetch already attached.")
        if grouter and (online_rank or getattr(transformer.block, "_mirai_expert_lookahead", None) is not None):
            raise ValueError("GRouter conflicts with another lookahead predictor.")
        self.layers = tuple(transformer.block.layers)
        self.transformer = transformer
        self.oracle_depth = int(oracle_depth)
        self.timestep_bins = int(timestep_bins)
        self.online_rank = int(online_rank)
        if contextual and not self.online_rank:
            raise ValueError("Contextual lookahead requires a positive online rank.")
        self.contextual = contextual
        self._metadata = self._context = self._context_hook = None
        self.reader = None
        experts_by_layer = []
        for block_index, layer in enumerate(self.layers):
            experts = getattr(layer.mlp, "moe_mlp", None)
            if experts is None:
                continue
            store = magi2_expert_store(experts)
            view = getattr(store, "_packed_range_reader", None)
            if view is None:
                continue
            if self.reader is not None and self.reader is not view.reader:
                raise RuntimeError("MAGI-2 training prefetch requires a shared packed range reader.")
            self.reader = view.reader
            experts_by_layer.append((block_index, len(experts_by_layer), experts, view))
        if self.reader is None:
            raise ValueError("MAGI-2 training prefetch requires packed range-backed expert stores.")
        self.grouter = None
        self._steps = 0
        if grouter:
            from mirai.core.moe.routing.grouter_prefetch import GRouterPrefetchPredictor

            dimensions = {(e.num_heads, e.num_experts, e.topk) for _, _, e, _ in experts_by_layer}
            if len(experts_by_layer) < 2 or len(dimensions) != 1:
                raise ValueError("GRouter requires multiple routed layers with matching dimensions.")
            heads, width, k = dimensions.pop()
            self.grouter = GRouterPrefetchPredictor(num_heads=heads, num_experts=width, top_k=k)
            self._routed_layers = experts_by_layer
        self.oracle = (
            BackwardExpertOraclePrefetcher(
                self.reader, depth=oracle_depth, budget_bytes=oracle_bytes,
                max_experts_per_layer=None if oracle_bytes else 64,
            )
            if oracle_depth else None
        )
        self.planner = TimestepExpertWarmupPlanner(num_bins=timestep_bins) if timestep_bins else None
        self.probes = {}
        self._captured: dict[str, tuple[int, ...]] = {}
        self._early_inputs: dict[int, tuple[torch.Tensor, int | torch.Tensor]] = {}
        self._target_logits = {}
        self._wrapped = []
        self._step_active = False
        for block_index, moe_index, experts, view in experts_by_layer:
            if self.online_rank:
                mlp_config = getattr(self.layers[block_index].mlp, "config", None)
                residual_width = int(getattr(mlp_config, "hidden_size", experts.num_heads * experts.d_head))
                self.probes[block_index] = OnlineLookaheadRouterProbe(
                    residual_width + (8 if contextual else 0),
                    experts.num_experts,
                    rank=online_rank,
                    num_heads=experts.num_heads,
                    generator=torch.Generator().manual_seed(block_index),
                )
            original_route = experts._route
            had_prev_observer = hasattr(experts, "_mirai_router_logits_observer")
            prev_observer = getattr(experts, "_mirai_router_logits_observer", None)

            def route(x_heads, *, observe=True, _original=original_route, _block=block_index,
                      _moe=moe_index, _experts=experts, _view=view):
                result = _original(x_heads, observe=observe)
                if observe and self._step_active:
                    self._capture_route(_block, _moe, _experts, _view, result[1])
                return result

            def observe_logits(logits, _block=block_index, _experts=experts, _prev=prev_observer):
                if _prev is not None:
                    _prev(logits)
                if self._step_active and self.grouter is not None:
                    self._target_logits[_block] = logits.detach()
                if self._step_active and self.online_rank and torch.is_grad_enabled() and _experts.training:
                    self._target_logits[_block] = logits.detach()

            experts._route = route
            experts._mirai_router_logits_observer = observe_logits
            if self.oracle is not None:
                self.oracle.register_layer(moe_index, experts)
            self._wrapped.append((experts, original_route, had_prev_observer, prev_observer))

        self._had_prev_lookahead = hasattr(transformer.block, "_mirai_expert_lookahead")
        self._prev_lookahead = getattr(transformer.block, "_mirai_expert_lookahead", None)
        previous = self._prev_lookahead

        def observe_input(index, hidden):
            if previous is not None:
                previous(index, hidden)
            if self._step_active:
                self.observe_layer_input(index, hidden)

        transformer.block._mirai_training_prefetch = self
        transformer.block._mirai_expert_lookahead = observe_input
        if contextual:
            self._context_hook = transformer.block.register_forward_pre_hook(self._bind_context)

    def _bind_context(self, module, args):
        if self._step_active and self._metadata is not None:
            self._context = _sample_context(args[3], *self._metadata)
            self._metadata = None

    def observe_layer_input(self, index: int, hidden) -> None:
        if self._step_active:
            self.forecast(index, hidden, self._context, self._early_inputs)

    def forecast(self, index, hidden, sampled_context, early_inputs):
        if not self.online_rank or hidden.shape[0] == 0 or index + 1 >= len(self.layers):
            return
        streams = self.layers[index].config_mhc.num_stream
        if self.contextual:
            if sampled_context is None:
                return
            stride, context = sampled_context
            residual = hidden.detach().index_select(0, stride).reshape(len(stride), streams, -1).mean(dim=1)
            sample = torch.cat((residual.float(), context), dim=1)
        else:
            sample, stride = _stream_sample(hidden.detach(), streams)
        target_layer = int(index) + 1
        experts = getattr(self.layers[target_layer].mlp, "moe_mlp", None)
        probe = self.probes.get(target_layer)
        if experts is None or probe is None or sample.shape[-1] != probe.d_model:
            return
        early_inputs[target_layer] = (sample, stride)
        if not probe.has_updates:
            return
        store = magi2_expert_store(experts)
        view = getattr(store, "_packed_range_reader", None)
        if view is None:
            return
        predicted = probe.predict_top_k(sample, min(8, experts.num_experts))
        if probe.num_heads == 1:
            predicted = predicted.unsqueeze(1)
        self._warm_prediction(experts, view, store, predicted)

    def _warm_prediction(self, experts, view, store, predicted):
        # _flatten_magi2_expert_ids expects [num_heads, tokens, k], matching CoreMultiHeadMoE._route.
        async_ids = getattr(self.reader, "warm_expert_cache_async_ids", None)
        # CUDA unique would synchronize to determine the output size. The
        # reader already deduplicates staged IDs once on its host worker.
        stage = predicted.is_cuda and async_ids is not None
        groups = _flatten_magi2_expert_ids(experts, predicted.permute(1, 0, 2), unique=not stage)
        if stage:
            async_ids(dict.fromkeys(self._requests_for_ids(view, store, ()), groups))
        else:
            self.reader.warm_expert_cache(self._requests_for_ids(view, store, groups.tolist()))

    @torch.no_grad()
    def _forecast_next(self, block_index, index, indices):
        logits = self._target_logits.pop(block_index)
        held_out = self._steps % 5 == 0
        stride = 1 if held_out else max(1, (logits.shape[1] + 31) // 32)
        if index:
            self.grouter.observe(index, indices[:, ::stride].transpose(0, 1), held_out=held_out)
        if index + 1 < len(self._routed_layers):
            _, _, future, view = self._routed_layers[index + 1]
            predicted = self.grouter.predict(index, logits[:, ::stride].transpose(0, 1))
            self._warm_prediction(future, view, magi2_expert_store(future), predicted)

    def _capture_route(self, block_index, moe_index, experts, view, indices) -> None:
        if self.grouter is not None:
            self._forecast_next(block_index, moe_index, indices)
        if self.oracle is not None or self.planner is not None:
            groups = _flatten_magi2_expert_ids(experts, indices.detach())
            ids = tuple(groups.tolist())
            store = magi2_expert_store(experts)
            if self.planner is not None:
                self._captured.update(self._requests_for_ids(view, store, ids))
            if self.oracle is not None:
                selected = ids if self.oracle.budget_bytes else _bounded_head_ids(ids, experts.num_experts, 64)
                self.oracle.record(moe_index, self._requests_for_ids(view, store, selected))
        probe = self.probes.get(block_index)
        if probe is None or not torch.is_grad_enabled() or not experts.training:
            self._target_logits.pop(block_index, None)
            self._early_inputs.pop(block_index, None)
            return
        target = self._target_logits.pop(block_index, None)
        early_pair = self._early_inputs.pop(block_index, None)
        if target is None or early_pair is None:
            return
        self.update_probe(block_index, early_pair, target)

    def update_probe(self, block_index, early_pair, target):
        probe = self.probes[block_index]
        early, stride = early_pair
        target_rows = target.detach().permute(1, 0, 2)
        target_rows = target_rows.index_select(0, stride) if self.contextual else target_rows[::stride]
        if probe.num_heads == 1:
            target_rows = target_rows.squeeze(1)
        if early.shape[0] > 0 and early.shape[0] == target_rows.shape[0]:
            probe.observe_and_update(early, target_rows, defer_loss=True)

    @staticmethod
    def _requests_for_ids(view, store, ids):
        keys = tuple(view)
        if not isinstance(store, Magi2PackedExpertStore):
            keys = tuple(
                key for key in keys if key.endswith(tuple(f"_{suffix}" for suffix in MAGI2_NF4_GROUP_FIELDS))
            )
        return {view.prefix + key: tuple(ids) for key in keys}

    def begin_step(self, timestep_bin: int | None, *, metadata=None) -> None:
        if self.contextual and metadata is None:
            raise ValueError("Contextual lookahead requires packed training metadata.")
        self._metadata = metadata
        self._context = None
        if self.grouter is not None:
            self.grouter.reset_pending()
            self._steps += 1
        self._step_active = True
        if self.oracle is not None:
            self.oracle.reset()
        self._captured.clear()
        self._early_inputs.clear()
        self._target_logits.clear()
        if self.planner is not None and timestep_bin is not None:
            self.planner.warm(self.reader, timestep_bin)

    def finish_step(self, timestep_bin: int | None) -> None:
        self._step_active = False
        self._metadata = self._context = None
        self._early_inputs.clear()
        self._target_logits.clear()
        if self.planner is not None and timestep_bin is not None and self._captured:
            self.planner.record(timestep_bin, self._captured)

    def detach(self) -> None:
        self._step_active = False
        self._metadata = self._context = None
        if self._context_hook is not None:
            self._context_hook.remove()
            self._context_hook = None
        if self.oracle is not None:
            self.oracle.detach()
        self._captured.clear()
        self._early_inputs.clear()
        self._target_logits.clear()
        if self._had_prev_lookahead:
            self.transformer.block._mirai_expert_lookahead = self._prev_lookahead
        elif hasattr(self.transformer.block, "_mirai_expert_lookahead"):
            delattr(self.transformer.block, "_mirai_expert_lookahead")
        for experts, original, had_prev_observer, prev_observer in self._wrapped:
            experts._route = original
            if had_prev_observer:
                experts._mirai_router_logits_observer = prev_observer
            elif hasattr(experts, "_mirai_router_logits_observer"):
                delattr(experts, "_mirai_router_logits_observer")
        if getattr(self.transformer.block, "_mirai_training_prefetch", None) is self:
            del self.transformer.block._mirai_training_prefetch
        self._wrapped.clear()

    def snapshot(self) -> dict[str, object]:
        return {
            **({"grouter": self.grouter.calibration.metrics()} if self.grouter is not None else {}),
            "oracle": {} if self.oracle is None else self.oracle.snapshot(),
            "timestep": {} if self.planner is None else self.planner.snapshot(),
            "online": {index: probe.snapshot() for index, probe in self.probes.items()},
        }


def attach_magi2_training_prefetch(
    transformer, *, oracle_depth: int = 0, timestep_bins: int = 0, online_rank: int = 0, oracle_bytes: int = 0,
    contextual: bool = False, grouter: bool = False,
) -> Magi2TrainingPrefetchRuntime:
    return Magi2TrainingPrefetchRuntime(
        transformer, oracle_depth=oracle_depth, timestep_bins=timestep_bins, online_rank=online_rank,
        oracle_bytes=oracle_bytes, contextual=contextual, grouter=grouter,
    )


class ResidualExpertLookaheadCorrector(torch.nn.Module):
    """Sparse-only residual corrector: (h_L @ W^T) + alpha * MLP(h_L)."""

    def __init__(
        self,
        in_features: int,
        num_experts: int,
        *,
        hidden_dim: int = 64,
        alpha: float = 0.0,
        max_active_expert_ratio: float = 0.35,
        refresh_interval: int = 8,
        near_zero_init: bool = False,
    ) -> None:
        super().__init__()
        if type(in_features) is not int or in_features < 1 or type(num_experts) is not int or num_experts < 1:
            raise ValueError("in_features and num_experts must be positive integers.")
        if type(hidden_dim) is not int or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer.")
        if not 0.0 < float(max_active_expert_ratio) <= 1.0:
            raise ValueError("max_active_expert_ratio must be in (0, 1].")
        if type(refresh_interval) is not int or refresh_interval < 1:
            raise ValueError("refresh_interval must be a positive integer.")
        self.in_features = in_features
        self.num_experts = num_experts
        self.alpha = float(alpha)
        self.max_active_expert_ratio = float(max_active_expert_ratio)
        self.refresh_interval = refresh_interval
        self.linear = torch.nn.Linear(in_features, num_experts, bias=False)
        self.fc1 = torch.nn.Linear(in_features, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, num_experts)
        if near_zero_init:
            with torch.no_grad():
                self.fc2.weight.mul_(0.05)
                self.fc2.bias.zero_()
        self.dense_batch_skips: int = 0
        self._step_count: int = 0
        self._cached_eviction_scores: torch.Tensor | None = None

    def should_suppress_prefetch(self, active_expert_ids: torch.Tensor) -> bool:
        """Suppress speculative lookahead when active expert ratio exceeds threshold."""
        if active_expert_ids.numel() == 0:
            return False
        unique_active = int(torch.unique(active_expert_ids).numel())
        ratio = unique_active / float(self.num_experts)
        if ratio > self.max_active_expert_ratio:
            self.dense_batch_skips += 1
            return True
        return False

    def forward(self, hidden: torch.Tensor, *, alpha_override: float | None = None) -> torch.Tensor:
        base = self.linear(hidden)
        scale = self.alpha if alpha_override is None else float(alpha_override)
        if scale == 0.0:
            return base
        return base + scale * self.fc2(torch.nn.functional.gelu(self.fc1(hidden)))

    def loss(
        self,
        logits: torch.Tensor,
        target_logits: torch.Tensor,
        target_mask: torch.Tensor,
        *,
        bce_weight: float = 1.0,
        pos_weight: float = 2.0,
    ) -> torch.Tensor:
        """Combined KL + WeightedBCE objective for residual lookahead fitting."""
        log_p = torch.nn.functional.log_softmax(logits.float(), dim=-1)
        q = torch.nn.functional.softmax(target_logits.float(), dim=-1)
        kl = torch.nn.functional.kl_div(log_p, q, reduction="batchmean")
        pw = torch.tensor(float(pos_weight), device=logits.device, dtype=torch.float32)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits.float(), target_mask.float(), pos_weight=pw
        )
        return kl + float(bce_weight) * bce

    def refresh_eviction_scores(self, logits: torch.Tensor) -> torch.Tensor:
        """Amortize eviction score recomputation over refresh_interval calls."""
        if self._cached_eviction_scores is None or (self._step_count % self.refresh_interval) == 0:
            self._cached_eviction_scores = logits.detach().float().mean(dim=0)
        self._step_count += 1
        return self._cached_eviction_scores
