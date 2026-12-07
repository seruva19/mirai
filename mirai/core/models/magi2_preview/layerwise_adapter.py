"""MAGI-2 adapter for layer-wise microbatch gradient accumulation."""

from __future__ import annotations

import sys
from collections import defaultdict, deque
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch

from mirai.core.training.objectives.engine import compute_training_loss
from mirai.core.training.objectives.flow_loss import apply_noise_offset
from mirai.core.training.runtime.layerwise_microbatch import RoutingRecord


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


class _PreparedStrategyProxy:
    """Reuse already-prepared TrainingInputs during Phase E loss computation."""

    def __init__(self, strategy: Any, prepared_inputs: Any) -> None:
        self._strategy = strategy
        self._prepared_inputs = prepared_inputs

    def prepare_inputs(self, **_kwargs: Any) -> Any:
        return self._prepared_inputs

    def __getattr__(self, name: str) -> Any:
        return getattr(self._strategy, name)


class Magi2LayerwiseAdapter:
    """LayerwiseMicrobatchAdapter implementation for Magi2PreviewPipeline."""

    def __init__(self, pipeline: Any, trainer: Any) -> None:
        self.pipeline = pipeline
        self.trainer = trainer
        self._scoped_weight_borrow = bool(
            getattr(getattr(trainer.config, "training", None), "layerwise_scoped_weight_borrow", False)
        )
        self._prologue_states: dict[int, deque[_Magi2PrologueState]] = defaultdict(deque)
        self._layer_devices: dict[int, torch.device] = {}
        self._packed_prefetches: dict[int, list[tuple[Any, Any]]] = defaultdict(list)
        self.prologue_device = next(pipeline.transformer.pre_adapter.parameters(), torch.empty(0)).device
        self._loss_config = trainer.config
        if float(trainer.config.training.noise_offset) != 0.0:
            self._loss_config = copy(trainer.config)
            self._loss_config.training = copy(trainer.config.training)
            self._loss_config.training.noise_offset = 0.0

    def num_layers(self) -> int:
        return len(self.pipeline.transformer.block.layers)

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
                int(self.pipeline.options.audio_tokens), int(latents.shape[2])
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
        captured: dict[Any, torch.Tensor] = {}
        saved_observers: list[tuple[Any, Any]] = []
        saved_replays: list[tuple[Any, Any]] = []
        saved_logits_observers: list[tuple[Any, Any]] = []
        collapse = getattr(self.pipeline, "_routing_collapse", None)
        observer = collapse.observer if collapse is not None else None
        silence = observer is not None and observer.enabled and not record_routing
        if silence:
            observer.set_enabled(False)
        try:
            if record_routing and moe_modules:
                for mod in moe_modules:
                    prev_obs = getattr(mod, "_mirai_expert_selection_observer", None)
                    saved_observers.append((mod, prev_obs))

                    def _capture(indices: torch.Tensor, _prev: Any = prev_obs, module: Any = mod) -> None:
                        if module in captured:
                            raise RuntimeError("Layer-wise MAGI-2 requires one routing decision per MoE module.")
                        captured[module] = indices.detach().to(device="cpu", dtype=torch.int32, copy=True)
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

            with layerwise_training_math():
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
                idx_t = captured.get(mod)
                if idx_t is None:
                    if mod.has_real_moe_heads:
                        raise RuntimeError(f"No routing decision was captured for MAGI-2 layer {layer_idx}.")
                    continue
                head_offsets = torch.arange(idx_t.shape[0], dtype=torch.long) * mod.num_experts
                flat_ids = (idx_t + head_offsets[:, None, None]).unique()
                aliases = getattr(mod, "_mirai_expert_alias_indices", None)
                if aliases is not None:
                    flat_ids = aliases.detach().cpu().index_select(0, flat_ids)
                experts.update(flat_ids.tolist())
                module_indices.append(mod_idx)
                indices.append(idx_t)
            rec = RoutingRecord(
                layer_idx=layer_idx,
                microbatch_idx=0,
                expert_indices=tuple(indices),
                union_experts=frozenset(experts),
                aux=tuple(module_indices),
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
    def enter_layer_residency(
        self, layer_idx: int, active_experts: frozenset[int] | None = None
    ) -> Iterator[None]:
        manager = getattr(self.pipeline, "_block_swap_manager", None)
        scope = nullcontext() if manager is None else manager.hold_layer_residency(layer_idx)
        try:
            with scope:
                yield
        finally:
            try:
                self._release_packed_prefetches(layer_idx)
            finally:
                self._release_overlap_scopes()
        if self._scoped_weight_borrow:
            self._assert_no_arena_leaks(f"layerwise.layer_{layer_idx}")

    def _assert_no_arena_leaks(self, context: str) -> None:
        for name, store in getattr(self.pipeline, "_expert_stores", {}).items():
            reader = getattr(store, "_packed_range_reader", None)
            active_leases = getattr(reader, "active_cuda_arena_leases", None)
            if active_leases is not None and (count := active_leases()):
                raise RuntimeError(f"{context}: {name} has {count} outstanding CUDA arena leases.")

    def prefetch_layer(
        self, layer_idx: int, active_experts: frozenset[int] | None = None
    ) -> None:
        from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import packed_prefetch_identity
        from mirai.core.models.magi2_preview.quantized_experts import (
            MAGI2_FUSED_GATE_UP, MAGI2_NF4_GROUP_FIELDS, Magi2PackedExpertStore,
        )

        manager = getattr(self.pipeline, "_block_swap_manager", None)
        if manager is not None:
            manager.prefetch_block(layer_idx)
        if not active_experts:
            return
        layer_prefix = f"block.layers.{layer_idx}."
        device = self._layer_devices.get(layer_idx, self.prologue_device)
        indices = sorted(active_experts)
        for name, store in self.pipeline._expert_stores.items():
            if not name.startswith(layer_prefix) or not store.packed_prefetch_enabled:
                continue
            group_ids = [index for index in indices if index < store.num_groups]
            if not group_ids:
                continue
            view = store._packed_range_reader
            reader = getattr(view, "reader", view)
            prefix = getattr(view, "prefix", "")
            ring = getattr(reader, "_prefetch", None)
            keys = (MAGI2_FUSED_GATE_UP, "W_down") if store.has_fused_gate_up else ("W_gate", "W_up", "W_down")
            if isinstance(store, Magi2PackedExpertStore):
                fields = [buf_name for key in keys for buf_name in store._buffer_names(key)]
            elif store.quant_format == "nf4":
                fields = [f"{key}_{suffix}" for key in keys for suffix in MAGI2_NF4_GROUP_FIELDS]
            else:
                continue
            for field_name in fields:
                if view.prefetch_slices_to_device(field_name, group_ids, device=device) and ring is not None:
                    identity = packed_prefetch_identity(prefix + field_name, group_ids, device=device, dtype=None)
                    self._packed_prefetches[layer_idx].append((ring, identity))

    def _release_packed_prefetches(self, layer_idx: int) -> None:
        with ExitStack() as cleanup:
            for ring, identity in self._packed_prefetches.pop(layer_idx, ()):
                cleanup.callback(self._discard_packed_prefetch, ring, identity)

    @staticmethod
    def _discard_packed_prefetch(ring: Any, identity: Any) -> None:
        # A union request may not match any one microbatch's read identity.
        with ring._lock:
            if identity not in ring._entries:
                return
        _, transfer = ring.take(identity)
        if callable(release := getattr(transfer, "release", None)):
            release()

    def _release_overlap_scopes(self) -> None:
        scopes = getattr(self.pipeline, "_active_overlap_scopes", None)
        while scopes:
            scopes.pop().__exit__(None, None, None)

    def release_step_leases(self) -> None:
        self._prologue_states.clear()
        self._layer_devices.clear()
        collapse = getattr(self.pipeline, "_routing_collapse", None)
        if collapse is not None:
            collapse.observer.clear()
        with ExitStack() as cleanup:
            cleanup.callback(self._release_overlap_scopes)
            if getattr(self.pipeline, "_block_swap_manager", None) is not None:
                cleanup.callback(self.pipeline.flush_runtime_offloads)
            for layer_idx in tuple(self._packed_prefetches):
                cleanup.callback(self._release_packed_prefetches, layer_idx)
        if self._scoped_weight_borrow and sys.exc_info()[0] is None:
            self._assert_no_arena_leaks("layerwise.release_step_leases")
