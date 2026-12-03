"""Paired native MAGI-2 forwards for SAGE training."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Callable, Mapping

import torch
from torch import nn

from mirai.core.models.magi2_preview.sage_alignment import (
    Magi2SagePackedWrite,
    pair_magi2_sage_media_writes,
)
from mirai.core.training.policies.sage_cfg_alignment import sage_alignment_loss
from mirai.core.training.strategies.base import TrainingInputs
from mirai.vendors.magi2_preview.infra.distributed import psm
from mirai.vendors.magi2_preview.model import magi2_preview as native
from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy


def _process_rng_state(device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return torch.get_rng_state(), cuda


def _set_process_rng_state(
    state: tuple[torch.Tensor, torch.Tensor | None], device: torch.device
) -> None:
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


class Magi2SageRuntime:
    """Use native media-token identity with the release model's null context."""

    def __init__(self, pipeline: Any, *, config: Any, split_factor: int, epsilon: float):
        if config is None:
            raise ValueError("MAGI-2 SAGE requires the training configuration.")
        self.pipeline = pipeline
        self.config = config
        self.split_factor = split_factor
        self.epsilon = epsilon
        self._projection_generator = torch.Generator(device="cpu")
        self._projection_generator.manual_seed((int(config.training.seed) ^ 0x53414745) % (2**63))
        self._running = False
        self._validate_config()

    def _validate_config(self) -> None:
        training, memory, params, adapter = (
            self.config.training, self.config.memory, self.config.model.params, self.config.adapter
        )
        if (str(adapter.type).strip().lower() != "lora"
                or str(adapter.target_preset).strip().lower() not in {"attn_only", "attn_router"}):
            raise ValueError(
                "MAGI-2 SAGE requires attention or attention/router LoRA; routed-expert LoRA "
                "requires packed expert stores, whose paired execution is not supported."
            )
        if (bool(training.activation_compression) or bool(training.activation_cpu_offload)
                or bool(training.lazy_sparse_attention_backward)
                or str(training.fp4_training_recipe).strip().lower() != "off"):
            raise ValueError("MAGI-2 SAGE requires ordinary activation and backward execution.")
        if (str(memory.frozen_weight_quantization).strip().lower() != "none"
                or bool(memory.quantize_experts_on_load)
                or bool(memory.frozen_weight_packed_state_path)
                or str(memory.moe_kernel_backend).strip().lower() not in {"auto", "torch"}
                or str(memory.moe_expert_autograd).strip().lower() != "standard"
                or str(memory.hardware_policy).strip().lower() != "disabled"):
            raise ValueError("MAGI-2 SAGE requires resident dense native expert execution.")
        if (float(params.expert_subset_fraction) != 1.0
                or str(params.moe_routing_mode).strip().lower() != "token_choice"
                or str(params.cache_aware_routing_mode).strip().lower() != "off"):
            raise ValueError("MAGI-2 SAGE requires stable native routing.")

    def _validate_runtime(self, inputs: TrainingInputs) -> tuple[tuple[str, nn.Module], ...]:
        self._validate_config()
        pipeline = self.pipeline
        model = pipeline.transformer
        if (not isinstance(inputs, TrainingInputs) or inputs.extra_forward_kwargs
                or inputs.loss_mask is not None):
            raise ValueError("MAGI-2 SAGE requires unmasked text-to-video inputs without extra conditioning.")
        latents = inputs.noisy_latents
        if (not isinstance(latents, torch.Tensor) or latents.ndim != 5
                or latents.shape[0] < 1 or latents.shape[1] != 48):
            raise ValueError("MAGI-2 SAGE requires native five-dimensional video latents.")
        if (not isinstance(inputs.timestep, torch.Tensor)
                or inputs.timestep.numel() != latents.shape[0]):
            raise ValueError("MAGI-2 SAGE requires one timestep per sample.")
        if type(pipeline.data_proxy) is not Magi2DataProxy:
            raise ValueError("MAGI-2 SAGE requires the native media proxy.")
        proxy = pipeline.data_proxy
        sizes = (int(proxy.t_patch_size), int(proxy.patch_size), int(proxy.patch_size))
        if (any(size < 1 or dimension % size for dimension, size in zip(latents.shape[2:], sizes))
                or bool(proxy.config.add_time_token)):
            raise ValueError("MAGI-2 SAGE requires complete media patches without time tokens.")
        text, lengths = pipeline._text_features(inputs.text_embeds, batch=int(latents.shape[0]), like=latents)
        if (not isinstance(inputs.text_embeds, dict) or text.ndim != 3
                or lengths.shape != (latents.shape[0],) or bool((lengths <= 0).any())):
            raise ValueError("MAGI-2 SAGE requires nonempty conditional text for every sample.")
        mask = inputs.text_embeds.get("text_mask", inputs.text_embeds.get("attention_mask"))
        if mask is not None:
            mask = torch.as_tensor(mask, device=latents.device)
            expected = torch.arange(text.shape[1], device=latents.device)[None, :] < lengths[:, None]
            if mask.shape != expected.shape or not torch.equal(mask.bool(), expected):
                raise ValueError("MAGI-2 SAGE requires prefix-valid text masks.")
        if (type(model) is not native.Transformer or type(model.block) is not native.TransformerBlock
                or not model.training or model.block.gradient_checkpointing
                or not getattr(pipeline, "_adapter_configured", False)):
            raise ValueError("MAGI-2 SAGE requires the native LoRA training transformer without checkpointing.")
        if (any(parameter.device != latents.device for parameter in model.parameters())
                or any(buffer.device != latents.device for buffer in model.buffers())):
            raise ValueError("MAGI-2 SAGE requires transformer tensors on the latent device.")
        if (psm.get_world_size("cp") != 1 or psm.get_world_size("ep") != 1
                or getattr(pipeline, "_block_swap_manager", None) is not None
                or getattr(pipeline, "_expert_feature_cache", None) is not None
                or getattr(pipeline, "_moe_token_chunk_policy", None) is not None
                or getattr(pipeline, "_routing_collapse", None) is not None
                or getattr(pipeline, "_sampler_graph_mode", "off") != "off"
                or getattr(pipeline, "_expert_stores", None)
                or getattr(pipeline, "_packed_companion_linears", None)
                or getattr(pipeline._expert_working_set, "fraction", 1.0) != 1.0):
            raise ValueError("MAGI-2 SAGE does not support parallel, cached, streamed, or mutable execution.")
        unsupported = (
            "_mirai_basa_layout_factory", "_mirai_basa_execute", "_mirai_attention_backend",
            "_mirai_expert_lookahead", "_mirai_moe_kernel_backend", "_mirai_int8_router_executor",
            "_mirai_inference_router", "_mirai_importance_observer", "_mirai_pruning_observer",
            "_mirai_expert_selection_observer", "_mirai_prototype_callbacks", "_mirai_diet_callbacks",
            "_mirai_router_candidates", "_mirai_expert_aliases", "_mirai_expert_alias_indices",
            "_mirai_expert_lora",
        )
        global_hooks = nn.modules.module
        if any(getattr(global_hooks, name, None) for name in (
            "_global_forward_hooks", "_global_forward_pre_hooks", "_global_backward_hooks",
            "_global_backward_pre_hooks",
        )):
            raise ValueError("MAGI-2 SAGE does not support global module hooks.")
        for module in model.modules():
            if (module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                    or getattr(module, "_mirai_experts_pruned", False)
                    or any(getattr(module, name, None) is not None for name in unsupported)
                    or (isinstance(module, nn.modules.dropout._DropoutNd) and module.training and module.p > 0)):
                raise ValueError("MAGI-2 SAGE requires unmodified, deterministic native layers.")
        if any(type(layer) is not native.TransformerLayer
               or type(layer.attention) is not native.Attention
               or type(layer.mlp) not in (native.MLP, native.MultiHeadMoELayer)
               for layer in model.block.layers):
            raise ValueError("MAGI-2 SAGE requires native transformer layer layouts.")
        layers = tuple((f"block.layers.{index}.mlp", layer.mlp)
                       for index, layer in enumerate(model.block.layers)
                       if type(layer.mlp) is native.MultiHeadMoELayer)
        if not layers:
            raise ValueError("MAGI-2 SAGE requires at least one native MoE layer.")
        if latents.is_cuda:
            with torch.cuda.device(latents.device):
                if torch.cuda.is_current_stream_capturing():
                    raise ValueError("MAGI-2 SAGE does not support CUDA graph capture.")
        return layers

    @contextmanager
    def _capture(self, layers: tuple[tuple[str, nn.Module], ...], batch_size: int):
        pipeline = self.pipeline
        metadata: list[tuple[Any, ...]] = []
        writes: dict[str, Magi2SagePackedWrite] = {}
        handles = []

        def capture_packed(_model: Any, args: tuple[Any, ...]) -> None:
            if metadata or len(args) != 5:
                raise RuntimeError("MAGI-2 SAGE requires one native packed transformer forward.")
            mapping = args[2]
            if not isinstance(mapping, torch.Tensor):
                raise RuntimeError("MAGI-2 SAGE requires native modality metadata.")
            valid = (mapping == int(native.Modality.VIDEO)) | (mapping == int(native.Modality.AUDIO))
            metadata.append((args[1], args[3], valid, pipeline.data_proxy.get_saved_data("pad_size")))

        try:
            handles.append(pipeline.transformer.register_forward_pre_hook(capture_packed))
            for name, layer in layers:
                def capture_write(_layer: Any, args: tuple[Any, ...], output: Any, *, key: str = name) -> None:
                    if key in writes or len(metadata) != 1 or len(args) != 2 or not isinstance(output, torch.Tensor):
                        raise RuntimeError("MAGI-2 SAGE requires one complete native MoE write per layer.")
                    coords, varlen, valid, pad_size = metadata[0]
                    writes[key] = Magi2SagePackedWrite(
                        output, args[1], coords, varlen, valid, batch_size, pad_size,
                    )
                handles.append(layer.register_forward_hook(capture_write))
            yield writes
        finally:
            for handle in handles:
                handle.remove()

    def predict(self, inputs: Any, predict: Callable[[Any], Any]) -> tuple[Any, torch.Tensor]:
        if self._running:
            raise RuntimeError("MAGI-2 SAGE paired forwards cannot be nested.")
        self._running = True
        try:
            layers = self._validate_runtime(inputs)
            latents = inputs.noisy_latents
            # SandAI's no-negative CFG context has zero text tokens.
            null_text = latents.new_empty((latents.shape[0], 0, 5120))
            null_inputs = replace(inputs, text_embeds={"magi2": null_text})
            audio_generator = self.pipeline._audio_noise_generator
            initial_rng = _process_rng_state(latents.device)
            initial_audio = audio_generator.get_state()
            with self._capture(layers, int(latents.shape[0])) as conditional:
                prediction = predict(inputs)
            after_rng = _process_rng_state(latents.device)
            after_audio = audio_generator.get_state()
            proxy_state = self.pipeline.data_proxy._saved_data
            saved_proxy = dict(proxy_state)
            saved_audio = self.pipeline._last_audio_prediction
            saved_diagnostics = self.pipeline._last_diagnostics
            try:
                _set_process_rng_state(initial_rng, latents.device)
                audio_generator.set_state(initial_audio)
                with self._capture(layers, int(latents.shape[0])) as unconditional:
                    predict(null_inputs)
            finally:
                _set_process_rng_state(after_rng, latents.device)
                audio_generator.set_state(after_audio)
                proxy_state.clear()
                proxy_state.update(saved_proxy)
                self.pipeline.data_proxy._saved_data = proxy_state
                self.pipeline._last_audio_prediction = saved_audio
                self.pipeline._last_diagnostics = saved_diagnostics
            names = {name for name, _ in layers}
            if set(conditional) != names or set(unconditional) != names:
                raise RuntimeError("MAGI-2 SAGE did not capture every native MoE write in both branches.")
            projection_state = self._projection_generator.get_state()
            try:
                terms = []
                for name, _ in layers:
                    first, second = pair_magi2_sage_media_writes(conditional[name], unconditional[name])
                    n, d = int(first.shape[0] * first.shape[1]), int(first.shape[2])
                    m = min(n, d // self.split_factor)
                    columns = torch.randperm(n, generator=self._projection_generator)[:m].to(first.device)
                    terms.append(sage_alignment_loss(first, second, split_factor=self.split_factor,
                                                     epsilon=self.epsilon, columns=columns))
                return prediction, torch.stack(terms).sum()
            except BaseException:
                self._projection_generator.set_state(projection_state)
                raise
        finally:
            self._running = False

    def state_dict(self) -> Mapping[str, Any]:
        if self._running:
            raise RuntimeError("Cannot checkpoint a MAGI-2 SAGE paired forward in progress.")
        return {"version": 1, "projection_rng": self._projection_generator.get_state(),
                "audio_rng": self.pipeline._audio_noise_generator.get_state()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if self._running or set(state) != {"version", "projection_rng", "audio_rng"} or state["version"] != 1:
            raise ValueError("Invalid MAGI-2 SAGE runtime checkpoint.")
        projection, audio = state["projection_rng"], state["audio_rng"]
        try:
            torch.Generator(device="cpu").set_state(projection)
            torch.Generator(device="cpu").set_state(audio)
        except (TypeError, RuntimeError) as exc:
            raise ValueError("Invalid MAGI-2 SAGE generator state.") from exc
        self._projection_generator.set_state(projection)
        self.pipeline._audio_noise_generator.set_state(audio)

    def checkpoint_metadata(self) -> Mapping[str, Any]:
        return {"format": "magi2_native_null_media_v1"}
