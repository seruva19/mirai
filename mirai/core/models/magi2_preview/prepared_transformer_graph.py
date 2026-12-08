"""Private fixed-layout MAGI-2 transformer capture with sequential expert staging."""

from __future__ import annotations

import os
from threading import RLock
from typing import Any

import torch
from torch import nn

from .flex_attention import _FlexExecutionContext
from .grouped_moe import Magi2GroupedMoEBackend
from .packed_mlp_graph import Magi2SequentialGraphStaging
from .quantized_experts import Magi2PackedExpertStore, magi2_expert_store
from mirai.vendors.magi2_preview.model import magi2_preview as native


def _tensor_state(tensor: torch.Tensor) -> tuple[Any, ...]:
    if tensor.is_inference():
        raise ValueError("Fixed MAGI graph state must have version counters.")
    return (
        id(tensor), tensor.data_ptr(), tensor._version, tensor.dtype, tensor.device,
        tuple(tensor.shape), tuple(tensor.stride()), tensor.requires_grad,
    )


def _input_state(tensor: torch.Tensor) -> tuple[Any, ...]:
    return (id(tensor), tensor.data_ptr(), tensor.dtype, tensor.device,
            tuple(tensor.shape), tuple(tensor.stride()), tensor.requires_grad)


def _attention_state(device: torch.device) -> tuple[Any, ...]:
    cuda = torch.backends.cuda
    return (
        native._HAS_MAGI2_FAST_ATTENTION, id(native.flash_attn_3_cuda),
        torch.cuda.get_device_capability(device), cuda.flash_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(), cuda.math_sdp_enabled(),
        cuda.cudnn_sdp_enabled(), cuda.matmul.allow_tf32,
    )


def _layout_state(prepared: native._PreparedForward) -> tuple[Any, ...]:
    topology = prepared.topology
    dispatcher = topology.dispatcher
    varlen = topology.varlen
    if (type(dispatcher) is not native.ModalityDispatcher
            or set(vars(dispatcher)) != {
                "modality_mapping", "num_modalities", "permute_mapping", "inv_permute_mapping",
                "permuted_modality_mapping", "group_size", "group_size_cpu_tensor", "group_size_cpu",
                "cu_group_sizes", "expert_ranges",
            }):
        raise RuntimeError("The fixed MAGI graph requires the native modality dispatcher.")
    tensors = (
        topology.coords, topology.cp_split_sizes, topology.video_idx, topology.audio_idx,
        topology.text_idx, topology.time_idx, varlen.cu_seqlens_q, varlen.cu_seqlens_k,
        dispatcher.modality_mapping, dispatcher.permuted_modality_mapping,
        dispatcher.permute_mapping, dispatcher.inv_permute_mapping, dispatcher.group_size,
        dispatcher.group_size_cpu_tensor, dispatcher.cu_group_sizes, dispatcher.expert_ranges,
    )
    return (
        id(prepared), id(prepared.owner), id(topology), id(varlen), id(dispatcher),
        prepared.input_shape, prepared.input_dtype, prepared.device,
        prepared.time_shape, prepared.time_dtype,
        varlen.max_seqlen_q, varlen.max_seqlen_k, varlen.q_offsets, varlen.k_offsets,
        varlen.cp_split_sizes, dispatcher.num_modalities, tuple(dispatcher.group_size_cpu),
        tuple(_tensor_state(tensor) for tensor in tensors),
    )


def _model_state(model: native.Transformer) -> tuple[Any, ...]:
    modules = []
    for name, module in model.named_modules():
        scalars = tuple(sorted(
            (key, value) for key, value in vars(module).items()
            if not key.startswith("_") and type(value) in (str, int, float, bool, torch.dtype)
        ))
        configs = tuple((key, repr(getattr(module, key))) for key in ("config", "config_mhc")
                        if hasattr(module, key))
        handler = getattr(module, "mhc_handler", None)
        handler_state = None if handler is None else (
            id(handler), type(handler), handler.n, handler.hidden_size, handler.num_sk_iters,
            handler.sk_eps, handler.dtype, handler.backend, handler.matmul_scale,
        )
        modules.append((name, id(module), type(module), scalars, configs, handler_state,
                        id(getattr(module, "activation_func", None))))
    tensors = tuple((name, _tensor_state(tensor)) for name, tensor in model.named_parameters())
    tensors += tuple((name, _tensor_state(tensor)) for name, tensor in model.named_buffers())
    return tuple(modules), tensors


def _validate_model(model: native.Transformer) -> tuple[tuple[int, native.CoreMultiHeadMoE], ...]:
    if type(model) is not native.Transformer:
        raise ValueError("The fixed MAGI graph requires the native transformer.")
    model._validate_fixed_forward_support()
    module_hooks = nn.modules.module
    if any(getattr(module_hooks, name, None) for name in (
        "_global_forward_hooks", "_global_forward_pre_hooks",
        "_global_backward_hooks", "_global_backward_pre_hooks",
    )):
        raise RuntimeError("The fixed MAGI graph does not support global module hooks.")
    allowed = {
        native.Transformer, native.TransformerBlock, native.TransformerLayer,
        native.Attention, native.MLP, native.MultiHeadMoELayer, native.CoreMultiHeadMoE,
        native.PreAdapter, native.PostAdapter, native.CustomGroupedLinear,
        native.MultiModalityRMSNorm, native.ElementWiseFourierEmbed,
        Magi2PackedExpertStore, nn.Module, nn.ModuleList, nn.Linear,
    }
    overridden = {
        "forward", "_forward_impl", "_route", "_forward_branch", "_forward_mhc_pre_attn",
        "_forward_mhc_attn_to_mlp", "_forward_mhc_post_mlp", "_shared_expert_forward",
        "_apply_forward_topology",
    }
    for module in model.modules():
        if getattr(module, "_mirai_inference_decoupled_topk", None) is not None:
            raise ValueError("Magi2PreparedTransformerGraph does not support inference decoupled top-k.")
        if (type(module) not in allowed or overridden.intersection(vars(module))
                or module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                or module._backward_pre_hooks
                or any(key.startswith("_mirai_") and value is not None
                       for key, value in vars(module).items())):
            raise RuntimeError("The fixed MAGI graph does not support variants, hooks or extensions.")

    routed = []
    for index, layer in enumerate(model.block.layers):
        if type(layer.mhc_handler) is not native.MHCHandler:
            raise RuntimeError("The fixed MAGI graph requires native mHC operations.")
        if set(vars(layer.mhc_handler)) != {
            "n", "hidden_size", "num_sk_iters", "sk_eps", "dtype", "backend", "matmul_scale",
        }:
            raise RuntimeError("The fixed MAGI graph requires unmodified native mHC operations.")
        if layer.mlp.activation_func is not native.swiglu7:
            raise RuntimeError("The fixed MAGI graph requires the native SwiGLU activation.")
        if type(layer.mlp) is native.MultiHeadMoELayer:
            moe = layer.mlp.moe_mlp
            if type(moe) is not native.CoreMultiHeadMoE:
                raise RuntimeError("The fixed MAGI graph requires native MoE routing.")
            store = magi2_expert_store(moe)
            if type(store) is not Magi2PackedExpertStore:
                raise ValueError("Every routed MAGI layer requires a uniform packed expert store.")
            shapes = ((moe.flatten_num_experts, moe.d_head, moe.d_expert),
                      (moe.flatten_num_experts, moe.d_head, moe.d_expert),
                      (moe.flatten_num_experts, moe.d_expert, moe.d_head))
            if (moe.ep_size != 1 or moe.ep_pad_heads or not moe.has_real_moe_heads
                    or not 1 <= moe.topk <= moe.num_experts
                    or moe.config.score_func not in {"sigmoid", "softmax"}
                    or native._magi2_moe_registry.get(moe._moe_key) is not moe
                    or store.num_groups != moe.flatten_num_experts
                    or tuple(store.expert_weight_shape(key) for key in ("W_gate", "W_up", "W_down")) != shapes
                    or any(store.expert_weight_dtype(key) != torch.bfloat16
                           for key in ("W_gate", "W_up", "W_down"))):
                raise ValueError("Packed expert dimensions or routing do not match the MAGI layer.")
            routed.append((index, moe))
    if not routed or len({id(magi2_expert_store(moe)) for _, moe in routed}) != len(routed):
        raise ValueError("The fixed MAGI graph requires distinct per-layer packed stores.")
    return tuple(routed)


class Magi2PreparedTransformerGraph:
    """One fixed-layout graph; callers serialize model, layout and input mutations.

    The caller owns ``x`` and optional ``time_values`` and updates them on the
    capture stream or orders a producer event before replay. They must wait for
    ``completion_event`` before reusing those buffers on another stream. Native
    model state and the prepared topology are immutable until this owner closes.
    """

    def __init__(
        self, model: native.Transformer, prepared: native._PreparedForward,
        x: torch.Tensor, time_values: torch.Tensor | None, *, pool: Any, stream: Any,
        source_epoch: int, max_pinned_bytes: int, activation_backend: str = "torch",
        staging: Magi2SequentialGraphStaging | None = None,
    ) -> None:
        routed = _validate_model(model)
        if not isinstance(prepared, native._PreparedForward) or prepared.owner is not model:
            raise ValueError("The prepared MAGI layout belongs to another transformer.")
        if type(prepared.topology.varlen) is not native._PreparedVarlenHandler:
            raise ValueError("The fixed MAGI graph requires prepared host attention offsets.")
        if (tuple(x.shape) != prepared.input_shape or x.dtype != prepared.input_dtype
                or x.device != prepared.device or x.device.type != "cuda" or x.device != pool.device):
            raise ValueError("The fixed MAGI graph activation metadata changed.")
        if ((time_values is None) != (prepared.time_shape is None)
                or (time_values is not None and (tuple(time_values.shape) != prepared.time_shape
                    or time_values.dtype != prepared.time_dtype or time_values.device != prepared.device))):
            raise ValueError("The fixed MAGI graph time metadata changed.")
        if any(x.shape[0] * moe.num_heads * moe.topk > 2**31 - 1 for _, moe in routed):
            raise ValueError("The fixed MAGI graph routing histogram exceeds int32 capacity.")
        self.model, self.prepared, self.x, self.time_values = model, prepared, x, time_values
        self._routed = routed
        self._epoch = source_epoch
        self._layout_signature = _layout_state(prepared)
        self._model_signature = _model_state(model)
        self._input_signature = tuple(_input_state(value) for value in (
            (x,) if time_values is None else (x, time_values)
        ))
        self._context = _FlexExecutionContext.current("cuda")
        self._attention_signature = _attention_state(prepared.device)
        self._deterministic_env = os.environ.get("MAGI2_DETERMINISTIC", "0")
        self._lock = RLock()
        stores = tuple(magi2_expert_store(moe) for _, moe in routed)
        if staging is None:
            staging = Magi2SequentialGraphStaging(
                pool, stores, stream=stream, source_epoch=source_epoch,
                max_pinned_bytes=max_pinned_bytes, activation_backend=activation_backend,
            )
            self._owns_staging = True
        else:
            if (type(staging) is not Magi2SequentialGraphStaging
                    or staging.pool is not pool or staging.stream is not stream
                    or staging.source_epoch != source_epoch
                    or staging.max_pinned_bytes != max_pinned_bytes
                    or staging.activation_backend != activation_backend
                    or len(staging.stores) != len(stores)
                    or any(actual is not expected for actual, expected in zip(staging.stores, stores, strict=True))):
                raise ValueError("Shared MAGI graph staging does not match the transformer layout.")
            self._owns_staging = False
        self._staging = staging
        self._capture_index: int | None = None
        self._closed = False

    @property
    def host_bytes(self) -> int:
        return self._staging.host_bytes

    @property
    def device_bytes(self) -> int:
        return self._staging.device_bytes

    @property
    def completion_event(self) -> Any:
        return self._staging.completion_event

    def _check(self) -> None:
        inputs = (self.x,) if self.time_values is None else (self.x, self.time_values)
        if (_validate_model(self.model) != self._routed
                or _model_state(self.model) != self._model_signature
                or _layout_state(self.prepared) != self._layout_signature
                or tuple(_input_state(value) for value in inputs) != self._input_signature):
            raise RuntimeError("The fixed MAGI graph model or layout changed; create a new owner.")
        if (_FlexExecutionContext.current("cuda") != self._context
                or _attention_state(self.prepared.device) != self._attention_signature
                or os.environ.get("MAGI2_DETERMINISTIC", "0") != self._deterministic_env):
            raise RuntimeError("The fixed MAGI graph execution context changed.")

    def _routed_forward(self, moe: native.CoreMultiHeadMoE, stage: int, x: torch.Tensor) -> torch.Tensor:
        tokens, heads, width = x.shape[0], moe.num_heads, moe.d_head
        x_heads = x.view(tokens, heads, width)
        probabilities, indices = moe._route(x_heads, observe=False)
        head_axis = torch.arange(heads, device=x.device).view(heads, 1, 1)
        token_axis = torch.arange(tokens, device=x.device).view(1, tokens, 1)
        groups = heads * moe.num_experts
        experts = (indices + head_axis * moe.num_experts).reshape(-1)
        rows = (token_axis * heads + head_axis).expand_as(indices).reshape(-1)
        order = experts.argsort(stable=True)
        sorted_rows = rows.index_select(0, order)
        ends = Magi2GroupedMoEBackend._grouped_offsets(experts, groups)
        sorted_x = x_heads.reshape(tokens * heads, width).index_select(0, sorted_rows)
        features = self._staging.stage(stage, sorted_x, ends)
        if torch.are_deterministic_algorithms_enabled():
            inverse = torch.empty_like(order)
            inverse.scatter_(0, order, torch.arange(order.numel(), device=x.device, dtype=order.dtype))
            inverse = inverse.reshape_as(indices)
            output = torch.zeros((heads, tokens, width), device=x.device, dtype=torch.float32)
            for slot in range(moe.topk):
                selected = features.index_select(0, inverse[..., slot].reshape(-1))
                output = output + selected.reshape_as(output).float() * probabilities[..., slot, None].float()
            return output.transpose(0, 1).contiguous().to(x.dtype).reshape(tokens, heads * width)
        weights = probabilities.reshape(-1).index_select(0, order).to(features.dtype)
        weighted = features * weights[:, None]
        output = torch.zeros((tokens * heads, width), device=x.device, dtype=x.dtype)
        output = output.index_add(0, sorted_rows, weighted.to(x.dtype))
        return output.view(tokens, heads * width)

    def _compute(self) -> tuple[torch.Tensor, ...]:
        branch, video_idx, audio_idx = self.model._apply_forward_topology(
            self.x, self.time_values, self.prepared.topology, fixed=True,
        )
        x, rope, varlen, dispatcher, cp_split_sizes = branch
        x = dispatcher._permute(x.to(torch.bfloat16))
        stage = 0
        for layer in self.model.block.layers:
            streams = x.reshape(x.shape[0], layer.config_mhc.num_stream, -1)
            post_attn, res_attn, attn_in = layer._forward_mhc_pre_attn(streams, dispatcher)
            attn_out = layer.attention(attn_in, rope, varlen, dispatcher, cp_split_sizes)
            streams, post_mlp, res_mlp, mlp_in = layer._forward_mhc_attn_to_mlp(
                streams, attn_out, post_attn, res_attn, dispatcher,
            )
            mlp = layer.mlp
            if type(mlp) is native.MultiHeadMoELayer:
                norm = mlp.pre_norm(mlp_in, modality_dispatcher=dispatcher)
                routed = self._routed_forward(mlp.moe_mlp, stage, mlp.split_linear(norm))
                mlp_out = mlp.merge_linear(routed) + mlp._shared_expert_forward(norm, dispatcher)
                stage += 1
            else:
                mlp_out = mlp(mlp_in, dispatcher)
            streams = layer._forward_mhc_post_mlp(streams, mlp_out, post_mlp, res_mlp)
            x = streams.reshape(streams.shape[0], -1)
        x = dispatcher._inv_permute(x)
        return (self.model.post_adapter(x, video_idx, audio_idx),)

    def capture(self, *, input_ready: Any | None = None) -> None:
        with self._lock:
            if self._closed or self._capture_index is not None:
                raise RuntimeError("The fixed MAGI graph is closed or already captured.")
            self._check()
            inputs = (self.x,) if self.time_values is None else (self.x, self.time_values)
            self._capture_index = self._staging.capture_shared(
                self._compute, inputs=inputs, source_epoch=self._epoch, input_ready=input_ready,
            )
            self._check()

    def replay(self, *, source_epoch: int, input_ready: Any | None = None,
               output_stream: Any | None = None) -> torch.Tensor:
        with self._lock:
            if self._closed or self._capture_index is None:
                raise RuntimeError("The fixed MAGI graph is closed or has no capture.")
            self._check()
            return self._staging.replay(
                source_epoch=source_epoch, input_ready=input_ready,
                output_stream=output_stream, capture_index=self._capture_index,
            )[0]

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._owns_staging:
                self._staging.close()
            self._closed = True
