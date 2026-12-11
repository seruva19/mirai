"""Agnes joint selected-query RhymeFlow evaluator.

Scheduling follows https://arxiv.org/abs/2606.06309. At deeper layers the
non-selected video K/V come from the latest dense visit; selected video, all
audio, and all text K/V are refreshed. This is a stale-hidden-state
approximation to recomputing the full transformer at each solver time.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from mirai.core.models.agnes_video.packing import pack_inputs
from mirai.vendors.agnes_video.dit import ModalityDispatcher, apply_rotary_emb_torch


AGNES_RHYMEFLOW_CACHE_BUDGET_BYTES = 24 * 1024 ** 3


class AgnesRhymeFlowEvaluator:
    """One sampling request's independent CFG-branch attention histories."""

    def __init__(self, pipeline, *, context, unconditional_context, guidance_scale,
                 sigmas: tuple[float, ...], source_timesteps: tuple[int, ...]):
        self.pipeline = pipeline
        self.model = pipeline.transformer
        self.guidance_scale = float(guidance_scale)
        self.audio_scale = float(pipeline.options.get("audio_guidance_scale", 5.0))
        self.low_scale = float(pipeline.options.get("guidance_low_scale", 2.0))
        if not all(math.isfinite(x) for x in (self.guidance_scale, self.audio_scale, self.low_scale)):
            raise ValueError("Agnes RhymeFlow guidance scales must be finite.")
        if len(sigmas) != len(source_timesteps) or len(set(sigmas)) != len(sigmas):
            raise ValueError("Agnes RhymeFlow requires one source timestep per solver sigma.")
        if not all(isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[0] == 1
                   and x.shape[1] > 0 for x in (context, unconditional_context)):
            raise ValueError("Agnes RhymeFlow requires nonempty B=1 CFG text tensors.")
        self.contexts = (context.detach().clone(), unconditional_context.detach().clone())
        self.source_timesteps = dict(zip(sigmas, source_timesteps))
        self.cache: dict[int, list[tuple[torch.Tensor, torch.Tensor] | None]] = {}
        self.clip = None
        self.last_sigma = None
        self.closed = False
        self.cache_bound_bytes = None
        self._validate_model()

    def _validate_model(self):
        model, pipeline = self.model, self.pipeline
        if (model.training or model.gradient_checkpointing or not model.block.layers
                or getattr(pipeline, "_block_swap_manager", None) is not None
                or getattr(pipeline, "_block_hook_handles", ())
                or getattr(model, "_mirai_basa_layout_factory", None) is not None
                or any(module._forward_hooks or module._forward_pre_hooks
                       for module in (pipeline, model, model.block))):
            raise ValueError("Agnes RhymeFlow requires an eager resident model in eval mode.")
        for layer in model.block.layers:
            if (layer.attention.backend != "auto"
                    or getattr(layer.attention, "_mirai_basa_policy", None) is not None
                    or any(module._forward_hooks or module._forward_pre_hooks
                           for module in (layer, layer.attention))):
                raise ValueError("Agnes RhymeFlow requires dense auto attention without layer hooks.")

    @property
    def cache_nbytes(self):
        return sum(t.numel() * t.element_size() for history in self.cache.values()
                   for pair in history if pair is not None for t in pair)

    def close(self):
        self.cache.clear()
        self.contexts = ()
        self.closed = True

    def _reserve_cache(self, video, audio):
        _, _, frames, height, width = video.shape
        tokens = frames * (height // 2) * (width // 2) + audio.shape[1]
        branches = self.contexts if self.guidance_scale != 1 else self.contexts[:1]
        lengths = [tokens + int(text.shape[1]) for text in branches]
        width_kv = self.model.config.num_query_groups * self.model.config.head_dim
        element_bytes = max(4, video.element_size(), audio.element_size())
        retained = 2 * (len(self.model.block.layers) - 1) * sum(lengths) * width_kv * element_bytes
        workspace = 4 * max(lengths) * width_kv * element_bytes
        bound = retained + workspace
        if bound > AGNES_RHYMEFLOW_CACHE_BUDGET_BYTES:
            raise ValueError(f"Agnes RhymeFlow K/V budget exceeded: {bound} bytes required, "
                             f"limit is {AGNES_RHYMEFLOW_CACHE_BUDGET_BYTES} bytes.")
        self.cache_bound_bytes = bound
        self._cache_element_bytes = element_bytes

    @torch.inference_mode()
    def __call__(self, video: torch.Tensor, audio: torch.Tensor, sigma: float,
                 query_frames: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.closed:
            raise RuntimeError("Agnes RhymeFlow evaluator is closed.")
        self._validate_model()
        if (video.ndim != 5 or video.shape[0] != 1 or not video.is_floating_point()
                or audio.ndim != 3 or audio.shape[0] != 1 or not audio.is_floating_point()
                or audio.device != video.device or audio.shape[1] < 1
                or video.shape[1] * 4 != self.model.config.video_in_channels
                or audio.shape[2] != self.model.config.audio_in_channels
                or video.shape[2] < 3 or video.shape[3] % 2 or video.shape[4] % 2):
            raise ValueError("Agnes RhymeFlow requires compatible B=1 video and full audio latents.")
        frame_count = int(video.shape[2])
        if (not isinstance(query_frames, tuple) or not query_frames
                or any(type(frame) is not int for frame in query_frames)
                or tuple(sorted(set(query_frames))) != query_frames
                or query_frames[0] < 0 or query_frames[-1] >= frame_count):
            raise ValueError("Agnes RhymeFlow query frames must be sorted unique native indices.")
        sigma = float(sigma)
        if (sigma not in self.source_timesteps or not 0 < sigma <= 1
                or self.last_sigma is not None and sigma >= self.last_sigma):
            raise ValueError("Agnes RhymeFlow requires descending configured solver sigmas.")
        clip = (tuple(video.shape), video.dtype, video.device, tuple(audio.shape), audio.dtype, audio.device)
        if self.clip is not None and self.clip != clip:
            raise ValueError("Agnes RhymeFlow cannot change media geometry or dtype during sampling.")
        dense = len(query_frames) == frame_count
        if not dense and not self.cache:
            raise ValueError("Agnes RhymeFlow requires a dense visit before partial queries.")
        if self.clip is None:
            self._reserve_cache(video, audio)
        self.clip = clip
        source_timestep = self.source_timesteps[sigma]
        video_scale = self.guidance_scale if source_timestep > 500 else self.low_scale
        audio_scale = self.audio_scale
        if self.guidance_scale == 1:
            video_scale = audio_scale = 1.0
        try:
            with torch.autocast(device_type=video.device.type, dtype=self.pipeline._compute_dtype,
                                enabled=self.pipeline._compute_dtype != torch.float32):
                conditional = self._branch(video, audio, query_frames, 0, dense)
                needs_cfg = video_scale != 1 or audio_scale != 1
                # Prime each branch on dense visits even if its current scales
                # happen to be one; a later partial visit can require that history.
                if needs_cfg or (dense and self.guidance_scale != 1):
                    unconditional = self._branch(video, audio, query_frames, 1, dense)
                if needs_cfg:
                    result = tuple(u + scale * (c - u) for u, c, scale in
                                   zip(unconditional, conditional, (video_scale, audio_scale)))
                else:
                    result = conditional
        except Exception:
            self.cache.clear()
            raise
        self.last_sigma = sigma
        return result[0].to(video.dtype), result[1].to(audio.dtype)

    @staticmethod
    def _attention(attn, q, k, v):
        from mirai.core.models.attention_backends import dispatch_attention, dispatch_varlen_attention

        selected = attn.prepare_backend(device=q.device, needs_backward=False)
        if attn.released_inference_attention:
            _, function = attn._released_attention_functions[str(q.device)]
            if function is not None:
                result = function(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))
                return (result[0] if isinstance(result, tuple) else result).squeeze(0)
            query, key, value = [tensor.unsqueeze(0).transpose(1, 2).contiguous() for tensor in (q, k, v)]
            factor = query.shape[1] // key.shape[1]
            return F.scaled_dot_product_attention(query, key.repeat_interleave(factor, 1),
                value.repeat_interleave(factor, 1), dropout_p=0.0, is_causal=False).transpose(1, 2).squeeze(0)
        if selected in {"flash3", "flash4"}:
            q_bounds = torch.tensor([0, len(q)], device=q.device, dtype=torch.int32)
            k_bounds = torch.tensor([0, len(k)], device=q.device, dtype=torch.int32)
            return dispatch_varlen_attention(q, k, v, cu_seqlens_q=q_bounds, cu_seqlens_k=k_bounds,
                max_seqlen_q=len(q), max_seqlen_k=len(k), backend=selected, self_attention=True)
        factor = q.shape[1] // k.shape[1]
        return dispatch_attention(q.unsqueeze(0), k.repeat_interleave(factor, 1).unsqueeze(0),
            v.repeat_interleave(factor, 1).unsqueeze(0), backend=selected).squeeze(0)

    def _branch(self, video, audio, frames, branch, dense):
        model = self.model
        packed = pack_inputs(video, audio, self.contexts[branch])
        per_frame = (int(video.shape[3]) // 2) * (int(video.shape[4]) // 2)
        video_count = int(video.shape[2]) * per_frame
        video_indices = [frame * per_frame + offset for frame in frames for offset in range(per_frame)]
        indices = torch.tensor(video_indices + list(range(video_count, len(packed.modalities))),
                               device=video.device, dtype=torch.long)
        active_modality = packed.modalities.index_select(0, indices)
        full_dispatcher = ModalityDispatcher(packed.modalities)
        dispatcher = ModalityDispatcher(active_modality)
        all_hidden, rope = model.adapter(packed.native_tokens, packed.coordinates, packed.modalities)
        all_hidden = all_hidden.to(model.config.params_dtype)
        x = all_hidden.index_select(0, indices)[dispatcher.permute_mapping]
        previous = self.cache.get(branch)
        if not dense and (previous is None or any(pair is None for pair in previous)):
            raise ValueError("Agnes RhymeFlow CFG branch lacks a compatible dense context.")
        if previous is None:
            previous = [None] * (len(model.block.layers) - 1)
            self.cache[branch] = previous
        for layer_index, layer in enumerate(model.block.layers):
            attn = layer.attention
            first = layer_index == 0
            source_dispatcher = full_dispatcher if first else dispatcher
            source = all_hidden[full_dispatcher.permute_mapping] if first else x
            normalized = attn.pre_norm(source, source_dispatcher).to(torch.bfloat16)
            q, k, v, gate = attn.linear_qkv(normalized, source_dispatcher).split(
                (attn.q_size, attn.kv_size, attn.kv_size, attn.gating_size), -1)
            q = attn.q_norm(q.reshape(-1, attn.num_heads_q, attn.head_dim), source_dispatcher)
            k = attn.k_norm(k.reshape(-1, attn.num_heads_kv, attn.head_dim), source_dispatcher)
            v = v.reshape(-1, attn.num_heads_kv, attn.head_dim)
            q, k, v, gate = [t[source_dispatcher.inv_permute_mapping] for t in (q, k, v, gate)]
            position = rope if first else rope.index_select(0, indices)
            sin, cos = position.chunk(2, -1)
            q, k = [apply_rotary_emb_torch(t, cos, sin).to(torch.bfloat16) for t in (q, k)]
            v = v.to(torch.bfloat16)
            if first:
                q, gate = q.index_select(0, indices), gate.index_select(0, indices)
            else:
                if k.element_size() > self._cache_element_bytes or v.element_size() > self._cache_element_bytes:
                    raise ValueError("Agnes RhymeFlow K/V dtype exceeds the reserved budget.")
                if dense:
                    previous[layer_index - 1] = (k.detach(), v.detach())
                else:
                    full_k, full_v = previous[layer_index - 1]
                    full_k.index_copy_(0, indices, k)
                    full_v.index_copy_(0, indices, v)
                    k, v = full_k, full_v
            out = self._attention(attn, q, k, v)[dispatcher.permute_mapping]
            gate = gate[dispatcher.permute_mapping]
            if attn.gating_size:
                out = out * gate.reshape(-1, attn.num_heads_q, 1).sigmoid()
            attention = attn.linear_proj(out.flatten(1).to(torch.bfloat16), dispatcher)
            if layer.post_norm:
                attention = layer.attn_post_norm(attention, dispatcher)
            x = x + attention
            mlp = layer.mlp(x, dispatcher)
            if layer.post_norm:
                mlp = layer.mlp_post_norm(mlp, dispatcher)
            x = x + mlp
        x = x[dispatcher.inv_permute_mapping]
        selected_count = len(video_indices)
        video_tokens = model.final_linear_video(model.final_norm_video(x[:selected_count].float()))
        audio_tokens = model.final_linear_audio(model.final_norm_audio(
            x[selected_count:selected_count + audio.shape[1]].float()))
        _, channels, _, height, width = video.shape
        predicted_video = video_tokens.reshape(len(frames), height // 2, width // 2, 2, 2, channels)
        predicted_video = predicted_video.permute(5, 0, 1, 3, 2, 4).reshape(1, channels, len(frames), height, width)
        return predicted_video.to(x.dtype), audio_tokens.unsqueeze(0).to(x.dtype)


@torch.inference_mode()
def sample_agnes_rhymeflow(pipeline, *, request, prepared, noise, context, context_null,
                           denoise_steps: int, guidance_scale: float, generator,
                           solver_name: str, rhymeflow_keyframe_density: float,
                           cfg_mode: str = "sequential", rhymeflow_similarity_threshold: float | None = None):
    """Use Agnes' shifted grid and CFG rules with deterministic joint Euler."""
    from mirai.core.inference.conditioning import blend_source_with_noise, denoising_schedule_start
    from mirai.core.inference.rhymeflow_scheduler import (
        RhymeFlowSchedule, run_rhymeflow_joint_euler, uniform_keyframes, validate_similarity_threshold,
    )
    from mirai.core.models.agnes_video.sampler import _agnes_schedule, agnes_audio_token_count
    from mirai.core.models.native_video import JointMediaLatents

    validate_similarity_threshold(rhymeflow_similarity_threshold, density=rhymeflow_keyframe_density)
    if solver_name != "euler" or cfg_mode != "sequential":
        raise ValueError("Agnes partial RhymeFlow requires deterministic Euler and sequential CFG.")
    if request.task not in {"text_to_video", "image_to_video", "video_to_video", "audio_to_video"}:
        raise ValueError("Agnes partial RhymeFlow does not support this conditioning task.")
    if prepared.prompt_media is not None:
        raise ValueError("Agnes partial RhymeFlow does not support prompt media.")
    media = prepared.forward_media
    extra = set(media) - {"audio_latents", "audio_noise", "audio_lengths", "sample_rate", "fps", "freeze_audio"}
    if extra or "audio_latents" in media and "audio_noise" in media:
        raise ValueError("Agnes partial RhymeFlow received unsupported or conflicting media conditioning.")
    device = noise.device
    fps = float(pipeline.options.get("fps", 30))
    rate, hop, dim = pipeline._native_assets().audio_geometry()
    pipeline._native_assets().offload_audio_vae()
    if dim != pipeline.runtime_config.audio_in_channels:
        raise ValueError("OmniVAE audio channels do not match the Agnes checkpoint.")
    frames = int(request.frame_count)
    video = noise.unsqueeze(0) if noise.ndim == 4 else noise
    audio_count = agnes_audio_token_count(frames, fps, rate, hop, conditioned="audio_latents" in media)
    audio_source = media.get("audio_latents", media.get("audio_noise"))
    if audio_source is None:
        audio = torch.randn((1, audio_count, dim), device=device, dtype=torch.float32, generator=generator)
    else:
        audio = audio_source.to(device=device, dtype=torch.float32).clone()
        if audio.shape != (1, audio_count, dim):
            raise ValueError("Agnes audio conditioning does not cover the requested timeline.")
    if "audio_lengths" in media and tuple(torch.as_tensor(media["audio_lengths"]).reshape(-1).tolist()) != (audio_count,):
        raise ValueError("Agnes audio lengths must cover the entire conditioned timeline.")
    freeze_audio = bool(media.get("freeze_audio", False))
    sigmas_tensor, source_tensor = _agnes_schedule(
        denoise_steps, shift=pipeline.resolve_flow_shift_for_latent_shape(tuple(video.shape)), device=device)
    if prepared.source_latent is not None:
        begin = denoising_schedule_start(denoise_steps, prepared.denoising_strength)
        sigmas_tensor, source_tensor = sigmas_tensor[begin:], source_tensor[begin:]
        source = prepared.source_latent.to(device=device, dtype=video.dtype)
        if source.shape != video.shape:
            raise ValueError("Agnes source video latent geometry does not match the request.")
        if len(sigmas_tensor) == 0:
            return JointMediaLatents(video=source[0], audio=audio[0], fps=fps, sample_rate=rate,
                                     requested_frame_count=frames)
        video = blend_source_with_noise(source, video, sigmas_tensor[0])
    sigmas = tuple(float(value) for value in sigmas_tensor.detach().cpu().tolist())
    source_timesteps = tuple(int(value) for value in source_tensor.detach().cpu().tolist())
    schedule = RhymeFlowSchedule(
        keyframes=uniform_keyframes(int(video.shape[2]), float(rhymeflow_keyframe_density)),
        warmup_steps=min(2, len(sigmas)),
        similarity_threshold=rhymeflow_similarity_threshold,
    )
    evaluator = AgnesRhymeFlowEvaluator(
        pipeline, context=context, unconditional_context=context_null, guidance_scale=guidance_scale,
        sigmas=sigmas, source_timesteps=source_timesteps,
    )
    def pin_video(value: torch.Tensor) -> None:
        prepared.pin_condition(value)

    try:
        video, audio = run_rhymeflow_joint_euler(
            video=video, audio=audio, sigmas=sigmas + (0.0,), evaluator=evaluator,
            schedule=schedule, freeze_audio=freeze_audio, pin_video=pin_video,
        )
    finally:
        evaluator.close()
    return JointMediaLatents(video=video[0], audio=audio[0], fps=fps, sample_rate=rate,
                             requested_frame_count=frames)
