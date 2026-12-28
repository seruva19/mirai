"""Selected-query MAGI-2 joint Euler inference.

The schedule follows https://arxiv.org/abs/2606.06309. Skipped video K/V
after the first layer are reused from the latest dense visit, so partial visits
are a stale-hidden-state approximation to a full transformer evaluation.
"""

from __future__ import annotations

import math

import torch
from einops import rearrange

from mirai.vendors.magi2_preview.infra.distributed import psm
from mirai.vendors.magi2_preview.infra.parallelism.context_parallel.ulysses_scheduler import UlyssesScheduler
from mirai.vendors.magi2_preview.model.magi2_preview import (
    Attention, Modality, ModalityDispatcher, Transformer, TransformerBlock,
    TransformerLayer, VarlenHandler, apply_rotary_emb_torch, flash_attn_with_sink,
)
from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import CFGConfig, Magi2DataProxy
from mirai.vendors.magi2_preview.pipeline.sampler import FlowUniPCMultistepScheduler, Magi2PreviewSampler


MAGI2_RHYMEFLOW_CACHE_BUDGET_BYTES = 24 * 1024**3


class Magi2RhymeFlowEvaluator:
    """One request's packed, document-isolated conditional K/V histories."""

    def __init__(self, pipeline, *, context, unconditional_context, cfg, sigmas, timesteps,
                 ref_image_feat=None, ref_image_feat_len=None, ref_image_special_token_embedding=None,
                 cache_budget_bytes: int | None = None):
        if cache_budget_bytes is not None and (
            type(cache_budget_bytes) is not int or cache_budget_bytes <= 0
        ):
            raise ValueError("MAGI-2 RhymeFlow cache budget must be a positive integer byte count.")
        if (len(sigmas) != len(timesteps) or not sigmas or len(set(sigmas)) != len(sigmas)
                or any(a <= b for a, b in zip(sigmas, sigmas[1:]))
                or any(not math.isfinite(float(x)) or not 0 < float(x) <= 1 for x in sigmas)):
            raise ValueError("MAGI-2 RhymeFlow needs distinct positive sigmas and source timesteps.")
        if not all(isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > 0
                   for x in (context, unconditional_context)):
            raise ValueError("MAGI-2 RhymeFlow needs nonempty B=1 CFG text tensors.")
        if not isinstance(cfg, CFGConfig) or cfg.cfg_rescale != 0 or cfg.use_skimmed_cfg_linear:
            raise ValueError("MAGI-2 partial RhymeFlow does not support CFG rescale or skimming.")
        if not all(math.isfinite(float(x)) for x in (cfg.video_txt_guidance_scale,
                cfg.audio_txt_guidance_scale, cfg.cfg_trick_value, cfg.dynamic_cfg_cutoff_value,
                cfg.skimmed_cfg_scale)):
            raise ValueError("MAGI-2 RhymeFlow guidance scales must be finite.")
        refs = (ref_image_feat, ref_image_feat_len, ref_image_special_token_embedding)
        if any(x is not None for x in refs) and not all(isinstance(x, torch.Tensor) for x in refs):
            raise ValueError("MAGI-2 RhymeFlow reference images need features, lengths and special tokens.")
        self.pipeline = pipeline
        self.model = pipeline.transformer
        self.proxy = type(pipeline.data_proxy)(pipeline.data_proxy.config)
        self.context = context.detach().clone()
        self.unconditional_context = unconditional_context.detach().clone()
        self.refs = tuple(x.detach().clone() if x is not None else None for x in refs)
        self.cfg = cfg
        self.sigmas = tuple(float(x) for x in sigmas)
        self.timesteps = tuple(int(x) for x in timesteps)
        self.sampler = Magi2PreviewSampler(self.model, self.proxy, str(context.device), torch.bfloat16)
        self.cache: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        self.cache_budget_bytes = cache_budget_bytes
        self.cache_bound_bytes = None
        self.layout = None
        self.coordinates = None
        self.modalities = None
        self.last_index = -1
        self.closed = False
        self._validate_model()

    def _validate_model(self):
        model, pipeline = self.model, self.pipeline
        if (type(model) is not Transformer or type(model.block) is not TransformerBlock
                or type(pipeline.data_proxy) is not Magi2DataProxy
                or model.training or model.block.gradient_checkpointing or not model.block.layers
                or psm.get_world_size("cp") > 1 or psm.get_world_size("ep") > 1
                or getattr(pipeline, "_block_swap_manager", None) is not None
                or getattr(pipeline, "_block_hook_handles", ())
                or getattr(pipeline, "_moe_token_chunk_policy", None) is not None
                or getattr(pipeline, "_expert_feature_cache", None) is not None
                or getattr(model, "_mirai_basa_layout_factory", None) is not None
                or getattr(model.block, "_mirai_expert_lookahead", None) is not None
                or any(m._forward_hooks or m._forward_pre_hooks for m in (pipeline, model, model.block))):
            raise ValueError("MAGI-2 RhymeFlow requires an eager, resident single-device model in eval mode.")
        if self.proxy.t_patch_size != 1 or self.proxy.patch_size < 1:
            raise ValueError("MAGI-2 RhymeFlow requires temporal patch size one.")
        for layer in model.block.layers:
            attn = layer.attention
            experts = getattr(layer.mlp, "moe_mlp", None)
            backend = getattr(experts, "_mirai_moe_kernel_backend", None)
            if getattr(backend, "_paged_graph_provider", None) is not None:
                raise ValueError("MAGI-2 RhymeFlow requires resident experts without paged graphs.")
            if (type(layer) is not TransformerLayer or type(attn) is not Attention
                    or attn._mirai_attention_backend is not None
                    or getattr(attn, "_mirai_basa_execute", None) is not None
                    or any(m._forward_hooks or m._forward_pre_hooks for m in (layer, attn))):
                raise ValueError("MAGI-2 RhymeFlow needs native dense attention without layer hooks.")

    @property
    def cache_nbytes(self):
        return sum(t.numel() * t.element_size() for pair in self.cache if pair is not None for t in pair)

    def close(self):
        self.cache.clear()
        self.context = self.unconditional_context = None
        self.refs = ()
        self.coordinates = self.modalities = None
        self.closed = True

    def _reserve(self, tokens):
        widths = [layer.attention.num_heads_kv * layer.attention.head_dim for layer in self.model.block.layers]
        workspace_width = max(max(layer.attention.num_heads_kv, layer.attention.num_heads_q)
                              * layer.attention.head_dim for layer in self.model.block.layers)
        # Include retained histories plus transient replacement and Q/K/V workspace.
        bound = 2 * tokens * sum(widths[1:]) * 4 + 4 * tokens * workspace_width * 4
        budget = (
            MAGI2_RHYMEFLOW_CACHE_BUDGET_BYTES
            if self.cache_budget_bytes is None
            else self.cache_budget_bytes
        )
        if bound > budget:
            raise ValueError(f"MAGI-2 RhymeFlow K/V budget exceeded: {bound} bytes required.")
        self.cache_bound_bytes = bound
        self.cache = [None] * (len(widths) - 1)

    @torch.inference_mode()
    def __call__(self, video, audio, sigma, query_frames):
        if self.closed:
            raise RuntimeError("MAGI-2 RhymeFlow evaluator is closed.")
        self._validate_model()
        if (not isinstance(video, torch.Tensor) or video.ndim != 5 or video.shape[0] != 1
                or not video.is_floating_point() or video.shape[2] < 3
                or not isinstance(audio, torch.Tensor) or audio.ndim != 3 or audio.shape[0] != 1
                or not audio.is_floating_point() or audio.shape[1] < 1 or audio.device != video.device
                or video.shape[3] % self.proxy.patch_size or video.shape[4] % self.proxy.patch_size
                or video.shape[1] * self.proxy.patch_size**2 != self.model.config.video_in_channels
                or audio.shape[2] != self.model.config.audio_in_channels
                or any(x.device != video.device for x in (self.context, self.unconditional_context))):
            raise ValueError("MAGI-2 RhymeFlow requires compatible B=1 video and full audio latents.")
        if any(p.device != video.device for p in self.model.parameters()):
            raise ValueError("MAGI-2 RhymeFlow requires resident model parameters on the media device.")
        if (not isinstance(query_frames, tuple) or not query_frames
                or any(type(f) is not int for f in query_frames)
                or tuple(sorted(set(query_frames))) != query_frames
                or query_frames[0] < 0 or query_frames[-1] >= video.shape[2]):
            raise ValueError("MAGI-2 RhymeFlow query frames must be sorted unique native indices.")
        try:
            index = self.sigmas.index(float(sigma))
        except ValueError as exc:
            raise ValueError("MAGI-2 RhymeFlow received an unknown sigma.") from exc
        if index != self.last_index + 1:
            raise ValueError("MAGI-2 RhymeFlow requires ordered solver visits.")
        dense = len(query_frames) == video.shape[2]
        if not dense and self.last_index < 0:
            raise ValueError("MAGI-2 RhymeFlow requires a dense visit before partial queries.")
        t = torch.tensor(self.timesteps[index], device=video.device)
        model_input = self.sampler.prepare_model_input(
            latent=video, audio_latent=audio, txt_feat=self.context, null_txt_feat=self.unconditional_context,
            ref_audio_feat=audio.new_zeros((1, 0, audio.shape[2])), ref_video_feat=None,
            ref_image_feat=self.refs[0], ref_image_feat_len=self.refs[1],
            ref_image_special_token_embedding=self.refs[2], t=t, cfg_config=self.cfg,
        )
        try:
            predictions = self._forward(model_input, query_frames, dense)
            video_cfgs, audio_cfgs = self.sampler.precalculate_cfg([t], int(video.shape[2]), self.cfg)
            video_cfg = video_cfgs[0]
            if video_cfg.ndim == 5:
                video_cfg = video_cfg.index_select(2, torch.tensor(query_frames, device=video.device))
            selected = video.index_select(2, torch.tensor(query_frames, device=video.device))
            out_video, out_audio = self.sampler.cfg_velocity(
                predictions, video_cfg, audio_cfgs[0], cfg_config=self.cfg,
                latent=selected, audio_latent=audio,
            )
        except Exception:
            self.cache.clear()
            self.closed = True
            raise
        self.last_index = index
        return out_video.to(video.dtype), out_audio.to(audio.dtype)

    def _forward(self, model_input, frames, dense):
        packed = self.proxy.process_input(model_input)
        items = self.proxy.get_saved_data("simple_packed_data").items
        if len(items) != 2 or self.proxy.get_saved_data("pad_size") != 0:
            raise ValueError("MAGI-2 RhymeFlow requires two unpadded CFG documents.")
        per_frame = (int(model_input.x_t.shape[3]) // self.proxy.patch_size) * (
            int(model_input.x_t.shape[4]) // self.proxy.patch_size)
        frame_count = int(model_input.x_t.shape[2])
        if any(item.video_token_num != frame_count * per_frame for item in items):
            raise ValueError("MAGI-2 RhymeFlow received an unsupported packed video layout.")
        lengths = tuple(item.total_token_num for item in items)
        geometry = (tuple(model_input.x_t.shape), tuple(model_input.audio_x_t.shape), lengths,
                    model_input.x_t.dtype, model_input.x_t.device, model_input.audio_x_t.dtype)
        coords, modes = packed[1], packed[2]
        if self.layout is None:
            self._reserve(sum(lengths))
            self.layout, self.coordinates, self.modalities = geometry, coords.clone(), modes.clone()
        elif (geometry != self.layout or not torch.equal(coords, self.coordinates)
              or not torch.equal(modes, self.modalities)):
            raise ValueError("MAGI-2 RhymeFlow cannot change packed geometry or coordinates.")
        selected, active_lengths, offset = [], [], 0
        for item in items:
            chosen = [offset + f * per_frame + j for f in frames for j in range(per_frame)]
            chosen.extend(range(offset + item.video_token_num, offset + item.total_token_num))
            selected.extend(chosen)
            active_lengths.append(len(chosen))
            offset += item.total_token_num
        indices = torch.tensor(selected, device=coords.device, dtype=torch.long)
        scheduler = UlyssesScheduler()
        branch, _, _ = self.model._prepare_forward(scheduler, *packed)
        full_x, rope, full_varlen, full_dispatch, cp_sizes = branch
        active_modes = modes.index_select(0, indices).clone()
        active_modes[active_modes == Modality.TIME] = Modality.TEXT
        active_dispatch = ModalityDispatcher(active_modes, 3)
        q_bounds = torch.tensor([0, active_lengths[0], sum(active_lengths)], device=coords.device, dtype=torch.int32)
        varlen = VarlenHandler(q_bounds, full_varlen.cu_seqlens_k, max(active_lengths), max(lengths))
        active_rope = rope.index_select(0, indices)
        full_positions = full_dispatch.inv_permute_mapping.index_select(
            0, indices.index_select(0, active_dispatch.permute_mapping))
        full_x = full_dispatch._permute(full_x.to(torch.bfloat16))
        x = full_x.index_select(0, full_positions)
        for layer_no, layer in enumerate(self.model.block.layers):
            first = layer_no == 0
            source = full_x if first else x
            dispatcher = full_dispatch if first else active_dispatch
            n = layer.config_mhc.num_stream
            streams = source.reshape(source.shape[0], n, -1).contiguous()
            post, residual, attn_in = layer._forward_mhc_pre_attn(streams, dispatcher)
            attn_out = self._attention(layer.attention, attn_in, dispatcher, rope if first else active_rope,
                                       active_dispatch, indices, varlen, cp_sizes, layer_no, dense)
            if first:
                streams, post, residual = (z.index_select(0, full_positions) for z in (streams, post, residual))
            streams, post, residual, mlp_in = layer._forward_mhc_attn_to_mlp(
                streams, attn_out, post, residual, active_dispatch)
            mlp_out = layer.mlp(mlp_in, active_dispatch)
            x = layer._forward_mhc_post_mlp(streams, mlp_out, post, residual).reshape(len(indices), -1)
        x = active_dispatch._inv_permute(x)
        video_idx = (active_modes == Modality.VIDEO).nonzero().flatten()
        audio_idx = (active_modes == Modality.AUDIO).nonzero().flatten()
        output = self.model.post_adapter(x, video_idx, audio_idx)
        videos, audios, offset = [], [], 0
        for item, active_length in zip(items, active_lengths):
            video_tokens = len(frames) * per_frame
            part = output[offset:offset + active_length]
            videos.append(rearrange(part[:video_tokens, :item.video_channel],
                "(t h w) (ph pw c) -> c t (h ph) (w pw)", t=len(frames),
                h=item.h // item.patch_size, w=item.w // item.patch_size,
                ph=item.patch_size, pw=item.patch_size))
            audios.append(part[video_tokens:video_tokens + item.audio_feat_len, :item.audio_channel])
            offset += active_length
        return torch.stack(videos), torch.stack(audios)

    def _attention(self, attn, hidden, dispatcher, rope, active_dispatch, indices, varlen, cp_sizes, layer_no, dense):
        x = attn.pre_norm(hidden, modality_dispatcher=dispatcher)
        gate = attn.linear_g(x, modality_dispatcher=dispatcher).view(-1, attn.num_heads_q, 1)
        qkv = attn.linear_qkv(x, modality_dispatcher=dispatcher)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=1)
        q = attn.q_norm(q.view(-1, attn.num_heads_q, attn.head_dim), modality_dispatcher=dispatcher)
        k = attn.k_norm(k.view(-1, attn.num_heads_kv, attn.head_dim), modality_dispatcher=dispatcher)
        v = v.view(-1, attn.num_heads_kv, attn.head_dim)
        q, k, v, gate = (dispatcher._inv_permute(z) for z in (q, k, v, gate))
        sin, cos = rope.tensor_split(2, -1)
        rotate = getattr(attn, "_mirai_rotary", apply_rotary_emb_torch)
        q = rotate(q.unsqueeze(0), cos, sin).squeeze(0)
        k = rotate(k.unsqueeze(0), cos, sin).squeeze(0)
        if layer_no == 0:
            q, gate = q.index_select(0, indices), gate.index_select(0, indices)
        elif dense:
            if k.element_size() > 4 or v.element_size() > 4:
                raise ValueError("MAGI-2 RhymeFlow K/V dtype exceeds the reserved budget.")
            self.cache[layer_no - 1] = (k.detach(), v.detach())
        else:
            pair = self.cache[layer_no - 1]
            if pair is None:
                raise ValueError("MAGI-2 RhymeFlow CFG documents lack a dense K/V history.")
            full_k, full_v = pair
            full_k.index_copy_(0, indices, k)
            full_v.index_copy_(0, indices, v)
            k, v = full_k, full_v
        if attn.config.attn_softcap > 0 and 1 < k.shape[1] < q.shape[1]:
            factor = q.shape[1] // k.shape[1]
            k, v = k.repeat_interleave(factor, 1), v.repeat_interleave(factor, 1)
        out = flash_attn_with_sink(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), varlen,
                                   cp_sizes, attn.config.attn_softcap, attn.sinks, None)
        out = active_dispatch._permute(out)
        gate = active_dispatch._permute(gate)
        out = (out * torch.sigmoid(gate)).reshape(-1, attn.q_size).to(torch.bfloat16)
        return attn.linear_proj(out, modality_dispatcher=active_dispatch)


@torch.inference_mode()
def sample_magi2_rhymeflow(pipeline, *, request, prepared, noise, context, context_null,
                           denoise_steps, guidance_scale, generator, solver_name,
                           rhymeflow_keyframe_density, cfg_mode="batched", rhymeflow_similarity_threshold=None,
                           rhymeflow_cache_budget_bytes: int | None = None):
    from mirai.core.inference.rhymeflow_scheduler import (
        RhymeFlowSchedule, run_rhymeflow_joint_euler, uniform_keyframes, validate_similarity_threshold,
    )
    from mirai.core.models.magi2_preview.pipeline import resolve_magi2_audio_tokens

    validate_similarity_threshold(rhymeflow_similarity_threshold, density=rhymeflow_keyframe_density)
    if solver_name != "euler" or cfg_mode != "batched":
        raise ValueError("MAGI-2 partial RhymeFlow requires Euler and batched native CFG.")
    if (request.task != "text_to_video" or prepared.task != request.task or prepared.prompt_media is not None
            or prepared.source_latent is not None or prepared.condition_latent is not None or prepared.forward_media):
        raise ValueError("MAGI-2 partial RhymeFlow supports unconditioned text-to-video requests only.")
    if noise.ndim != 4:
        raise ValueError("MAGI-2 partial RhymeFlow requires CTHW initial noise.")
    video = noise.unsqueeze(0)
    tokens = resolve_magi2_audio_tokens(pipeline.options.audio_tokens, int(noise.shape[1]))
    if tokens < 1:
        raise ValueError("MAGI-2 partial RhymeFlow requires a full nonempty audio timeline.")
    audio = torch.randn((1, tokens, 64), device=noise.device, dtype=torch.float32, generator=generator)
    pipeline._refiner_generator_state = generator.get_state().detach().cpu().clone()
    evaluation = pipeline.runtime_config.evaluation_config
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(int(denoise_steps), device=noise.device, shift=float(evaluation.shift))
    sigmas = tuple(float(x) for x in scheduler.sigmas.tolist())
    timesteps = tuple(int(x) for x in scheduler.timesteps.detach().cpu().tolist())
    cfg = CFGConfig(use_cfg_trick=bool(evaluation.use_cfg_trick),
        cfg_trick_start_frame=int(evaluation.cfg_trick_start_frame), cfg_trick_value=float(evaluation.cfg_trick_value),
        use_dynamic_cfg=bool(evaluation.use_dynamic_cfg), dynamic_cfg_start_t=int(evaluation.dynamic_cfg_start_t),
        dynamic_cfg_cutoff_value=float(evaluation.dynamic_cfg_cutoff_value), video_txt_guidance_scale=float(guidance_scale),
        audio_txt_guidance_scale=float(evaluation.audio_txt_guidance_scale), use_ref_for_uncond=bool(evaluation.use_ref_for_uncond),
        use_skimmed_cfg_linear=bool(evaluation.use_skimmed_cfg_linear), skimmed_cfg_scale=float(evaluation.skimmed_cfg_scale),
        cfg_rescale=float(evaluation.cfg_rescale))
    schedule = RhymeFlowSchedule(uniform_keyframes(int(video.shape[2]), float(rhymeflow_keyframe_density)),
                                  warmup_steps=min(2, len(timesteps)),
                                  similarity_threshold=rhymeflow_similarity_threshold)
    evaluator = Magi2RhymeFlowEvaluator(pipeline, context=context, unconditional_context=context_null,
                                         cfg=cfg, sigmas=sigmas[:-1], timesteps=timesteps,
                                         cache_budget_bytes=rhymeflow_cache_budget_bytes)
    try:
        video, _audio = run_rhymeflow_joint_euler(video=video, audio=audio, sigmas=sigmas,
                                                   evaluator=evaluator, schedule=schedule)
    finally:
        evaluator.close()
    pipeline._refiner_context_pair = (context.detach().cpu(), context_null.detach().cpu())
    if pipeline._audio_enabled():
        from mirai.core.models.native_video import JointMediaLatents

        return JointMediaLatents(video=video[0], audio=_audio[0])
    return video[0]
