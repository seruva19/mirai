"""LingBot selected-query evaluator for the RhymeFlow Euler adaptation.

The scheduling/projection comes from https://arxiv.org/abs/2606.06309 and
https://github.com/Simon-Dcs/RhymeFlow. Reusing the most recent dense visit's
deeper non-key K/V is a causal approximation, not the paper's full recomputation.
"""

from __future__ import annotations

import math

import torch

from mirai.core.models.attention_backends import dispatch_attention
from mirai.core.models.lingbot_video.router_runtime import _clear_router_runtime_state
from mirai.vendors.lingbot_video.transformer_lingbot_video import (
    LingBotVideoSparseMoeBlock,
    _infer_bf16_fastmath,
    apply_rotary_emb,
    make_joint_position_ids,
)


# Includes the retained K/V for both CFG branches and two full-layer K/V
# work pairs, using at least float32 bytes per element.
LINGBOT_RHYMEFLOW_CACHE_BUDGET_BYTES = 24 * 1024 ** 3


class LingBotRhymeFlowEvaluator:
    """One clip's branch-local rolling K/V, released at the end of sampling."""

    def __init__(self, pipeline, *, context, unconditional_context, guidance_scale):
        self.pipeline = pipeline
        self.model = pipeline.transformer
        self.scale = float(guidance_scale)
        if not math.isfinite(self.scale):
            raise ValueError("RhymeFlow guidance scale must be finite.")
        if not all(isinstance(x, torch.Tensor) for x in (context, unconditional_context)):
            raise TypeError("RhymeFlow requires tensor conditioning for each CFG branch.")
        self.contexts = (context.detach().clone(), unconditional_context.detach().clone())
        self.cache: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.clip = None
        self.last_sigma = None
        self.closed = False
        self.cache_bound_bytes = None
        self._validate_model()

    def _validate_model(self):
        model, pipe = self.model, self.pipeline
        if model.training or tuple(model.config.patch_size)[0] != 1:
            raise ValueError("LingBot RhymeFlow requires eval mode and temporal patch size 1.")
        if (getattr(model, "_parallel_config", None) is not None
                or getattr(model, "_mirai_vsqa_policy", None) is not None
                or getattr(model, "_mirai_vsqa_inference_policy", None) is not None
                or getattr(model, "_mirai_block_swap_manager", None) is not None
                or getattr(model, "_mirai_compile_token_bucket_plan", None) is not None
                or getattr(model, "_mirai_mixture_of_depths_spec", None) is not None
                or getattr(model, "_mirai_prototypical_routing_enabled", False)
                or getattr(model, "_mirai_sharp_moe_enabled", False)
                or getattr(model, "_mirai_learned_prefetch_run", None) is not None
                or getattr(pipe, "_layer_router_policy", None) is not None
                or getattr(pipe, "_router_subset_policy", None) is not None
                or getattr(pipe, "_timestep_adapter_policy", None) is not None
                or getattr(getattr(pipe, "_expert_device_cache", None), "enabled", False)
                or getattr(getattr(pipe, "_timestep_capacity_policy", None), "enabled", False)
                or getattr(pipe, "_inference_routing_telemetry", False)
                or getattr(getattr(pipe, "_runtime_options", None), "fused_qkv_linear", False)):
            raise ValueError("LingBot RhymeFlow requires resident eager execution without dynamic routing or timestep adapter policies.")
        if not model.blocks:
            raise ValueError("LingBot RhymeFlow requires transformer blocks.")
        for block in model.blocks:
            attn = block.attn
            if (attn.backend != "auto" or getattr(attn, "_mirai_capture_received_attention", False)
                    or any(getattr(attn, name, None) is not None for name in (
                        "_mirai_sparse_cache", "_mirai_block_sparse_policy", "_mirai_basa_policy"))):
                raise ValueError("LingBot RhymeFlow supports only dense auto attention.")
            if isinstance(block.ffn, LingBotVideoSparseMoeBlock):
                router = block.ffn.router
                if (getattr(router, "_expert_choice_extension", None) is not None
                        or getattr(router, "saliency_harnessing", None) is not None
                        or any(getattr(router, name, None) is not None for name in (
                            "_route_selection_extension", "_router_logit_extension",
                            "_route_score_extension", "_lightweight_expert_extension",
                            "decoupled_routing"))
                        or block.ffn.get_diet_capture_observer() is not None
                        or getattr(block.ffn, "chain_of_experts", None) is not None):
                    raise ValueError("LingBot RhymeFlow requires token-choice routing without observers.")

    @property
    def cache_nbytes(self):
        return sum(t.numel() * t.element_size() for branch in self.cache.values()
                   for pair in branch for t in pair)

    def close(self):
        self.cache.clear()
        self.contexts = ()
        self.closed = True

    def _reserve_cache(self, sample):
        from mirai.core.models.lingbot_video.pipeline import _text_embeddings

        _, _, frames, height, width = sample.shape
        _, ph, pw = self.model.config.patch_size
        video_tokens = frames * (height // ph) * (width // pw)
        contexts = self.contexts if self.scale > 1.0 else self.contexts[:1]
        lengths = []
        for context in contexts:
            text = _text_embeddings({"t5": context}, batch=1,
                                    text_dim=self.model.config.text_dim, like=sample)
            if int(text.shape[1]) < 1:
                raise ValueError("LingBot RhymeFlow requires nonempty text conditioning.")
            lengths.append(video_tokens + int(text.shape[1]))
        element_bytes = max(4, sample.element_size())
        hidden = int(self.model.config.hidden_size)
        retained = 2 * (len(self.model.blocks) - 1) * sum(lengths) * hidden * element_bytes
        refresh_workspace = 4 * max(lengths) * hidden * element_bytes
        bound = retained + refresh_workspace
        if bound > LINGBOT_RHYMEFLOW_CACHE_BUDGET_BYTES:
            raise ValueError(
                f"LingBot RhymeFlow K/V budget exceeded: {bound} bytes required, "
                f"limit is {LINGBOT_RHYMEFLOW_CACHE_BUDGET_BYTES} bytes."
            )
        self.cache_bound_bytes = bound
        self._cache_element_bytes = element_bytes

    @torch.inference_mode()
    def __call__(self, sample: torch.Tensor, sigma: float, query_frames: tuple[int, ...]):
        if self.closed:
            raise RuntimeError("RhymeFlow evaluator is closed.")
        self._validate_model()
        if (not isinstance(sample, torch.Tensor) or sample.ndim != 5
                or not sample.is_floating_point() or sample.shape[0] != 1):
            raise ValueError("LingBot RhymeFlow requires floating B=1 video latents.")
        b, c, frames, height, width = sample.shape
        pt, ph, pw = self.model.config.patch_size
        if (c != self.model.config.in_channels or c != self.model.config.out_channels
                or frames < 3 or height <= 0 or width <= 0 or height % ph or width % pw):
            raise ValueError("LingBot RhymeFlow video geometry is incompatible with the native patch grid.")
        if (not isinstance(query_frames, tuple) or not query_frames
                or any(type(frame) is not int for frame in query_frames)
                or tuple(sorted(set(query_frames))) != query_frames
                or query_frames[0] < 0 or query_frames[-1] >= frames):
            raise ValueError("RhymeFlow query frames must be sorted unique native frame indices.")
        sigma = float(sigma)
        if not math.isfinite(sigma) or not 0 < sigma <= 1 or (self.last_sigma is not None and sigma >= self.last_sigma):
            raise ValueError("RhymeFlow visits must use strictly descending positive sigmas.")
        clip = (tuple(sample.shape), sample.dtype, sample.device)
        if self.clip is not None and self.clip != clip:
            raise ValueError("RhymeFlow evaluator cannot be reused for a different clip geometry or dtype.")
        dense = len(query_frames) == frames
        if not dense and not self.cache:
            raise ValueError("RhymeFlow requires a previous dense visit before partial queries.")
        if self.clip is None:
            self._reserve_cache(sample)
        self.clip = clip
        try:
            cond = self._branch(sample, sigma, query_frames, 0, dense)
            if self.scale > 1.0:
                uncond = self._branch(sample, sigma, query_frames, 1, dense)
                result = uncond + self.scale * (cond - uncond)
            else:
                result = cond
        except Exception:
            self.cache.clear()
            raise
        finally:
            _clear_router_runtime_state(self.model)
        self.last_sigma = sigma
        return result.to(dtype=sample.dtype)

    def _branch(self, sample, sigma, frames, branch, dense):
        from mirai.core.models.lingbot_video.pipeline import _text_embeddings

        model = self.model
        _, channels, total_frames, height, width = sample.shape
        _, ph, pw = model.config.patch_size
        gh, gw = height // ph, width // pw
        per_frame = gh * gw
        video_count = total_frames * per_frame
        tokens = sample.reshape(1, channels, total_frames, 1, gh, ph, gw, pw)
        tokens = tokens.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(1, video_count, ph * pw * channels)
        text = _text_embeddings({"t5": self.contexts[branch]}, batch=1,
                                text_dim=model.config.text_dim, like=sample)
        text_count = int(text.shape[1])
        if text_count < 1:
            raise ValueError("LingBot RhymeFlow requires nonempty text conditioning.")
        all_hidden = torch.cat((model.patch_embedder(tokens), model.text_embedder(text)), dim=1)
        rotary = model.rope(make_joint_position_ids(text_count, total_frames, gh, gw, sample.device)).unsqueeze(0)
        video_indices = [frame * per_frame + offset for frame in frames for offset in range(per_frame)]
        indices = torch.tensor(video_indices + list(range(video_count, video_count + text_count)),
                               device=sample.device, dtype=torch.long)
        x = all_hidden.index_select(1, indices)
        selected_rotary = rotary.index_select(1, indices)
        timestep = torch.tensor([sigma], device=sample.device, dtype=sample.dtype) * 1000.0
        temb = model.time_embedder(model.time_proj(timestep.float()))
        temb6 = model.time_modulation(temb).unsqueeze(1)
        previous = self.cache.get(branch)
        if not dense and (previous is None or len(previous) != len(model.blocks) - 1):
            raise ValueError("RhymeFlow CFG branch has no compatible dense context.")
        if previous is None:
            previous = [None] * (len(model.blocks) - 1)
            self.cache[branch] = previous
        for layer, block in enumerate(model.blocks):
            mod = temb6 + block.scale_shift_table.unsqueeze(0)
            shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.chunk(6, dim=-1)
            gate_a, gate_f = gate_a.tanh(), gate_f.tanh()
            dtype = getattr(block, "_mirai_compute_dtype", block.attn.to_q.weight.dtype)
            active_input = (block.norm1(x) * (1.0 + scale_a) + shift_a).to(dtype)
            # At layer zero the projected latents supply exact current K/V for
            # every frame; deeper missing hidden states come from the last visit.
            kv_input = ((block.norm1(all_hidden) * (1.0 + scale_a) + shift_a).to(dtype)
                        if layer == 0 else active_input)
            attn = block.attn
            q = attn.to_q(active_input).unflatten(2, (attn.num_heads, attn.head_dim))
            k = attn.to_k(kv_input).unflatten(2, (attn.num_heads, attn.head_dim))
            v = attn.to_v(kv_input).unflatten(2, (attn.num_heads, attn.head_dim))
            if k.element_size() > self._cache_element_bytes or v.element_size() > self._cache_element_bytes:
                raise ValueError("LingBot RhymeFlow K/V dtype exceeds its reserved byte budget.")
            fastmath = _infer_bf16_fastmath(attn, False)
            q = apply_rotary_emb(attn.norm_q(q, bf16_fastmath=fastmath), selected_rotary, bf16_fastmath=fastmath)
            k = apply_rotary_emb(attn.norm_k(k, bf16_fastmath=fastmath),
                                 rotary if layer == 0 else selected_rotary, bf16_fastmath=fastmath)
            if layer != 0 and not dense:
                k_full, v_full = previous[layer - 1]
                k_full.index_copy_(1, indices, k)
                v_full.index_copy_(1, indices, v)
                k, v = k_full, v_full
            elif layer != 0:
                previous[layer - 1] = (k.detach(), v.detach())
            out = dispatch_attention(q, k, v, backend="auto", self_attention=True)
            out = attn.to_out(out.flatten(2, 3).type_as(active_input))
            x = x + (gate_a * block.norm_post_attn(out)).to(x.dtype)
            router_input = block.norm2(x)
            ffn_input = (router_input * (1.0 + scale_f) + shift_f).to(dtype)
            if isinstance(block.ffn, LingBotVideoSparseMoeBlock):
                ffn_out = block.ffn(ffn_input, router_input=router_input.to(dtype),
                                    timestep_router_input=temb.unsqueeze(1))
            else:
                ffn_out = block.ffn(ffn_input)
            x = x + (gate_f * block.norm_post_ffn(ffn_out)).to(x.dtype)
        shift, scale = model.norm_out_modulation(temb).unsqueeze(1).chunk(2, dim=-1)
        x = model.norm_out(x) * (1.0 + scale) + shift
        output_dtype = getattr(model, "_mirai_compute_dtype", model.proj_out.weight.dtype)
        x = model.proj_out(x[:, :len(video_indices)].to(output_dtype))
        x = x.reshape(1, len(frames), gh, gw, 1, ph, pw, model.config.out_channels)
        return x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(1, model.config.out_channels, len(frames), height, width)
