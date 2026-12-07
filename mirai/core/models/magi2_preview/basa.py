"""MAGI-2 packed layout and native sink-aware sparse attention."""

from contextlib import contextmanager
import hashlib
import json
import math
from types import SimpleNamespace
import uuid

import torch

from mirai.core.models.basa_attention import basa_attention, coordinate_layout
from mirai.core.models.block_sparse_video_attention import BlockSparseRun


def magi2_basa_layout(coordinates, modalities, cu_seqlens):
    return coordinate_layout(coordinates, modalities, cu_seqlens, video_modality=0)


def magi2_basa_attention(module, query, key, value, layout, cp_split_sizes):
    from mirai.vendors.magi2_preview.model.magi2_preview import VarlenHandler, flash_attn_with_sink

    def window_backend(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
        # The vendor torch softcap reference broadcasts a single KV head but
        # requires explicit replication for intermediate GQA group counts.
        if module.config.attn_softcap > 0 and 1 < k.shape[1] < q.shape[1]:
            factor = q.shape[1] // k.shape[1]
            k, v = k.repeat_interleave(factor, dim=1), v.repeat_interleave(factor, dim=1)
        handler = VarlenHandler(cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
        return flash_attn_with_sink(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), handler, cp_split_sizes,
            module.config.attn_softcap, module.sinks, module._mirai_attention_backend,
        )

    return basa_attention(
        query.squeeze(0), key.squeeze(0), value.squeeze(0), layout=layout,
        policy=module._mirai_basa_policy, layer=module._mirai_basa_layer,
        window_backend=window_backend,
    )


def bind_magi2_basa(transformer, policy):
    if getattr(transformer, "_mirai_block_sparse_policy", None) is not None:
        raise ValueError("MAGI-2 sparse attention cannot share another sparse binding.")
    transformer._mirai_basa_layout_factory = magi2_basa_layout
    for index, layer in enumerate(transformer.block.layers):
        layer.attention._mirai_basa_policy = policy
        layer.attention._mirai_basa_layer = index
        layer.attention._mirai_basa_execute = magi2_basa_attention


def magi2_block_sparse_attention(module, query, key, value, layout, cp_split_sizes):
    run = getattr(module, "_mirai_block_sparse_run", None)
    if run is None:
        raise ValueError("MAGI-2 block-sparse attention requires a clip-scoped inference run.")
    if (torch.is_grad_enabled() or query.ndim != 4 or key.ndim != 4 or value.ndim != 4
            or query.shape[0] != 1 or key.shape[0] != 1 or value.shape[0] != 1
            or cp_split_sizes.numel() != 1 or int(cp_split_sizes.item()) != layout.tokens):
        raise ValueError("MAGI-2 block-sparse attention requires single-device packed inference.")
    softcap = float(module.config.attn_softcap)
    if not math.isfinite(softcap):
        raise ValueError("MAGI-2 attention softcap must be finite.")
    if run.selector is not None and run.selector.selector == "west":
        output_dtype = torch.bfloat16 if magi2_west_backend(value.device) == "fa3" else query.dtype
        query, key = magi2_west_attention_inputs(query, key, value)
        return run.attention(query.squeeze(0), key.squeeze(0), value.squeeze(0), layout=layout,
                             layer=module._mirai_block_sparse_layer, sink_logits=module.sinks,
                             softcap=max(softcap, 0.0)).to(output_dtype)
    return run.attention(
        query.to(value.dtype).squeeze(0),
        key.to(value.dtype).squeeze(0),
        value.squeeze(0),
        layout=layout,
        layer=module._mirai_block_sparse_layer,
        sink_logits=module.sinks,
        softcap=max(softcap, 0.0),
    )


def magi2_west_attention_inputs(query, key, value):
    if value.dtype != torch.bfloat16:
        raise ValueError("WEST MAGI-2 requires BF16 native attention values.")
    return query.to(torch.bfloat16), key.to(torch.bfloat16)


def magi2_west_backend(device):
    from mirai.vendors.magi2_preview.model.magi2_preview import _HAS_MAGI2_FAST_ATTENTION

    if device.type == "cuda" and _HAS_MAGI2_FAST_ATTENTION and torch.cuda.get_device_capability(device) == (9, 0):
        return "fa3"
    return "torch"


def bind_magi2_block_sparse(transformer, policy):
    layers = tuple(transformer.block.layers)
    if (not layers or getattr(transformer, "_mirai_basa_layout_factory", None) is not None
            or any(getattr(layer.attention, "_mirai_basa_execute", None) is not None
                   or getattr(layer.attention, "_mirai_attention_backend", None) is not None
                   for layer in layers)):
        raise ValueError("MAGI-2 block-sparse attention requires an unshared automatic backend.")
    transformer._mirai_basa_layout_factory = magi2_basa_layout
    transformer._mirai_block_sparse_policy = policy
    for index, layer in enumerate(layers):
        layer.attention._mirai_block_sparse_layer = index
        layer.attention._mirai_basa_execute = magi2_block_sparse_attention


@contextmanager
def bind_magi2_block_sparse_run(transformer, seed, *, pipeline=None):
    policy = getattr(transformer, "_mirai_block_sparse_policy", None)
    layers = tuple(transformer.block.layers)
    if (policy is None or getattr(transformer, "_mirai_block_sparse_run", None) is not None
            or any(getattr(layer.attention, "_mirai_block_sparse_run", None) is not None
                   or getattr(layer.attention, "_mirai_basa_execute", None) is not magi2_block_sparse_attention
                   for layer in layers)):
        raise ValueError("MAGI-2 block-sparse attention requires an unshared configured inference run.")
    run = Magi2BlockSparseRun(policy, seed, pipeline) if policy.selector == "west" else BlockSparseRun(policy, seed)
    if policy.selector != "none":
        from mirai.core.models.bsa_selectors import SelectorRun, WestPrior

        prior = None
        guard = None
        if policy.selector == "west":
            if pipeline is None or pipeline.get_training_model() is not transformer or transformer.training:
                raise ValueError("MAGI-2 WEST requires its loaded evaluation pipeline.")
            prior = WestPrior.load(policy.west_prior_path, model_sha256=magi2_west_fingerprint(pipeline))
            expected = {f"{branch}:{layer}:{step}" for branch in ("cond", "uncond")
                        for layer in range(len(layers)) for step in range(len(prior.sigmas))}
            if (prior.branches != ("cond", "uncond") or prior.sampler != "unipc"
                    or prior.cfg_scale <= 1 or prior.adapter_sha256 != magi2_west_adapter_signature(transformer)
                    or set(prior.maps) != expected
                    or any(len(prior.maps[f"{branch}:{index}:{step}"]) != layer.attention.num_heads_q
                           for branch in prior.branches for step in range(len(prior.sigmas))
                           for index, layer in enumerate(layers))):
                raise ValueError("WEST MAGI-2 family, adapter or attention topology differs from calibration.")
            guard = magi2_west_guard(pipeline)
            run.west_adapter_guard = guard
        run.selector = SelectorRun(policy.selector, run.clip, prior=prior,
                                   block_size=prior.block_size if prior is not None else 16,
                                   west_modifier_guard=guard)
    transformer._mirai_block_sparse_run = run
    try:
        for layer in layers:
            layer.attention._mirai_block_sparse_run = run
        yield run
    finally:
        for layer in layers:
            if getattr(layer.attention, "_mirai_block_sparse_run", None) is run:
                del layer.attention._mirai_block_sparse_run
        if getattr(transformer, "_mirai_block_sparse_run", None) is run:
            del transformer._mirai_block_sparse_run
        run.clear()


def configure_magi2_selector_schedule(run, video_scheduler, audio_scheduler, steps):
    """Use the paired native flow sigmas, excluding the terminal solver sigma."""
    if run.selector is None:
        return
    run.configure_timesteps(magi2_selector_sigmas(video_scheduler, audio_scheduler, steps))


def magi2_selector_sigmas(video_scheduler, audio_scheduler, steps):
    from mirai.vendors.magi2_preview.pipeline.sampler import FlowUniPCMultistepScheduler

    if type(steps) is not int or steps < 1:
        raise ValueError("MAGI-2 selector requires a positive native schedule length.")
    for scheduler in (video_scheduler, audio_scheduler):
        if (type(scheduler) is not FlowUniPCMultistepScheduler
                or scheduler.num_inference_steps != steps
                or scheduler.step_index is not None or scheduler.begin_index is not None
                or not isinstance(scheduler.sigmas, torch.Tensor) or scheduler.sigmas.ndim != 1
                or scheduler.sigmas.dtype != torch.float32 or scheduler.sigmas.device.type != "cpu"
                or scheduler.sigmas.numel() != steps + 1
                or not isinstance(scheduler.timesteps, torch.Tensor) or scheduler.timesteps.ndim != 1
                or scheduler.timesteps.dtype != torch.int64 or scheduler.timesteps.numel() != steps):
            raise ValueError("MAGI-2 selector requires unstarted native FP32 video and audio schedules.")
        sigmas = scheduler.sigmas
        if (not bool(torch.isfinite(sigmas).all()) or bool((sigmas[:-1] <= 0).any())
                or bool((sigmas[:-1] > 1).any()) or bool(sigmas[-1] < 0)
                or bool((sigmas[:-1] <= sigmas[1:]).any())):
            raise ValueError("MAGI-2 selector requires strictly decreasing valid flow sigmas.")
    if (not torch.equal(video_scheduler.sigmas, audio_scheduler.sigmas)
            or not torch.equal(video_scheduler.timesteps.cpu(), audio_scheduler.timesteps.cpu())):
        raise ValueError("MAGI-2 video and audio selector schedules must match exactly.")
    return video_scheduler.sigmas[:-1]


def magi2_west_adapter_signature(model):
    from mirai.core.models.bsa_selectors import west_adapter_signature
    from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA
    from mirai.core.models.magi2_preview.pipeline import LowRankWeight

    settings = []
    for name, module in model.named_modules():
        if isinstance(module, LowRankWeight):
            scales = (float(module.scale), float(module.runtime_scale))
            if module.training or not all(math.isfinite(value) for value in scales):
                raise ValueError("WEST requires finite evaluation adapter settings.")
            settings.append((name, module.shape, module.rank, scales))
        elif isinstance(module, ActiveExpertLoRA):
            if (module.training or module._timestep_mask_per_sample is not None
                    or module._timestep_mask_uniform is not None or module._tc_gate_hypernet is not None
                    or module.has_condenser()):
                raise ValueError("WEST does not support dynamic or condenser expert adapters.")
            scales = (float(module._lora_scale), float(module._rank_schedule_scale), float(module._alpha()))
            if not all(math.isfinite(value) for value in scales):
                raise ValueError("WEST requires finite evaluation adapter settings.")
            settings.append((name, module.rank, module.use_rslora, module._expert_selection_active,
                             module.compact_expert_ids() if hasattr(module, "compact_expert_ids") else None,
                             scales))
    data = (west_adapter_signature(model), settings)
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def magi2_west_settings(pipeline):
    model = pipeline.get_training_model()
    parameter = next(model.parameters(), None)
    if parameter is None or parameter.device.type == "meta":
        raise ValueError("WEST MAGI-2 requires loaded resident weights.")
    evaluation = pipeline.runtime_config.evaluation_config
    floats = tuple(float(getattr(evaluation, name)) for name in (
        "shift", "audio_txt_guidance_scale", "cfg_trick_value", "dynamic_cfg_cutoff_value",
        "skimmed_cfg_scale", "cfg_rescale"))
    if (model.training or not all(math.isfinite(value) for value in floats) or floats[0] <= 0
            or evaluation.use_dynamic_cfg or evaluation.use_skimmed_cfg_linear or evaluation.use_ref_for_uncond
            or getattr(pipeline, "_sampler_graph_mode", "off") != "off"
            or getattr(pipeline, "_refine_settings", None) is not None):
        raise ValueError("WEST MAGI-2 requires finite static sampling without reference, graph or refiner.")
    flags = (bool(evaluation.use_cfg_trick), int(evaluation.cfg_trick_start_frame),
             int(evaluation.dynamic_cfg_start_t), bool(evaluation.use_negative_prompt))
    return (floats, flags, (parameter.device.type, magi2_west_backend(parameter.device), "bf16"),
            int(pipeline.options.audio_tokens), repr(pipeline.data_proxy.config),
            int(pipeline.data_proxy.t_patch_size), int(pipeline.data_proxy.patch_size),
            magi2_west_adapter_signature(model))


def magi2_west_topology(model, *, check_finite=True):
    result = []
    for layer in model.block.layers:
        attention = layer.attention
        softcap = float(attention.config.attn_softcap)
        sink = attention.sinks
        if (not math.isfinite(softcap) or not isinstance(sink, torch.Tensor) or sink.ndim != 2
                or sink.shape[1] != attention.num_heads_q
                or check_finite and not bool(torch.isfinite(sink).all())
                or attention.num_heads_kv < 1 or attention.num_heads_q % attention.num_heads_kv):
            raise ValueError("WEST requires finite MAGI-2 sinks, softcap and valid GQA topology.")
        result.append((attention.num_heads_q, attention.num_heads_kv, attention.head_dim,
                       tuple(sink.shape), max(softcap, 0.0)))
    return tuple(result)


def magi2_west_fingerprint(pipeline):
    from mirai.core.models.bsa_selectors import fingerprint_west_model

    model = pipeline.get_training_model()
    settings, topology = magi2_west_settings(pipeline), magi2_west_topology(model)
    data = ("magi2-preview.west.sink-softcap.v1", fingerprint_west_model(model), repr(model.config),
            settings, topology)
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def magi2_west_guard(pipeline):
    model = pipeline.get_training_model()
    layers = tuple(model.block.layers)
    settings, topology = magi2_west_settings(pipeline), magi2_west_topology(model)
    try:
        sinks = tuple((layer.attention.sinks, layer.attention.sinks._version) for layer in layers)
    except RuntimeError as exc:
        raise ValueError("WEST MAGI-2 sinks require mutation version counters.") from exc

    def guard(request=None, sink_logits=None, softcap=0.0):
        if (pipeline.get_training_model() is not model or model.training
                or tuple(model.block.layers) != layers or magi2_west_settings(pipeline) != settings
                or magi2_west_topology(model, check_finite=False) != topology
                or any(layer.attention.training or getattr(layer.attention, "_mirai_attention_backend", None)
                       is not None for layer in layers)
                or any(layer.attention.sinks is not sink or sink._version != version
                       for layer, (sink, version) in zip(layers, sinks))):
            raise ValueError("WEST MAGI-2 sampling, adapter or attention settings changed after binding.")
        if request is not None:
            if not 0 <= request.layer < len(layers):
                raise ValueError("WEST MAGI-2 layer is outside its calibrated topology.")
            attention = layers[request.layer].attention
            if (sink_logits is not attention.sinks or softcap != topology[request.layer][-1]
                    or (request.query.device.type, magi2_west_backend(request.query.device), "bf16") != settings[2]
                    or request.query.shape[1] != attention.num_heads_q
                    or request.key.shape[1] != attention.num_heads_kv
                    or request.query.shape[-1] != attention.head_dim):
                raise ValueError("WEST MAGI-2 attention modifiers or GQA topology differ from calibration.")

    return guard


def validate_magi2_west_sampling(*, sampler, geometry, cfg_scale, solver, expected):
    from mirai.vendors.magi2_preview.pipeline.sampler import FlowUniPCMultistepScheduler

    if (sampler != "unipc" or not math.isfinite(cfg_scale) or cfg_scale <= 1
            or type(solver) is not FlowUniPCMultistepScheduler
            or (sampler, tuple(geometry), float(cfg_scale)) != expected):
        raise ValueError("WEST MAGI-2 sampler, geometry or CFG scale differs from calibration.")


class Magi2BlockSparseRun(BlockSparseRun):
    requires_sampling_lineage = True
    requires_native_sampling_geometry = True

    def __init__(self, policy, seed, pipeline):
        super().__init__(policy, seed)
        self.pipeline = pipeline
        self.sampling_ready = False

    def configure_sampling(self, *, sampler, geometry, cfg_scale, solver):
        prior = self.selector.prior
        if self.sampling_ready:
            raise ValueError("WEST sampling can only be configured once.")
        validate_magi2_west_sampling(sampler=sampler, geometry=geometry, cfg_scale=cfg_scale, solver=solver,
                                     expected=(prior.sampler, prior.geometry, prior.cfg_scale))
        self.sampling_ready = True

    def configure_timesteps(self, timesteps):
        if not self.sampling_ready:
            raise ValueError("WEST MAGI-2 sampling lineage must be configured first.")
        super().configure_timesteps(timesteps)


class Magi2WestCaptureRun:
    requires_sampling_lineage = True
    requires_native_sampling_geometry = True

    def __init__(self, pipeline, accumulator, seed):
        self.pipeline, self.accumulator = pipeline, accumulator
        self.clip = f"west-{int(seed)}-{uuid.uuid4().hex}"
        self.selector = self
        self.guard = magi2_west_guard(pipeline)
        self.step = self.branch = None
        self.next_call = self.next_layer = 0
        self.invalid = self.sampling_ready = self.schedule_ready = False

    def configure_sampling(self, *, sampler, geometry, cfg_scale, solver):
        if self.sampling_ready:
            raise ValueError("WEST sampling can only be configured once.")
        validate_magi2_west_sampling(sampler=sampler, geometry=geometry, cfg_scale=cfg_scale, solver=solver,
                                     expected=(self.accumulator.sampler, self.accumulator.geometry,
                                               self.accumulator.cfg_scale))
        self.sampling_ready = True

    def configure_timesteps(self, timesteps):
        schedule = tuple(float(value) for value in timesteps.detach().cpu().tolist())
        if not self.sampling_ready or self.schedule_ready or schedule != self.accumulator.sigmas:
            raise ValueError("WEST capture schedule changed.")
        self.schedule_ready = True

    def begin_branch(self, step, branch):
        branches = self.accumulator.branches
        expected = (self.next_call // len(branches), branches[self.next_call % len(branches)])
        if (self.invalid or not self.sampling_ready or not self.schedule_ready or self.branch is not None
                or (step, branch) != expected or step >= len(self.accumulator.sigmas)):
            raise ValueError("WEST capture requires every step and CFG branch in order.")
        self.step, self.branch, self.next_layer = step, branch, 0

    def end_branch(self):
        if self.branch is None or self.next_layer != len(self.pipeline.transformer.block.layers):
            self.invalid = True
        else:
            self.next_call += 1
        self.step = self.branch = None

    def observe(self, query, key, value, *, layout, layer, attention, cp_split_sizes):
        from mirai.core.models.block_sparse_video_attention import BlockSparseRequest

        if (self.branch is None or layer != self.next_layer or torch.is_grad_enabled()
                or query.ndim != 4 or key.ndim != 4 or query.shape[0] != 1 or key.shape[0] != 1
                or cp_split_sizes.numel() != 1 or int(cp_split_sizes.item()) != layout.tokens
                or attention is not self.pipeline.transformer.block.layers[layer].attention):
            raise ValueError("WEST MAGI-2 capture requires ordered single-device packed inference.")
        query, key = magi2_west_attention_inputs(query, key, value)
        request = BlockSparseRequest(query.squeeze(0), key.squeeze(0), layout, step=self.step,
                                     branch=self.branch, layer=layer, clip=self.clip)
        softcap = max(float(attention.config.attn_softcap), 0.0)
        self.guard(request, attention.sinks, softcap)
        self.accumulator.observe(request, sink_logits=attention.sinks, softcap=softcap)
        self.next_layer += 1

    def finish(self):
        expected = len(self.accumulator.sigmas) * len(self.accumulator.branches)
        if self.invalid or self.branch is not None or self.next_call != expected:
            raise ValueError("WEST capture trajectory is incomplete.")


class Magi2WestCaptureConsumer:
    cfg_mode = "batched"

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def _model(self):
        model = self.pipeline.get_training_model()
        if model is None or model.training or not model.block.layers:
            raise ValueError("WEST capture requires a loaded MAGI-2 evaluation denoiser.")
        return model

    def source_fingerprint(self):
        self._model()
        return magi2_west_fingerprint(self.pipeline)

    def adapter_signature(self):
        return magi2_west_adapter_signature(self._model())

    def layer_count(self):
        return len(self._model().block.layers)

    def capture_shape(self, geometry):
        model = self._model()
        _, frames, height, width = self.pipeline.preview_latent_geometry(
            frame_count=geometry[0], height=geometry[1], width=geometry[2])
        proxy = self.pipeline.data_proxy
        patches = (int(proxy.t_patch_size), int(proxy.patch_size), int(proxy.patch_size))
        dimensions = (frames, height, width)
        if any(size < 1 or dim % size for dim, size in zip(dimensions, patches)):
            raise ValueError("WEST MAGI-2 latent geometry must be divisible by the native patch sizes.")
        return tuple(dim // size for dim, size in zip(dimensions, patches)), tuple(
            int(layer.attention.num_heads_q) for layer in model.block.layers)

    def calibration_solver(self, *, sampler, steps, geometry, cfg_scale, device):
        from mirai.vendors.magi2_preview.pipeline.sampler import FlowUniPCMultistepScheduler

        self._model()
        magi2_west_settings(self.pipeline)
        video, audio = FlowUniPCMultistepScheduler(), FlowUniPCMultistepScheduler()
        shift = float(self.pipeline.runtime_config.evaluation_config.shift)
        for scheduler in (video, audio):
            scheduler.set_timesteps(steps, device=device, shift=shift)
        validate_magi2_west_sampling(sampler=sampler, geometry=geometry, cfg_scale=cfg_scale, solver=video,
                                     expected=(sampler, tuple(geometry), cfg_scale))
        return SimpleNamespace(timesteps=magi2_selector_sigmas(video, audio, steps).clone())

    @contextmanager
    def bind(self, accumulator, seed):
        model = self._model()
        layers = tuple(model.block.layers)
        if (getattr(model, "_mirai_basa_layout_factory", None) is not None
                or getattr(model, "_mirai_block_sparse_policy", None) is not None
                or getattr(model, "_mirai_block_sparse_run", None) is not None
                or any(layer.attention.training or any(getattr(layer.attention, name, None) is not None
                       for name in ("_mirai_basa_execute", "_mirai_attention_backend", "_mirai_block_sparse_run",
                                    "_mirai_west_capture_run", "_mirai_sparse_cache")) for layer in layers)):
            raise ValueError("WEST MAGI-2 capture requires unshared dense automatic attention.")
        run = Magi2WestCaptureRun(self.pipeline, accumulator, seed)
        absent = object()
        originals = []

        def bind(target, name, value):
            originals.append((target, name, getattr(target, name, absent)))
            setattr(target, name, value)

        try:
            bind(model, "_mirai_basa_layout_factory", magi2_basa_layout)
            bind(model, "_mirai_block_sparse_policy", run)
            bind(model, "_mirai_block_sparse_run", run)
            for index, layer in enumerate(layers):
                bind(layer.attention, "_mirai_west_capture_run", run)
                bind(layer.attention, "_mirai_west_capture_layer", index)
            yield run
        finally:
            for target, name, original in reversed(originals):
                if original is absent:
                    delattr(target, name)
                else:
                    setattr(target, name, original)
