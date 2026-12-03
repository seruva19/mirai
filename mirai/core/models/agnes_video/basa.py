"""Agnes packed video/audio/text layout for sparse attention."""

from contextlib import contextmanager
import hashlib
import json
import math
import uuid

from mirai.core.models.basa_attention import coordinate_layout
from mirai.core.models.block_sparse_video_attention import BlockSparseRun


def agnes_basa_layout(coordinates, modalities, cu_seqlens):
    return coordinate_layout(coordinates, modalities, cu_seqlens, video_modality=0)


def bind_agnes_basa(transformer, policy):
    if getattr(transformer, "_mirai_block_sparse_policy", None) is not None:
        raise ValueError("Agnes sparse attention cannot share another sparse binding.")
    transformer._mirai_basa_layout_factory = agnes_basa_layout
    for index, layer in enumerate(transformer.block.layers):
        layer.attention._mirai_basa_policy = policy
        layer.attention._mirai_basa_layer = index


def bind_agnes_block_sparse(transformer, policy):
    layers = tuple(transformer.block.layers)
    if (not layers or getattr(transformer, "_mirai_basa_layout_factory", None) is not None
            or getattr(transformer, "_mirai_block_sparse_policy", None) is not None
            or any(getattr(layer.attention, "_mirai_basa_policy", None) is not None
                   or getattr(layer.attention, "_mirai_block_sparse_policy", None) is not None
                   or str(layer.attention.backend).strip().lower() != "auto" for layer in layers)):
        raise ValueError("Agnes block-sparse attention requires an unshared automatic backend.")
    transformer._mirai_basa_layout_factory = agnes_basa_layout
    transformer._mirai_block_sparse_policy = policy
    for index, layer in enumerate(layers):
        layer.attention._mirai_block_sparse_policy = policy
        layer.attention._mirai_block_sparse_layer = index


def agnes_west_adapter_signature(transformer):
    from mirai.core.models.agnes_video.lora import ModalityLoRALinear
    from mirai.core.models.bsa_selectors import west_adapter_signature

    settings = []
    for name, module in transformer.named_modules():
        if isinstance(module, ModalityLoRALinear):
            scale = float(module.runtime_scale)
            if module.training or not math.isfinite(scale):
                raise ValueError("WEST requires finite evaluation adapter settings.")
            settings.append((name, module.rank, scale))
    data = (west_adapter_signature(transformer), settings)
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def agnes_west_settings(pipeline):
    transformer = pipeline.get_training_model()
    settings = (float(pipeline.options.get("fps", 30)),
                float(pipeline.options.get("audio_guidance_scale", 5.0)),
                float(pipeline.options.get("guidance_low_scale", 2.0)))
    if not all(math.isfinite(value) for value in settings) or settings[0] <= 0:
        raise ValueError("WEST requires finite Agnes sampling settings and positive fps.")
    return (settings, tuple(pipeline._native_assets().audio_geometry()), str(pipeline._compute_dtype),
            agnes_west_adapter_signature(transformer))


def agnes_west_fingerprint(pipeline):
    from mirai.core.models.bsa_selectors import fingerprint_west_model

    model = pipeline.get_training_model()
    layers = tuple(model.block.layers)
    data = ("agnes-video.west.v1", fingerprint_west_model(model), repr(model.config),
            agnes_west_settings(pipeline),
            tuple((layer.attention.num_heads_q, layer.attention.num_heads_kv,
                   layer.attention.released_inference_attention) for layer in layers))
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_agnes_west_sampling(pipeline, *, sampler, geometry, cfg_scale, solver, expected):
    from mirai.core.models.agnes_video.sampler import AgnesDDIMFlowSolver, AgnesFlowUniPCMultistepSolver

    if (sampler != "unipc" or cfg_scale < 1
            or type(solver) is not (AgnesDDIMFlowSolver if cfg_scale == 1 else AgnesFlowUniPCMultistepSolver)
            or (sampler, tuple(geometry), float(cfg_scale)) != expected):
        raise ValueError("WEST Agnes sampler, geometry or CFG scale differs from calibration.")
    audio_scale = float(pipeline.options.get("audio_guidance_scale", 5.0))
    low_scale = float(pipeline.options.get("guidance_low_scale", 2.0))
    if cfg_scale > 1 and any(audio_scale == 1 and (cfg_scale if int(t) > 500 else low_scale) == 1
                             for t in solver.source_timesteps.tolist()):
        raise ValueError("WEST requires the same Agnes CFG branch inventory at every step.")


class AgnesBlockSparseRun(BlockSparseRun):
    def __init__(self, policy, seed, pipeline):
        super().__init__(policy, seed)
        self.pipeline = pipeline
        self.requires_sampling_lineage = policy.selector == "west"

    def configure_sampling(self, *, sampler, geometry, cfg_scale, solver):
        prior = self.selector.prior if self.selector is not None else None
        if prior is not None:
            validate_agnes_west_sampling(self.pipeline, sampler=sampler, geometry=geometry,
                                         cfg_scale=cfg_scale, solver=solver,
                                         expected=(prior.sampler, prior.geometry, prior.cfg_scale))


@contextmanager
def bind_agnes_block_sparse_run(pipeline, seed):
    transformer = pipeline.transformer

    policy = getattr(transformer, "_mirai_block_sparse_policy", None)
    layers = tuple(transformer.block.layers)
    if (policy is None or not layers or getattr(transformer, "_mirai_block_sparse_run", None) is not None
            or any(getattr(layer.attention, "_mirai_block_sparse_run", None) is not None
                   or getattr(layer.attention, "_mirai_block_sparse_policy", None) is not policy
                   or str(layer.attention.backend).strip().lower() != "auto" for layer in layers)):
        raise ValueError("Agnes block-sparse attention requires an unshared configured inference run.")
    run = AgnesBlockSparseRun(policy, seed, pipeline)
    if policy.selector != "none":
        from mirai.core.models.bsa_selectors import SelectorRun, WestPrior

        prior = None
        if policy.selector == "west":
            prior = WestPrior.load(policy.west_prior_path, model_sha256=agnes_west_fingerprint(pipeline))
            adapter = agnes_west_adapter_signature(transformer)
            expected = {f"{branch}:{layer}:{step}" for branch in prior.branches
                        for layer in range(len(layers)) for step in range(len(prior.sigmas))}
            if (not prior.branches or prior.sampler != "unipc" or prior.adapter_sha256 != adapter
                    or set(prior.maps) != expected
                    or any(len(prior.maps[f"{branch}:{index}:{step}"]) != layer.attention.num_heads_q
                           for branch in prior.branches for step in range(len(prior.sigmas))
                           for index, layer in enumerate(layers))):
                raise ValueError("WEST Agnes adapter, family or attention topology differs from calibration.")
            settings = agnes_west_settings(pipeline)

            def guard_west_adapters():
                if transformer.training or agnes_west_settings(pipeline) != settings:
                    raise ValueError("WEST Agnes sampling or adapter settings changed after binding.")

            run.west_adapter_guard = guard_west_adapters
        run.selector = SelectorRun(policy.selector, run.clip, prior=prior,
                                   block_size=prior.block_size if prior is not None else 16)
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


class AgnesWestCaptureRun:
    """Observe complete native CFG trajectories without replacing attention."""

    requires_sampling_lineage = True

    def __init__(self, pipeline, accumulator, seed):
        self.pipeline, self.accumulator = pipeline, accumulator
        self.clip = f"west-{int(seed)}-{uuid.uuid4().hex}"
        self.settings = agnes_west_settings(pipeline)
        self.branch = self.step = None
        self.next_call = self.next_layer = 0
        self.invalid = self.sampling_ready = self.schedule_ready = False

    def configure_sampling(self, *, sampler, geometry, cfg_scale, solver):
        if self.sampling_ready:
            raise ValueError("WEST sampling can only be configured once.")
        validate_agnes_west_sampling(self.pipeline, sampler=sampler, geometry=geometry,
                                     cfg_scale=cfg_scale, solver=solver,
                                     expected=(self.accumulator.sampler, self.accumulator.geometry,
                                               self.accumulator.cfg_scale))
        self.sampling_ready = True

    def configure_timesteps(self, timesteps):
        schedule = tuple(float(value) for value in timesteps.detach().cpu().tolist())
        if self.schedule_ready or schedule != self.accumulator.sigmas:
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
        self.branch = self.step = None

    def observe(self, query, key, *, layout, layer):
        from mirai.core.models.block_sparse_video_attention import BlockSparseRequest

        if (self.branch is None or layer != self.next_layer or self.pipeline.transformer.training
                or agnes_west_settings(self.pipeline) != self.settings):
            raise ValueError("WEST Agnes capture layer order or settings changed.")
        self.accumulator.observe(BlockSparseRequest(query, key, layout, step=self.step, branch=self.branch,
                                                    layer=layer, clip=self.clip))
        self.next_layer += 1

    def finish(self):
        expected = len(self.accumulator.sigmas) * len(self.accumulator.branches)
        if self.invalid or self.branch is not None or self.next_call != expected:
            raise ValueError("WEST capture trajectory is incomplete.")


class AgnesWestCaptureConsumer:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def _model(self):
        model = self.pipeline.get_training_model()
        if model is None or model.training or not model.block.layers:
            raise ValueError("WEST capture requires a loaded Agnes evaluation denoiser.")
        return model

    def source_fingerprint(self):
        self._model()
        return agnes_west_fingerprint(self.pipeline)

    def adapter_signature(self):
        return agnes_west_adapter_signature(self._model())

    def layer_count(self):
        return len(self._model().block.layers)

    def capture_shape(self, geometry):
        model = self._model()
        _, frames, height, width = self.pipeline.preview_latent_geometry(
            frame_count=geometry[0], height=geometry[1], width=geometry[2])
        if height % 2 or width % 2:
            raise ValueError("WEST Agnes latent spatial dimensions must be divisible by two.")
        return (frames, height // 2, width // 2), tuple(
            int(layer.attention.num_heads_q) for layer in model.block.layers)

    def calibration_solver(self, *, sampler, steps, geometry, cfg_scale, device):
        from mirai.core.models.agnes_video.sampler import build_agnes_solver

        if sampler != "unipc" or cfg_scale < 1:
            raise ValueError("WEST Agnes calibration requires UniPC and CFG scale at least one.")
        target = self.pipeline.preview_latent_geometry(
            frame_count=geometry[0], height=geometry[1], width=geometry[2])
        shift = self.pipeline.resolve_flow_shift_for_latent_shape((1, *target))
        solver = build_agnes_solver(num_inference_steps=steps, shift=shift, device=device,
                                    stochastic=cfg_scale == 1)
        validate_agnes_west_sampling(self.pipeline, sampler=sampler, geometry=geometry,
                                     cfg_scale=cfg_scale, solver=solver,
                                     expected=(sampler, tuple(geometry), cfg_scale))
        return solver

    @contextmanager
    def bind(self, accumulator, seed):
        model = self._model()
        layers = tuple(model.block.layers)
        if (getattr(model, "_mirai_basa_layout_factory", None) is not None
                or getattr(model, "_mirai_block_sparse_policy", None) is not None
                or getattr(model, "_mirai_block_sparse_run", None) is not None
                or any(layer.attention.training or str(layer.attention.backend).strip().lower() != "auto"
                       or any(getattr(layer.attention, name, None) is not None for name in (
                           "_mirai_basa_policy", "_mirai_block_sparse_policy", "_mirai_block_sparse_run",
                           "_mirai_west_capture_run", "_mirai_sparse_cache")) for layer in layers)):
            raise ValueError("WEST Agnes capture requires unshared dense automatic attention.")
        run = AgnesWestCaptureRun(self.pipeline, accumulator, seed)
        absent = object()
        originals = []

        def bind(target, name, value):
            originals.append((target, name, getattr(target, name, absent)))
            setattr(target, name, value)

        try:
            bind(model, "_mirai_basa_layout_factory", agnes_basa_layout)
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
