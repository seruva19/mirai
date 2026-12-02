"""LingBot's joint video/text layout for sparse attention."""

from contextlib import contextmanager
from dataclasses import replace
import hashlib
import math
import time
import uuid

import torch

from mirai.core.models.basa_attention import BasaLayout, BasaSample


ALLOT_BASA_MAPPING = "basa.1d_visual_window_tokens.v1"
ALLOT_BSA_BACKEND = "torch.eager.block_sparse.v1"
ALLOT_BSA_MAPPINGS = {
    mode: f"bsa.{mode}.ceil_group_budget.v1" for mode in ("ab_sparse", "hva", "spade")
}


def allot_device_profile(tensor):
    """Describe the execution device used by a measured latency profile."""
    device = tensor.device
    if device.type == "cuda":
        capability = torch.cuda.get_device_capability(device)
        name = torch.cuda.get_device_name(device)
        hardware = f"cuda:{name}:sm{capability[0]}{capability[1]}"
    else:
        hardware = device.type
    return f"{hardware}|torch={torch.__version__}|cuda={torch.version.cuda}"


def allot_backend_identity(backend, device):
    """Record which packed-attention implementation automatic selection uses."""
    if backend != "auto":
        return str(backend)
    from mirai.core.models.attention_backends import attention_backend_status

    for candidate in ("flash4", "flash3"):
        if attention_backend_status(candidate, device=device, varlen=True).available:
            return f"auto:{candidate}"
    return "auto:sdpa"


def allot_basa_window(density, visual_grid):
    """Map a target visual-window fraction to an exact integer window size.

    The fraction describes the maximum candidate video window, not the actual
    number of visible query-key pairs; partial windows and global text differ.
    """
    if type(density) not in (int, float) or not math.isfinite(density) or not 0 < density <= 1:
        raise ValueError("ALLOT density must be finite and in (0, 1].")
    count = math.prod(visual_grid)
    size = round(density * count)
    if size < 1 or size > count or not math.isclose(density, size / count, rel_tol=0, abs_tol=1e-12):
        raise ValueError("ALLOT density cannot be represented by this BASA window mapping.")
    return size


class LingBotBasaDensityConsumer:
    """Bind a validated allocation to LingBot's sparse attention hooks."""

    def __init__(self, pipeline, model_type):
        self.pipeline = pipeline
        self.model_type = model_type

    def _strategy(self, model):
        blocks = tuple(model.blocks)
        policy = getattr(model, "_mirai_block_sparse_policy", None)
        if policy is not None:
            if (not blocks or policy.mode not in ALLOT_BSA_MAPPINGS or policy.selector != "none"
                    or policy.execution_planner != "off"
                    or any(getattr(block.attn, "_mirai_block_sparse_policy", None) != policy
                           or block.attn.backend != "auto" for block in blocks)):
                raise ValueError("ALLOT block-sparse requires the built-in selector and no execution planner.")
            return ALLOT_BSA_MAPPINGS[policy.mode], ALLOT_BSA_BACKEND
        parameter = next(model.parameters(), None)
        policies = tuple(getattr(block.attn, "_mirai_basa_policy", None) for block in blocks)
        if parameter is None or not blocks:
            raise ValueError("ALLOT requires nonempty model layers and parameters.")
        backends = {allot_backend_identity(block.attn.backend, parameter.device) for block in blocks}
        if (len(backends) != 1
                or any(policy is None or policy.mode != "basa" or policy.layout != "1d"
                       for policy in policies)):
            raise ValueError("ALLOT requires one 1-D BASA or supported block-sparse attention strategy.")
        return ALLOT_BASA_MAPPING, next(iter(backends))

    def source_fingerprint(self, mapping):
        model = self.pipeline.get_training_model()
        if mapping in ALLOT_BSA_MAPPINGS.values():
            from mirai.core.models.bsa_selectors import fingerprint_west_model

            return fingerprint_west_model(model)
        from mirai.core.moe.routing.esea_schedule import fingerprint_model

        return fingerprint_model(model)

    def candidates(self, lineage, *, window_sizes=None, densities=None):
        if lineage.mapping == ALLOT_BASA_MAPPING:
            if densities is not None or window_sizes is None or any(type(v) is not int for v in window_sizes):
                raise ValueError("ALLOT BASA calibration requires integer window sizes.")
            count = math.prod(lineage.visual_grid)
            sizes = tuple(sorted(count if value == 0 else value for value in window_sizes))
            if (not sizes or len(set(sizes)) != len(sizes) or sizes[-1] != count
                    or any(not 1 <= size <= count for size in sizes)):
                raise ValueError("ALLOT window sizes must be unique and include the full grid.")
            return tuple(size / count for size in sizes)
        if lineage.mapping not in ALLOT_BSA_MAPPINGS.values() or window_sizes is not None or densities is None:
            raise ValueError("ALLOT block-sparse calibration requires density candidates.")
        values = tuple(densities)
        if (not values or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 < v <= 1
                              for v in values)):
            raise ValueError("ALLOT density candidates must be finite values in (0, 1].")
        values = tuple(sorted(float(v) for v in values))
        if len(set(values)) != len(values) or values[-1] != 1.0:
            raise ValueError("ALLOT density candidates must be unique and include 1.0.")
        return values

    def calibration_lineage(self, *, split_sha256, sampler, timesteps, geometry, cfg_scale):
        from mirai.core.inference.allot_sparsity_plan import AllotLineage
        model = self.pipeline.get_training_model()
        if model is None or model.training:
            raise ValueError("ALLOT calibration requires a loaded evaluation denoiser.")
        blocks = tuple(model.blocks)
        parameter = next(model.parameters(), None)
        if parameter is None or not blocks:
            raise ValueError("ALLOT calibration requires nonempty model layers.")
        mapping, backend = self._strategy(model)
        patch = tuple(int(v) for v in model.config.patch_size)
        latent = self.pipeline.preview_latent_geometry(frame_count=geometry[0], height=geometry[1], width=geometry[2])
        dims = tuple(int(v) for v in latent[1:])
        if any(size % p for size, p in zip(dims, patch)):
            raise ValueError("ALLOT latent shape is not divisible by the model patch size.")
        return AllotLineage(
            model_sha256=self.source_fingerprint(mapping), calibration_split_sha256=split_sha256,
            model_type=self.model_type, sampler=sampler, timesteps=timesteps, geometry=geometry,
            visual_grid=tuple(size // p for size, p in zip(dims, patch)),
            layers=tuple(f"blocks.{i}.attn" for i in range(len(blocks))),
            mapping=mapping, backend=backend, dtype=str(parameter.dtype),
            device_profile=allot_device_profile(parameter), cfg_scale=cfg_scale,
        ).validate()

    def timer(self, steps):
        return LingBotAttentionTimer(self.pipeline.get_training_model(), steps)

    @contextmanager
    def bind(self, lineage, densities, **sampling):
        lineage.validate()
        transformer = self.pipeline.get_training_model()
        blocks = tuple(transformer.blocks)
        expected = (self.model_type, sampling["sampler"], tuple(sampling["timesteps"]),
                    tuple(sampling["geometry"]), float(sampling["cfg_scale"]))
        actual = (lineage.model_type, lineage.sampler, lineage.timesteps,
                  lineage.geometry, lineage.cfg_scale)
        names = tuple(f"blocks.{i}.attn" for i in range(len(blocks)))
        patch = tuple(int(v) for v in transformer.config.patch_size)
        latent = self.pipeline.preview_latent_geometry(
            frame_count=lineage.geometry[0], height=lineage.geometry[1], width=lineage.geometry[2])
        dims = tuple(int(v) for v in latent[1:])
        if any(size % p for size, p in zip(dims, patch)):
            raise ValueError("ALLOT latent shape is not divisible by the model patch size.")
        grid = tuple(size // p for size, p in zip(dims, patch))
        parameter = next(transformer.parameters(), None)
        mapping, backend = self._strategy(transformer)
        if (expected != actual or lineage.mapping != mapping or lineage.backend != backend or lineage.layers != names
                or grid != lineage.visual_grid or parameter is None
                or str(parameter.dtype) != lineage.dtype or allot_device_profile(parameter) != lineage.device_profile
                or self.source_fingerprint(mapping) != lineage.model_sha256):
            raise ValueError("ALLOT artifact model, sampler, shape, layer or device lineage mismatch.")
        if (len(densities) != len(lineage.timesteps)
                or any(len(row) != len(blocks) for row in densities)):
            raise ValueError("ALLOT density matrix does not match the model and sampler.")
        if any(type(d) not in (int, float) or not math.isfinite(d) or not 0 < d <= 1
               for row in densities for d in row):
            raise ValueError("ALLOT densities must be finite values in (0, 1].")
        windows = (tuple(tuple(allot_basa_window(density, grid) for density in row) for row in densities)
                   if mapping == ALLOT_BASA_MAPPING else None)
        if (getattr(transformer, "_mirai_allot_active", False)
                or getattr(transformer, "_mirai_basa_layout_factory", None) is not lingbot_basa_layout):
            raise ValueError("ALLOT requires an unshared active LingBot BASA binding.")
        originals = tuple(getattr(block.attn, "_mirai_basa_policy", None) for block in blocks)
        run = getattr(transformer, "_mirai_block_sparse_run", None) if windows is None else None
        if windows is None and (run is None or run.policy != transformer._mirai_block_sparse_policy
                                or run.branch is not None or run.allot_densities is not None):
            raise ValueError("ALLOT block-sparse allocation requires an unshared active run.")

        class Binding:
            def set_step(self, step):
                if type(step) is not int or not 0 <= step < len(densities):
                    raise ValueError("ALLOT step is outside its calibrated sampler grid.")
                transformer._mirai_allot_step = step
                if windows is not None:
                    for block, policy, window in zip(blocks, originals, windows[step]):
                        block.attn._mirai_basa_policy = replace(policy, window_1d=window)
                else:
                    run.set_allot_step(step)

        def checked_layout(actual_grid, *args, **kwargs):
            if tuple(actual_grid) != grid:
                raise ValueError("ALLOT actual visual token grid changed during sampling.")
            return lingbot_basa_layout(actual_grid, *args, **kwargs)

        transformer._mirai_allot_active = True
        transformer._mirai_basa_layout_factory = checked_layout
        if run is not None:
            run.allot_densities = tuple(tuple(float(d) for d in row) for row in densities)
        try:
            yield Binding()
        finally:
            if windows is not None:
                for block, policy in zip(blocks, originals):
                    block.attn._mirai_basa_policy = policy
            else:
                run.allot_densities = None
                run.allot_step = None
            transformer._mirai_basa_layout_factory = lingbot_basa_layout
            if hasattr(transformer, "_mirai_allot_step"):
                del transformer._mirai_allot_step
            del transformer._mirai_allot_active


class LingBotAttentionTimer:
    """Measure complete denoising wall time and each sequential attention call."""

    def __init__(self, transformer, steps):
        self.transformer = transformer
        self.steps = steps
        self.latency_ms = 0.0
        self.cell_latency_ms = ()
        self.handles = []
        self.pending = {}
        self.events = []

    def __enter__(self):
        parameter = next(self.transformer.parameters())
        if parameter.device.type != "cuda":
            raise ValueError("Native ALLOT latency calibration requires a CUDA denoiser.")
        self.device = parameter.device
        try:
            for layer, block in enumerate(self.transformer.blocks):
                def start(module, args, index=layer):
                    del args
                    if module in self.pending:
                        raise RuntimeError("ALLOT attention timing does not support reentrant forwards.")
                    event = torch.cuda.Event(enable_timing=True)
                    event.record(torch.cuda.current_stream(self.device))
                    self.pending[module] = (getattr(self.transformer, "_mirai_allot_step"), index, event)

                def end(module, args, output):
                    del args, output
                    step, index, begin = self.pending.pop(module)
                    finish = torch.cuda.Event(enable_timing=True)
                    finish.record(torch.cuda.current_stream(self.device))
                    self.events.append((step, index, begin, finish))

                self.handles.append(block.attn.register_forward_pre_hook(start))
                self.handles.append(block.attn.register_forward_hook(end))
            torch.cuda.synchronize(self.device)
            self.started = time.perf_counter()
        except Exception:
            for handle in self.handles:
                handle.remove()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            torch.cuda.synchronize(self.device)
            self.latency_ms = (time.perf_counter() - self.started) * 1000.0
            if exc_type is None:
                totals = [[0.0 for _ in self.transformer.blocks] for _ in range(self.steps)]
                for step, layer, begin, end in self.events:
                    totals[step][layer] += float(begin.elapsed_time(end))
                self.cell_latency_ms = tuple(tuple(row) for row in totals)
        finally:
            for handle in self.handles:
                handle.remove()
            self.pending.clear()


def lingbot_basa_layout(grid, text_lengths, text_width, attention_mask, *, device):
    video_count = grid[0] * grid[1] * grid[2]
    packed = len(text_lengths) > 1
    samples = []
    start = 0
    for batch, text_length in enumerate(text_lengths):
        count = text_length if packed else text_width
        video = torch.arange(start, start + video_count, device=device)
        text = torch.arange(start + video_count, start + video_count + count, device=device)
        keys = text
        if not packed and attention_mask is not None:
            keys = text[attention_mask[batch].bool()]
        samples.append(BasaSample(video, text, keys, tuple(grid)))
        start += video_count + count
    return BasaLayout(tuple(samples), start)


def bind_lingbot_basa(transformer, policy):
    transformer._mirai_basa_layout_factory = lingbot_basa_layout
    for index, block in enumerate(transformer.blocks):
        block.attn._mirai_basa_policy = policy
        block.attn._mirai_basa_layer = index


def bind_lingbot_block_sparse(transformer, policy):
    if getattr(transformer, "_mirai_basa_layout_factory", None) is not None:
        raise ValueError("Block-sparse attention cannot share another sparse-attention binding.")
    if any(block.attn.backend != "auto" for block in transformer.blocks):
        raise ValueError("Block-sparse reference requires the automatic attention backend.")
    transformer._mirai_basa_layout_factory = lingbot_basa_layout
    transformer._mirai_block_sparse_policy = policy
    for index, block in enumerate(transformer.blocks):
        block.attn._mirai_block_sparse_policy = policy
        block.attn._mirai_block_sparse_layer = index


class LingBotBlockSparseRun:
    def __init__(self, policy, seed):
        from mirai.core.models.block_sparse_video_attention import HVAState

        self.policy = policy
        self.seed = int(seed)
        self.clip = uuid.uuid4().hex
        self.state = HVAState(self.clip, max_entries=8192, max_tokens=2_000_000)
        self.selector = None
        self.scheduler = None
        self.scheduler_device = None
        self.west_adapter_guard = None
        self.generators = {}
        self.branch = None
        self.step = None
        self.allot_densities = None
        self.allot_step = None

    def set_allot_step(self, step):
        expected = 0 if self.allot_step is None else self.allot_step + 1
        if (self.allot_densities is None or self.branch is not None or step != expected
                or not 0 <= step < len(self.allot_densities)):
            raise ValueError("ALLOT block-sparse steps must advance through the calibrated schedule.")
        self.allot_step = step

    def configure_timesteps(self, timesteps):
        if self.selector is not None:
            self.selector.configure_schedule(tuple(float(value) for value in timesteps.detach().cpu().tolist()))

    def configure_sampling(self, *, sampler, geometry, cfg_scale, solver):
        prior = self.selector.prior if self.selector is not None else None
        if prior is not None and prior.branches:
            from mirai.core.inference.solvers.flow import EulerFlowSolver, FlowUniPCMultistepSolver

            if (sampler, tuple(geometry), float(cfg_scale)) != (prior.sampler, prior.geometry, prior.cfg_scale):
                raise ValueError("WEST sampler, geometry or CFG scale differs from calibration.")
            if type(solver) is not {"euler": EulerFlowSolver, "unipc": FlowUniPCMultistepSolver}[prior.sampler]:
                raise ValueError("WEST requires the calibrated built-in sampler implementation.")

    def begin_branch(self, step, branch):
        if self.branch is not None or type(step) is not int or step < 0 or branch not in {"cond", "uncond"}:
            raise ValueError("Block-sparse inference requires a non-overlapping step and CFG branch.")
        if self.allot_densities is not None and step != self.allot_step:
            raise ValueError("ALLOT block-sparse CFG branch does not match the calibrated step.")
        self.step, self.branch = step, branch

    def end_branch(self):
        self.step, self.branch = None, None

    def attention(self, query, key, value, *, layout, layer):
        from mirai.core.models.block_sparse_video_attention import (
            ABPicker, BlockSparseRequest, HVAPicker, SPADEPicker, block_sparse_attention,
        )

        if self.branch is None or self.step is None:
            raise ValueError("Block-sparse attention requires a clip-scoped step and CFG branch.")
        if layout.tokens > 1024:
            raise ValueError("Block-sparse eager reference is limited to 1024 packed tokens.")
        density = self.policy.density
        if self.allot_densities is not None:
            if (self.step != self.allot_step or type(layer) is not int
                    or not 0 <= layer < len(self.allot_densities[self.step])):
                raise ValueError("ALLOT block-sparse attention is outside its calibrated step or layer.")
            density = self.allot_densities[self.step][layer]
        request = BlockSparseRequest(query, key, layout, density=density,
                                     step=self.step, branch=self.branch, layer=layer, clip=self.clip)
        if self.policy.execution_planner != "off" and self.scheduler is None:
            from mirai.core.models.bsa_execution_planner import (
                BSAExecutionPlanner, CalibrationProfile, execution_architecture,
            )

            profile = (CalibrationProfile.load(self.policy.execution_profile_path)
                       if self.policy.execution_profile_path else None)
            self.scheduler = BSAExecutionPlanner(self.policy.execution_planner,
                                                 execution_architecture(query.device), profile=profile)
            self.scheduler_device = query.device
        if self.scheduler is not None and query.device != self.scheduler_device:
            raise ValueError("Block-sparse execution planner cannot change devices during a clip.")
        if self.selector is not None:
            if self.west_adapter_guard is not None:
                self.west_adapter_guard()
            return self.selector.attention(request, value, scheduler=self.scheduler)
        if self.policy.mode == "ab_sparse":
            generator_key = (self.branch, layer, str(query.device))
            if generator_key not in self.generators:
                digest = hashlib.sha256(f"{self.seed}:{self.branch}:{layer}".encode()).digest()
                generator = torch.Generator(device=query.device)
                generator.manual_seed(int.from_bytes(digest[:8], "little"))
                self.generators[generator_key] = generator
            picker = ABPicker(generator=self.generators[generator_key])
        elif self.policy.mode == "hva":
            picker = HVAPicker(self.state)
        else:
            picker = SPADEPicker()
        return block_sparse_attention(request, value, picker, scheduler=self.scheduler)


@contextmanager
def bind_lingbot_block_sparse_run(transformer, seed):
    policy = getattr(transformer, "_mirai_block_sparse_policy", None)
    if policy is None or getattr(transformer, "_mirai_block_sparse_run", None) is not None:
        raise ValueError("Block-sparse attention requires an unshared configured inference run.")
    run = LingBotBlockSparseRun(policy, seed)
    if policy.selector != "none":
        from mirai.core.models.bsa_selectors import (
            SelectorRun, WestPrior, fingerprint_west_model, west_adapter_signature,
        )

        prior = None
        if policy.selector == "west":
            prior = WestPrior.load(policy.west_prior_path, model_sha256=fingerprint_west_model(transformer))
            adapter_signature = west_adapter_signature(transformer)
            if prior.branches:
                expected_keys = {f"{branch}:{layer}:{step}" for branch in prior.branches
                                 for layer in range(len(transformer.blocks)) for step in range(len(prior.sigmas))}
                if (prior.adapter_sha256 != adapter_signature or set(prior.maps) != expected_keys
                        or any(len(prior.maps[f"{branch}:{layer}:{step}"]) != block.attn.num_heads
                               for branch in prior.branches for step in range(len(prior.sigmas))
                               for layer, block in enumerate(transformer.blocks))):
                    raise ValueError("WEST adapter or attention layer topology differs from calibration.")

            def guard_west_adapters():
                if west_adapter_signature(transformer) != adapter_signature:
                    raise ValueError("WEST adapter settings changed after calibration binding.")

            run.west_adapter_guard = guard_west_adapters
        run.selector = SelectorRun(policy.selector, run.clip, prior=prior,
                                   block_size=prior.block_size if prior is not None else 16)
    transformer._mirai_block_sparse_run = run
    try:
        for block in transformer.blocks:
            block.attn._mirai_block_sparse_run = run
        yield run
    finally:
        for block in transformer.blocks:
            if getattr(block.attn, "_mirai_block_sparse_run", None) is run:
                del block.attn._mirai_block_sparse_run
        del transformer._mirai_block_sparse_run
        run.state.clear()
        if run.selector is not None:
            run.selector.clear()
        if run.scheduler is not None:
            run.scheduler.clear()
        run.west_adapter_guard = None
        run.generators.clear()


class LingBotWestCaptureRun:
    """Capture one complete sequential-CFG trajectory at native attention calls."""

    def __init__(self, transformer, accumulator, seed):
        self.transformer, self.accumulator = transformer, accumulator
        self.clip = f"west-{int(seed)}-{uuid.uuid4().hex}"
        self.adapter_signature = accumulator.adapter_sha256
        self.branch = None
        self.step = None
        self.next_call = 0
        self.next_layer = 0
        self.invalid = False
        self.schedule_ready = False
        self.sampling_ready = False

    def configure_sampling(self, *, sampler, geometry, cfg_scale, solver):
        from mirai.core.inference.solvers.flow import EulerFlowSolver, FlowUniPCMultistepSolver

        expected = (self.accumulator.sampler, self.accumulator.geometry, self.accumulator.cfg_scale)
        if (self.sampling_ready or (sampler, tuple(geometry), float(cfg_scale)) != expected
                or type(solver) is not {"euler": EulerFlowSolver, "unipc": FlowUniPCMultistepSolver}[sampler]):
            raise ValueError("WEST capture sampler, geometry or CFG scale changed.")
        self.sampling_ready = True

    def configure_timesteps(self, timesteps):
        schedule = tuple(float(value) for value in timesteps.detach().cpu().tolist())
        if self.schedule_ready or schedule != self.accumulator.sigmas:
            raise ValueError("WEST capture schedule changed.")
        self.schedule_ready = True

    def begin_branch(self, step, branch):
        branches = self.accumulator.branches
        expected = (self.next_call // len(branches), branches[self.next_call % len(branches)])
        if (self.invalid or not self.schedule_ready or not self.sampling_ready or self.branch is not None
                or (step, branch) != expected or step >= len(self.accumulator.sigmas)):
            raise ValueError("WEST capture requires every step and CFG branch in order.")
        self.step, self.branch, self.next_layer = step, branch, 0

    def end_branch(self):
        if self.branch is None or self.next_layer != len(self.transformer.blocks):
            self.invalid = True
        else:
            self.next_call += 1
        self.branch, self.step = None, None

    def attention(self, query, key, value, *, layout, layer):
        from mirai.core.models.block_sparse_video_attention import BlockSparseRequest, block_sparse_attention
        from mirai.core.models.bsa_selectors import _dense_plan, west_adapter_signature

        if (self.branch is None or layer != self.next_layer or self.transformer.training
                or west_adapter_signature(self.transformer) != self.adapter_signature):
            raise ValueError("WEST capture layer order or model adapter settings changed.")
        request = BlockSparseRequest(query, key, layout, step=self.step, branch=self.branch,
                                     layer=layer, clip=self.clip)
        self.accumulator.observe(request)
        result = block_sparse_attention(request, value, _dense_plan)
        self.next_layer += 1
        return result

    def finish(self):
        expected = len(self.accumulator.sigmas) * len(self.accumulator.branches)
        if self.invalid or self.branch is not None or self.next_call != expected:
            raise ValueError("WEST capture trajectory is incomplete.")


class LingBotWestCaptureConsumer:
    """Temporarily attach dense-reference capture to an unshared LingBot model."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def _model(self):
        model = self.pipeline.get_training_model()
        if model is None or model.training or not getattr(model, "blocks", None):
            raise ValueError("WEST capture requires a loaded evaluation denoiser with attention layers.")
        return model

    def source_fingerprint(self):
        from mirai.core.models.bsa_selectors import fingerprint_west_model

        return fingerprint_west_model(self._model())

    def adapter_signature(self):
        from mirai.core.models.bsa_selectors import west_adapter_signature

        return west_adapter_signature(self._model())

    def layer_count(self):
        return len(self._model().blocks)

    def capture_shape(self, geometry):
        model = self._model()
        latent = self.pipeline.preview_latent_geometry(
            frame_count=geometry[0], height=geometry[1], width=geometry[2])
        dims = tuple(int(v) for v in latent[1:])
        patch = tuple(int(v) for v in model.config.patch_size)
        if len(patch) != 3 or any(p < 1 or d % p for d, p in zip(dims, patch)):
            raise ValueError("WEST latent shape is not divisible by the model patch size.")
        return tuple(d // p for d, p in zip(dims, patch)), tuple(int(b.attn.num_heads) for b in model.blocks)

    @contextmanager
    def bind(self, accumulator, seed):
        from mirai.core.models.block_sparse_video_attention import BlockSparsePolicy

        transformer = self._model()
        blocks = tuple(transformer.blocks)
        if (getattr(transformer, "_mirai_basa_layout_factory", None) is not None
                or getattr(transformer, "_mirai_block_sparse_run", None) is not None
                or any(block.attn.training or block.attn.backend != "auto"
                       or getattr(block.attn, "_mirai_block_sparse_policy", None) is not None
                       or getattr(block.attn, "_mirai_basa_policy", None) is not None
                       or getattr(block.attn, "_mirai_sparse_cache", None) is not None
                       or getattr(block.attn, "_mirai_capture_received_attention", False)
                       for block in blocks)):
            raise ValueError("WEST capture requires unshared dense automatic attention without score capture.")
        run = LingBotWestCaptureRun(transformer, accumulator, seed)
        policy = BlockSparsePolicy("spade", density=1.0)
        absent = object()
        originals = []

        def bind(target, name, value):
            originals.append((target, name, getattr(target, name, absent)))
            setattr(target, name, value)

        try:
            bind(transformer, "_mirai_basa_layout_factory", lingbot_basa_layout)
            bind(transformer, "_mirai_block_sparse_run", run)
            for index, block in enumerate(blocks):
                bind(block.attn, "_mirai_block_sparse_policy", policy)
                bind(block.attn, "_mirai_block_sparse_layer", index)
                bind(block.attn, "_mirai_block_sparse_run", run)
                bind(block.attn, "_mirai_basa_layout", None)
            yield run
        finally:
            for target, name, original in reversed(originals):
                if original is absent:
                    delattr(target, name)
                else:
                    setattr(target, name, original)


@contextmanager
def bind_lingbot_sparse_cache(transformer, controller):
    """Bind one run to the existing joint-token layout without persisting it."""
    if getattr(transformer, "_mirai_sparse_cache_active", False):
        raise ValueError("Sparse-cache inference on a pipeline must be serialized.")
    if getattr(transformer, "_mirai_basa_layout_factory", None) is not None:
        raise ValueError("Sparse-cache coupling cannot share the BASA attention binding.")
    absent = object()
    originals = []

    def bind(target, name, value):
        originals.append((target, name, getattr(target, name, absent)))
        setattr(target, name, value)

    bind(transformer, "_mirai_sparse_cache_active", True)
    try:
        if not controller.exact_dense:
            bind(transformer, "_mirai_basa_layout_factory", lingbot_basa_layout)
            for index, block in enumerate(transformer.blocks):
                bind(block.attn, "_mirai_sparse_cache", controller)
                bind(block.attn, "_mirai_sparse_cache_layer", index)
                bind(block.attn, "_mirai_basa_layout", None)
        yield
    finally:
        for target, name, original in reversed(originals):
            if original is absent:
                delattr(target, name)
            else:
                setattr(target, name, original)
        controller.reset()
