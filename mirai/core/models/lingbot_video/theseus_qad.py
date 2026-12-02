"""Resident base-teacher binding for LingBot's native transformer blocks."""

from __future__ import annotations

import copy
import hashlib
from typing import Any

import torch

from mirai.core.training.objectives.fp4_training_recipe import TheseusQAD
from mirai.core.training.objectives.theseus_qad_int4 import PlainInt4ExpertExecutor
from mirai.core.training.optim.selected_expert_plan import SelectedExpertRegionOwner


class _CapturedBlockInput(Exception):
    pass


class LingBotTheseusTeacher:
    """Keep a separate frozen copy of the pre-adaptation base transformer."""

    def __init__(self, pipeline: Any, *, max_bytes: int) -> None:
        model = pipeline.transformer
        tensors = list(model.named_parameters()) + list(model.named_buffers())
        if not tensors or any(t.device.type != "cpu" or not t.is_contiguous() for _, t in tensors):
            raise ValueError("Theseus requires a contiguous, materialized CPU base before placement")
        # A later dtype conversion can expand half-precision floating tensors.
        size = sum(t.numel() * (max(t.element_size(), 4) if t.is_floating_point()
                                else t.element_size()) for _, t in tensors)
        if size > max_bytes:
            raise ValueError(f"Theseus teacher needs up to {size} bytes; budget is {max_bytes}")
        digest = hashlib.sha256()
        for name, value in tensors:
            digest.update(name.encode("utf-8"))
            digest.update(str((tuple(value.shape), value.dtype)).encode("ascii"))
            byte_view = value.detach().view(-1).view(torch.uint8)
            for start in range(0, byte_view.numel(), 1024 * 1024):
                digest.update(memoryview(byte_view[start:start + 1024 * 1024].numpy()))
        self.fingerprint = digest.hexdigest()
        self.resident_bytes_bound = int(size)
        self.teacher = copy.deepcopy(model).eval()
        self.teacher.requires_grad_(False)
        self.pipeline = pipeline
        self._placed = False
        self._qad: TheseusQAD | None = None

    def bind(self, optimizer: Any, *, steps: int, gamma: float) -> TheseusQAD:
        if self._qad is not None:
            raise ValueError("Theseus teacher is already bound")
        if not isinstance(optimizer, SelectedExpertRegionOwner):
            raise ValueError("Theseus requires a selected-expert optimizer")
        pipeline = self.pipeline
        from mirai.core.models.lingbot_video.pipeline import (
            LingBotVideoSparseMoeBlock, _is_lingbot_grouped_experts,
        )

        model = pipeline.transformer
        plan = dict(pipeline._selected_expert_plan)
        modules = dict(model.named_modules())
        blocks = [block for block in model.modules() if isinstance(block, LingBotVideoSparseMoeBlock)]
        if (not pipeline._direct_expert_tuning or not plan or not blocks
                or pipeline._runtime_options.moe_expert_backend != "loop"
                or any(block._mirai_moe_kernel_backend is not None for block in blocks)
                or {id(block.experts) for block in blocks} != {id(modules.get(name)) for name in plan}):
            raise ValueError("Theseus requires a complete resident native-loop expert plan")
        for block in blocks:
            chunk = block._mirai_token_chunk_policy
            observer = block._mirai_expert_intermediate_observer
            router = block.router
            if ((chunk is not None and bool(getattr(chunk, "enabled", False)))
                    or block._mirai_importance_calibration_observer is not None
                    or (observer is not None and bool(getattr(observer, "is_enabled", True)))
                    or getattr(block.experts, "_expert_deletion_plan", None) is not None
                    or getattr(block, "_mirai_scalar_folding", None) is not None
                    or block._mirai_expert_input_scale is not None
                    or block._mirai_adjugate_expert_extension is not None
                    or block.chain_of_experts is not None
                    or router._expert_choice_extension is not None
                    or router._lightweight_expert_extension is not None):
                raise ValueError("Theseus cannot combine with an alternate expert executor or observer")
        pending = []
        expected_regions = {}
        for name, ids in sorted(plan.items()):
            bank = modules[name]
            if (not _is_lingbot_grouped_experts(bank) or bank.linear_extension() is not None
                    or any(not isinstance(getattr(bank, key, None), torch.nn.Parameter)
                           for key in ("w1", "w2", "w3"))):
                raise ValueError(f"Theseus requires unmodified resident experts at {name!r}")
            for key in ("w1", "w2", "w3"):
                expected_regions[id(getattr(bank, key))] = tuple(sorted(ids))
            pending.append((bank, PlainInt4ExpertExecutor(layer=name, selected_ids=ids)))
        regions = optimizer.selected_expert_regions()
        actual = {id(region.parameter): tuple(region.expert_ids) for region in regions}
        if actual != expected_regions:
            raise ValueError("Theseus optimizer must own exactly the selected expert regions")
        student = tuple(model.blocks)
        teacher = tuple(self.teacher.blocks)
        qad = TheseusQAD(teacher, student, steps=steps, gamma=gamma,
                         layout_id="lingbot-video-transformer-blocks-v1")
        for bank, executor in pending:
            bank.set_linear_extension(executor)
        self._qad = qad
        return qad

    def release_device(self) -> None:
        if self._placed:
            self.teacher.rope.freqs_cis = None
            self.teacher._text_lens_cache.clear()
            validated = getattr(self.teacher.rope, "_validated_shape_keys", None)
            if validated is not None:
                validated.clear()
            self.teacher.to(device="cpu")
            self._placed = False

    def loss(self, inputs: Any) -> torch.Tensor:
        if self._qad is None:
            raise RuntimeError("Theseus requires optimizer binding before its first step")
        if inputs.extra_forward_kwargs:
            raise ValueError("Theseus supports text-to-video inputs without extra forward arguments")
        student_parameter = next(self.pipeline.transformer.parameters())
        if not self._placed:
            self.teacher.to(device=student_parameter.device, dtype=student_parameter.dtype)
            self.teacher.eval()
            self._placed = True
        teacher_parameter = next(self.teacher.parameters())
        if (teacher_parameter.device != student_parameter.device
                or teacher_parameter.dtype != student_parameter.dtype):
            raise ValueError("Theseus teacher and student placement changed")
        from mirai.core.models.lingbot_video.pipeline import (
            _as_lingbot_latents, _text_attention_mask, _text_embeddings,
            _trim_encoder_states_to_prefix_mask,
        )
        from mirai.core.models.moe_dit_common import as_latent_tensor

        latents = _as_lingbot_latents(inputs.noisy_latents, self.pipeline.transformer_config,
                                      label="noisy_latents")
        timesteps = as_latent_tensor(inputs.timestep, dtype=latents.dtype,
                                     device=latents.device).reshape(latents.shape[0])
        text = _text_embeddings(inputs.text_embeds, batch=int(latents.shape[0]),
                                text_dim=int(self.pipeline.transformer_config["text_dim"]), like=latents)
        mask = _text_attention_mask(inputs.text_embeds, batch=int(latents.shape[0]), like=latents)
        text, mask = _trim_encoder_states_to_prefix_mask(text, mask)
        captured: list[Any] = []

        def capture(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            captured.append((args, kwargs))
            raise _CapturedBlockInput()

        hook = self.teacher.blocks[0].register_forward_pre_hook(capture, with_kwargs=True)
        try:
            with torch.no_grad():
                try:
                    self.teacher(latents, timesteps * 1000.0, text,
                                 encoder_attention_mask=mask, return_dict=False)
                except _CapturedBlockInput:
                    pass
        finally:
            hook.remove()
        if len(captured) != 1:
            raise RuntimeError("Theseus teacher did not expose exactly one block input")
        args, kwargs = captured[0]
        from mirai.core.models.lingbot_video.router_runtime import _clear_router_runtime_state

        try:
            return self._qad.loss(args[0], *args[1:], **kwargs)
        finally:
            _clear_router_runtime_state(self.teacher)
            _clear_router_runtime_state(self.pipeline.transformer)
