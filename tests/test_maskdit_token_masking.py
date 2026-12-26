"""Contract tests for provider-owned MaskDiT token masking (maskdit_token_masking)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
from mirai.core.models.providers import get_model_family_provider
from mirai.core.training.masking import (
    TokenMaskPlan,
    build_token_mask_plan,
    derive_patch_masks_from_latent_loss_mask,
    effective_maskdit_mask_ratio,
    resolve_training_progress,
)
from mirai.core.training.runtime.contract import validate_training_runtime_config


@dataclass
class _FakeVarlenHandler:
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


class _FakeMagi2Item:
    def __init__(self, *, t: int, h: int, w: int, audio_len: int, text_len: int) -> None:
        self.t = t
        self.h = h
        self.w = w
        self.t_patch_size = 1
        self.patch_size = 2
        self.video_token_num = t * (h // 2) * (w // 2)
        self.audio_feat_len = audio_len
        self.origin_audio_feat_len = audio_len
        self.txt_feat_len = text_len
        self.total_token_num = self.video_token_num + audio_len + text_len
        self.video_channel = 48 * 1 * 2 * 2
        self.audio_channel = 64


class _FakeMagi2SimplePacked:
    def __init__(self, items: list[_FakeMagi2Item]) -> None:
        self.items = items


class _FakeMagi2DataProxy:
    def __init__(self) -> None:
        self._saved: dict[str, object] = {}

    def get_saved_data(self, key: str):
        return self._saved[key]

    def process_input(self, model_input):
        x = model_input.x_t  # (B, 48, T, H, W)
        batch, c, t, h, w = x.shape
        gh, gw = h // 2, w // 2
        n_video = t * gh * gw
        audio_len = int(model_input.audio_feat_len[0].item())
        text_len = int(model_input.txt_feat_len[0].item())
        items = [_FakeMagi2Item(t=t, h=h, w=w, audio_len=audio_len, text_len=text_len) for _ in range(batch)]

        token_parts = []
        coord_parts = []
        mod_parts = []
        time_parts = []
        seqlens = []
        for i in range(batch):
            patches = (
                x[i]
                .reshape(c, t, 1, gh, 2, gw, 2)
                .permute(1, 3, 5, 2, 4, 6, 0)
                .reshape(n_video, c * 4)
            )
            audio_tok = torch.nn.functional.pad(
                model_input.audio_x_t[i, :audio_len],
                (0, c * 4 - 64),
            )
            txt_tok = torch.nn.functional.pad(
                model_input.txt_feat[i, :text_len],
                (0, c * 4 - model_input.txt_feat.shape[-1]),
            )
            token_parts.extend([patches, audio_tok, txt_tok])

            v_coords = torch.arange(n_video, device=x.device, dtype=torch.float32).unsqueeze(-1).expand(-1, 9).clone()
            a_coords = torch.full((audio_len, 9), -1.0, device=x.device)
            t_coords = torch.full((text_len, 9), -2.0, device=x.device)
            coord_parts.extend([v_coords, a_coords, t_coords])

            mod_parts.extend(
                [
                    torch.zeros(n_video, dtype=torch.int32, device=x.device),
                    torch.ones(audio_len, dtype=torch.int32, device=x.device),
                    torch.full((text_len,), 2, dtype=torch.int32, device=x.device),
                ]
            )
            v_time = torch.arange(n_video, device=x.device, dtype=torch.float32).unsqueeze(-1) + 10.0 * (i + 1)
            a_time = torch.full((audio_len, 1), float(model_input.t[i].item()), device=x.device)
            t_time = torch.zeros((text_len, 1), device=x.device)
            time_parts.extend([v_time, a_time, t_time])
            seqlens.append(n_video + audio_len + text_len)

        cu = torch.zeros(batch + 1, dtype=torch.int32, device=x.device)
        cu[1:] = torch.cumsum(torch.tensor(seqlens, dtype=torch.int32, device=x.device), dim=0)
        varlen = _FakeVarlenHandler(
            cu_seqlens_q=cu,
            cu_seqlens_k=cu.clone(),
            max_seqlen_q=max(seqlens),
            max_seqlen_k=max(seqlens),
        )
        self._saved = {
            "simple_packed_data": _FakeMagi2SimplePacked(items),
            "pad_size": 0,
        }
        return (
            torch.cat(token_parts, dim=0),
            torch.cat(coord_parts, dim=0),
            torch.cat(mod_parts, dim=0),
            varlen,
            torch.cat(time_parts, dim=0),
        )

    def process_output(self, pred: torch.Tensor):
        simple = self._saved["simple_packed_data"]
        lens = [it.total_token_num for it in simple.items]
        videos = []
        audios = []
        for it, sl in zip(simple.items, torch.split(pred, lens, dim=0)):
            v = (
                sl[: it.video_token_num, : it.video_channel]
                .reshape(it.t, it.h // 2, it.w // 2, 1, 2, 2, 48)
                .permute(6, 0, 3, 1, 4, 2, 5)
                .reshape(48, it.t, it.h, it.w)
                .contiguous()
            )
            a = sl[it.video_token_num : it.video_token_num + it.audio_feat_len, : it.audio_channel]
            videos.append(v)
            audios.append(a)
        return torch.stack(videos, dim=0), torch.stack(audios, dim=0)


class _SpyMagi2Transformer(nn.Module):
    def __init__(self, width: int = 48 * 4) -> None:
        super().__init__()
        self.proj = nn.Linear(width, width)
        self.last_packed: tuple | None = None

    def forward(self, tokens, coords, modality, varlen, time_seq):
        self.last_packed = (tokens, coords, modality, varlen, time_seq)
        # Position-dependent output so wrong coords/RoPE alignment is immediately detectable.
        pos_bias = coords[:, :1].to(dtype=tokens.dtype) * 0.01
        return self.proj(tokens) + pos_bias


class _SpyContextualPrefetchRuntime:
    def __init__(self) -> None:
        self.planner = SimpleNamespace(bin_for_timestep=lambda val, scale: 0)
        self.begin_calls: list[tuple] = []
        self.finish_calls: list[int] = []

    def begin_step(self, timestep_bin, metadata=None) -> None:
        self.begin_calls.append((timestep_bin, metadata))

    def finish_step(self, timestep_bin) -> None:
        self.finish_calls.append(timestep_bin)


def _tiny_lingbot_pipeline() -> LingBotVideoPipeline:
    cfg = TrainingConfig.from_dict(
        {
            "model": {
                "type": "lingbot-video",
                "params": {
                    "variant": "tiny-video",
                    "hidden_size": 32,
                    "attention_heads": 2,
                    "num_layers": 1,
                    "num_experts": 2,
                    "experts_per_token": 1,
                    "shared_experts": 0,
                    "latent_channels": 4,
                    "patch_size": 2,
                },
            }
        }
    )
    return LingBotVideoPipeline.from_training_config(cfg)


class MaskDiTContractTests(unittest.TestCase):
    def test_masking_module_has_no_model_family_imports(self) -> None:
        source_path = (
            Path(__file__).resolve().parents[1]
            / "mirai"
            / "core"
            / "training"
            / "masking.py"
        )
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("mirai.core.models", node.module)
                self.assertNotIn("mirai.vendors", node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("mirai.core.models", alias.name)
                    self.assertNotIn("mirai.vendors", alias.name)

    def test_token_mask_plan_visibility_vs_supervision_and_tail(self) -> None:
        self.assertEqual(resolve_training_progress(0, 100), 0.0)
        self.assertEqual(resolve_training_progress(50, 100), 0.5)
        self.assertEqual(resolve_training_progress(100, 100), 1.0)
        self.assertAlmostEqual(
            effective_maskdit_mask_ratio(0.5, progress=0.84, unmasked_tail_fraction=0.15),
            0.5,
        )
        self.assertEqual(
            effective_maskdit_mask_ratio(0.5, progress=0.85, unmasked_tail_fraction=0.15),
            0.0,
        )
        self.assertEqual(
            effective_maskdit_mask_ratio(0.0, progress=0.2, unmasked_tail_fraction=0.15),
            0.0,
        )

        # Build an I2V latent loss_mask where frame 0 is clean conditioning (0.0) and frames 1..3 are supervised (1.0).
        base_mask = torch.ones((2, 4, 4, 4, 4), dtype=torch.float32)
        base_mask[:, :, 0, :, :] = 0.0
        protected, supervised = derive_patch_masks_from_latent_loss_mask(
            base_mask,
            grid_shape=(4, 2, 2),
            patch_size=(1, 2, 2),
        )
        gen = torch.Generator().manual_seed(123)
        plan = build_token_mask_plan(
            batch_size=2,
            grid_shape=(4, 2, 2),
            patch_size=(1, 2, 2),
            mask_ratio=0.5,
            protected_token_mask=protected,
            supervised_token_mask=supervised,
            conditioning_token_counts={"text": 6},
            generator=gen,
        )
        self.assertIsInstance(plan, TokenMaskPlan)
        self.assertTrue(plan.active)
        # Protected frame-0 tokens (indices 0..3) are 100% visible, 0% supervised.
        self.assertTrue(bool(plan.visibility_mask[:, :4].all()))
        self.assertEqual(float(plan.loss_mask[:, :4].sum()), 0.0)
        # Half of the 12 maskable tokens are kept (6) -> total 4 protected + 6 supervised = 10 kept.
        self.assertEqual(plan.num_kept_tokens, 10)
        self.assertEqual(float(plan.loss_mask[0].sum()), 6.0)
        self.assertEqual(float(plan.loss_mask[1].sum()), 6.0)

        # Verify unreduced masked loss normalizes strictly by loss_mask.sum().
        pred = torch.zeros((2, 4, 4, 4, 4), requires_grad=True)
        target = torch.ones((2, 4, 4, 4, 4))
        per_sample = plan.compute_masked_per_sample_loss(
            prediction=pred,
            target=target,
            loss_fn=lambda p, y: (p - y).square(),
            base_loss_mask=base_mask,
        )
        # Every supervised kept element has (0 - 1)^2 = 1.0 -> exact mean is 1.0.
        torch.testing.assert_close(per_sample, torch.ones(2), rtol=0, atol=1e-6)
        per_sample.sum().backward()
        # Masked and protected frame-0 positions must receive zero gradient.
        self.assertEqual(float(pred.grad[:, :, 0].abs().sum()), 0.0)
        self.assertGreater(float(pred.grad[:, :, 1:].abs().sum()), 0.0)

    def test_lingbot_maskdit_zero_parity_and_masked_forward_backward(self) -> None:
        pipeline = _tiny_lingbot_pipeline()
        pipeline.transformer.train()

        torch.manual_seed(7)
        latents = torch.randn(2, 4, 4, 4, 4, requires_grad=True)
        timesteps = torch.tensor([0.3, 0.7])
        text_embeds = {
            "t5": torch.randn(2, 5, int(pipeline.transformer_config["text_dim"])),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]]),
        }

        # mask_ratio=0.0 must be bit-identical.
        out_default = pipeline.forward(latents.detach(), timesteps, text_embeds)
        pipeline.configure_maskdit(mask_ratio=0.0, unmasked_tail_fraction=0.15, seed=11)
        out_zero = pipeline.forward(latents.detach(), timesteps, text_embeds)
        torch.testing.assert_close(out_default, out_zero, rtol=0, atol=0)
        self.assertIsNone(pipeline._last_token_mask_plan)

        # mask_ratio=0.5 with I2V protected frame 0.
        pipeline.configure_maskdit(mask_ratio=0.5, unmasked_tail_fraction=0.15, seed=11)
        pipeline.set_maskdit_progress(0.2)
        base_loss_mask = torch.ones_like(latents)
        base_loss_mask[:, :, 0, :, :] = 0.0

        # Spy on rope input to confirm position_ids length equals n_kept + text_len.
        rope_lengths: list[int] = []
        orig_rope = pipeline.transformer.rope.forward

        def _spy_rope(pos_ids):
            rope_lengths.append(int(pos_ids.shape[0]))
            return orig_rope(pos_ids)

        pairs = []
        pipeline.transformer._mirai_joint_aux_enabled = True
        hook = pipeline.transformer.register_forward_hook(
            lambda model, args, result: pairs.append(model._mirai_joint_aux_token_pairs)
        )
        pipeline.transformer.rope.forward = _spy_rope
        try:
            pred = pipeline.forward(latents, timesteps, text_embeds, loss_mask=base_loss_mask)
        finally:
            hook.remove()
            pipeline.transformer.rope.forward = orig_rope

        plan = pipeline._last_token_mask_plan
        self.assertIsNotNone(plan)
        self.assertTrue(plan.active)
        # 4*2*2 = 16 visual tokens: 4 protected (frame 0) + 6 kept of 12 maskable = 10 kept.
        self.assertEqual(plan.num_kept_tokens, 10)
        self.assertEqual(rope_lengths, [10 + 3, 10 + 4])
        total, previous, following = pairs[0]
        self.assertEqual(total, 27)
        expected = []
        for offset, kept in zip((0, 13), plan.keep_indices.tolist(), strict=True):
            for i, token in enumerate(kept):
                if token + 4 in kept:
                    expected.append((offset + i, offset + kept.index(token + 4)))
        self.assertTrue(expected)
        self.assertEqual(list(zip(previous.tolist(), following.tolist(), strict=True)), expected)
        self.assertEqual(tuple(pred.shape), tuple(latents.shape))

        # Unreduced masked loss normalized strictly by loss_mask.sum().
        target = torch.randn_like(pred)
        inputs = SimpleNamespace(loss_mask=base_loss_mask)
        per_sample = pipeline.compute_token_masked_per_sample_loss(
            prediction=pred,
            target=target,
            inputs=inputs,
            loss_fn=lambda p, y: (p - y).square(),
        )
        self.assertIsNotNone(per_sample)
        self.assertTrue(bool(torch.isfinite(per_sample).all()))
        per_sample.mean().backward()
        self.assertIsNotNone(latents.grad)
        self.assertTrue(bool(torch.isfinite(latents.grad).all()))

        # Unmasked tail disables masking automatically.
        pipeline.set_maskdit_progress(0.9)
        _ = pipeline.forward(latents.detach(), timesteps, text_embeds)
        self.assertIsNone(pipeline._last_token_mask_plan)

    def test_magi2_maskdit_rebuilds_rope_varlen_and_contextual_prefetch(self) -> None:
        pipe = object.__new__(Magi2PreviewPipeline)
        nn.Module.__init__(pipe)
        pipe._sampler_graph_mode = "off"
        pipe.options = SimpleNamespace(audio_tokens=2)
        pipe._audio_noise_generator = torch.Generator().manual_seed(5)
        pipe.data_proxy = _FakeMagi2DataProxy()
        pipe.transformer = _SpyMagi2Transformer()
        pipe.transformer.train()
        pipe._training_prefetch_runtime = _SpyContextualPrefetchRuntime()
        pipe._expert_contextual_lookahead = True
        pipe._routing_collapse = None
        pipe._last_diagnostics = {}
        pipe._last_audio_prediction = None
        pipe._maskdit_mask_ratio = 0.0
        pipe._maskdit_unmasked_tail_fraction = 0.15
        pipe._maskdit_progress = None
        pipe._maskdit_generator = torch.Generator().manual_seed(99)
        pipe._last_token_mask_plan = None
        pipe._text_features = lambda text_embeds, batch, like: (
            torch.zeros(batch, 3, 16, device=like.device, dtype=like.dtype),
            torch.full((batch,), 3, device=like.device, dtype=torch.long),
        )
        from contextlib import nullcontext
        pipe._runtime_forward_scope = lambda: nullcontext()
        pipe._inference_decoupled_topk_timestep = lambda _t: nullcontext()

        latents = torch.randn(2, 48, 2, 4, 4, requires_grad=True)  # 2 * 2 * 2 = 8 video tokens/sample
        timesteps = torch.tensor([0.25, 0.75])

        # On Windows without triton, vendor preview_data_proxy cannot be imported;
        # inject a minimal ModelInput stub for this unit test when needed.
        extra_modules: dict[str, ModuleType] = {}
        try:
            import mirai.vendors.magi2_preview.pipeline.preview_data_proxy  # noqa: F401
        except ModuleNotFoundError:
            @dataclass
            class _StubModelInput:
                x_t: torch.Tensor
                audio_x_t: torch.Tensor
                audio_feat_len: torch.Tensor
                txt_feat: torch.Tensor
                txt_feat_len: torch.Tensor
                t: torch.Tensor
                per_token_video_t: torch.Tensor
                per_token_audio_t: torch.Tensor

            stub_mod = ModuleType("mirai.vendors.magi2_preview.pipeline.preview_data_proxy")
            stub_mod.ModelInput = _StubModelInput  # type: ignore[attr-defined]
            extra_modules["mirai.vendors.magi2_preview.pipeline.preview_data_proxy"] = stub_mod

        with patch.dict(sys.modules, extra_modules):
            # mask_ratio=0.0 exact baseline (same audio generator state).
            audio_state = pipe._audio_noise_generator.get_state()
            out_base = pipe.forward(latents.detach(), timesteps, {})
            pipe._audio_noise_generator.set_state(audio_state)
            pipe.configure_maskdit(mask_ratio=0.0, unmasked_tail_fraction=0.15, seed=7)
            out_zero = pipe.forward(latents.detach(), timesteps, {})
            torch.testing.assert_close(out_base, out_zero, rtol=0, atol=0)
            self.assertIsNone(pipe._last_token_mask_plan)

            # mask_ratio=0.5 -> 4 kept video + 2 audio + 3 text = 9 tokens per sample (total 18).
            pipe._training_prefetch_runtime.begin_calls.clear()
            pipe.configure_maskdit(mask_ratio=0.5, unmasked_tail_fraction=0.15, seed=7)
            pipe.set_maskdit_progress(0.1)
            out_masked = pipe.forward(latents, timesteps, {})

        plan = pipe._last_token_mask_plan
        self.assertIsNotNone(plan)
        self.assertEqual(plan.num_kept_tokens, 4)
        self.assertEqual(tuple(out_masked.shape), tuple(latents.shape))

        # Verify transformer received synchronously rebuilt coords/modality/varlen/time.
        tokens, coords, modality, varlen, time_seq = pipe.transformer.last_packed
        self.assertEqual(int(tokens.shape[0]), 18)
        self.assertEqual(int(coords.shape[0]), 18)
        self.assertEqual(int(modality.shape[0]), 18)
        self.assertEqual(int(time_seq.shape[0]), 18)
        self.assertEqual(varlen.cu_seqlens_q.tolist(), [0, 9, 18])
        self.assertEqual(varlen.cu_seqlens_q.dtype, torch.int32)
        self.assertEqual(varlen.cu_seqlens_k.dtype, torch.int32)
        self.assertEqual(varlen.max_seqlen_q, 9)
        # Kept video coordinates match plan.keep_indices exactly.
        torch.testing.assert_close(
            coords[:4, 0].long(),
            plan.keep_indices[0],
            rtol=0,
            atol=0,
        )
        # Audio (modality=1) and text (modality=2) are 100% preserved.
        self.assertEqual(int((modality == 1).sum()), 4)
        self.assertEqual(int((modality == 2).sum()), 6)
        # Contextual prefetch received the rebuilt masked metadata.
        self.assertEqual(len(pipe._training_prefetch_runtime.begin_calls), 1)
        _, meta = pipe._training_prefetch_runtime.begin_calls[0]
        self.assertEqual(int(meta[0].shape[0]), 18)
        self.assertEqual(meta[3].tolist(), [0, 9, 18])

        # Unreduced masked loss + backward.
        target = torch.randn_like(out_masked)
        per_sample = pipe.compute_token_masked_per_sample_loss(
            prediction=out_masked,
            target=target,
            inputs=SimpleNamespace(loss_mask=None),
            loss_fn=lambda p, y: (p - y).square(),
        )
        per_sample.mean().backward()
        self.assertIsNotNone(latents.grad)
        self.assertTrue(bool(torch.isfinite(latents.grad).all()))

        from mirai.vendors.magi2_preview.model.magi2_preview import VarlenHandler

        with patch.dict(sys.modules, extra_modules), patch.object(sys.modules[__name__], "_FakeVarlenHandler", VarlenHandler):
            pipe.forward(latents.detach(), timesteps, {})
            self.assertEqual(pipe.transformer.last_packed[3].host_offsets, (0, 9, 18))

    def test_contract_validation_and_negative_gates(self) -> None:
        self.assertTrue(get_model_family_provider("magi2-preview").supports_token_masking())
        self.assertTrue(get_model_family_provider("lingbot-video").supports_token_masking())
        self.assertTrue(get_model_family_provider("agnes-video").supports_token_masking())
        self.assertTrue(get_model_family_provider("vidu-s3").supports_token_masking())

        # Valid config passes for lingbot-video and magi2-preview.
        for model_type in ("lingbot-video", "magi2-preview"):
            cfg = TrainingConfig.from_dict(
                {
                    "model": {"type": model_type},
                    "training": {
                        "maskdit_mask_ratio": 0.5,
                        "maskdit_unmasked_tail_fraction": 0.15,
                    },
                }
            )
            validate_training_runtime_config(cfg)

        cfg = TrainingConfig.from_dict({"model": {"type": "vidu-s3"},
                                        "training": {"maskdit_mask_ratio": 0.5}})
        with self.assertRaises(ValueError):
            validate_training_runtime_config(cfg)
        provider = get_model_family_provider("vidu-s3")
        cfg.model.params.allow_distilled_training = True
        cfg.model.params.vidu_s3_training_objective = "euler_2step"
        self.assertFalse(provider.supports_token_masking(cfg))
        cfg.model.params.vidu_s3_training_objective = "grid_velocity_1step"
        self.assertTrue(provider.supports_token_masking(cfg))

        # MaskDiT x layerwise fails closed (both explicit window > 0 and default window = 0).
        for lw_override in (
            {"maskdit_mask_ratio": 0.5, "layerwise_microbatch_window": 2},
            {"maskdit_mask_ratio": 0.5, "grad_accum_schedule": "layerwise"},
        ):
            layerwise_cfg = TrainingConfig.from_dict(
                {
                    "model": {"type": "lingbot-video"},
                    "training": lw_override,
                }
            )
            with self.assertRaises(ValueError):
                validate_training_runtime_config(layerwise_cfg)

        # MaskDiT x contrastive_flow / latent_wavelet fails closed so auxiliary objective terms are never dropped.
        for obj_override in (
            {"maskdit_mask_ratio": 0.5, "contrastive_flow_weight": 0.1},
            {"maskdit_mask_ratio": 0.5, "latent_wavelet_loss_weight": 0.1},
        ):
            obj_cfg = TrainingConfig.from_dict(
                {
                    "model": {"type": "lingbot-video"},
                    "training": obj_override,
                }
            )
            with self.assertRaises(ValueError):
                validate_training_runtime_config(obj_cfg)

        # MAGI-2 pipeline default-off construction accepts seed=None without raising TypeError.
        from unittest import mock

        from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

        magi_cfg = TrainingConfig.from_dict({"model": {"type": "magi2-preview"}})
        with (
            mock.patch.object(
                Magi2PreviewPipeline,
                "_build_model",
                return_value=(SimpleNamespace(), torch.nn.Identity(), SimpleNamespace()),
            ),
            mock.patch.object(Magi2PreviewPipeline, "_configure_inference_decoupled_topk"),
        ):
            magi_pipe = Magi2PreviewPipeline(magi_cfg.model, seed=None)
        self.assertEqual(magi_pipe._maskdit_mask_ratio, 0.0)
        self.assertIsInstance(magi_pipe._maskdit_generator, torch.Generator)

        # MaskDiT x sparse attention fails closed.
        for sparse_override in (
            {"training": {"maskdit_mask_ratio": 0.5, "lazy_sparse_attention_backward": True}},
            {"model": {"type": "lingbot-video", "params": {"vsqa_training": True}}, "training": {"maskdit_mask_ratio": 0.5}},
            {"inference": {"sparse_attention_mode": "basa"}, "training": {"maskdit_mask_ratio": 0.5}},
        ):
            payload = {
                "model": {"type": "lingbot-video", **sparse_override.get("model", {})},
                "training": {**sparse_override.get("training", {})},
                "inference": {**sparse_override.get("inference", {})},
            }
            cfg = TrainingConfig.from_dict(payload)
            with self.assertRaises(ValueError):
                validate_training_runtime_config(cfg)

        # Schema bounds validation.
        for bad_ratio in (-0.1, 0.76, math.nan, math.inf, True):
            with self.assertRaises(ConfigError):
                TrainingConfig.from_dict({"training": {"maskdit_mask_ratio": bad_ratio}})
        for bad_tail in (-0.1, 1.1, math.nan, True):
            with self.assertRaises(ConfigError):
                TrainingConfig.from_dict({"training": {"maskdit_unmasked_tail_fraction": bad_tail}})


if __name__ == "__main__":
    unittest.main()
