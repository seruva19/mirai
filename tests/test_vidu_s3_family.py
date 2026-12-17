"""Clean-room family contracts for Vidu-S3 Editing-Pro + Refiner MVP."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from mirai.config.loader import load_config
from mirai.config.runtime_policy import validate_runtime_compatibility
from mirai.core.inference.conditioning import VIDEO_TO_VIDEO, InferenceConditioningRequest
from mirai.core.models.providers import get_model_family_provider
from mirai.core.models.vidu_s3 import (
    GroupedSignMagW4A8Linear,
    GroupInt8Linear,
    LightVAEDecoder,
    SignMagW4A8Linear,
    TP4EmulatedGroupedW4A8MLP,
    TP4EmulatedRouter,
    TP4EmulatedW4A8Linear,
    ViduS3Assets,
    ViduS3BackboneConfig,
    ViduS3EditingRefiner,
    ViduS3KVCache,
    ViduS3MoEBackbone,
    ViduS3Pipeline,
    ViduS3RefinerConfig,
    Wan22VideoEncoder,
    deshard_tp4_column,
    deshard_tp4_expert_fc1,
    deshard_tp4_expert_fc2,
    deshard_tp4_qkv,
    deshard_tp4_row,
    load_vidu_s3_backbone,
    load_vidu_s3_refiner,
    pad_video_frames_4k_plus_1,
    save_vidu_s3_checkpoint,
    trim_video_frames,
)
from mirai.core.models.vidu_s3.checkpoints import (
    backbone_config_from_checkpoint_dict,
    refiner_config_from_checkpoint_dict,
    resolve_published_source_key,
)
from mirai.core.models.vidu_s3.rotary import apply_rotary_emb_3d
from mirai.core.training.residency.block_swap import BlockSwapManager


def _toy_backbone_cfg(*, gemm_backend: str = "bf16", tp_size: int = 2) -> ViduS3BackboneConfig:
    return ViduS3BackboneConfig(
        hidden_size=128,
        num_heads=4,
        head_dim=32,
        num_layers=2,
        dense_ffn_dim=256,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=128,
        caption_dim=64,
        latent_channels=4,
        patch_size=(1, 2, 2),
        tp_size=tp_size,
        gemm_backend=gemm_backend,
        sink_frames=1,
        cache_frames=3,
        router_hidden=32,
    )


def _toy_refiner_cfg(*, gemm_backend: str = "int8") -> ViduS3RefinerConfig:
    return ViduS3RefinerConfig(
        hidden_size=128,
        num_heads=4,
        head_dim=32,
        num_layers=2,
        ffn_dim=128,
        latent_channels=4,
        upscaler_channels=16,
        upscaler_blocks=2,
        gemm_backend=gemm_backend,
        int8_group_size=64,
    )


def _attach_toy_assets(pipeline: ViduS3Pipeline, *, latent_channels: int = 4, caption_dim: int = 64) -> None:
    assets = ViduS3Assets({"model_path": ".", "latent_channels": latent_channels, "caption_dim": caption_dim})
    assets.video_encoder = Wan22VideoEncoder(
        latent_channels=latent_channels, temporal_stride=2, spatial_stride=4
    ).eval()
    assets.lightvae_decoder = LightVAEDecoder(
        latent_channels=latent_channels, temporal_stride=2, spatial_stride=4
    ).eval()
    pipeline.assets = assets


# ---------------------------------------------------------------------------
# 1. W4A8 & INT8 math + TP4 de-sharding
# ---------------------------------------------------------------------------


def test_w4a8_int8_and_tp4_desharding_contracts(tmp_path: Path) -> None:
    torch.manual_seed(101)
    x = torch.randn(3, 128)
    w = torch.randn(64, 128) * 0.1
    inv_smooth = torch.rand(128) + 0.5
    w4 = SignMagW4A8Linear.from_float(w, inv_smooth=inv_smooth)
    y_w4 = w4(x)
    y_ref = F.linear(x, w)
    rel_err = (y_w4 - y_ref).norm() / y_ref.norm().clamp(min=1e-6)
    assert float(rel_err) < 0.20

    # GroupInt8Linear G=64 accuracy
    w8 = GroupInt8Linear.from_float(w, group_size=64)
    y_w8 = w8(x)
    assert float((y_w8 - y_ref).norm() / y_ref.norm().clamp(min=1e-6)) < 0.05

    # Explicit 4-rank TP4 column & row emulation vs de-sharded matrix
    w_col_shards = torch.randn(4, 16, 128) * 0.1
    w_col_full = deshard_tp4_column(w_col_shards)
    assert tuple(w_col_full.shape) == (64, 128)
    torch.testing.assert_close(
        F.linear(x, w_col_full),
        torch.cat([F.linear(x, w_col_shards[r]) for r in range(4)], dim=-1),
        rtol=1e-5,
        atol=1e-5,
    )

    x_wide = torch.randn(3, 512)
    w_row_shards = torch.randn(4, 64, 128) * 0.1
    w_row_full = deshard_tp4_row(w_row_shards)
    assert tuple(w_row_full.shape) == (64, 512)
    x_chunks = x_wide.chunk(4, dim=-1)
    torch.testing.assert_close(
        F.linear(x_wide, w_row_full),
        sum(F.linear(x_chunks[r], w_row_shards[r]) for r in range(4)),
        rtol=1e-5,
        atol=1e-5,
    )

    # TP4 expert fc1/fc2 de-sharding
    fc1_shards = torch.randn(4, 4, 32, 128) * 0.1
    fc2_shards = torch.randn(4, 4, 128, 32) * 0.1
    assert tuple(deshard_tp4_expert_fc1(fc1_shards).shape) == (4, 128, 128)
    assert tuple(deshard_tp4_expert_fc2(fc2_shards).shape) == (4, 128, 128)

    # TP4 router & grouped W4A8 MLP
    router = TP4EmulatedRouter(128, 32, 4, 2, tp_size=4)
    topk_idx, topk_w, logits = router(x)
    assert tuple(topk_idx.shape) == (3, 2)
    assert tuple(logits.shape) == (3, 4)
    torch.testing.assert_close(topk_w.sum(dim=-1), torch.ones(3), rtol=1e-4, atol=1e-4)

    grouped = GroupedSignMagW4A8Linear.from_float(torch.randn(4, 64, 128) * 0.1)
    tp_col = TP4EmulatedW4A8Linear(128, 64, tp_mode="column", tp_size=4)
    assert tuple(tp_col(x).shape) == (3, 64)
    tp_mlp = TP4EmulatedGroupedW4A8MLP(128, 256, 4, tp_size=2)
    out_mlp = tp_mlp(x, topk_idx, topk_w)
    assert tuple(out_mlp.shape) == (3, 128)
    assert grouped.forward_expert(x, 0).shape == (3, 64)

    # Checkpoint TP4 semantic QKV de-sharding load into BF16 backbone (P1 #9)
    cfg = _toy_backbone_cfg(gemm_backend="bf16", tp_size=2)
    backbone = ViduS3MoEBackbone(cfg, dtype=torch.float32)
    ckpt_dir = tmp_path / "bf16_sharded_ckpt"
    save_vidu_s3_checkpoint(backbone, ckpt_dir, sharded=False)
    from safetensors.torch import load_file

    state = {k: v.clone() for k, v in load_file(str(ckpt_dir / "model.safetensors")).items()}
    qkv_key = "vidu_blocks.0.self_attention.x_qkv.weight"
    # Shard as per-head interleaved [rank=4, local_heads * 3 * head_dim, in]
    qkv_full = state[qkv_key]
    qkv_sharded = qkv_full.view(4, -1, qkv_full.shape[-1]).contiguous()
    torch.testing.assert_close(deshard_tp4_qkv(qkv_sharded), qkv_full, rtol=0, atol=0)
    state[qkv_key] = qkv_sharded
    sharded_dir = tmp_path / "bf16_sharded_ckpt_tp4"
    sharded_dir.mkdir(parents=True, exist_ok=True)
    for meta_name in ("config.json", "export_manifest.json"):
        (sharded_dir / meta_name).write_text((ckpt_dir / meta_name).read_text(encoding="utf-8"), encoding="utf-8")
    save_file(state, str(sharded_dir / "model.safetensors"))

    reloaded = load_vidu_s3_backbone(sharded_dir, gemm_backend="bf16", dtype=torch.float32)
    torch.testing.assert_close(
        reloaded.vidu_blocks[0].self_attention.x_qkv.weight,
        backbone.vidu_blocks[0].self_attention.x_qkv.weight,
        rtol=0,
        atol=0,
    )

    # P1 #8: No INT32 overflow at shipped dense FFN width 24576
    w_wide = torch.ones(2, 24576, dtype=torch.float32)
    x_wide_ones = torch.ones(1, 24576, dtype=torch.float32)
    w4_wide = SignMagW4A8Linear.from_float(w_wide)
    y_wide = w4_wide(x_wide_ones)
    torch.testing.assert_close(y_wide, torch.full((1, 2), 24576.0), rtol=1e-4, atol=1e-2)


# ---------------------------------------------------------------------------
# 2. Toy E2E past eviction boundary + base -> refine -> base & failure recovery
# ---------------------------------------------------------------------------


def test_toy_e2e_past_eviction_and_refiner_lifecycle_recovery() -> None:
    torch.manual_seed(202)
    cfg = _toy_backbone_cfg(gemm_backend="w4a8", tp_size=2)
    backbone = ViduS3MoEBackbone(cfg, dtype=torch.float32).eval()
    refiner = ViduS3EditingRefiner(_toy_refiner_cfg(gemm_backend="int8"), dtype=torch.float32).eval()

    pipeline = ViduS3Pipeline(
        model_path=".",
        dtype=torch.float32,
        transformer=backbone,
        refiner=refiner,
        family_params={"gemm_backend": "w4a8", "refiner_gemm_backend": "int8"},
    )
    _attach_toy_assets(pipeline, latent_channels=4, caption_dim=64)

    # 5 latent chunks with sink=1, cache=3 -> strictly past eviction boundary (evictions == 2)
    source_latents = torch.randn(1, 4, 5, 4, 4)
    ref_latents = (torch.randn(1, 4, 1, 4, 4), torch.randn(1, 4, 1, 4, 4))
    caption = torch.randn(1, 3, 64)
    gen = torch.Generator().manual_seed(77)
    cache = ViduS3KVCache(cfg.num_layers, sink_frames=cfg.sink_frames, cache_frames=cfg.cache_frames)
    out_latents = backbone.generate_editing_chunks(
        source_latents, ref_latents, caption, generator=gen, cache=cache
    )
    assert tuple(out_latents.shape) == (1, 4, 5, 4, 4)
    assert cache.eviction_count == 2
    assert cache.committed_frame_ids == [0, 3, 4]

    # Full pipeline prepare -> sample -> refine -> decode lifecycle
    request = InferenceConditioningRequest(
        task=VIDEO_TO_VIDEO,
        input_video=torch.rand(1, 3, 9, 16, 16),
        reference_images=(torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16)),
        denoising_strength=1.0,
        frame_count=9,
        height=16,
        width=16,
    ).validate()
    prepared = pipeline.prepare_inference_conditioning(request, device="cpu")
    assert len(prepared.forward_media["reference_latents"]) == 2
    base_lat = pipeline.sample_native_conditioned_media(
        request=request,
        prepared=prepared,
        context=caption,
        denoise_steps=2,
        guidance_scale=1.0,
        generator=torch.Generator().manual_seed(77),
        solver_name="euler",
        seed=77,
    )
    assert pipeline._refiner_context is not None
    assert pipeline._refiner_context.expected_frames == 9

    resolved_ref = pipeline.validate_refinement_request({}, frames=9, height=16, width=16)
    refined = pipeline.refine_inference_latent(
        base_latent=base_lat, request=resolved_ref, seed=77, device="cpu"
    )
    assert refined.shape[-2] == base_lat.shape[-2] * 2
    assert refined.shape[-1] == base_lat.shape[-1] * 2

    decoded = pipeline.decode_latents_native([refined])
    assert tuple(decoded.shape) == (9, 3, 32, 32)
    assert float(decoded.min()) >= 0.0 and float(decoded.max()) <= 1.0

    # Recovery after refiner failure: base transformer placement is restored cleanly
    pipeline._last_device = torch.device("cpu")
    with patch.object(refiner, "refine_latents", side_effect=RuntimeError("injected refiner failure")):
        with pytest.raises(RuntimeError, match="injected refiner failure"):
            pipeline.refine_inference_latent(
                base_latent=base_lat, request=resolved_ref, seed=77, device="cpu"
            )
    # Base forward still works right after refiner crash
    next_lat = pipeline.sample_native_conditioned_media(
        request=request,
        prepared=prepared,
        context=caption,
        denoise_steps=2,
        guidance_scale=1.0,
        generator=torch.Generator().manual_seed(77),
        solver_name="euler",
        seed=77,
    )
    torch.testing.assert_close(next_lat, base_lat, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 3. W4A8 BlockSwapManager transport gate (RAM block_swap + stream_disk)
# ---------------------------------------------------------------------------


def test_w4a8_block_swap_and_stream_disk_transport_gate(tmp_path: Path) -> None:
    torch.manual_seed(303)
    cfg = _toy_backbone_cfg(gemm_backend="w4a8", tp_size=2)
    backbone = ViduS3MoEBackbone(cfg, dtype=torch.float32).eval()

    # Snapshot every quantized & floating buffer on MoE block 1 before transport
    moe_block = backbone.vidu_blocks[1]
    pre_buffers = {
        name: (buf.dtype, tuple(buf.shape), buf.detach().cpu().clone())
        for name, buf in moe_block.named_buffers()
    }
    assert any(dtype == torch.uint8 for dtype, _, _ in pre_buffers.values())
    assert any(dtype == torch.float32 for dtype, _, _ in pre_buffers.values())

    source = torch.randn(1, 4, 2, 4, 4)
    refs = (torch.randn(1, 4, 1, 4, 4),)
    caption = torch.randn(1, 2, 64)
    ref_out = backbone.generate_editing_chunks(
        source, refs, caption, generator=torch.Generator().manual_seed(11)
    )

    # Save checkpoint & verify streaming per-block disk load + BlockSwapManager disk round-trip
    ckpt_dir = tmp_path / "w4a8_ckpt"
    save_vidu_s3_checkpoint(backbone, ckpt_dir, sharded=True)
    stream_dir = tmp_path / "weight_stream"
    streamed = load_vidu_s3_backbone(
        ckpt_dir, gemm_backend="w4a8", stream_disk_dir=stream_dir, dtype=torch.float32
    )
    assert (stream_dir / "block_0000.safetensors").is_file()
    assert (stream_dir / "block_0001.safetensors").is_file()

    # Round-trip through BlockSwapManager (both RAM block_swap and SAME-DIR stream_disk P2 #1)
    for strategy in ("block_swap", "stream_disk"):
        offload_dir = str(stream_dir) if strategy == "stream_disk" else None
        pipe = ViduS3Pipeline(model_path=".", dtype=torch.float32, transformer=streamed)
        pipe.set_weight_residency_strategy(
            strategy=strategy,
            blocks_to_swap=2,
            mode="sync",
            offload_dir=offload_dir,
        )
        pipe.place_offloaded_modules(device=torch.device("cpu"), strategy=strategy)
        # P1 #7: block_swap_backward must be enabled so after_block actually evicts blocks
        assert pipe._block_swap_manager is not None
        assert pipe._block_swap_manager.block_swap_backward is True
        # P1 #6: prefill must fire block forward hooks
        prefill_hits: list[int] = []
        hook_handles = [
            blk.register_forward_pre_hook(
                lambda _m, _i, idx=i, hits=prefill_hits: hits.append(idx)
            )
            for i, blk in enumerate(streamed.vidu_blocks)
        ]
        try:
            streamed.prefill_editing(refs, caption)
        finally:
            for h in hook_handles:
                h.remove()
        assert prefill_hits == [0, 1]
        out1 = streamed.generate_editing_chunks(
            source, refs, caption, generator=torch.Generator().manual_seed(11)
        )
        pipe.flush_runtime_offloads()
        out2 = streamed.generate_editing_chunks(
            source, refs, caption, generator=torch.Generator().manual_seed(11)
        )
        torch.testing.assert_close(out1, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(out2, ref_out, rtol=0, atol=0)

        # Verify every buffer on block 1 kept exact name, dtype, shape, and bytes
        post_buffers = dict(streamed.vidu_blocks[1].named_buffers())
        assert set(post_buffers.keys()) == set(pre_buffers.keys())
        for name, (exp_dtype, exp_shape, exp_tensor) in pre_buffers.items():
            actual = post_buffers[name]
            assert actual.dtype == exp_dtype
            assert tuple(actual.shape) == exp_shape
            torch.testing.assert_close(actual.cpu(), exp_tensor, rtol=0, atol=0)
        # Release and rebind on the SAME directory (P2 #1 + P1 #7 hook cleanup)
        pipe.release_base_transformer()
        assert len(streamed.vidu_blocks[0]._forward_pre_hooks) == 0
        pipe.place_offloaded_modules(device=torch.device("cpu"), strategy=strategy)
        out3 = streamed.generate_editing_chunks(
            source, refs, caption, generator=torch.Generator().manual_seed(11)
        )
        torch.testing.assert_close(out3, ref_out, rtol=0, atol=0)
        pipe.release_base_transformer()

    # Direct refiner checkpoint save & reload round-trip
    refiner = ViduS3EditingRefiner(_toy_refiner_cfg(gemm_backend="int8"), dtype=torch.float32).eval()
    ref_ckpt = tmp_path / "refiner_ckpt"
    save_vidu_s3_checkpoint(refiner, ref_ckpt, sharded=False)
    reloaded_refiner = load_vidu_s3_refiner(ref_ckpt, gemm_backend="int8", dtype=torch.float32)
    lr = torch.randn(1, 4, 2, 4, 4)
    torch.testing.assert_close(
        reloaded_refiner.refine_latents(lr, seed=5),
        refiner.refine_latents(lr, seed=5),
        rtol=0,
        atol=0,
    )
    assert BlockSwapManager is not None


# ---------------------------------------------------------------------------
# 4. Meaningful gradients evidence at off-grid t=0.37 vs independent reference
# ---------------------------------------------------------------------------


def test_bf16_backbone_gradients_match_independent_reference_at_offgrid_timestep() -> None:
    torch.manual_seed(404)
    cfg = _toy_backbone_cfg(gemm_backend="bf16", tp_size=2)
    backbone = ViduS3MoEBackbone(cfg, dtype=torch.float32).train()

    # Attach an explicit differentiable LoRA branch on block 0 x_proj to verify adapter grads
    base_proj = backbone.vidu_blocks[0].self_attention.x_proj
    lora_a = nn.Parameter(torch.randn(4, base_proj.in_features) * 0.05)
    lora_b = nn.Parameter(torch.randn(base_proj.out_features, 4) * 0.05)

    def _run_with_lora(mod: ViduS3MoEBackbone, x_in: torch.Tensor, t_val: torch.Tensor, cap: torch.Tensor):
        handle = mod.vidu_blocks[0].self_attention.x_proj.register_forward_hook(
            lambda _m, inp, out: out + F.linear(F.linear(inp[0], lora_a), lora_b)
        )
        try:
            return mod(x_in, t_val, cap)
        finally:
            handle.remove()

    x = torch.randn(1, 4, 1, 4, 4, requires_grad=True)
    t = torch.tensor([0.37], dtype=torch.float32)
    cap = torch.randn(1, 2, 64)

    out = _run_with_lora(backbone, x, t, cap)
    loss = out.square().mean()
    grad_x, grad_a, grad_b = torch.autograd.grad(loss, (x, lora_a, lora_b))
    assert torch.isfinite(grad_x).all() and float(grad_x.abs().max()) > 0.0
    assert torch.isfinite(grad_a).all() and float(grad_a.abs().max()) > 0.0
    assert torch.isfinite(grad_b).all() and float(grad_b.abs().max()) > 0.0

    # Independent finite-difference numerical gradient oracle on random coordinates of x and lora_b
    eps = 1e-3
    with torch.no_grad():
        x_base = x.detach().clone()
        coord = (0, 0, 0, 1, 2)
        x_plus = x_base.clone()
        x_plus[coord] += eps
        x_minus = x_base.clone()
        x_minus[coord] -= eps
        fd_x = (_run_with_lora(backbone, x_plus, t, cap).square().mean()
                - _run_with_lora(backbone, x_minus, t, cap).square().mean()) / (2 * eps)
        assert abs(float(fd_x) - float(grad_x[coord])) < 1e-3

        b_coord = (0, 0)
        orig_b = lora_b.data[b_coord].clone()
        lora_b.data[b_coord] = orig_b + eps
        loss_p = _run_with_lora(backbone, x_base, t, cap).square().mean()
        lora_b.data[b_coord] = orig_b - eps
        loss_m = _run_with_lora(backbone, x_base, t, cap).square().mean()
        lora_b.data[b_coord] = orig_b
        fd_b = (loss_p - loss_m) / (2 * eps)
        assert abs(float(fd_b) - float(grad_b[b_coord])) < 1e-3


# ---------------------------------------------------------------------------
# 5. Fail-closed training & operation guards with loader-spy
# ---------------------------------------------------------------------------


def test_vidu_s3_fail_closed_training_and_operation_guards(tmp_path: Path) -> None:
    provider = get_model_family_provider("vidu-s3")
    assert provider is not None
    assert provider.is_native_model()
    assert provider.is_sparse_moe_model()
    assert not provider.is_trainable_model()
    assert provider.supports_reference_images()
    assert provider.max_reference_images == 2

    cfg = load_config("configs/vidu_s3/inference_editing_pro_offload.toml")

    with patch.object(ViduS3Pipeline, "load_model", side_effect=AssertionError("Loader must not run!")):
        # Allowed declarative inference operations pass
        for ok_op in ("infer", "inference", "eval-generate"):
            validate_runtime_compatibility(cfg, entrypoint=ok_op)

        # All non-inference or unrecognized operations fail closed before loading weights
        for blocked_op in (
            "train",
            "train-lora",
            "dry-run",
            "dryrun",
            "dry-run-check",
            "cache",
            "calibrate",
            "calibrate-pruning",
            "eval",
            "",
            "unknown-op",
        ):
            with pytest.raises(ValueError):
                validate_runtime_compatibility(cfg, entrypoint=blocked_op)

        from mirai.core.training.lifecycle.training_session import create_training_session
        from mirai.core.training.runtime.contract import validate_training_runtime_config

        with pytest.raises(ValueError):
            validate_training_runtime_config(cfg)
        with pytest.raises(ValueError):
            create_training_session(
                config=cfg,
                config_path="configs/vidu_s3/inference_editing_pro_offload.toml",
                runtime_policy_notes=[],
                output_dir=tmp_path,
            )


# ---------------------------------------------------------------------------
# 6. Codec 4k+1 padding/trimming & unsupported sampling parameter rejections
# ---------------------------------------------------------------------------


def test_codec_4k_plus_1_padding_and_unsupported_sampling_rejections() -> None:
    # 3 frames -> padded to 9 (>= min_frames=9, 4*2+1=9), then trimmed back to 3
    vid = torch.rand(1, 3, 3, 16, 16)
    padded, expected = pad_video_frames_4k_plus_1(vid)
    assert expected == 3
    assert padded.shape[2] == 9
    trimmed = trim_video_frames(padded, expected)
    assert trimmed.shape[2] == 3

    # 10 frames -> padded to 13 (4*3+1)
    vid10 = torch.rand(1, 3, 10, 16, 16)
    padded10, expected10 = pad_video_frames_4k_plus_1(vid10)
    assert expected10 == 10
    assert padded10.shape[2] == 13

    # Unsupported denoising_strength, cfg_scale, solver, and step count fail closed
    cfg = _toy_backbone_cfg(gemm_backend="bf16", tp_size=2)
    pipe = ViduS3Pipeline(model_path=".", dtype=torch.float32, transformer=ViduS3MoEBackbone(cfg))
    _attach_toy_assets(pipe, latent_channels=4, caption_dim=64)

    bad_req = InferenceConditioningRequest(
        task=VIDEO_TO_VIDEO,
        input_video=torch.rand(1, 3, 9, 16, 16),
        denoising_strength=0.7,
        frame_count=9,
        height=16,
        width=16,
    ).validate()
    with pytest.raises(ValueError, match="denoising_strength=1.0"):
        pipe.prepare_inference_conditioning(bad_req)

    ok_req = InferenceConditioningRequest(
        task=VIDEO_TO_VIDEO,
        input_video=torch.rand(1, 3, 9, 16, 16),
        denoising_strength=1.0,
        frame_count=9,
        height=16,
        width=16,
    ).validate()
    prepared = pipe.prepare_inference_conditioning(ok_req)
    cap = torch.randn(1, 2, 64)
    with pytest.raises(ValueError, match="cfg_scale=1.0"):
        pipe.sample_native_conditioned_media(request=ok_req, prepared=prepared, context=cap, guidance_scale=2.0)
    with pytest.raises(ValueError, match="solver_name='euler'"):
        pipe.sample_native_conditioned_media(request=ok_req, prepared=prepared, context=cap, solver_name="dpm")
    with pytest.raises(ValueError, match="denoise_steps"):
        pipe.sample_native_conditioned_media(request=ok_req, prepared=prepared, context=cap, denoise_steps=4)

    # Confirm architecture.json isolates vidu_s3
    arch = json.loads(Path("agent/architecture.json").read_text(encoding="utf-8"))
    assert "vidu_s3" in arch["supported_families"]
    rule = next(
        r for r in arch["dependency_rules"]
        if r["name"] == "generic_core_must_not_import_model_family_implementations"
    )
    assert "mirai.core.models.vidu_s3" in rule["target_prefixes"]


def test_real_session_constructor_surviving_trainer_guard_and_review_regressions(tmp_path: Path) -> None:
    from mirai.core.inference.session import InferenceSession

    # P1 #1 & #2 & #10: Real InferenceSession.from_config builds ViduS3Pipeline cleanly,
    # preserves model_path/family_params, and surviving session.trainer blocks training/loss!
    session = InferenceSession.from_config(
        "configs/vidu_s3/inference_editing_pro_offload.toml",
        place_on_device=False,
    )
    assert isinstance(session.pipeline, ViduS3Pipeline)
    assert session.pipeline.model_path.endswith("models/vidu-s3")
    assert session.pipeline.options.get("gemm_backend") == "w4a8"
    assert session.pipeline.options.get("sink_frames") == 1
    assert session.pipeline.options.get("cache_frames") == 7

    with pytest.raises(ValueError, match="inference-only"):
        session.trainer.train_step({"latents": torch.zeros(1), "text_embeds": torch.zeros(1)})
    with pytest.raises(ValueError, match="inference-only"):
        session.trainer.dry_run()

    # P2 #5: Unordered set/dict rejected for reference_images at session boundary
    with pytest.raises(ValueError, match="ordered sequence"):
        session.generate(
            prompt="edit prompt",
            out_path=tmp_path / "out.mp4",
            input_video="dummy.mp4",
            reference_images={"a.png", "b.png"},  # type: ignore[arg-type]
        )

    # P1 #3 & #4: Published editing-pro & refiner/editing config fields parse to exact dimensions
    pub_b_cfg = backbone_config_from_checkpoint_dict(
        {
            "hidden_size": 4096,
            "video_channels": 48,
            "num_attention_heads": 32,
            "num_layers": 29,
            "ffn_hidden_size": 24576,
            "condition_ffn_hidden_size": 16320,
            "text_dim": 3584,
            "num_experts": 256,
            "expert_hidden_size": 1920,
            "top_k": 8,
            "gemm_backend": "w4a8",
        },
        sink_frames=2,
        cache_frames=5,
    )
    assert pub_b_cfg.condition_ffn_hidden_size == 16320
    assert pub_b_cfg.sink_frames == 2 and pub_b_cfg.cache_frames == 5
    assert resolve_published_source_key("vidu_blocks.1.x_mlp.experts.shards.2.fc1.qweight") == (
        "vidu_blocks.1.x_mlp.experts.linear_fc1.weight",
        2,
    )

    pub_r_cfg = refiner_config_from_checkpoint_dict(
        {
            "hidden_size": 4096,
            "video_channels": 48,
            "num_attention_heads": 32,
            "num_layers": 24,
            "ffn_hidden_size": 10880,
            "upscaler_channels": 256,
            "upscaler_blocks": 4,
            "gemm_backend": "int8",
        }
    )
    assert pub_r_cfg.num_heads == 32 and pub_r_cfg.ffn_dim == 10880 and pub_r_cfg.upscaler_channels == 256

    # P1 #5: Codecs fail closed on incompatible checkpoint files
    bad_ckpt = tmp_path / "bad_codec.safetensors"
    save_file({"unrelated.weight": torch.zeros(4)}, str(bad_ckpt))
    with pytest.raises(ValueError, match="incompatible"):
        Wan22VideoEncoder(latent_channels=4, checkpoint_path=bad_ckpt)
    with pytest.raises(ValueError, match="incompatible"):
        LightVAEDecoder(latent_channels=4, checkpoint_path=bad_ckpt)

    # P2 #6: Batched RoPE frequencies cannot silently change activation batch size
    with pytest.raises(ValueError):
        apply_rotary_emb_3d(torch.randn(1, 2, 1, 4), torch.randn(3, 2, 2))

    # P2 #2: Refiner uses explicit seed passed to refine_inference_latent (not stale context seed=0)
    refiner = ViduS3EditingRefiner(_toy_refiner_cfg(gemm_backend="int8"), dtype=torch.float32).eval()
    pipe = ViduS3Pipeline(
        model_path=".",
        dtype=torch.float32,
        transformer=ViduS3MoEBackbone(_toy_backbone_cfg(gemm_backend="bf16"), dtype=torch.float32),
        refiner=refiner,
    )
    lr = torch.randn(1, 4, 2, 4, 4)
    from mirai.core.models.vidu_s3 import ViduS3RefinerContext

    pipe._refiner_context = ViduS3RefinerContext(low_res_latents=lr, expected_frames=5, height=16, width=16, seed=0)
    req = pipe.validate_refinement_request({}, frames=5, height=16, width=16)
    out_with_ctx = pipe.refine_inference_latent(base_latent=lr, request=req, seed=42, device="cpu")
    out_direct = pipe.refine_inference_latent(base_latent=lr, request=req, seed=42, device="cpu")
    torch.testing.assert_close(out_with_ctx, out_direct, rtol=0, atol=0)


def test_cached_values_own_compact_storage():
    model = ViduS3MoEBackbone(_toy_backbone_cfg(gemm_backend="bf16", tp_size=1),
                              dtype=torch.float32).eval()
    frame = torch.randn(1, 4, 1, 2, 2)
    cache = model.prefill_editing([frame], torch.randn(1, 1, 64))
    first = model.forward_chunk(frame, frame, 1., cache=cache, frame_index=0)
    values = [pair[1] for pair in cache._source_kv + cache.caption_kv + cache.reference_kv]
    repeated = model.forward_chunk(frame, frame, 1., cache=cache, frame_index=0, commit_kv=True)
    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
    values.extend(history[0][1] for history in cache.history)
    for value in values:
        assert value.is_contiguous()
        assert value.untyped_storage().nbytes() == value.numel() * value.element_size()


def test_loaded_smoothing_shares_row_quantization(monkeypatch):
    from mirai.core.models.vidu_s3 import ops
    from mirai.core.models.vidu_s3.checkpoints import _validate_and_assign_state

    linear = ops.TP4EmulatedW4A8Linear(32, 16)
    grouped = ops.TP4EmulatedGroupedW4A8MLP(32, 64, 3)
    for model in (linear, grouped):
        state = {k: t.clone() for k, t in model.state_dict().items()}
        _validate_and_assign_state(model, state)
        model._apply(lambda t: t.clone())
        parts = model._smooth_projections()
        assert len({part.inv_smooth.data_ptr() for part in parts}) == 1
    x = torch.randn(4, 32)
    reference = linear.forward_reference(x)
    calls = []
    quantize = ops.dynamic_quantize_activation_int8

    def counted(*args):
        calls.append(True)
        return quantize(*args)

    monkeypatch.setattr(ops, "dynamic_quantize_activation_int8", counted)
    with monkeypatch.context() as scoped:
        scoped.setattr(torch, "equal", lambda *_: pytest.fail("unexpected equality check"))
        result = linear(x)
        grouped._quantize_shared_fc1(x, torch.tensor([0, 1, 1, 2]))
    assert len(calls) == 2
    torch.testing.assert_close(reference, result, rtol=0, atol=0)
    state = {k: t.clone() for k, t in linear.state_dict().items()}
    state["shards.3.inv_smooth"].mul_(2)
    _validate_and_assign_state(linear, state)
    calls.clear()
    linear(x)
    assert len(calls) == 4


@pytest.mark.parametrize("batch,frames", [(1, 8), (2, 7)])
@torch.no_grad()
def test_lightvae_streams_causal_chunks_and_trims_padding(batch, frames):
    from mirai.core.models.vidu_s3 import vae

    torch.manual_seed(112)
    model = LightVAEDecoder(latent_channels=4)
    model._uses_full_lightvae = True
    model.conv2 = vae._CausalConv3d(4, 4, 1)
    model.decoder = vae._WanDecoder3d(dim=4, z_dim=4, num_res_blocks=1)
    model.eval()
    latent = torch.randn(batch, 4, 4, 2, 3)
    x = model.conv2(latent * model.latent_std + model.latent_mean)
    cache = [None] * vae._count_causal_conv3d(model.decoder)
    chunks = [model.decoder(row, feat_cache=cache, feat_idx=[0], first_chunk=i == 0)
              for i, row in enumerate(x.split(1, dim=2))]
    dense = vae._unpatchify_2x2(torch.cat(chunks, 2)).float().clamp(-1, 1)
    resized = torch.nn.functional.interpolate(
        dense.transpose(1, 2).reshape(-1, 3, 32, 48), (27, 39), mode="bilinear", align_corners=False,
    ).reshape(batch, -1, 3, 27, 39).transpose(1, 2)
    result = model.decode(latent, expected_frames=frames, target_height=27, target_width=39)
    assert result.device.type == "cpu" and result.is_contiguous()
    torch.testing.assert_close(result, resized[:, :, :frames], rtol=0, atol=0)
    torch.testing.assert_close(model.decode(latent), dense, rtol=0, atol=0)


def test_staged_encoder_offload_follows_last_reference(monkeypatch):
    pipe = ViduS3Pipeline(model_path=".", dtype=torch.float32)
    _attach_toy_assets(pipe)
    events = []
    encoder = pipe.assets.video_encoder
    encode = encoder.encode_reference_image

    def reference(image):
        events.append("reference")
        return encode(image)

    monkeypatch.setattr(encoder, "encode_reference_image", reference)
    monkeypatch.setattr(pipe.assets, "offload_video_encoder", lambda: events.append("offload"))
    request = InferenceConditioningRequest(
        task=VIDEO_TO_VIDEO, input_video=torch.rand(1, 3, 9, 16, 16),
        reference_images=(torch.rand(1, 3, 16, 16),) * 2,
        denoising_strength=1., frame_count=9, height=16, width=16,
    ).validate()
    resident = pipe.prepare_inference_conditioning(request)
    pipe.release_base_transformer()
    staged = pipe.prepare_inference_conditioning(request)
    assert events == ["reference"] * 4 + ["offload"]
    torch.testing.assert_close(resident.source_latent, staged.source_latent, rtol=0, atol=0)


def test_vidu_s3_nvfp4_backbone_parity_checkpoint_qlora_and_guards(tmp_path: Path) -> None:
    from mirai.core.models.vidu_s3 import (
        GroupedNVFP4MLP,
        NVFP4Linear,
        quantize_vidu_s3_backbone_nvfp4,
    )
    from mirai.core.models.vidu_s3.qlora import inject_vidu_s3_qlora

    torch.manual_seed(501)
    bf16_cfg = _toy_backbone_cfg(gemm_backend="bf16", tp_size=1)
    bf16_model = ViduS3MoEBackbone(bf16_cfg, dtype=torch.float32).eval()
    nvfp4_model = quantize_vidu_s3_backbone_nvfp4(bf16_model)

    assert nvfp4_model.config.gemm_backend == "nvfp4"
    assert isinstance(nvfp4_model.vidu_blocks[0].self_attention.x_qkv, NVFP4Linear)
    assert isinstance(nvfp4_model.vidu_blocks[0].x_mlp.linear_fc1, NVFP4Linear)
    assert isinstance(nvfp4_model.vidu_blocks[1].x_mlp.experts, GroupedNVFP4MLP)

    hidden = torch.randn(1, 4, 2, 2, 2)
    source = torch.randn(1, 4, 2, 2, 2)
    caption = torch.randn(1, 3, bf16_cfg.caption_dim)
    with torch.no_grad():
        out_bf16 = bf16_model(hidden, 0.75, caption, source_latents=source)
        out_nvfp4 = nvfp4_model(hidden, 0.75, caption, source_latents=source)
    assert torch.isfinite(out_nvfp4).all()
    cos = torch.nn.functional.cosine_similarity(out_nvfp4.flatten(), out_bf16.flatten(), dim=0)
    assert float(cos) > 0.90

    # Causal editing chunk rollout parity.
    ref = [torch.randn(1, 4, 1, 2, 2)]
    gen_a = torch.Generator().manual_seed(77)
    gen_b = torch.Generator().manual_seed(77)
    chunks_bf16 = bf16_model.generate_editing_chunks(source, ref, caption, generator=gen_a)
    chunks_nvfp4 = nvfp4_model.generate_editing_chunks(source, ref, caption, generator=gen_b)
    assert torch.isfinite(chunks_nvfp4).all()
    cos_chunks = torch.nn.functional.cosine_similarity(
        chunks_nvfp4.flatten(), chunks_bf16.flatten(), dim=0
    )
    assert float(cos_chunks) > 0.90

    # Save/load checkpoint roundtrip preserves exact NVFP4 output and custom scale rule.
    nvfp4_4o6 = quantize_vidu_s3_backbone_nvfp4(bf16_model, nvfp4_scale_rule="4over6_mse")
    assert nvfp4_4o6.config.nvfp4_scale_rule == "4over6_mse"
    nvfp4_4o6.to("cpu")  # Exercises _FP32ScaleModule._apply with bias=None projections.
    ckpt_dir = tmp_path / "nvfp4_ckpt"
    save_vidu_s3_checkpoint(nvfp4_4o6, ckpt_dir, sharded=True)
    reloaded = load_vidu_s3_backbone(ckpt_dir, gemm_backend="nvfp4", dtype=torch.float32)
    assert reloaded.config.nvfp4_scale_rule == "4over6_mse"
    assert reloaded.vidu_blocks[0].self_attention.x_qkv.nvfp4_scale_rule == "4over6_mse"
    assert reloaded.vidu_blocks[1].x_mlp.experts.nvfp4_scale_rule == "4over6_mse"
    with torch.no_grad():
        out_4o6 = nvfp4_4o6(hidden, 0.75, caption, source_latents=source)
        out_reloaded = reloaded(hidden, 0.75, caption, source_latents=source)
    torch.testing.assert_close(out_reloaded, out_4o6, rtol=0, atol=0)

    # Provider validation and fail-closed training guard preserved under nvfp4.
    provider = get_model_family_provider("vidu-s3")
    assert provider is not None
    assert provider.validate_family_params({"gemm_backend": "nvfp4"}) == []
    cfg = load_config("configs/vidu_s3/inference_editing_pro_offload.toml")
    cfg.model.params.family_params["gemm_backend"] = "nvfp4"
    validate_runtime_compatibility(cfg, entrypoint="infer")
    with pytest.raises(ValueError):
        validate_runtime_compatibility(cfg, entrypoint="train")
    pipe = ViduS3Pipeline.from_training_config(cfg)
    assert pipe.has_quantized_frozen_weights()

    # Invalid unaligned NVFP4 dimension fails closed.
    with pytest.raises(ValueError, match="divisible by 16"):
        ViduS3BackboneConfig(
            hidden_size=24,
            num_heads=4,
            head_dim=6,
            num_layers=2,
            dense_ffn_dim=32,
            num_experts=4,
            top_k=2,
            expert_hidden_dim=32,
            caption_dim=16,
            latent_channels=4,
            tp_size=1,
            gemm_backend="nvfp4",
        )

    # Opt-in QLoRA over frozen NVFP4 base computes finite gradients across attention, dense, and experts.
    nvfp4_train = quantize_vidu_s3_backbone_nvfp4(bf16_model)
    inject_vidu_s3_qlora(nvfp4_train, rank=4, alpha=4.0, target_preset="all_with_experts")
    nvfp4_train.train()
    pred = nvfp4_train(hidden.requires_grad_(True), 0.75, caption)
    loss = pred.square().mean()
    loss.backward()
    trainable_params = [p for p in nvfp4_train.parameters() if p.requires_grad]
    assert trainable_params
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable_params)
    assert any(float(p.grad.abs().max()) > 0.0 for p in trainable_params)


def test_vidu_s3_kv_cache_quantization_bitwise_disabled_savings_and_parity(tmp_path: Path) -> None:
    from mirai.core.models.vidu_s3 import (
        QuantizedKVTensor,
        ViduS3KVCache,
        dequantize_kv_tensor,
        quantize_kv_tensor,
    )

    torch.manual_seed(607)
    # Direct quantize/dequantize checks on BF16 production-like head_dim=128 plus edge cases.
    sample = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    raw_bytes = sample.numel() * sample.element_size()
    q8 = quantize_kv_tensor(sample, 8)
    q4 = quantize_kv_tensor(sample, 4)
    assert isinstance(q8, QuantizedKVTensor) and isinstance(q4, QuantizedKVTensor)
    assert q8.nbytes < raw_bytes * 0.55
    assert q4.nbytes < q8.nbytes * 0.55
    assert q4.nbytes < raw_bytes * 0.30
    dq8 = dequantize_kv_tensor(q8)
    dq4 = dequantize_kv_tensor(q4)
    assert dq8.dtype == sample.dtype and dq8.shape == sample.shape
    assert dq4.dtype == sample.dtype and dq4.shape == sample.shape
    assert float(torch.nn.functional.cosine_similarity(dq8.float().flatten(), sample.float().flatten(), dim=0)) > 0.999
    assert float(torch.nn.functional.cosine_similarity(dq4.float().flatten(), sample.float().flatten(), dim=0)) > 0.985

    # Edge cases: zeros, empty sequence, odd last_dim, invalid bits.
    zeros = torch.zeros(1, 2, 2, 16, dtype=torch.bfloat16)
    for bits in (8, 4):
        torch.testing.assert_close(dequantize_kv_tensor(quantize_kv_tensor(zeros, bits)), zeros, rtol=0, atol=0)
        empty = torch.empty(1, 0, 2, 16, dtype=torch.bfloat16)
        rt_empty = dequantize_kv_tensor(quantize_kv_tensor(empty, bits))
        assert rt_empty.shape == empty.shape and rt_empty.dtype == empty.dtype
        odd = torch.randn(1, 3, 2, 15, dtype=torch.float32)
        rt_odd = dequantize_kv_tensor(quantize_kv_tensor(odd, bits))
        assert rt_odd.shape == odd.shape
    with pytest.raises(ValueError, match="4 or 8"):
        quantize_kv_tensor(sample, 2)

    # Full causal chunk rollout past eviction with disabled, int8, and int4 KV caches.
    cfg = ViduS3BackboneConfig(
        hidden_size=128,
        num_heads=4,
        head_dim=32,
        num_layers=2,
        dense_ffn_dim=128,
        condition_ffn_hidden_size=128,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=64,
        caption_dim=64,
        latent_channels=4,
        tp_size=1,
        gemm_backend="bf16",
        sink_frames=1,
        cache_frames=3,
        kv_cache_quantization="disabled",
    )
    model = ViduS3MoEBackbone(cfg, dtype=torch.bfloat16).eval()
    source = torch.randn(1, 4, 5, 2, 2, dtype=torch.bfloat16)
    refs = [torch.randn(1, 4, 1, 2, 2, dtype=torch.bfloat16)]
    caption = torch.randn(1, 4, cfg.caption_dim, dtype=torch.bfloat16)

    cache_default = ViduS3KVCache(cfg.num_layers, cfg.sink_frames, cfg.cache_frames)
    cache_disabled = ViduS3KVCache(
        cfg.num_layers, cfg.sink_frames, cfg.cache_frames, quantization="disabled"
    )
    cache_int8 = ViduS3KVCache(
        cfg.num_layers, cfg.sink_frames, cfg.cache_frames, quantization="int8"
    )
    cache_int4 = ViduS3KVCache(
        cfg.num_layers, cfg.sink_frames, cfg.cache_frames, quantization="int4"
    )

    out_default = model.generate_editing_chunks(
        source, refs, caption, generator=torch.Generator().manual_seed(91), cache=cache_default
    )
    out_disabled = model.generate_editing_chunks(
        source, refs, caption, generator=torch.Generator().manual_seed(91), cache=cache_disabled
    )
    out_int8 = model.generate_editing_chunks(
        source, refs, caption, generator=torch.Generator().manual_seed(91), cache=cache_int8
    )
    out_int4 = model.generate_editing_chunks(
        source, refs, caption, generator=torch.Generator().manual_seed(91), cache=cache_int4
    )

    # Disabled path is bitwise identical.
    torch.testing.assert_close(out_default, out_disabled, rtol=0, atol=0)
    assert cache_default.eviction_count == cache_int8.eviction_count == cache_int4.eviction_count == 2

    # Memory reduction strictly holds: int4 < int8 < disabled.
    bytes_disabled = cache_disabled.kv_memory_bytes()
    bytes_int8 = cache_int8.kv_memory_bytes()
    bytes_int4 = cache_int4.kv_memory_bytes()
    assert bytes_int8 < bytes_disabled * 0.65
    assert bytes_int4 < bytes_int8 * 0.65
    assert bytes_int4 < bytes_disabled * 0.40

    # Numerical accuracy tolerance on end-to-end rollout.
    assert torch.isfinite(out_int8).all() and torch.isfinite(out_int4).all()
    cos8 = torch.nn.functional.cosine_similarity(
        out_int8.float().flatten(), out_disabled.float().flatten(), dim=0
    )
    cos4 = torch.nn.functional.cosine_similarity(
        out_int4.float().flatten(), out_disabled.float().flatten(), dim=0
    )
    assert float(cos8) > 0.995
    assert float(cos4) > 0.95

    # Fail-closed training and validation guards for quantized KV cache (including under no_grad).
    q_cache = ViduS3KVCache(cfg.num_layers, cfg.sink_frames, cfg.cache_frames, quantization="int8")
    k_grad = torch.randn(1, 4, 4, 32, requires_grad=True)
    v_grad = torch.randn(1, 4, 4, 32, requires_grad=True)
    with pytest.raises(ValueError, match="inference-only"):
        q_cache.commit_frame(0, k_grad, v_grad, frame_index=0, detach=False)
    with torch.no_grad(), pytest.raises(ValueError, match="inference-only"):
        q_cache.commit_frame(0, torch.randn(1, 4, 4, 32), torch.randn(1, 4, 4, 32), frame_index=0, detach=False)

    q_cfg = ViduS3BackboneConfig(
        hidden_size=128,
        num_heads=4,
        head_dim=32,
        num_layers=2,
        dense_ffn_dim=128,
        condition_ffn_hidden_size=128,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=64,
        caption_dim=64,
        latent_channels=4,
        tp_size=1,
        gemm_backend="bf16",
        kv_cache_quantization="int4",
    )
    q_model = ViduS3MoEBackbone(q_cfg, dtype=torch.float32)
    with pytest.raises(ValueError, match="inference-only"):
        q_model.forward_causal_euler(
            torch.randn(1, 4, 2, 2, 2, requires_grad=True),
            torch.randn(1, 2, 64),
        )
    with torch.no_grad(), pytest.raises(ValueError, match="inference-only"):
        q_model.forward_causal_euler(
            torch.randn(1, 4, 2, 2, 2),
            torch.randn(1, 2, 64),
        )

    # Checkpoint-inherited quantized KV cache fails closed in both validation and 1-step forward.
    q_ckpt_dir = tmp_path / "kv_quant_ckpt"
    save_vidu_s3_checkpoint(q_model, q_ckpt_dir, sharded=True)
    inherited_train_cfg = load_config("configs/vidu_s3/train_qlora_w4a8_disk_stream.toml")
    inherited_train_cfg.model.params.family_params.pop("kv_cache_quantization", None)
    inherited_train_cfg.model.params.family_params["backbone_path"] = str(q_ckpt_dir)
    with pytest.raises(ValueError, match="inference-only"):
        validate_runtime_compatibility(inherited_train_cfg, entrypoint="train")

    q_pipe = ViduS3Pipeline(model_path=str(tmp_path), dtype=torch.float32, family_params={"backbone_path": str(q_ckpt_dir)})
    q_pipe.transformer = q_model
    with pytest.raises(ValueError, match="inference-only"):
        q_pipe.forward(
            torch.randn(1, 4, 2, 2, 2),
            torch.tensor([0.75]),
            torch.randn(1, 2, 64),
            vidu_s3_objective="grid_velocity_1step",
        )

    # Inference-only kv_cache_quantization must not invalidate existing QLoRA adapter lineage.
    from mirai.core.models.vidu_s3.qlora import (
        build_vidu_s3_adapter_lineage,
        extract_vidu_s3_adapter_state,
        inject_vidu_s3_qlora,
        validate_vidu_s3_adapter_payload,
    )

    train_backbone = ViduS3MoEBackbone(cfg, dtype=torch.float32).eval()
    base_state = {k: v.clone() for k, v in train_backbone.state_dict().items()}
    spec = inject_vidu_s3_qlora(train_backbone, rank=4, alpha=4.0, target_preset="attention_only")
    lineage = build_vidu_s3_adapter_lineage(train_backbone, spec)
    assert "kv_cache_quantization" not in lineage["architecture"]
    assert "nvfp4_scale_rule" not in lineage["architecture"]
    payload = extract_vidu_s3_adapter_state(train_backbone, lineage=lineage)

    infer_q_cfg = ViduS3BackboneConfig(
        hidden_size=128,
        num_heads=4,
        head_dim=32,
        num_layers=2,
        dense_ffn_dim=128,
        condition_ffn_hidden_size=128,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=64,
        caption_dim=64,
        latent_channels=4,
        tp_size=1,
        gemm_backend="bf16",
        sink_frames=1,
        cache_frames=3,
        kv_cache_quantization="int8",
    )
    infer_backbone = ViduS3MoEBackbone(infer_q_cfg, dtype=torch.float32).eval()
    infer_backbone.load_state_dict(base_state, strict=True)
    infer_pipe = ViduS3Pipeline(
        model_path=str(tmp_path),
        dtype=torch.float32,
        family_params={"kv_cache_quantization": "int8"},
    )
    infer_pipe.transformer = infer_backbone
    validated = infer_pipe.validate_adapter_payload(payload)
    assert validated

    # Legacy/explicit kv_cache_quantization field in serialized lineage also normalizes cleanly.
    lineage_with_kv = dict(lineage)
    lineage_with_kv["architecture"] = dict(lineage["architecture"], kv_cache_quantization="disabled")
    payload_with_kv = extract_vidu_s3_adapter_state(train_backbone, lineage=lineage_with_kv)
    assert validate_vidu_s3_adapter_payload(payload_with_kv, expected_lineage=infer_pipe._adapter_lineage)

    provider = get_model_family_provider("vidu-s3")
    assert provider is not None
    assert provider.validate_family_params({"kv_cache_quantization": "int8"}) == []
    assert provider.validate_family_params({"kv_cache_quantization": "int4"}) == []
    assert provider.validate_family_params({"kv_cache_quantization": "fp8"}) != []
    assert provider.validate_family_params({"kv_cache_quantization": True}) != []

    train_cfg = load_config("configs/vidu_s3/train_qlora_w4a8_disk_stream.toml")
    train_cfg.model.params.family_params["kv_cache_quantization"] = "int8"
    with pytest.raises(ValueError, match="inference-only"):
        validate_runtime_compatibility(train_cfg, entrypoint="train")


@pytest.mark.parametrize("strategy", ("routed_experts", "split_block"))
def test_vidu_s3_intra_block_routed_and_split_block_wiring(monkeypatch, strategy: str) -> None:
    from mirai.core.training.residency.block_swap import BlockSwapManager

    cfg = _toy_backbone_cfg(gemm_backend="bf16", tp_size=1)
    backbone = ViduS3MoEBackbone(cfg, dtype=torch.float32).eval()
    pipe = ViduS3Pipeline(model_path=".", dtype=torch.float32)
    pipe.transformer = backbone
    pipe.set_weight_residency_strategy(
        strategy="block_swap",
        blocks_to_swap=2,
        mode="async",
        block_swap_transfer_strategy=strategy,
    )
    with pytest.raises(ValueError, match="requires CUDA"):
        pipe.place_offloaded_modules(device="cpu", strategy="block_swap")

    captured: dict[str, object] = {}

    def _fake_bind(self_mgr, units, *, device, routed_units=None):
        captured["units"] = units
        captured["device"] = device
        captured["routed_units"] = routed_units

    excluded_seen: list[object] = []

    def _fake_move_outside(_mod, *, excluded_modules, device):
        _ = device
        excluded_seen.extend(excluded_modules)

    monkeypatch.setattr(BlockSwapManager, "bind", _fake_bind)
    monkeypatch.setattr(
        "mirai.core.models.vidu_s3.pipeline.move_trainable_tensors",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "mirai.core.models.vidu_s3.pipeline.move_tensors_outside_modules",
        _fake_move_outside,
    )
    pipe.place_offloaded_modules(device="cuda", strategy="block_swap")
    routed_units = captured["routed_units"]
    assert isinstance(routed_units, dict) and list(routed_units) == [1]
    moe_block = backbone.vidu_blocks[1]
    assert routed_units[1].weights is moe_block.x_mlp.experts
    assert routed_units[1].entrypoint is moe_block.x_mlp
    if strategy == "routed_experts":
        assert excluded_seen == [moe_block.x_mlp.experts]
    else:
        assert excluded_seen == list(backbone.vidu_blocks)


def test_vidu_s3_preview_runtime_guards_and_restores_split_block() -> None:
    from mirai.core.training.preview.preview_runtime import (
        begin_preview_runtime,
        restore_preview_runtime,
    )

    cfg = _toy_backbone_cfg(gemm_backend="bf16", tp_size=1)
    backbone = ViduS3MoEBackbone(cfg, dtype=torch.float32).eval()
    pipe = ViduS3Pipeline(model_path=".", dtype=torch.float32)
    pipe.transformer = backbone
    pipe.set_weight_residency_strategy(
        strategy="block_swap",
        blocks_to_swap=2,
        mode="async",
        block_swap_backward=True,
        block_swap_transfer_strategy="split_block",
    )
    snap = pipe.get_block_swap_state()
    assert snap["enabled"] is True
    assert snap["weight_residency_strategy"] == "block_swap"
    assert snap["block_swap_transfer_strategy"] == "split_block"

    with pytest.raises(ValueError, match="must reuse the training swap count"):
        begin_preview_runtime(
            pipeline=pipe,
            sample_blocks_to_swap=1,
            training_blocks_to_swap=2,
            block_swap_mode="async",
            block_swap_backward=True,
        )

    # Non-split strategy overrides and restores cleanly without dropping weight_residency_strategy.
    pipe.set_weight_residency_strategy(
        strategy="block_swap",
        blocks_to_swap=2,
        mode="async",
        block_swap_backward=True,
        block_swap_transfer_strategy="per_tensor",
    )
    ctx = begin_preview_runtime(
        pipeline=pipe,
        sample_blocks_to_swap=1,
        training_blocks_to_swap=2,
        block_swap_mode="async",
        block_swap_backward=True,
    )
    assert ctx.block_swap_overridden is True
    assert pipe.get_block_swap_state()["blocks_to_swap"] == 1
    restore_preview_runtime(ctx)
    restored = pipe.get_block_swap_state()
    assert restored["weight_residency_strategy"] == "block_swap"
    assert restored["blocks_to_swap"] == 2
    assert restored["block_swap_transfer_strategy"] == "per_tensor"


def test_vidu_s3_preview_runtime_preserves_stream_disk_transport_modes(tmp_path: Path) -> None:
    from mirai.core.training.preview.preview_runtime import (
        begin_preview_runtime,
        restore_preview_runtime,
    )

    cfg = _toy_backbone_cfg(gemm_backend="bf16", tp_size=1)
    backbone = ViduS3MoEBackbone(cfg, dtype=torch.float32).eval()
    pipe = ViduS3Pipeline(model_path=".", dtype=torch.float32)
    pipe.transformer = backbone

    # Mode 1: explicit disk offload_dir.
    offload_dir = str(tmp_path / "vidu_offload")
    pipe.set_weight_residency_strategy(
        strategy="stream_disk",
        blocks_to_swap=2,
        mode="async",
        block_swap_backward=True,
        offload_dir=offload_dir,
        block_swap_transfer_strategy="per_tensor",
    )
    ctx_dir = begin_preview_runtime(
        pipeline=pipe,
        sample_blocks_to_swap=1,
        training_blocks_to_swap=2,
        block_swap_mode="async",
        block_swap_backward=True,
    )
    assert ctx_dir.block_swap_overridden is True
    overridden_dir = pipe.get_block_swap_state()
    assert overridden_dir["weight_residency_strategy"] == "stream_disk"
    assert overridden_dir["blocks_to_swap"] == 1
    assert overridden_dir["disk_offload_dir"] == offload_dir
    restore_preview_runtime(ctx_dir)
    restored_dir = pipe.get_block_swap_state()
    assert restored_dir["weight_residency_strategy"] == "stream_disk"
    assert restored_dir["blocks_to_swap"] == 2
    assert restored_dir["disk_offload_dir"] == offload_dir

    # Mode 2: direct-shard disk streaming without offload_dir.
    pipe.set_weight_residency_strategy(
        strategy="stream_disk",
        blocks_to_swap=2,
        mode="async",
        block_swap_backward=True,
        stream_disk_direct_shards=True,
        block_swap_transfer_strategy="per_tensor",
    )
    ctx_shards = begin_preview_runtime(
        pipeline=pipe,
        sample_blocks_to_swap=1,
        training_blocks_to_swap=2,
        block_swap_mode="async",
        block_swap_backward=True,
    )
    assert ctx_shards.block_swap_overridden is True
    overridden_shards = pipe.get_block_swap_state()
    assert overridden_shards["weight_residency_strategy"] == "stream_disk"
    assert overridden_shards["blocks_to_swap"] == 1
    assert overridden_shards["stream_disk_direct_shards"] is True
    restore_preview_runtime(ctx_shards)
    restored_shards = pipe.get_block_swap_state()
    assert restored_shards["weight_residency_strategy"] == "stream_disk"
    assert restored_shards["blocks_to_swap"] == 2
    assert restored_shards["stream_disk_direct_shards"] is True


def test_vidu_s3_preview_runtime_rebinds_live_manager_and_preserves_planner_fields(
    tmp_path: Path,
) -> None:
    from mirai.core.training.preview.preview_runtime import (
        begin_preview_runtime,
        restore_preview_runtime,
    )

    cfg = _toy_backbone_cfg(gemm_backend="bf16", tp_size=1)
    backbone = ViduS3MoEBackbone(cfg, dtype=torch.float32).eval()
    pipe = ViduS3Pipeline(model_path=".", dtype=torch.float32)
    pipe.transformer = backbone

    # Unbound snapshot preserves non-default planner, prefetch depth, and priority.
    pipe.set_weight_residency_strategy(
        strategy="block_swap",
        blocks_to_swap=2,
        mode="sync",
        block_swap_backward=True,
        block_residency_planner="phase_aware",
        block_swap_prefetch_depth=2,
        block_residency_priority="routing_hot",
        block_swap_transfer_strategy="per_tensor",
    )
    unbound_snap = pipe.get_block_swap_state()
    assert unbound_snap["block_residency_planner"] == "phase_aware"
    assert unbound_snap["block_swap_prefetch_depth"] == 2
    assert unbound_snap["block_residency_priority"] == "routing_hot"
    assert unbound_snap.get("bound_device") is None

    # Bound live manager is rebound during preview override and restored afterward.
    offload_dir = str(tmp_path / "vidu_live_offload")
    pipe.set_weight_residency_strategy(
        strategy="stream_disk",
        blocks_to_swap=2,
        mode="sync",
        block_swap_backward=True,
        offload_dir=offload_dir,
        block_residency_planner="phase_aware",
        block_swap_prefetch_depth=2,
        block_residency_priority="routing_hot",
        block_swap_transfer_strategy="per_tensor",
    )
    pipe.place_offloaded_modules(device="cpu", strategy="stream_disk")
    live_before = pipe.get_block_swap_state()
    assert live_before["active"] is True
    assert live_before["bound_device"] == "cpu"
    assert pipe._block_swap_manager is not None
    assert pipe._block_swap_manager.blocks_to_swap == 2

    ctx = begin_preview_runtime(
        pipeline=pipe,
        sample_blocks_to_swap=1,
        training_blocks_to_swap=2,
        block_swap_mode="sync",
        block_swap_backward=True,
    )
    assert ctx.block_swap_overridden is True
    assert ctx.live_residency_device == "cpu"
    assert pipe._block_swap_manager is not None
    assert pipe._block_swap_manager.blocks_to_swap == 1
    live_preview = pipe.get_block_swap_state()
    assert live_preview["active"] is True
    assert live_preview["bound_device"] == "cpu"
    assert live_preview["disk_offload_dir"] == offload_dir
    assert live_preview["block_residency_planner"] == "phase_aware"
    assert live_preview["block_swap_prefetch_depth"] == 2
    assert live_preview["block_residency_priority"] == "routing_hot"

    restore_preview_runtime(ctx)
    assert pipe._block_swap_manager is not None
    assert pipe._block_swap_manager.blocks_to_swap == 2
    live_restored = pipe.get_block_swap_state()
    assert live_restored["active"] is True
    assert live_restored["bound_device"] == "cpu"
    assert live_restored["weight_residency_strategy"] == "stream_disk"
    assert live_restored["disk_offload_dir"] == offload_dir
    assert live_restored["block_residency_planner"] == "phase_aware"
    assert live_restored["block_swap_prefetch_depth"] == 2
    assert live_restored["block_residency_priority"] == "routing_hot"


def test_vidu_s3_stream_disk_zero_training_blocks_allows_preview_overrides(
    tmp_path: Path,
) -> None:
    from mirai.core.training.preview.preview_runtime import (
        begin_preview_runtime,
        restore_preview_runtime,
    )

    cfg = _toy_backbone_cfg(gemm_backend="bf16", tp_size=1)
    backbone = ViduS3MoEBackbone(cfg, dtype=torch.float32).eval()
    pipe = ViduS3Pipeline(model_path=".", dtype=torch.float32)
    pipe.transformer = backbone
    offload_dir = str(tmp_path / "vidu_stream_all")
    pipe.set_weight_residency_strategy(
        strategy="stream_disk",
        blocks_to_swap=0,
        mode="sync",
        block_swap_backward=True,
        offload_dir=offload_dir,
        block_swap_transfer_strategy="per_tensor",
    )
    pipe.place_offloaded_modules(device="cpu", strategy="stream_disk")
    initial = pipe.get_block_swap_state()
    assert initial["active"] is True
    assert initial["blocks_to_swap"] == len(backbone.vidu_blocks)

    for sample_swap in (1, 0):
        ctx = begin_preview_runtime(
            pipeline=pipe,
            sample_blocks_to_swap=sample_swap,
            training_blocks_to_swap=0,
            block_swap_mode="sync",
            block_swap_backward=True,
        )
        assert ctx.block_swap_overridden is True
        preview_state = pipe.get_block_swap_state()
        if sample_swap > 0:
            assert preview_state["active"] is True
            assert preview_state["weight_residency_strategy"] == "stream_disk"
            assert preview_state["blocks_to_swap"] == sample_swap
            assert preview_state["disk_offload_dir"] == offload_dir
        else:
            assert preview_state["active"] is False
            assert preview_state["weight_residency_strategy"] == "disabled"
            assert preview_state["blocks_to_swap"] == 0

        restore_preview_runtime(ctx)
        restored = pipe.get_block_swap_state()
        assert restored["active"] is True
        assert restored["weight_residency_strategy"] == "stream_disk"
        assert restored["blocks_to_swap"] == len(backbone.vidu_blocks)
        assert restored["disk_offload_dir"] == offload_dir
