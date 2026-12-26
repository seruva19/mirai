from types import SimpleNamespace
import pytest
import torch

from mirai.core.models.agnes_video.pipeline import AgnesVideoPipeline
from mirai.vendors.agnes_video.dit import AgnesDiT, AgnesDiTConfig
from mirai.core.models.vidu_s3.pipeline import ViduS3Pipeline
from test_vidu_s3_qlora import _write_published_tp4, _adapter_config, _batch


@pytest.mark.parametrize("family", ["agnes", "vidu"])
@pytest.mark.parametrize("mode", ["standalone", "combined"])
def test_masked_ladder(tmp_path, family, mode):
    if family == "agnes":
        native = AgnesDiT(
            AgnesDiTConfig(
                num_layers=2,
                hidden_size=16,
                head_dim=8,
                num_query_groups=1,
                video_in_channels=8,
                audio_in_channels=4,
                text_in_channels=12,
                mm_layers=(0,),
                sparse_moe_layers=(1,),
                gelu7_layers=(0,),
                params_dtype=torch.float32,
            )
        )
        pipe = AgnesVideoPipeline(
            SimpleNamespace(dtype="fp32", params=SimpleNamespace(family_params={})),
            transformer=native,
        )
        cfg = _adapter_config("attn_mlp")
        cfg.train_router = False
        video = torch.randn(1, 2, 2, 4, 4)
        audio = torch.randn(1, 3, 4)
        args = (
            torch.cat((video.flatten(1), audio.flatten(1)), 1),
            torch.tensor([0.75]),
            torch.randn(1, 3, 12),
        )
        kwargs = dict(video_shape=video.shape, audio_shape=audio.shape)
    else:
        _write_published_tp4(tmp_path)
        pipe = ViduS3Pipeline(
            dtype=torch.float32,
            family_params={"backbone_path": str(tmp_path), "gemm_backend": "w4a8"},
            allow_distilled_training=True,
            vidu_s3_training_objective="grid_velocity_1step",
        )
        cfg = _adapter_config("attention_and_dense")
        batch = _batch(paired=True)
        args = (batch["target_latents"], torch.tensor([0.75]), batch["text_embeds"])
        kwargs = dict(
            source_latents=batch["source_latents"], vidu_s3_objective="grid_velocity_1step"
        )
    cfg.ladder_side_enabled = True
    cfg.ladder_side_mode = mode
    cfg.ladder_side_dim = 8
    cfg.ladder_side_stride = 1
    cfg.ladder_side_dropout = 0.0
    pipe.set_adapter_config(cfg)
    if family == "vidu":
        pipe.place_offloaded_modules(device="cpu", strategy="disabled")
    pipe.transformer.train()
    pipe.configure_maskdit(mask_ratio=0.5, unmasked_tail_fraction=0.1, seed=5)
    state = pipe.get_maskdit_rng_state()
    args[0].requires_grad_(True)
    out = pipe.forward(*args, **kwargs)
    assert pipe._mask_plan.num_kept_tokens < pipe._mask_plan.num_visual_tokens
    assert out.shape == args[0].shape
    loss = pipe.compute_token_masked_per_sample_loss(
        prediction=out,
        target=torch.ones_like(out),
        inputs=SimpleNamespace(loss_mask=None),
        loss_fn=lambda x, y: (x - y) ** 2,
    )
    loss.mean().backward()
    assert (args[0].grad is None) == (mode == "standalone")
    grads = {
        name: p.grad for name, p in pipe.get_named_trainable_parameters() if p.grad is not None
    }
    assert all(torch.isfinite(g).all() for g in grads.values())
    assert any("ladder_side" in n and g.abs().sum() > 0 for n, g in grads.items())
    assert any("ladder_side" not in n and g.abs().sum() > 0 for n, g in grads.items()) == (
        mode == "combined"
    )
    pipe.load_adapter_state(pipe.state_dict())
    pipe.set_maskdit_rng_state(state)
    torch.testing.assert_close(pipe.forward(*args, **kwargs), out)
    pipe.set_maskdit_progress(1.0)
    assert pipe.forward(*args, **kwargs).shape == out.shape
    assert pipe._mask_plan is None
