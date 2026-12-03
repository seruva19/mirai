"""Reduced native MAGI-2 MoE write and LoRA-gradient contract."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_magi2_media_write_pair_has_lora_gradients(monkeypatch):
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.models.magi2_preview.sage_alignment import Magi2SagePackedWrite, pair_magi2_sage_media_writes
    from mirai.core.training.policies.sage_cfg_alignment import sage_alignment_loss
    from mirai.vendors.magi2_preview.common.magi2_config import DataProxyConfig, MHCConfig, ModelConfig, MoEConfig
    from mirai.vendors.magi2_preview.model import magi2_preview as native
    from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy, ModelInput

    monkeypatch.setenv("MAGI2_MHC_BACKEND", "torch")
    monkeypatch.setattr(native, "_HAS_MAGI2_FAST_ATTENTION", False)
    torch.manual_seed(716)
    device = torch.device("cuda", torch.cuda.current_device())
    config = ModelConfig(
        num_layers=2, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=1,
        num_query_groups=1, video_in_channels=8, audio_in_channels=6, text_in_channels=7,
        mm_layers=[0, 1], mhc_config=MHCConfig(num_stream=2),
        moe_config=MoEConfig(
            moe_layers=[1], num_heads=2, num_experts=3, top_k=2,
            expert_intermediate_size=64, shared_expert_intermediate_size=64,
            modality_specific_expert_intermediate_size=64,
        ),
    )
    model = native.Transformer(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=.03)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = model
    pipeline._lora_scale = 1.0
    pipeline.set_adapter_config(SimpleNamespace(type="lora", target_preset="attn_only", rank=2, alpha=2.))
    model.to(device).train()
    assert not model.block.gradient_checkpointing
    layer = model.block.layers[1].mlp
    assert isinstance(layer, native.MultiHeadMoELayer)

    latent = torch.randn(1, 8, 1, 2, 2, device=device)
    audio = torch.randn(1, 3, 6, device=device)
    time = torch.full((1,), .5, device=device)
    text_cond = torch.randn(1, 3, 7, device=device)
    text_uncond = torch.randn(1, 2, 7, device=device)
    captures = []

    def capture(_module, args, output):
        captures.append((output, args[1]))

    handle = layer.register_forward_hook(capture)

    def forward(text):
        proxy = Magi2DataProxy(DataProxyConfig(time_channel_dim=0))
        packed = proxy.process_input(ModelInput(
            x_t=latent, audio_x_t=audio,
            audio_feat_len=torch.full((1,), audio.shape[1], dtype=torch.long, device=device),
            txt_feat=text, txt_feat_len=torch.full((1,), text.shape[1], dtype=torch.long, device=device),
            t=time,
        ))
        model(*packed)
        write, dispatcher = captures.pop()
        return Magi2SagePackedWrite(
            write, dispatcher, packed[1], packed[3], packed[2] != int(native.Modality.TEXT),
            batch_size=1, pad_size=proxy.get_saved_data("pad_size"),
        )

    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all()
    try:
        unconditional = forward(text_uncond)
        torch.random.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
        conditional = forward(text_cond)
    finally:
        handle.remove()
    first, second = pair_magi2_sage_media_writes(conditional, unconditional)
    loss = sage_alignment_loss(first, second, split_factor=64, columns=torch.tensor([0], device=device))
    uncond_grad, cond_grad = torch.autograd.grad(
        loss, (unconditional.values, conditional.values), allow_unused=True, retain_graph=True
    )
    assert cond_grad is None and uncond_grad is not None and torch.isfinite(uncond_grad).all()
    loss.backward()
    gradients = [p.grad for p in pipeline.get_trainable_parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
    assert any(torch.count_nonzero(grad) for grad in gradients)
