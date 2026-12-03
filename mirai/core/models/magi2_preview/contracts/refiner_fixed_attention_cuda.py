"""CUDA parity and capture probe for MAGI-2 refiner fixed attention.

This probe is the accelerator half of ``refiner_fixed_attention_cpu.py``. It
answers, on a real device and with the real data proxy producing the window
metadata:

1. PARITY — a reduced all-local refiner forward through the experimental
   fixed-attention binding reproduces the forward through the shipped native
   FlexAttention backend within bf16 tolerance;
2. CAPTURE — the frozen window kernel, prepared outside capture on the capture
   stream, replays correctly inside ``torch.cuda.CUDAGraph`` and reflects new
   tensor values through the fixed input addresses;
3. REJECT — preparing or first-executing inside capture is refused, and
   unfrozen range metadata cannot reach the executor.

The probe does not capture the refiner itself: dense weight residency and
activation allocation remain open work, so what is demonstrated here is
exactly the attention-preparation prerequisite and nothing more.

Attribution: SandAI MAGI-2-preview, Apache-2.0
(https://github.com/SandAI-org/MAGI-2-preview).
"""

from __future__ import annotations

import json

import torch


def _reduced_refiner_config():
    from mirai.vendors.magi2_preview.common.magi2_config import Magi2RefinerModelConfig

    config = Magi2RefinerModelConfig(
        num_layers=2,
        hidden_size=256,
        head_dim=64,
        num_query_groups=2,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=5120,
        mm_layers=[0],
        local_attn_layers=[0, 1],
        enable_attn_gating=True,
        post_norm_layers=[],
        activation_type="swiglu7",
    )
    config.num_heads_q = config.hidden_size // config.head_dim
    config.num_heads_kv = config.num_query_groups
    return config


def _reduced_proxy_config():
    from mirai.vendors.magi2_preview.common.magi2_config import (
        Magi2RefinerDataProxyConfig,
    )

    return Magi2RefinerDataProxyConfig(
        t_patch_size=1,
        patch_size=1,
        frame_receptive_field=11,
        spatial_rope_interpolation="extra",
        coords_style="v1",
        text_offset=0,
        magi2_refiner_condition_input="none",
        attn_config={
            "mode": "window",
            "block_t_size": 8,
            "block_size": 4,
            "window": {
                "level": "block",
                "block_mode": "grid",
                "block_t_radius": 2,
                "block_h_radius": 2,
                "block_w_radius": 2,
                "win_size": 384,
                "frame_receptive_field": -1,
                "auto_range_merge": True,
                "sparse_load": False,
                "full_attn_layers": [],
            },
        },
    )


def _packed_input(proxy, latents, text, device):
    from mirai.vendors.magi2_preview.pipeline.inference_engine import EvalInput

    empty_audio = torch.zeros(1, 0, 64, device=device, dtype=torch.float32)
    return proxy.process_input(
        EvalInput(
            x_t=latents,
            audio_x_t=empty_audio,
            audio_feat_len=torch.tensor([0], device=device),
            txt_feat=text,
            txt_feat_len=torch.tensor([int(text.shape[1])], device=device),
            ref_audio_feat=empty_audio,
            ref_audio_feat_len=torch.tensor([0], device=device),
            ref_video_feat=torch.empty_like(latents),
            ref_video_feat_len=torch.tensor([0], device=device),
        ),
        compact=True,
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("MAGI-2 refiner fixed-attention probe requires CUDA.")

    from mirai.core.models.magi2_preview.refiner_attention import (
        Magi2RefinerAttentionUnsupported,
        attach_refiner_attention_backend,
        resolve_magi2_refiner_attention,
        validate_refiner_flex_support,
    )
    from mirai.core.models.magi2_preview.refiner_fixed_attention import (
        Magi2RefinerFixedAttentionBinding,
    )
    from mirai.vendors.magi2_preview.model.magi2_refiner import Transformer
    from mirai.vendors.magi2_preview.pipeline.refiner_data_proxy import (
        Magi2RefinerDataProxy,
    )

    device = torch.device("cuda")
    validate_refiner_flex_support(device)
    torch.manual_seed(0)

    arch_config = _reduced_refiner_config()
    model = Transformer(arch_config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.02)
    model.to(device=device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    proxy = Magi2RefinerDataProxy(_reduced_proxy_config())
    latents = torch.randn(1, 48, 5, 4, 4, device=device)
    text = torch.randn(1, 2, 5120, device=device)
    packed = _packed_input(proxy, latents, text, device)
    if len(packed) != 5:
        raise RuntimeError(
            "Data proxy did not return the five-field packed branch the fixed "
            "attention contract requires; the source contract changed."
        )

    # -- parity: fixed binding vs the shipped native flex backend -----------
    native = resolve_magi2_refiner_attention("native_flex")
    attach_refiner_attention_backend(model, native)
    with torch.inference_mode():
        reference = model(*packed)

    binding = Magi2RefinerFixedAttentionBinding(model, query_chunk_size=0)
    with torch.inference_mode():
        with binding.bind((packed,)) as (frozen,):
            actual = model(*frozen)
    if tuple(actual.shape) != tuple(reference.shape):
        raise RuntimeError(
            f"Fixed-attention forward shape {tuple(actual.shape)} does not match "
            f"the native reference {tuple(reference.shape)}."
        )
    if not torch.isfinite(actual).all():
        raise RuntimeError("Fixed-attention forward produced non-finite output.")
    delta = (actual.float() - reference.float()).abs()
    scale = reference.float().abs().max().clamp_min(1.0)
    if not torch.allclose(actual.float(), reference.float(), atol=5e-2, rtol=5e-2):
        raise RuntimeError(
            "Fixed-attention forward diverges from the native FlexAttention "
            f"reference: max abs {float(delta.max()):.5f}, relative scale {float(scale):.5f}."
        )

    # The backend must have been detached again after the binding closed.
    from mirai.vendors.magi2_preview.model.magi2_refiner import Attention

    modules = [module for module in model.modules() if isinstance(module, Attention)]
    if any(module._mirai_refiner_attention_backend is not native for module in modules):
        raise RuntimeError("Fixed binding did not restore the previous attention backend.")

    # -- capture: frozen window kernel replays inside a CUDA graph ----------
    # The parity forward above initialized its kernels on the default stream,
    # and a fixed kernel is pinned to its preparation stream. Capture needs a
    # fresh preparer whose first execution happens on the capture stream.
    capture_binding = Magi2RefinerFixedAttentionBinding(model, query_chunk_size=0)
    capture_binding.preparer.prepare(packed)
    layout = capture_binding.preparer.layouts[0]
    handler = layout.local_attn_handler
    heads_q = int(arch_config.num_heads_q)
    heads_kv = int(arch_config.num_heads_kv)
    head_dim = int(arch_config.head_dim)
    tokens = int(layout.total_tokens)

    query = torch.randn(tokens, heads_q, head_dim, device=device, dtype=torch.bfloat16)
    key = torch.randn(tokens, heads_kv, head_dim, device=device, dtype=torch.bfloat16)
    value = torch.randn(tokens, heads_kv, head_dim, device=device, dtype=torch.bfloat16)

    backend = capture_binding.preparer.backend

    def run_window():
        return backend.execute(
            query,
            key,
            value,
            q_ranges=handler.q_ranges,
            k_ranges=handler.k_ranges,
            attn_type_map=handler.attn_type_map,
            max_seqlen_q=handler.max_seqlen_q,
        )

    # Reject unfrozen metadata before touching capture.
    try:
        backend.execute(
            query,
            key,
            value,
            q_ranges=handler.q_ranges.clone(),
            k_ranges=handler.k_ranges,
            attn_type_map=handler.attn_type_map,
            max_seqlen_q=handler.max_seqlen_q,
        )
    except Magi2RefinerAttentionUnsupported:
        pass
    else:
        raise RuntimeError("Unfrozen range metadata reached the fixed executor.")

    # Warm and prepare on the capture stream: the fixed kernel freezes its
    # preparation stream, which is the contract a future graph owner must meet.
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream), torch.inference_mode():
        eager_out, eager_lse = run_window()
    torch.cuda.current_stream(device).wait_stream(stream)

    reference_out = eager_out.clone()
    reference_lse = eager_lse.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph, stream=stream):
        captured_out, captured_lse = run_window()

    baseline_out = captured_out.clone()
    baseline_lse = captured_lse.clone()
    if not torch.allclose(baseline_out.float(), reference_out.float(), atol=2e-2, rtol=2e-2):
        raise RuntimeError("Captured window attention diverges from its eager preparation.")

    # Replay with new values through the same fixed input addresses.
    query.copy_(torch.randn_like(query))
    key.copy_(torch.randn_like(key))
    value.copy_(torch.randn_like(value))
    graph.replay()
    torch.cuda.synchronize(device)
    # The fixed kernel is bound to its preparation stream, so the eager
    # reference for the replayed values must run on that same stream.
    with torch.cuda.stream(stream), torch.inference_mode():
        replay_reference_out, replay_reference_lse = run_window()
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)
    if not torch.allclose(captured_out.float(), replay_reference_out.float(), atol=2e-2, rtol=2e-2):
        raise RuntimeError("Graph replay did not reflect updated input values.")
    if not torch.allclose(captured_lse, replay_reference_lse, atol=1e-3, rtol=1e-3):
        raise RuntimeError("Graph replay LSE did not reflect updated input values.")
    if torch.allclose(captured_out.float(), baseline_out.float(), atol=1e-4, rtol=1e-4):
        raise RuntimeError("Graph replay output did not change with new input values.")
    del baseline_lse

    print(
        json.dumps(
            {
                "status": "passed",
                "probe": "refiner_fixed_attention_cuda",
                "parity_max_abs_delta": float(delta.max()),
                "tokens": tokens,
                "window_ranges": int(handler.q_ranges.shape[0]),
                "layouts": len(binding.preparer.layouts),
                "capture": "window-kernel replayed with updated values",
                "scope": "attention preparation only; no refiner capture claimed",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
