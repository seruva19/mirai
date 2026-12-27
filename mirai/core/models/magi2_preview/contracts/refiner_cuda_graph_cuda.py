"""CUDA capture/replay probe for the production MAGI-2 refiner graph owner.

The probe uses a reduced dense refiner and synthetic compact branches. It is a
low-level accelerator contract probe, not a substitute for a released-checkpoint
generation probe: it checks staged and resident full-branch capture, replay with
new values through fixed input addresses, eager fixed-attention parity, frozen
metadata rejection, memory-accounting terms, stream restoration, teardown, and
CUDA RNG-state preservation. The Python solver and data proxy are intentionally
absent because they remain outside the captured region.
"""

from __future__ import annotations

import copy

import torch


def _model():
    from mirai.core.models.magi2_preview.contracts.refiner_fixed_attention_cpu import (
        _install_flash_attn_stub,
    )

    _install_flash_attn_stub()
    from mirai.vendors.magi2_preview.common.magi2_config import Magi2RefinerModelConfig
    from mirai.vendors.magi2_preview.model.magi2_refiner import Transformer

    config = Magi2RefinerModelConfig(
        num_layers=4,
        hidden_size=64,
        head_dim=16,
        num_query_groups=2,
        video_in_channels=8,
        audio_in_channels=6,
        text_in_channels=7,
        mm_layers=[0],
        local_attn_layers=[0, 1],
        post_norm_layers=[1],
        enable_attn_gating=True,
    )
    config.num_heads_q = 4
    config.num_heads_kv = 2
    model = Transformer(config).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _branch(module, *, seed: int, text_tokens: int = 3, video_tokens: int = 8):
    total = video_tokens + text_tokens
    generator = torch.Generator(device="cuda").manual_seed(seed)
    video = torch.randn(video_tokens, 8, generator=generator, device="cuda")
    text = torch.randn(text_tokens, 7, generator=generator, device="cuda")
    order = torch.randperm(total, generator=generator, device="cuda")
    compact = module.CompactRefinerTokens(
        groups=(
            (int(module.Modality.VIDEO), video),
            (int(module.Modality.TEXT), text),
        ),
        token_order=order,
    )
    coords = torch.zeros(total, 9, device="cuda")
    coords[:, 0] = torch.arange(total, device="cuda", dtype=torch.float32) // 4
    coords[:, 3:6] = 2.0
    coords[:, 6:9] = 2.0
    modality = torch.tensor(
        [0] * video_tokens + [2] * text_tokens, dtype=torch.int64, device="cuda"
    )
    varlen = module.VarlenHandler(
        cu_seqlens_q=torch.tensor([0, total], dtype=torch.int32, device="cuda"),
        cu_seqlens_k=torch.tensor([0, total], dtype=torch.int32, device="cuda"),
        max_seqlen_q=total,
        max_seqlen_k=total,
    )
    window = module.FFAHandler(
        q_ranges=torch.tensor([[0, total]], dtype=torch.int64, device="cuda"),
        k_ranges=torch.tensor([[0, total]], dtype=torch.int64, device="cuda"),
        max_seqlen_q=total,
        max_seqlen_k=total,
        attn_type_map=torch.zeros(1, dtype=torch.int64, device="cuda"),
        softmax_scale=None,
        auto_range_merge=True,
        sparse_load=False,
    )
    return (compact, coords, modality, varlen, window)


def _eager_fixed(model, first, second):
    from mirai.core.models.magi2_preview.refiner import (
        _finish_refiner_branch,
        _prepare_refiner_branch,
    )
    from mirai.core.models.magi2_preview.refiner_fixed_attention import (
        Magi2RefinerFixedAttentionBinding,
    )

    binding = Magi2RefinerFixedAttentionBinding(model)
    with binding.bind((first, second)) as frozen:
        branches = [
            _prepare_refiner_branch(model, frozen[0]),
            _prepare_refiner_branch(model, frozen[1]),
        ]
        for layer in model.block.layers:
            for branch in branches:
                branch.x = layer(
                    branch.x,
                    branch.rope,
                    permute_mapping=branch.permute_mapping,
                    inv_permute_mapping=branch.inv_permute_mapping,
                    varlen_handler=branch.varlen_handler,
                    local_attn_handler=branch.local_attn_handler,
                    modality_dispatcher=branch.modality_dispatcher,
                    cp_split_sizes=branch.cp_split_sizes,
                )
        return (
            _finish_refiner_branch(model, branches[0]),
            _finish_refiner_branch(model, branches[1]),
        )


def _mutate_video(branch, scale: float) -> None:
    compact = branch[0]
    for modality, value in compact.groups:
        if int(modality) == 0:
            value.mul_(scale)


def _exercise_mode(mode: str) -> dict[str, int | None]:
    from mirai.core.models.magi2_preview.refiner_cuda_graph import (
        Magi2RefinerGraph,
        Magi2RefinerGraphMode,
    )
    from mirai.core.training.residency.tensor_residency import (
        move_tensors_outside_modules,
    )
    import mirai.vendors.magi2_preview.model.magi2_refiner as vendored

    device = torch.device("cuda", torch.cuda.current_device())
    base = _model()
    with torch.no_grad():
        for parameter in base.parameters():
            parameter.normal_(std=0.03)
    reference = copy.deepcopy(base).to(device).eval()
    graph_model = copy.deepcopy(base)
    if mode == "staged":
        move_tensors_outside_modules(
            graph_model,
            excluded_modules=list(graph_model.block.layers),
            device=device,
        )
    else:
        graph_model.to(device)
    owner = Magi2RefinerGraph(
        graph_model,
        mode=Magi2RefinerGraphMode(mode),
        device=device,
    )
    pool = owner._pool
    planner = owner._planner
    first = _branch(vendored, seed=100, text_tokens=3)
    second = _branch(vendored, seed=200, text_tokens=2)
    rng_before = torch.cuda.get_rng_state(device)
    try:
        with torch.no_grad():
            expected_first, expected_second = _eager_fixed(reference, first, second)
            actual_first, actual_second = owner.forward_pair(first, second)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(actual_first, expected_first, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(actual_second, expected_second, rtol=2e-2, atol=2e-2)

            conditional = owner.forward(first)
            torch.testing.assert_close(conditional, expected_first, rtol=2e-2, atol=2e-2)

            # New values must flow through the same fixed input addresses on
            # replay; metadata object identity and shapes remain unchanged.
            _mutate_video(first, 0.5)
            _mutate_video(second, 1.5)
            expected_first, expected_second = _eager_fixed(reference, first, second)
            actual_first, actual_second = owner.forward_pair(first, second)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(actual_first, expected_first, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(actual_second, expected_second, rtol=2e-2, atol=2e-2)

            # Changed coordinates are dynamic conditioning and must fail closed.
            changed = (first[0], first[1].clone(), *first[2:])
            changed[1][0, 0] += 1.0
            try:
                owner.forward_pair(changed, second)
            except RuntimeError as error:
                assert "layout changed" in str(error) or "fixed attention" in str(error)
            else:
                raise AssertionError("Changed conditioning metadata was not rejected")
        assert torch.equal(torch.cuda.get_rng_state(device), rng_before), (
            "Refiner graph capture/replay advanced the CUDA RNG state"
        )
        report = owner.memory_report()
        assert report["fixed_input_logical_bytes"] > 0
        assert report["fixed_metadata_logical_bytes"] > 0
        assert report["fixed_output_logical_bytes"] > 0
        assert report["measured_allocator_allocated_delta_bytes"] is not None
        assert report["measured_allocator_reserved_delta_bytes"] is not None
        assert report["estimated_workspace_bytes"] is not None
        assert report["capture_count"] == 2
        if mode == "staged":
            assert report["weight_staging_pinned_bytes"] > 0
            assert report["weight_staging_device_padded_bytes"] >= report["weight_staging_device_logical_bytes"] > 0
        else:
            assert report["weight_staging_pinned_bytes"] == 0
            assert report["resident_weight_logical_bytes"] > 0
        return report
    finally:
        owner.close()
        if pool is not None:
            assert pool.snapshot()["workspace_bytes"] == 0
        if planner is not None:
            assert planner.snapshot()["reserved_bytes"] == 0


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("The MAGI-2 refiner CUDA graph contract requires CUDA.")
    staged = _exercise_mode("staged")
    resident = _exercise_mode("resident")
    assert staged["capture_count"] == resident["capture_count"] == 2
    print("MAGI-2 refiner CUDA graph capture/replay contract passed")


if __name__ == "__main__":
    main()
