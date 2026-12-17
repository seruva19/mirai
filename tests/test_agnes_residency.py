"""Agnes RAM block residency, checkpointing, and adapter ownership contracts."""

from types import SimpleNamespace

import pytest
import torch

from mirai.core.models.agnes_video.pipeline import AgnesVideoPipeline
from mirai.vendors.agnes_video.dit import AgnesDiT, AgnesDiTConfig


def make_pipeline(adapter=True):
    config = AgnesDiTConfig(num_layers=2, hidden_size=16, head_dim=8,
        num_query_groups=1, video_in_channels=8, audio_in_channels=4,
        text_in_channels=12, mm_layers=(0,), sparse_moe_layers=(1,), gelu7_layers=(0,))
    result = AgnesVideoPipeline(SimpleNamespace(params=SimpleNamespace(family_params={})),
                                transformer=AgnesDiT(config))
    if adapter:
        result.set_adapter_config(SimpleNamespace(type="lora", target_preset="attn_mlp",
            rank=2, alpha=2, train_router=False, init="kaiming"))
    return result


def arm(model, **overrides):
    request = dict(strategy="block_swap", blocks_to_swap=2, mode="sync")
    request.update(overrides)
    model.set_weight_residency_strategy(**request)


def test_default_disabled_and_strict_training_preconditions():
    model = make_pipeline(False)
    assert model.get_block_swap_state() == {"enabled": False}
    assert model.get_memory_feature_capabilities().block_swap
    with pytest.raises(ValueError, match="configured adapter"):
        arm(model)
    with pytest.raises(ValueError, match="RAM"):
        arm(model, strategy="stream_disk")
    model = make_pipeline()
    arm(model)
    with pytest.raises(ValueError, match="standard gradient checkpointing"):
        model.place_offloaded_modules(device="cpu", strategy="block_swap")


def test_cpu_ram_swap_matches_resident_outputs_and_adapter_gradients():
    torch.manual_seed(104)
    resident, swapped = make_pipeline(), make_pipeline()
    swapped.transformer.load_state_dict(resident.transformer.state_dict(), strict=True)
    resident.set_gradient_checkpointing("standard")
    swapped.set_gradient_checkpointing("standard")
    arm(swapped)
    swapped.place_offloaded_modules(device="cpu", strategy="block_swap")
    manager = swapped._block_swap_manager
    trainable_ids = {id(parameter) for parameter in swapped.get_trainable_parameters()}
    assert manager._units
    assert all(not slot.owner._parameters[slot.name].requires_grad
        for unit in manager._units.values() for slot in unit._slots if slot.kind == "parameter")
    assert {id(parameter) for parameter in swapped.get_trainable_parameters()} == trainable_ids
    video, audio, text = torch.randn(1, 2, 1, 2, 2), torch.randn(1, 3, 4), torch.randn(1, 2, 12)
    outputs = []
    for model in (resident, swapped):
        frozen = {parameter.data_ptr() for parameter in model.transformer.parameters()
                  if not parameter.requires_grad and parameter.dtype == torch.bfloat16}
        saved = []
        def capture(tensor, saved=saved):
            if tensor.dtype == torch.bfloat16:
                saved.append(tensor.data_ptr())
            return tensor
        with torch.autograd.graph.saved_tensors_hooks(capture, lambda tensor: tensor):
            output = model(video, torch.tensor([0.5]), {"t5": text}, audio_latents=audio)
            sum(value.float().square().mean() for value in output).backward()
        assert not frozen.intersection(saved)
        outputs.append(output)
    for first, second in zip(*outputs):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    for (name, first), (other_name, second) in zip(resident.get_named_trainable_parameters(), swapped.get_named_trainable_parameters()):
        assert name == other_name
        assert (first.grad is None) == (second.grad is None)
        if first.grad is not None:
            torch.testing.assert_close(first.grad, second.grad, rtol=0, atol=0)
    state = swapped.get_block_swap_state()
    assert state["enabled"] and state["blocks_to_swap"] == 2
    assert any(event["kind"] == "swap_in" for event in state["events"])
    swapped.finish_backward_offloads()
    assert all(unit.device == "cpu" for unit in manager._units.values())


def test_rebinding_and_disabling_remove_stale_hooks():
    model = make_pipeline()
    model.set_gradient_checkpointing("standard")
    arm(model)
    model.place_offloaded_modules(device="cpu", strategy="block_swap")
    first_manager = model._block_swap_manager
    model.place_offloaded_modules(device="cpu", strategy="block_swap")
    assert len(model._block_hook_handles) == 4
    arm(model, strategy="disabled", blocks_to_swap=0)
    assert model.get_block_swap_state() == {"enabled": False}
    assert not model._block_hook_handles and not first_manager._backward_hooks
    model.place_offloaded_modules(device="cpu", strategy="disabled")


def test_inference_swap_requires_eval_but_not_adapter_or_checkpoint():
    model = make_pipeline(False)
    arm(model, execution_mode="inference")
    with pytest.raises(ValueError, match="eval"):
        model.place_offloaded_modules(device="cpu", strategy="block_swap")
    model.eval()
    model.place_offloaded_modules(device="cpu", strategy="block_swap")
    with torch.no_grad():
        output = model(torch.randn(1, 2, 1, 2, 2), torch.tensor([0.5]),
                       {"t5": torch.randn(1, 2, 12)}, audio_latents=torch.randn(1, 3, 4))
    assert all(torch.isfinite(value).all() for value in output)
    model.flush_runtime_offloads()
    with pytest.raises(ValueError, match="phase_aware"):
        arm(model, execution_mode="inference", block_residency_planner="phase_aware")


@pytest.mark.parametrize("strategy", ("routed_experts", "split_block"))
def test_agnes_intra_block_routed_and_split_block_wiring(monkeypatch, strategy):
    from mirai.core.training.residency.block_swap import BlockSwapManager

    model = make_pipeline(False)
    model.eval()
    arm(
        model,
        execution_mode="inference",
        mode="async",
        block_swap_transfer_strategy=strategy,
    )
    with pytest.raises(ValueError, match="requires CUDA"):
        model.place_offloaded_modules(device="cpu", strategy="block_swap")

    captured: dict[str, object] = {}

    def _fake_bind(self_mgr, units, *, device, routed_units=None):
        captured["units"] = units
        captured["device"] = device
        captured["routed_units"] = routed_units

    monkeypatch.setattr(BlockSwapManager, "bind", _fake_bind)
    monkeypatch.setattr(
        "mirai.core.models.agnes_video.pipeline.move_trainable_tensors",
        lambda *a, **k: None,
    )
    excluded_seen: list[object] = []

    def _fake_move_outside(_mod, *, excluded_modules, device):
        _ = device
        excluded_seen.extend(excluded_modules)

    monkeypatch.setattr(
        "mirai.core.models.agnes_video.pipeline.move_tensors_outside_modules",
        _fake_move_outside,
    )
    model.place_offloaded_modules(device="cuda", strategy="block_swap")
    routed_units = captured["routed_units"]
    assert isinstance(routed_units, dict) and list(routed_units) == [1]
    sparse_layer = model.transformer.block.layers[1]
    assert routed_units[1].weights is sparse_layer.mlp.experts
    assert routed_units[1].entrypoint is sparse_layer.mlp
    if strategy == "routed_experts":
        assert excluded_seen == [sparse_layer.mlp.experts]
    else:
        assert excluded_seen == list(model.transformer.block.layers)


def test_agnes_release_base_transformer_clears_hooks_and_releases_manager():
    model = make_pipeline(False)
    model.eval()
    arm(model, execution_mode="inference", mode="sync", block_swap_backward=True)
    model.place_offloaded_modules(device="cpu", strategy="block_swap")
    assert model._block_hook_handles
    assert model.get_block_swap_state()["weight_residency_strategy"] == "block_swap"
    model.release_base_transformer()
    assert model._block_hook_handles == []
    assert model._block_swap_manager._device is None


def test_bound_agnes_preview_runtime_rebinds_and_restores_live_residency():
    from mirai.core.training.preview.preview_runtime import (
        begin_preview_runtime,
        restore_preview_runtime,
    )

    model = make_pipeline()
    model.set_gradient_checkpointing("standard")
    arm(
        model,
        blocks_to_swap=2,
        mode="sync",
        block_swap_backward=True,
        block_residency_planner="phase_aware",
        block_swap_prefetch_depth=2,
        block_residency_priority="routing_hot",
    )
    model.place_offloaded_modules(device="cpu", strategy="block_swap")
    model.train()
    initial_state = model.get_block_swap_state()
    assert initial_state["bound_device"] == "cpu"
    assert initial_state["blocks_to_swap"] == 2
    assert initial_state["block_residency_planner"] == "phase_aware"
    assert initial_state["block_swap_prefetch_depth"] == 2
    assert initial_state["block_residency_priority"] == "routing_hot"
    assert len(model._block_hook_handles) == 4

    video, audio, text = (
        torch.randn(1, 2, 1, 2, 2),
        torch.randn(1, 3, 4),
        torch.randn(1, 2, 12),
    )

    for sample_swap in (1, 0):
        ctx = begin_preview_runtime(
            pipeline=model,
            sample_blocks_to_swap=sample_swap,
            training_blocks_to_swap=2,
            block_swap_mode="sync",
            block_swap_backward=True,
        )
        assert ctx.block_swap_overridden is True
        assert ctx.live_residency_device == "cpu"
        assert not model.transformer.training
        preview_state = model.get_block_swap_state()
        if sample_swap > 0:
            assert preview_state["enabled"] is True
            assert preview_state["blocks_to_swap"] == sample_swap
            assert preview_state["bound_device"] == "cpu"
            assert len(model._block_hook_handles) == 4
        else:
            assert preview_state == {"enabled": False}
            assert model._block_hook_handles == []
        with torch.no_grad():
            preview_out = model(video, torch.tensor([0.5]), {"t5": text}, audio_latents=audio)
        assert all(torch.isfinite(value).all() for value in preview_out)

        restore_preview_runtime(ctx)
        assert model.transformer.training
        restored = model.get_block_swap_state()
        assert restored["enabled"] is True
        assert restored["blocks_to_swap"] == 2
        assert restored["bound_device"] == "cpu"
        assert restored["block_residency_planner"] == "phase_aware"
        assert restored["block_swap_prefetch_depth"] == 2
        assert restored["block_residency_priority"] == "routing_hot"
        assert len(model._block_hook_handles) == 4

        train_out = model(video, torch.tensor([0.5]), {"t5": text}, audio_latents=audio)
        sum(value.float().square().mean() for value in train_out).backward()
        assert any(
            event["kind"] == "swap_in" for event in model.get_block_swap_state()["events"]
        )
        model.finish_backward_offloads()
