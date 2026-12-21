"""Acceptance tests for generic Ladder Side-Tuning (LST)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from mirai.core.moe.adaptation.ladder_side import (
    LadderSideConfig,
    LadderSideExecutionTrace,
    LadderSideNetwork,
)


def _run_lst_forward(
    trunk: nn.ModuleList,
    side_net: LadderSideNetwork,
    x: torch.Tensor,
    *,
    standalone: bool,
) -> torch.Tensor:
    tapped = set(side_net.config.tapped_layer_indices())
    tap_map = {layer_idx: i for i, layer_idx in enumerate(side_net.config.tapped_layer_indices())}
    state = side_net.init_state(x)
    h = x
    grad_was_enabled = torch.is_grad_enabled()
    for idx, layer in enumerate(trunk):
        if standalone:
            with torch.no_grad():
                h = layer(h)
        else:
            h = layer(h)
        if idx in tapped:
            if standalone and grad_was_enabled:
                with torch.enable_grad():
                    state = side_net.step(tap_map[idx], h, state)
            else:
                state = side_net.step(tap_map[idx], h, state)
    delta = side_net.finalize(state, target_dtype=h.dtype)
    return h + delta


def test_lst_tapped_layer_indices_stride_and_validation() -> None:
    cfg = LadderSideConfig(num_layers=6, hidden_size=8, side_dim=4, stride=2)
    assert cfg.tapped_layer_indices() == (0, 2, 4)

    cfg_explicit = LadderSideConfig(num_layers=6, hidden_size=8, side_dim=4, layer_indices=(1, 3, 5))
    assert cfg_explicit.tapped_layer_indices() == (1, 3, 5)

    with pytest.raises(ValueError):
        LadderSideConfig(num_layers=6, hidden_size=8, stride=2, layer_indices=(0, 3))
    with pytest.raises(ValueError):
        LadderSideConfig(num_layers=6, hidden_size=8, layer_indices=(3, 1))
    with pytest.raises(ValueError):
        LadderSideConfig(num_layers=6, hidden_size=8, layer_indices=(1, 1))
    with pytest.raises(ValueError):
        LadderSideConfig(num_layers=6, hidden_size=8, layer_indices=(0, 6))


def test_lst_step0_identity_and_step1_step2_gradients() -> None:
    torch.manual_seed(42)
    cfg = LadderSideConfig(num_layers=4, hidden_size=8, side_dim=4, stride=1, dropout=0.0)
    trunk = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])
    for p in trunk.parameters():
        p.requires_grad_(False)
    side_net = LadderSideNetwork(cfg)

    x = torch.randn(2, 3, 8, dtype=torch.float32)
    with torch.no_grad():
        base_out = x
        for layer in trunk:
            base_out = layer(base_out)

    out0 = _run_lst_forward(trunk, side_net, x, standalone=True)
    assert out0.dtype == x.dtype
    assert torch.equal(out0, base_out)

    # Step 1 backward: fc2.weight/bias MUST be non-zero; up_proj/fc1/down_proj strictly zero.
    loss1 = (out0 * torch.randn_like(out0)).sum()
    loss1.backward()
    for block in side_net.blocks:
        assert block.fc2.weight.grad is not None and block.fc2.weight.grad.abs().sum().item() > 0.0
        assert block.fc2.bias.grad is not None and block.fc2.bias.grad.abs().sum().item() > 0.0
        assert block.fc1.weight.grad is None or block.fc1.weight.grad.abs().sum().item() == 0.0
        assert block.down_proj.weight.grad is None or block.down_proj.weight.grad.abs().sum().item() == 0.0
    assert side_net.up_proj.weight.grad is None or side_net.up_proj.weight.grad.abs().sum().item() == 0.0

    # Step 1 optimizer update makes fc2 non-zero -> Step 2 wakes up all params.
    opt = torch.optim.SGD(side_net.parameters(), lr=0.1)
    opt.step()
    opt.zero_grad()

    out1 = _run_lst_forward(trunk, side_net, x, standalone=True)
    loss2 = (out1 * torch.randn_like(out1)).sum()
    loss2.backward()
    assert side_net.up_proj.weight.grad is not None and side_net.up_proj.weight.grad.abs().sum().item() > 0.0
    for block in side_net.blocks:
        assert block.fc1.weight.grad is not None and block.fc1.weight.grad.abs().sum().item() > 0.0
        assert block.down_proj.weight.grad is not None and block.down_proj.weight.grad.abs().sum().item() > 0.0


def test_lst_bf16_dtype_preservation_and_scale_zero_short_circuit() -> None:
    torch.manual_seed(7)
    cfg = LadderSideConfig(num_layers=2, hidden_size=8, side_dim=4)
    side_net = LadderSideNetwork(cfg)
    x = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    state = side_net.init_state(x)
    state = side_net.step(0, x, state)
    delta = side_net.finalize(state, target_dtype=x.dtype)
    assert delta.dtype == torch.bfloat16
    assert torch.equal(x + delta, x)

    side_net.set_lora_scale(0.0)
    delta_zero = side_net.finalize(torch.ones_like(state), target_dtype=x.dtype)
    assert delta_zero.dtype == torch.bfloat16
    assert torch.count_nonzero(delta_zero).item() == 0


def test_lst_zero_base_backward_trace_with_positive_control() -> None:
    torch.manual_seed(11)
    cfg = LadderSideConfig(num_layers=3, hidden_size=8, side_dim=4)
    trunk = nn.ModuleList([nn.Linear(8, 8) for _ in range(3)])
    for p in trunk.parameters():
        p.requires_grad_(False)
    side_net = LadderSideNetwork(cfg)

    trace = LadderSideExecutionTrace()
    trace.attach_base_backward_probes(trunk)
    trace.attach_ladder_backward_probes(side_net)
    try:
        x = torch.randn(2, 4, 8)
        out = _run_lst_forward(trunk, side_net, x, standalone=True)
        (out.pow(2).mean()).backward()
        assert trace.covered_base_modules == 3
        assert trace.ladder_backward_hook_calls > 0
        trace.assert_zero_base_backward()
    finally:
        trace.detach_probes()

    # Positive control: bypass no_grad/detach AND enable grad on trunk input.
    control_trace = LadderSideExecutionTrace()
    control_trace.attach_base_backward_probes(trunk)
    try:
        x_ctrl = torch.randn(2, 4, 8, requires_grad=True)
        out_ctrl = x_ctrl
        for layer in trunk:
            out_ctrl = layer(out_ctrl)
        out_ctrl.pow(2).mean().backward()
        assert control_trace.base_backward_hook_calls > 0
    finally:
        control_trace.detach_probes()


def test_lst_structural_state_roundtrip_and_strict_reject() -> None:
    torch.manual_seed(19)
    cfg = LadderSideConfig(num_layers=3, hidden_size=8, side_dim=4)
    net_a = LadderSideNetwork(cfg)
    with torch.no_grad():
        for block in net_a.blocks:
            block.fc2.weight.fill_(0.25)
    exported = net_a.export_structural_state()
    assert exported["ladder_side.schema_version"] == 1
    assert "ladder_side.topology" in exported

    net_b = LadderSideNetwork(cfg)
    net_b.load_structural_state(exported, strict=True)
    x = torch.randn(2, 2, 8)
    s_a = net_a.init_state(x)
    s_b = net_b.init_state(x)
    for i in range(3):
        s_a = net_a.step(i, x, s_a)
        s_b = net_b.step(i, x, s_b)
    assert torch.equal(
        net_a.finalize(s_a, target_dtype=torch.float32),
        net_b.finalize(s_b, target_dtype=torch.float32),
    )

    bad_state = dict(exported)
    bad_state["ladder_side.schema_version"] = 999
    with pytest.raises(ValueError):
        net_b.load_structural_state(bad_state, strict=True)


def test_lst_ema_preserves_structural_metadata_and_roundtrips() -> None:
    from mirai.core.training.optim.ema import init_ema_state, update_ema_state

    torch.manual_seed(23)
    cfg = LadderSideConfig(num_layers=3, hidden_size=8, side_dim=4)
    net = LadderSideNetwork(cfg)
    with torch.no_grad():
        for block in net.blocks:
            block.fc2.weight.fill_(0.2)
    live_a = net.export_structural_state()
    ema = init_ema_state(live_a)
    assert ema["ladder_side.schema_version"] == 1
    assert ema["ladder_side.topology"] == live_a["ladder_side.topology"]

    with torch.no_grad():
        for block in net.blocks:
            block.fc2.weight.fill_(0.6)
    live_b = net.export_structural_state()
    ema = update_ema_state(ema, live_b, decay=0.5)

    restored = LadderSideNetwork(cfg)
    restored.load_structural_state(ema, strict=True)
    assert torch.allclose(restored.blocks[0].fc2.weight, torch.full_like(restored.blocks[0].fc2.weight, 0.4))

    drifted = dict(live_b)
    drifted["ladder_side.topology"] = {"broken": True}
    with pytest.raises(ValueError, match="structural metadata changed"):
        update_ema_state(ema, drifted, decay=0.5)


def test_lst_finalize_training_artifacts_skips_portable_safetensors(tmp_path) -> None:
    from types import SimpleNamespace
    from mirai.core.persistence.checkpoints import load_checkpoint
    from mirai.core.training.lifecycle.artifacts import finalize_training_artifacts
    from mirai.core.training.optim.ema import init_ema_state

    torch.manual_seed(29)
    cfg = LadderSideConfig(num_layers=2, hidden_size=8, side_dim=4)
    net = LadderSideNetwork(cfg)
    live_state = net.export_structural_state()
    ema_state = init_ema_state(live_state)

    class _DummyPipeline:
        def state_dict(self):
            return dict(live_state)

        def get_gora_allocation_metadata(self):
            return {}

        def get_adapter_target_presets(self):
            return {"default": ["attn.to_q"]}

    trainer = SimpleNamespace(
        pipeline=_DummyPipeline(),
        training_policies=None,
        strategy=SimpleNamespace(get_checkpoint_metadata=lambda: {}),
        optimizer=SimpleNamespace(state_dict=lambda: {}),
        scheduler=SimpleNamespace(state_dict=lambda: {}),
    )
    from mirai.config.schema import TrainingConfig

    train_cfg = TrainingConfig()
    train_cfg.model.path = "dummy/magi2"
    train_cfg.model.family = "magi2_preview"
    train_cfg.adapter.target_preset = "default"
    train_cfg.adapter.ladder_side_enabled = True
    train_cfg.training.ema_enabled = True

    artifacts = finalize_training_artifacts(
        config=train_cfg,
        run_id="lst_test_run",
        output_dir=tmp_path / "out",
        ckpt_dir=tmp_path / "ckpt",
        trainer=trainer,
        manifest_path=tmp_path / "manifest.json",
        manifest_sha256="0" * 64,
        build_ckpt_payload=lambda step: {"step": step, "adapter_state": live_state},
        global_step=1,
        stopped_early=False,
        skipped_steps=0,
        optimizer_type="adamw",
        optimizer_fallback_used=False,
        lr=1e-4,
        last_metrics={},
        ema_state=ema_state,
        gradient_offload_ops=0,
        optimizer_offload_ops=0,
        compile_enabled=False,
        compile_warning="",
        runtime_policy={},
        runtime_policy_notes=[],
        log_on_this_rank=True,
        dataset_snapshot_id="snap_lst",
    )
    assert artifacts.adapter_safetensors_path is None
    assert artifacts.adapter_ema_safetensors_path is None
    assert artifacts.adapter_checkpoint_path.exists()
    loaded = load_checkpoint(artifacts.adapter_checkpoint_path)
    restored = LadderSideNetwork(cfg)
    restored.load_structural_state(loaded["adapter_state_ema"], strict=True)
