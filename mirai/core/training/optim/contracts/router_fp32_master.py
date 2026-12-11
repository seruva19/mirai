from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from mirai.core.training.optim.router_fp32_master import RouterFp32Master  # noqa: E402


def test_fp32_master_accumulates_sub_bf16_ulp_and_roundtrips() -> None:
    working = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))
    manager = RouterFp32Master([("blocks.0.router.weight", working)])
    master = manager.substitute_named_params(
        [("blocks.0.router.weight", working)]
    )[0][1]
    assert master.dtype == torch.float32
    working.grad = torch.tensor([1.0e-3], dtype=torch.bfloat16)
    manager.sync_grads_to_master()
    with torch.no_grad():
        master.add_(master.grad, alpha=-1.0)
    state = manager.state_dict()
    assert float(state["blocks.0.router.weight"]) < 1.0

    restored_working = torch.nn.Parameter(
        torch.tensor([0.0], dtype=torch.bfloat16)
    )
    restored = RouterFp32Master(
        [("blocks.0.router.weight", restored_working)]
    )
    restored.load_state_dict(state)
    torch.testing.assert_close(
        restored.state_dict()["blocks.0.router.weight"],
        state["blocks.0.router.weight"],
    )


def test_fp32_master_is_empty_without_trainable_router_parameters() -> None:
    frozen = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    dense = torch.nn.Parameter(torch.ones(1))
    manager = RouterFp32Master(
        [("blocks.0.router.weight", frozen), ("blocks.0.attn.weight", dense)]
    )
    assert not manager


@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("nonfinite", [False, True])
def test_router_gradients_reach_validation_and_clipping(offload, nonfinite):
    from types import SimpleNamespace
    from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
    from mirai.core.training.optim.gradients import (
        has_non_finite_gradients, restore_gradients_from_cpu,
    )
    from mirai.core.training.runtime.execution import accumulate_training_gradients, apply_optimizer_update

    working = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
    manager = RouterFp32Master([("router", working)])
    params = [manager.substitute_named_params([("router", working)])[0][1]]
    pipeline = LingBotVideoPipeline.__new__(LingBotVideoPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._router_fp32_master = manager
    pipeline._trainable_parameter_offload = False
    pipeline._moe_bias_update_rate = 0.0
    pipeline._pending_router_loads = {}
    pipeline._global_batch_load_accumulator = pipeline._routing_canary_load_accumulator = None
    pipeline.supports_runtime_offload_flush = lambda: False
    optimizer = torch.optim.SGD(params, lr=1)
    if nonfinite:
        working.register_hook(lambda grad: grad * float("nan"))

    def compute_loss(batch):
        loss = working.float().sum() * 50
        return loss, dict(loss_pre_accum=loss, per_sample_loss=[0], loss_weights=[1],
                          weighted_loss=[0], timesteps=[1])

    trainer = SimpleNamespace(pipeline=pipeline, compute_loss=compute_loss)
    result = accumulate_training_gradients(
        trainer=trainer, grad_accum=2, build_batch=lambda _: {}, params=params,
        gradient_cpu_offload=offload,
    )
    assert result.gradient_offload_ops == (2 if offload else 0)
    assert working.grad is None
    assert has_non_finite_gradients(params) == nonfinite
    restore_gradients_from_cpu(params)
    update = apply_optimizer_update(
        params=params, optimizer=optimizer, pipeline=pipeline,
        scheduler=SimpleNamespace(step=lambda: None), max_grad_norm=1,
        optimizer_cpu_offload=False, non_finite_gradients=has_non_finite_gradients(params),
        non_finite_grad_policy="skip_step", consecutive_skipped_steps=0,
        max_consecutive_skipped_steps=2, skipped_steps=0, global_step=0,
    )
    assert update.advanced == (not nonfinite)
    assert update.grad_norm == (None if nonfinite else 100.0)
    assert working.item() == (0 if nonfinite else -1)
    working.grad = torch.ones_like(working)
    pipeline.clear_working_gradients()
    assert working.grad is None
