"""Sequential trainer integration for grouped adapter gradients and tail windows."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from mirai.config.schema import TrainingConfig
from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA
from mirai.core.training.runtime.execution import TrainingLossResult, accumulate_training_gradients
from mirai.core.training.runtime.expert_major_accum import ExpertWindow


def _run(count, enabled):
    config = TrainingConfig.from_dict({"training": {
        "gradient_accumulation": count, "expert_major_grad_accum": enabled,
    }})
    torch.manual_seed(235)
    adapter = ActiveExpertLoRA(adapter_name="experts", num_experts=2, in_features=4,
                               out_features=4, rank=2, alpha=2, moe_adapter_basis_mode="shared_a")
    torch.nn.init.normal_(adapter.lora_b)
    weights = torch.randn(2, 4, 4)
    batches = [{"x": torch.randn(2, 4, requires_grad=True)} for _ in range(count)]
    loads, calls = [], []

    def prepare(part):
        return part["x"] + torch.randn_like(part["x"])

    def frozen(tokens):
        loads.append(weights.nbytes)
        return torch.bmm(tokens, weights.clone())

    def loss(batch):
        x = batch.prepare(prepare) if isinstance(batch, ExpertWindow) else prepare(batch)
        x = x.reshape(-1, 2, 4).transpose(0, 1)
        out = checkpoint(frozen, x, use_reentrant=False) + adapter.batched_forward(x)
        v = out.transpose(0, 1).reshape(-1, 4).square().mean(-1)
        return TrainingLossResult(
            loss=v.mean() / count, loss_pre_accum=v.mean(), per_sample_loss=v,
            per_sample_loss_normalized=v, loss_weights=torch.ones_like(v),
            weighted_loss=v, timesteps=torch.zeros_like(v),
        )

    result = accumulate_training_gradients(
        trainer=SimpleNamespace(config=config, compute_loss_result=loss), grad_accum=count,
        build_batch=batches.__getitem__, params=list(adapter.parameters()),
        gradient_cpu_offload=False, on_microstep_completed=calls.append,
    )
    assert calls == list(range(count))
    assert result.last_metrics["microbatch_sizes"] == [2] * count
    grads = [batch["x"].grad for batch in batches] + [p.grad for p in adapter.parameters()]
    return grads, torch.get_rng_state(), loads, result.last_metrics["loss_values"]


@pytest.mark.parametrize("count", [4, 8, 9, 11])
def test_trainer_expert_windows(count):
    with torch.random.fork_rng(devices=[]):
        expected, state, reference, losses = _run(count, False)
        actual, final, grouped, observed = _run(count, True)
    torch.testing.assert_close(final, state)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(observed, losses, atol=1e-5, rtol=1e-5)
    windows = (count + 7) // 8
    assert len(reference) == 2 * count and len(grouped) == 2 * windows
    assert sum(reference) * windows == sum(grouped) * count
