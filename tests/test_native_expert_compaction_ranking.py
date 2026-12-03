"""Bounded native expert ranking preserves the stable selected rows."""

import pytest
import torch

from mirai.core.training.objectives import backward_compaction as compaction


def _ranked_inputs(dtype=torch.float32, device="cpu"):
    values = torch.ones((64, 1), dtype=dtype, device=device)
    for row, score in ((6, 9), (18, 9), (24, 10), (29, 9), (43, 9), (49, 11), (58, 9)):
        values[row] = score
    return values, torch.ones_like(values)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_streamed_ranking_preserves_ties_and_rank_order(monkeypatch, dtype):
    monkeypatch.setattr(compaction, "_GROUPED_STAGING_BYTES", 512)
    activation, grad_output = _ranked_inputs(dtype)
    calls = []
    argsort = torch.argsort

    def record_argsort(scores, *args, **kwargs):
        calls.append(scores.numel())
        return argsort(scores, *args, **kwargs)

    monkeypatch.setattr(torch, "argsort", record_argsort)
    selected = compaction._rank_native_rows(activation, grad_output, 4, reserved_bytes=32)
    assert selected.tolist() == [49, 24, 6, 18]
    assert len(calls) > 1 and max(calls) < activation.shape[0]


def test_streamed_ranking_rejects_indices_that_cannot_fit(monkeypatch):
    monkeypatch.setattr(compaction, "_GROUPED_STAGING_BYTES", 31)
    activation, grad_output = _ranked_inputs()
    with pytest.raises(ValueError, match="scoring exceeds the staging buffer limit"):
        compaction._rank_native_rows(activation, grad_output, 4, reserved_bytes=0)


def test_streamed_ranking_splits_expert_groups_and_replays_tiles(monkeypatch):
    monkeypatch.setattr(compaction, "_GROUPED_STAGING_BYTES", 200)
    activation, grad_output = _ranked_inputs()
    activations = tuple(activation.clone().requires_grad_() for _ in range(4))
    weight = torch.nn.Parameter(torch.full((4, 1, 1), 2.0))
    outputs = tuple(x @ weight[index].detach().t() for index, x in enumerate(activations))
    operands = tuple(value for pair in zip(activations, outputs) for value in pair)
    batches = []
    bmm = torch.bmm

    def record_bmm(left, right):
        batches.append(left.shape[0])
        return bmm(left, right)

    monkeypatch.setattr(torch, "bmm", record_bmm)
    ranked_outputs = compaction._NativeGroupedGradient.apply(
        weight, (0, 1, 2, 3), 4 / 64, False, *operands,
    )
    sum(output.sum() for output in ranked_outputs).backward()
    assert batches and set(batches) == {2}
    torch.testing.assert_close(weight.grad, torch.full_like(weight, 39), rtol=0, atol=0)
    for x in activations:
        torch.testing.assert_close(x.grad, torch.full_like(x, 2), rtol=0, atol=0)

    producer = compaction._GroupedNativeGradientTileProducer(
        activations, (grad_output,) * 4, (0, 1, 2, 3), 4 / 64,
        weight.shape, weight.dtype, weight.device,
    )
    with torch.no_grad():
        for _ in range(2):
            tiles = list(producer.iter_tiles())
            assert [tile.start for tile in tiles] == [0, 1, 2, 3]
            torch.testing.assert_close(torch.cat([tile.values for tile in tiles]),
                                       torch.full((4,), 39.0), rtol=0, atol=0)
