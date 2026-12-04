"""CUDA parity contracts for native selected-expert backward compaction."""

import pytest
import torch

from mirai.core.training.objectives.contracts.backward_compaction import (
    _multi_expert_pass, _native_block, _routed_pass,
    exercise_native_grouped_fp4_fallbacks,
    exercise_native_grouped_mixed_fp4,
    exercise_native_grouped_tiled_fp4_matches_dense_harvest,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the configured remote GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fraction", [0., .5, 1.])
def test_native_selected_expert_cuda_forward_and_gradient_parity(dtype, fraction):
    dense, _ = _native_block(enabled=False, dtype=dtype, device="cuda")
    compact, _ = _native_block(enabled=True, dtype=dtype, device="cuda")
    baseline = _routed_pass(dense, 1., dtype=dtype)
    actual = _routed_pass(compact, fraction, dtype=dtype)
    tolerance = 0.02 if dtype == torch.bfloat16 else 1e-5
    for left, right in zip(baseline[:4], actual[:4]):
        torch.testing.assert_close(left, right, rtol=tolerance, atol=tolerance)
    for full, candidate in zip(baseline[4], actual[4]):
        torch.testing.assert_close(full[[0, 2]], candidate[[0, 2]], rtol=tolerance, atol=tolerance)
        if fraction == 1:
            torch.testing.assert_close(full[1], candidate[1], rtol=0, atol=0)
        elif fraction == 0:
            assert torch.count_nonzero(candidate[1]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the configured remote GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_grouped_cuda_matches_per_expert_compaction_and_batches(dtype, monkeypatch):
    reference, _ = _native_block(enabled=True, dtype=dtype, device="cuda", selected_ids=(0, 1, 2))
    grouped, _ = _native_block(enabled=True, dtype=dtype, device="cuda", selected_ids=(0, 1, 2))
    reference.experts.linear_extension()._grouped_cuda = lambda _: False
    expected = _multi_expert_pass(reference, .5)
    batches = []
    original_bmm = torch.bmm

    def record_bmm(left, right):
        batches.append(tuple(left.shape))
        return original_bmm(left, right)

    monkeypatch.setattr(torch, "bmm", record_bmm)
    actual = _multi_expert_pass(grouped, .5)
    tolerance = .02 if dtype == torch.bfloat16 else 1e-5
    for left, right in zip(expected[:4], actual[:4]):
        torch.testing.assert_close(left, right, rtol=tolerance, atol=tolerance)
    for left, right in zip(expected[4], actual[4]):
        torch.testing.assert_close(left, right, rtol=tolerance, atol=tolerance)
    assert sum(shape[0] == 2 for shape in batches) >= 3
    assert any(shape[0] == 1 for shape in batches)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the configured remote GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_grouped_cuda_streamed_ranking_preserves_gradients(dtype, monkeypatch):
    from mirai.core.training.objectives import backward_compaction as compaction

    monkeypatch.setattr(compaction, "_GROUPED_STAGING_BYTES", 200)
    values = torch.ones((64, 1), dtype=dtype, device="cuda")
    for row, score in ((6, 9), (18, 9), (24, 10), (29, 9), (43, 9), (49, 11), (58, 9)):
        values[row] = score
    grad_output = torch.ones_like(values)
    selected = compaction._rank_native_rows(values, grad_output, 4, reserved_bytes=0)
    assert selected.tolist() == [49, 24, 6, 18]

    activations = tuple(values.clone().requires_grad_() for _ in range(4))
    weight = torch.nn.Parameter(torch.full((4, 1, 1), 2.0, device="cuda"))
    outputs = tuple(x @ weight[index].detach().to(dtype).t()
                    for index, x in enumerate(activations))
    operands = tuple(value for pair in zip(activations, outputs) for value in pair)
    ranked_outputs = compaction._NativeGroupedGradient.apply(
        weight, (0, 1, 2, 3), 4 / 64, False, *operands,
    )
    sum(output.sum() for output in ranked_outputs).backward()
    torch.testing.assert_close(weight.grad, torch.full_like(weight, 39), rtol=0, atol=0)
    for activation in activations:
        torch.testing.assert_close(activation.grad, torch.full_like(activation, 2), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the configured remote GPU")
@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_grouped_tiled_fp4_matches_dense_harvest_cuda(format, dtype, monkeypatch):
    exercise_native_grouped_tiled_fp4_matches_dense_harvest(
        format, device="cuda", dtype=dtype, monkeypatch=monkeypatch,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the configured remote GPU")
@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("dtype,autocast", [
    (torch.float32, False), (torch.bfloat16, False), (torch.float32, True),
])
def test_native_grouped_mixed_fp4_cuda(monkeypatch, format, dtype, autocast):
    exercise_native_grouped_mixed_fp4(
        monkeypatch, format, device="cuda", dtype=dtype, autocast=autocast,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the configured remote GPU")
def test_native_grouped_fp4_fallbacks_cuda(monkeypatch):
    exercise_native_grouped_fp4_fallbacks(monkeypatch, device="cuda")
