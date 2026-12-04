"""CUDA parity contracts for native selected-expert backward compaction."""

import os
from pathlib import Path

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


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote GPU lease",
)
def test_mxfp4_gradient_epilogue_cuda_matches_stochastic_reference():
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import _decode_e2m1
    from mirai.core.training.objectives.fp4_training_recipe import stochastic_e2m1
    from mirai.core.training.objectives.fp4_gradient_epilogue_triton import (
        mxfp4_gradient_epilogue,
    )
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("requires CUDA SM80 or newer")
    root = Path(__file__).resolve().parents[5]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        pattern = torch.tensor(
            [
                -0.0, 0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5,
                5.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            ],
            dtype=torch.float32,
            device=device,
        )
        bounded = torch.where(pattern.abs() <= 1.5, pattern, 1.5).repeat(2)
        normalized = torch.stack((bounded, pattern.repeat(2), bounded))
        scale = torch.tensor((2.0**-127, 1.0, 2.0**127), dtype=torch.float32, device=device)
        rows = (normalized * scale[:, None]).contiguous()
        random = torch.full_like(rows, 0.5)
        random[0, 3] = torch.nextafter(random[0, 3], torch.zeros((), device=device))
        random[1, 2] = torch.nextafter(random[1, 2], torch.zeros((), device=device))
        random[1, 3] = 0.5
        random[2, 4] = torch.nextafter(random[2, 4], torch.zeros((), device=device))
        valid = 71

        safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        normalized_reference = rows / safe_scale[:, None]
        codes = stochastic_e2m1(normalized_reference, random)
        decoded = (_decode_e2m1(codes) * scale[:, None]).reshape(-1)[:valid]

        actual = mxfp4_gradient_epilogue(rows, scale, random, None, valid=valid)
        torch.testing.assert_close(actual, decoded, rtol=0, atol=0)
        assert torch.equal(torch.signbit(actual[:2]), torch.tensor([True, False], device=device))

        prior = torch.linspace(-0.25, 0.25, valid, dtype=torch.float32, device=device)
        accumulated = mxfp4_gradient_epilogue(rows, scale, random, prior, valid=valid)
        torch.testing.assert_close(accumulated, prior + decoded, rtol=0, atol=0)


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote GPU lease",
)
def test_mxfp4_rank_one_dw_fused_epilogue_cuda_matches_staged_bits():
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import _decode_e2m1
    from mirai.core.training.objectives.fp4_gradient_epilogue_triton import (
        mxfp4_dw_fused_k1_epilogue,
    )
    from mirai.core.training.objectives.fp4_training_recipe import (
        _gradient_scale_from_maxima,
        stochastic_e2m1,
    )
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("requires CUDA SM80 or newer")
    root = Path(__file__).resolve().parents[5]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        output_width, input_width = 3, 96
        magnitude_bits = torch.arange(1 << 15, dtype=torch.int32, device=device).to(torch.uint16)
        bf16_magnitudes = magnitude_bits.view(torch.bfloat16).float()
        bf16_magnitudes = torch.where(
            torch.isfinite(bf16_magnitudes), bf16_magnitudes, torch.ones_like(bf16_magnitudes),
        )
        scale_lut = _gradient_scale_from_maxima(bf16_magnitudes, "mxfp4").contiguous()

        x = torch.ones((1, input_width), dtype=torch.bfloat16, device=device)
        # Adjacent BF16 values below, at, and above 6 exercise the E8M0 jump.
        x[0, :32] = torch.tensor(5.96875, dtype=torch.bfloat16, device=device)
        x[0, 32:64] = torch.tensor(6.0, dtype=torch.bfloat16, device=device)
        x[0, 64:] = torch.tensor(6.03125, dtype=torch.bfloat16, device=device)
        x[0, 1] = -0.125
        x[0, 2] = 0.0
        dy = torch.tensor([[1.0, 2.0, -1.0]], dtype=torch.bfloat16, device=device)
        random = torch.full((output_width * input_width,), 0.5, dtype=torch.float32, device=device)

        product = dy[0].float()[:, None] * x[0].float()[None, :]
        product = product + 0.0
        leaf = product.to(torch.bfloat16).float()
        assert not torch.signbit(leaf[2, 2]).item()
        blocks = leaf.reshape(-1, 32)
        maxima = blocks.abs().amax(dim=1)
        scales = _gradient_scale_from_maxima(maxima, "mxfp4")
        expected_threshold_scales = torch.tensor(
            [1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 1.0, 1.0, 2.0],
            dtype=torch.float32,
            device=device,
        )
        torch.testing.assert_close(scales, expected_threshold_scales, rtol=0, atol=0)

        normalized = blocks / scales[:, None]
        codes = stochastic_e2m1(normalized, random.reshape(-1, 32))
        decoded = (_decode_e2m1(codes) * scales[:, None]).reshape(output_width, input_width)
        assert torch.signbit(decoded[0, 1]).item()

        output = torch.empty((output_width, input_width), dtype=torch.float32, device=device)
        returned = mxfp4_dw_fused_k1_epilogue(
            x, dy, 0, scale_lut, random, None, output,
        )
        assert returned.data_ptr() == output.data_ptr()
        assert torch.equal(returned.view(torch.int32), decoded.contiguous().view(torch.int32))

        prior = torch.linspace(
            -0.25, 0.25, output_width * input_width, dtype=torch.float32, device=device,
        ).reshape(output_width, input_width)
        prior[0, 0] = -0.0
        expected_accumulated = prior + decoded
        accumulated_output = torch.empty_like(output)
        accumulated = mxfp4_dw_fused_k1_epilogue(
            x, dy, 0, scale_lut, random, prior.reshape(-1), accumulated_output,
        )
        assert accumulated.data_ptr() == accumulated_output.data_ptr()
        assert torch.equal(
            accumulated.view(torch.int32), expected_accumulated.contiguous().view(torch.int32),
        )

        absent_x = torch.empty((0, input_width), dtype=torch.bfloat16, device=device)
        absent_dy = torch.empty((0, output_width), dtype=torch.bfloat16, device=device)
        absent_random = torch.zeros_like(random)
        absent_prior = torch.linspace(
            -0.25, 0.25, output_width * input_width, dtype=torch.float32, device=device,
        )
        absent_prior[0] = -0.0
        absent_output = torch.empty_like(output)
        absent = mxfp4_dw_fused_k1_epilogue(
            absent_x, absent_dy, None, scale_lut, absent_random, absent_prior, absent_output,
        )
        absent_reference = absent_prior.reshape(output_width, input_width) + torch.zeros_like(output)
        assert absent.data_ptr() == absent_output.data_ptr()
        assert torch.equal(absent.view(torch.int32), absent_reference.view(torch.int32))


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote GPU lease",
)
def test_mxfp4_block_dw_fused_epilogue_cuda_matches_stochastic_reference():
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import _decode_e2m1
    from mirai.core.training.objectives.fp4_gradient_epilogue_triton import (
        mxfp4_dw_fused_block_epilogue,
    )
    from mirai.core.training.objectives.backward_compaction import (
        _mxfp4_bf16_dw_exact_bound,
    )
    from mirai.core.training.objectives.fp4_training_recipe import (
        _mxfp4_bf16_scale_lut,
        stochastic_e2m1,
    )
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("requires CUDA SM80 or newer")
    root = Path(__file__).resolve().parents[5]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        output_width, input_width = 7, 96
        output_scale = torch.tensor(
            [1, 2, 4, 8, 16, 32, 64], dtype=torch.int32, device=device,
        )
        input_scale = torch.tensor([1, 2, 4], dtype=torch.int32, device=device)
        features = torch.arange(input_width, dtype=torch.int32, device=device)
        outputs = torch.arange(output_width, dtype=torch.int32, device=device)
        scale_lut = _mxfp4_bf16_scale_lut(device).contiguous()

        for selected_rows in (2, 17, 256):
            pair_count = (selected_rows + 1) // 2
            pairs = torch.arange(pair_count, dtype=torch.int32, device=device)
            row_ids = torch.arange(selected_rows, dtype=torch.int64, device=device)
            pair_ids = row_ids // 2

            x_magnitude = (pairs[:, None] * 5 + features[None, :] * 3).remainder(4) + 4
            x_sign = torch.where(features.remainder(2) == 0, 1, -1)
            x_lattice = x_magnitude * x_sign[None, :]
            x_rows = x_lattice * input_scale[features // 32][None, :]
            x = x_rows.index_select(0, pair_ids).to(torch.bfloat16).contiguous()

            dy_base = (
                (pairs[:, None] * 3 + outputs[None, :] * 2).remainder(4) + 4
            ) * output_scale[None, :]
            opposite_on_even_outputs = torch.where(outputs.remainder(2) == 0, -1, 1)
            row_direction = torch.where(
                row_ids.remainder(2)[:, None] == 0,
                torch.ones_like(row_ids, dtype=torch.int32)[:, None],
                opposite_on_even_outputs[None, :],
            )
            dy_lattice = dy_base.index_select(0, pair_ids) * row_direction
            if selected_rows % 2:
                last_row = row_ids == selected_rows - 1
                dy_lattice = torch.where(
                    last_row[:, None] & (outputs[None, :].remainder(2) == 0),
                    0,
                    dy_lattice,
                )
            dy = dy_lattice.to(torch.bfloat16).contiguous()
            assert _mxfp4_bf16_dw_exact_bound(x, dy)

            # Integer-lattice products keep the selected-row reduction exact before BF16 rounding.
            products = (
                dy.to(torch.int32).transpose(0, 1)[:, :, None]
                * x.to(torch.int32)[None, :, :]
            )
            dense_sum = products.sum(dim=1)
            leaf = dense_sum.to(torch.float32).to(torch.bfloat16).to(torch.float32)
            assert torch.count_nonzero(leaf) > 0
            assert torch.count_nonzero(leaf == 0) > 0
            assert torch.any(leaf > 0) and torch.any(leaf < 0)

            blocks = leaf.reshape(-1, 32)
            maxima = blocks.abs().amax(dim=1)
            magnitude_bits = maxima.to(torch.bfloat16).view(torch.uint16).to(torch.int64)
            scales = scale_lut[magnitude_bits]
            assert torch.unique(scales[maxima > 0]).numel() > 1
            normalized = blocks / scales[:, None]

            numel = output_width * input_width
            offsets = torch.arange(numel, dtype=torch.int32, device=device)
            random = (offsets * 37 + 13).remainder(97).to(torch.float32) / 97.0
            random[::11] = 0.5
            random = random.contiguous()
            codes = stochastic_e2m1(normalized, random.reshape(-1, 32))
            decoded = (_decode_e2m1(codes) * scales[:, None]).reshape(
                output_width, input_width,
            )

            output = torch.empty((output_width, input_width), dtype=torch.float32, device=device)
            returned = mxfp4_dw_fused_block_epilogue(
                x, dy, scale_lut, random, None, output,
            )
            assert returned.data_ptr() == output.data_ptr()
            assert torch.equal(
                returned.view(torch.int32),
                decoded.contiguous().view(torch.int32),
            )

            prior = ((offsets * 13 + 7).remainder(19) - 9).to(torch.float32) * 0.25
            prior[0] = -0.0
            prior = prior.contiguous()
            accumulated_output = torch.empty_like(output)
            accumulated = mxfp4_dw_fused_block_epilogue(
                x, dy, scale_lut, random, prior, accumulated_output,
            )
            expected_accumulated = prior.reshape(output_width, input_width) + decoded
            assert accumulated.data_ptr() == accumulated_output.data_ptr()
            assert torch.equal(
                accumulated.view(torch.int32),
                expected_accumulated.contiguous().view(torch.int32),
            )
