"""Contracts for routed MXFP8 activation and frozen FP4 weight reference math."""

from __future__ import annotations

import pytest
import torch

from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    dequantize_microscaling,
    quantize_microscaling,
)
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import (
    GroupedFP4Layout,
    GroupedFP4Payload,
    _flashinfer_mxfp8_mxfp4_inputs,
    _flashinfer_nvfp4_inputs,
    grouped_fp8_fp4_reference,
    grouped_mxfp8_mxfp4_flashinfer_sm120,
    grouped_nvfp4_flashinfer_sm120,
    grouped_nvfp4_reference,
    grouped_scale_atoms,
)


def _payload(fmt, rule, *, device, k=33, n=7):
    weights = torch.randn(3, n, k, device=device)
    weights[1] *= 3
    items = [quantize_microscaling(fmt, w, nvfp4_scale_rule=rule) for w in weights]
    return GroupedFP4Payload(
        torch.stack([p[0] for p in items]), torch.stack([p[1] for p in items]),
        torch.stack([p[2] for p in items]), items[0][3], rule,
    )


def _manual(x, payload, ends, a, b):
    pieces = []
    start = 0
    for group, end in enumerate(ends):
        if end > start:
            part = x[start:end]
            padded = torch.nn.functional.pad(part, (0, (-part.shape[1]) % 32))
            quantized = quantize_microscaling("mxfp8_e4m3", padded)
            decoded = dequantize_microscaling(*quantized, dtype=torch.float32, device=x.device)[:, :part.shape[1]]
            ste = part + (decoded - part).detach()
            weight = dequantize_microscaling(
                payload.codes[group], payload.scales[group], payload.global_scales[group], payload.meta,
                dtype=torch.float32, device=x.device,
            )
            pieces.append(ste @ weight.t() + part @ a[group] @ b[group])
        start = end
    return torch.cat(pieces) if pieces else x.new_empty((0, payload.meta.shape[0])) + x.sum() * 0


@pytest.mark.parametrize("fmt,rule", [("mxfp4", "standard"), ("nvfp4", "standard"), ("nvfp4", "4over6_mse"), ("nvfp4", "4over6_mae")])
def test_reference_output_loss_input_and_adapter_gradients(fmt, rule):
    torch.manual_seed(42)
    payload = _payload(fmt, rule, device="cpu")
    x = torch.randn(7, 33, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    a = torch.randn(3, 33, 2, requires_grad=True)
    b = torch.randn(3, 2, 7, requires_grad=True)
    ar = a.detach().clone().requires_grad_()
    br = b.detach().clone().requires_grad_()
    ends = (3, 3, 7)
    boundaries = torch.tensor(ends, dtype=torch.int32)
    actual = grouped_fp8_fp4_reference(x, payload, boundaries)
    adapter = torch.cat([x[:3] @ a[0] @ b[0], x[3:] @ a[2] @ b[2]])
    actual = actual + adapter
    expected = _manual(xr, payload, ends, ar, br)
    loss = actual.square().mean()
    expected_loss = expected.square().mean()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(loss, expected_loss, rtol=1e-5, atol=1e-5)
    gradients = torch.autograd.grad(loss, (x, a, b))
    expected_gradients = torch.autograd.grad(expected_loss, (xr, ar, br))
    for actual_grad, expected_grad in zip(gradients, expected_gradients):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-5)
    assert torch.count_nonzero(gradients[1][1]) == 0
    assert torch.count_nonzero(gradients[2][1]) == 0


def test_empty_groups_and_no_saved_dense_bf16_weight():
    payload = _payload("nvfp4", "4over6_mse", device="cpu", k=32, n=11)
    empty = torch.empty(0, 32, requires_grad=True)
    output = grouped_fp8_fp4_reference(empty, payload, torch.tensor([0, 0, 0]))
    assert output.shape == (0, 11)
    output.sum().backward()
    assert empty.grad.shape == empty.shape
    x = torch.randn(3, 32, dtype=torch.bfloat16, requires_grad=True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        y = grouped_fp8_fp4_reference(x, payload, torch.tensor([1, 1, 3]))
    assert not any(t.dtype == torch.bfloat16 and tuple(t.shape) == (11, 32) for t in saved)
    y.float().sum().backward()
    assert x.grad is not None


def test_layout_and_scale_atoms_preserve_per_group_boundaries():
    assert GroupedFP4Layout((3, 3, 7), 7, 33, "nvfp4").offset_divisibility == 1
    assert not GroupedFP4Layout((3, 3, 7), 7, 33, "nvfp4").row_aligned_payload
    assert GroupedFP4Layout((64, 64, 128), 128, 128, "mxfp4").offset_divisibility == 64
    assert GroupedFP4Layout((128, 128, 256), 256, 128, "mxfp4").offset_divisibility == 128
    source = (torch.arange(6, dtype=torch.uint8).reshape(2, 3), torch.empty((0, 3), dtype=torch.uint8), torch.arange(5, dtype=torch.uint8).reshape(1, 5))
    packed, offsets = grouped_scale_atoms(source)
    assert offsets == (0, 512, 512, 1536)
    for group, block in enumerate(source):
        if not block.numel():
            continue
        padded_cols = (block.shape[1] + 3) // 4 * 4
        restored = packed[offsets[group]:offsets[group + 1]].reshape(1, padded_cols // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(128, padded_cols)
        assert torch.equal(restored[:block.shape[0], :block.shape[1]], block)
    with pytest.raises(ValueError, match="nondecreasing"):
        GroupedFP4Layout((3, 2, 7), 7, 32, "mxfp4").validate()


def test_unaligned_activation_blocks_are_row_local():
    payload = _payload("mxfp4", "standard", device="cpu", k=33, n=7)
    rows = torch.randn(2, 33)
    baseline = grouped_fp8_fp4_reference(rows, payload, torch.tensor([2, 2, 2]))
    changed = rows.clone()
    changed[1].mul_(1000)
    result = grouped_fp8_fp4_reference(changed, payload, torch.tensor([2, 2, 2]))
    torch.testing.assert_close(result[0], baseline[0], atol=0, rtol=0)


@pytest.mark.parametrize("fmt,rule", [("mxfp4", "standard"), ("nvfp4", "standard"), ("nvfp4", "4over6_mse"), ("nvfp4", "4over6_mae")])
def test_weight_quantization_stays_within_reference_tolerance(fmt, rule):
    torch.manual_seed(74)
    weight = torch.randn(64, 128)
    data = quantize_microscaling(fmt, weight, nvfp4_scale_rule=rule)
    decoded = dequantize_microscaling(*data, dtype=torch.float32, device=weight.device)
    cosine = torch.nn.functional.cosine_similarity(weight.flatten(), decoded.flatten(), dim=0)
    relative_rmse = (weight - decoded).square().mean().sqrt() / weight.square().mean().sqrt()
    assert cosine.item() >= 0.97
    assert relative_rmse.item() <= 0.3


def test_reference_autocast_does_not_change_fp32_matmul():
    torch.manual_seed(51)
    payload = _payload("mxfp4", "standard", device="cpu", k=32, n=7)
    x = torch.randn(7, 32, requires_grad=True)
    expected = grouped_fp8_fp4_reference(x, payload, torch.tensor([3, 3, 7]))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = grouped_fp8_fp4_reference(x, payload, torch.tensor([3, 3, 7]))
        gradient = torch.autograd.grad(actual.sum(), x)[0]
    reference_gradient = torch.autograd.grad(expected.sum(), x)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(gradient, reference_gradient, rtol=0, atol=0)


def test_opt_in_executes_direct_routed_mlp_and_gradients():
    from mirai.core.models.compressed_weights import CompressedGroupedExperts
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy

    torch.manual_seed(55)
    host = CompressedGroupedExperts.from_empty(
        num_experts=3, quant_format="nvfp4", nvfp4_scale_rule="4over6_mae",
        expert_weight_access="active_dequant",
    )
    for key in ("w1", "w2", "w3"):
        host.load_dense_weight(key, torch.randn(3, 32, 32) / 8)
    adapter = host.attach_expert_lora(tensor_name="w1", adapter_name="default", rank=2, alpha=2)
    x = torch.randn(5, 32, requires_grad=True)
    scores = torch.randn(5, 1, requires_grad=True)
    indices = torch.tensor([[0], [2], [0], [2], [2]])
    with active_moe_optimization_policy(MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref")):
        output = host.run_direct_routed(x, scores, indices)
    assert output.shape == x.shape
    grads = torch.autograd.grad(output.square().sum(), (x, scores, *adapter.parameters()))
    assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)


def test_flashinfer_preparation_preserves_ragged_payload_and_scale_offsets():
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("PyTorch E4M3 is required")
    torch.manual_seed(64)
    parts = [quantize_microscaling("mxfp4", torch.randn(7, 128)) for _ in range(4)]
    codes = torch.stack([p[0] for p in parts])
    scales = torch.stack([p[1] for p in parts])
    inputs = torch.randn(134, 128, dtype=torch.bfloat16)
    x, w, xs, ws, indptr, active, boundaries = _flashinfer_mxfp8_mxfp4_inputs(
        inputs, codes, scales, parts[0][3], (3, 3, 131, 134),
    )
    assert active == [(0, 0, 3), (2, 3, 131), (3, 131, 134)]
    assert boundaries == [0, 4, 132, 136]
    assert indptr.tolist() == boundaries
    assert tuple(w.shape) == (3, 8, 64)
    assert tuple(xs.shape) == (512, 4)
    assert tuple(ws.shape) == (3, 128, 4)
    assert torch.count_nonzero(xs[256:384]) == 0

    def unswizzle(atom):
        return atom.reshape(1, 1, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(128, 4)

    for i, (group, start, end) in enumerate(active):
        source_codes, source_scales, _, _ = quantize_microscaling("mxfp8_e4m3", inputs[start:end])
        actual_codes = x[boundaries[i]:boundaries[i] + end - start].contiguous().view(torch.uint8)
        assert torch.equal(actual_codes, source_codes.reshape(-1, 128))
        assert torch.count_nonzero(x[boundaries[i] + end - start:boundaries[i + 1]].float()) == 0
        offset = (0, 128, 384)[i]
        restored_x = unswizzle(xs[offset:offset + 128])
        assert torch.equal(restored_x[:end - start], source_scales.reshape(-1, 4))
        assert torch.equal(w[i, :7], codes[group].reshape(7, 64))
        assert torch.count_nonzero(w[i, 7:]) == 0
        restored_w = unswizzle(ws[i])
        assert torch.equal(restored_w[:7], scales[group].reshape(7, 4))


def test_flashinfer_backend_is_explicit_and_requires_mxfp4():
    from mirai.config.schema import TrainingConfig
    from mirai.core.moe.runtime.gemm import probe_backend
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy
    from mirai.core.training.runtime.contract import validate_training_runtime_config

    name = "sm120_flashinfer_mxfp8_mxfp4"
    assert TrainingConfig.from_dict({}).memory.moe_gemm_backend_forward == ""
    memory = {
        "frozen_weight_quantization": "mxfp4",
        "frozen_weight_quantization_strategy": "compressed_weights",
        "expert_weight_access": "active_dequant",
        "moe_gemm_backend_forward": name,
    }
    config = TrainingConfig.from_dict({"memory": memory})
    validate_training_runtime_config(config)
    assert MoEOptimizationPolicy.from_memory_config(config.memory).moe_gemm_backend_forward == name
    assert not probe_backend(name, device=torch.device("cpu")).available
    with pytest.raises(ValueError, match="requires MXFP4"):
        invalid = TrainingConfig.from_dict({"memory": {**memory, "frozen_weight_quantization": "nvfp4"}})
        validate_training_runtime_config(invalid)
    payload = _payload("mxfp4", "standard", device="cpu", k=128, n=7)
    with pytest.raises(RuntimeError, match="requires CUDA SM120"):
        grouped_mxfp8_mxfp4_flashinfer_sm120(
            torch.randn(3, 128, dtype=torch.bfloat16), payload, torch.tensor([1, 1, 3]),
        )


@pytest.mark.parametrize("rule", ["standard", "4over6_mse", "4over6_mae"])
def test_flashinfer_nvfp4_group_layout_and_reference(rule):
    torch.manual_seed(515)
    payload = _payload("nvfp4", rule, device="cpu", k=128, n=33)
    x = torch.randn(137, 128, requires_grad=True)
    ends = (3, 3, 137)
    boundaries = torch.tensor(ends, dtype=torch.int32)
    with torch.no_grad():
        a, b, sa, sb, indptr, alpha, active, padded = _flashinfer_nvfp4_inputs(
            x, payload.codes, payload.scales, payload.global_scales, payload.meta, ends,
        )
        assert active == [(0, 0, 3), (2, 3, 137)]
        assert padded == indptr.tolist() == [0, 4, 140]
        assert a.shape == (140, 64) and b.shape == (2, 64, 64)
        assert sa.shape == (384, 8) and sb.shape == (2, 128, 8)
        assert not a[3].any() and not a[138:].any() and not b[:, 33:].any()
        for i, (g, start, stop) in enumerate(active):
            codes, scales, scale, _ = quantize_microscaling("nvfp4", x[start:stop])
            expected_atoms, _ = grouped_scale_atoms((scales.reshape(stop - start, 8),))
            offset = (padded[i] + i * 127) // 128 * 128
            assert torch.equal(a[padded[i]:padded[i] + stop - start], codes.reshape(-1, 64))
            assert torch.equal(sa[offset:].reshape(-1)[:expected_atoms.numel()], expected_atoms)
            assert alpha[i] == scale * payload.global_scales[g]
    actual = grouped_nvfp4_reference(x, payload, boundaries)
    expected, weights = [], []
    for group, start, stop in active:
        quantized = dequantize_microscaling(
            *quantize_microscaling("nvfp4", x.detach()[start:stop]),
            dtype=torch.float32,
            device=x.device,
        )
        weight = dequantize_microscaling(
            payload.codes[group], payload.scales[group], payload.global_scales[group], payload.meta,
            dtype=torch.float32, device=x.device,
        )
        expected.append(quantized @ weight.t())
        weights.append(weight)
    torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)
    grad, = torch.autograd.grad(actual.sum(), x)
    torch.testing.assert_close(grad, torch.cat([
        torch.ones(stop - start, 33) @ weight for (_, start, stop), weight in zip(active, weights, strict=True)
    ]), rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="requires CUDA SM120"):
        grouped_nvfp4_flashinfer_sm120(x, payload, boundaries)


def test_frozen_atoms_follow_storage_version_and_activation_quantization_avoids_item(monkeypatch):
    payload = _payload("nvfp4", "standard", device="cpu", k=128, n=33)
    inputs = torch.randn(5, 128)
    with pytest.raises(ValueError, match="finite"):
        quantize_microscaling("nvfp4", torch.tensor([float("nan")]))

    def prepare(scales, ends=(2, 2, 5)):
        return _flashinfer_nvfp4_inputs(inputs, payload.codes, scales, payload.global_scales, payload.meta, ends)

    def unexpected_sync(*args):
        raise AssertionError("Per-expert preparation synchronized with the host")

    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "item", unexpected_sync)
        first = prepare(payload.scales)
        second = prepare(payload.scales.view_as(payload.scales))
    assert first[3].data_ptr() == second[3].data_ptr()
    for a, b in zip(first[:6], second[:6], strict=True):
        assert torch.equal(a, b)
    payload.scales[0, 0] ^= 1
    updated = prepare(payload.scales)[3]
    assert not torch.equal(updated, first[3])
    other = prepare(payload.scales.clone())[3]
    assert torch.equal(other, updated) and other.data_ptr() != updated.data_ptr()
    changed = prepare(payload.scales, (0, 2, 5))[3]
    expected, _ = grouped_scale_atoms(tuple(payload.scales[g].reshape(33, 8) for g in (1, 2)))
    assert torch.equal(changed.flatten(), expected)


def test_vectorized_flashinfer_nvfp4_inputs_matches_scalar_reference_and_unpad() -> None:
    from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import (
        _flashinfer_nvfp4_inputs_with_unpad,
    )

    torch.manual_seed(23)
    k, n = 256, 40
    # Mix empty, jagged (not mult-of-4), and aligned groups across 6 experts.
    ends = (0, 5, 5, 13, 145, 149)
    total_rows = ends[-1]
    groups = len(ends)
    weight = torch.randn(groups, n, k, dtype=torch.float32) * 0.25
    codes, scales, globals_ = [], [], []
    meta = None
    for g in range(groups):
        c, s, gs, meta = quantize_microscaling("nvfp4", weight[g])
        codes.append(c)
        scales.append(s)
        globals_.append(gs)
    payload = GroupedFP4Payload(
        torch.stack(codes),
        torch.stack(scales),
        torch.stack(globals_),
        meta,
    )
    payload.validate()

    x = torch.randn(total_rows, k, dtype=torch.float32)
    a, b, sa, sb, indptr, alpha, active, padded, dst_rows = _flashinfer_nvfp4_inputs_with_unpad(
        x, payload.codes, payload.scales, payload.global_scales, payload.meta, ends,
    )
    assert active == [(1, 0, 5), (3, 5, 13), (4, 13, 145), (5, 145, 149)]
    assert padded == indptr.tolist() == [0, 8, 16, 148, 152]
    assert dst_rows is not None
    # Verify bit-exact parity with per-group scalar quantize_microscaling + grouped_scale_atoms.
    columns = k // 16
    for i, (g, start, stop) in enumerate(active):
        length = padded[i + 1] - padded[i]
        rows = torch.nn.functional.pad(x[start:stop], (0, 0, 0, length - (stop - start)))
        ref_codes, ref_scales, ref_global, _ = quantize_microscaling("nvfp4", rows)
        ref_atoms, _ = grouped_scale_atoms((ref_scales.reshape(length, columns),))
        offset = (padded[i] + i * 127) // 128 * 128
        assert torch.equal(a[padded[i]:padded[i + 1]], ref_codes.reshape(length, k // 2))
        assert torch.equal(sa[offset:].reshape(-1)[:ref_atoms.numel()], ref_atoms)
        assert torch.equal(alpha[i], ref_global * payload.global_scales[g])
        ref_w_atoms, _ = grouped_scale_atoms((payload.scales[g].reshape(n, columns),))
        assert torch.equal(sb[i].reshape(-1), ref_w_atoms)
    # Validate structural checks before any native dispatch.
    bad_payload = GroupedFP4Payload(
        payload.codes.to(torch.int16),
        payload.scales,
        payload.global_scales,
        meta,
    )
    with pytest.raises(ValueError, match="uint8"):
        bad_payload.validate()

    # Verify bounded row-tiled E2M1 path matches scalar reference (k=4096 -> tile_rows=256).
    k_wide, n_wide = 4096, 32
    ends_wide = (130, 300)
    w_wide = torch.randn(2, n_wide, k_wide, dtype=torch.float32) * 0.25
    c_w, s_w, gs_w = [], [], []
    meta_w = None
    for g in range(2):
        c, s, gs, meta_w = quantize_microscaling("nvfp4", w_wide[g])
        c_w.append(c)
        s_w.append(s)
        gs_w.append(gs)
    x_wide = torch.randn(300, k_wide, dtype=torch.float32)
    a_w, _, sa_w, _, _, alpha_w, act_w, pad_w, _ = _flashinfer_nvfp4_inputs_with_unpad(
        x_wide, torch.stack(c_w), torch.stack(s_w), torch.stack(gs_w), meta_w, ends_wide,
    )
    for i, (g, start, stop) in enumerate(act_w):
        length = pad_w[i + 1] - pad_w[i]
        rows = torch.nn.functional.pad(x_wide[start:stop], (0, 0, 0, length - (stop - start)))
        ref_c, ref_s, ref_g, _ = quantize_microscaling("nvfp4", rows)
        ref_a, _ = grouped_scale_atoms((ref_s.reshape(length, k_wide // 16),))
        offset = (pad_w[i] + i * 127) // 128 * 128
        assert torch.equal(a_w[pad_w[i]:pad_w[i + 1]], ref_c.reshape(length, k_wide // 2))
        assert torch.equal(sa_w[offset:].reshape(-1)[:ref_a.numel()], ref_a)
        assert torch.equal(alpha_w[i], ref_g * gs_w[g])

    # Verify unpad roundtrip via dst_rows matches original row order.
    fake_out = torch.arange(padded[-1] * n, dtype=torch.float32).view(padded[-1], n)
    unpadded_vec = fake_out.index_select(0, dst_rows)[:, :n]
    unpadded_ref = torch.cat([
        fake_out[padded[i]:padded[i] + (stop - start), :n]
        for i, (_, start, stop) in enumerate(active)
    ])
    assert torch.equal(unpadded_vec, unpadded_ref)
