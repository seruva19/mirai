"""Reference, persistence, numerical and routing contracts for quantization."""

from __future__ import annotations

import io
import math

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import TrainingConfig
from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
    MicroscalingMeta, _decode_e4m3, _pack_nibbles, dequantize_microscaling, quantize_microscaling,
)
from mirai.core.models.compressed_weights.quantization.shq_prism_int8mx import (
    PrismLinear, PrismRotation, SHQArtifact, SHQLinear, _pack_indices, _unpack_indices,
    doubled_e2m1, grouped_int8_mxfp4, prism_affine_int4, prism_fit, prism_linear,
    prism_rotate, shq_dequantize, shq_lut, shq_quantize,
)
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import GroupedFP4Payload
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy


def _payload(n=7, k=33, groups=3, device="cpu"):
    blocks = (n * k + 31) // 32
    codes = torch.arange(groups * blocks * 32, device=device, dtype=torch.int64).remainder(16).to(torch.uint8)
    codes = codes.reshape(groups, blocks * 32)
    codes[:, n * k:] = 0
    codes = codes.reshape(groups, blocks, 32)
    scales = torch.arange(groups * blocks, device=device, dtype=torch.int64).remainder(5).add(125).to(torch.uint8)
    return GroupedFP4Payload(_pack_nibbles(codes), scales.reshape(groups, blocks),
                             torch.ones(groups, device=device),
                             MicroscalingMeta("mxfp4", 32, (n, k), (-n * k) % 32))


def _manual_weights(payload, group):
    n, k = payload.meta.shape
    byte = payload.codes[group].reshape(-1).to(torch.int64)
    nibble = torch.stack((byte & 15, byte >> 4), dim=-1).reshape(-1)[:n * k]
    values = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12], device=byte.device, dtype=torch.float64)[nibble & 7]
    values = torch.where((nibble & 8) != 0, -values, values)
    blocks = torch.arange(n * k, device=byte.device) // 32
    exponents = payload.scales[group, blocks].to(torch.int32) - 128
    return torch.ldexp(values, exponents).reshape(n, k)


def _manual_input(x):
    k = x.shape[1]
    padded = F.pad(x.double(), (0, (-k) % 32)).reshape(x.shape[0], -1, 32)
    scale = padded.abs().amax(dim=-1, keepdim=True) / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    decoded = (torch.round(padded / safe).clamp(-127, 127) * scale).reshape(x.shape[0], -1)[:, :k]
    return x.double() + (decoded - x.double()).detach()


@pytest.mark.parametrize("bits", range(2, 7))
def test_shq_grid_and_byte_roundtrip(bits):
    lattice = torch.linspace(-1, 1, 1 << bits, dtype=torch.float64)
    raw = torch.sinh(1.75 * lattice) - 0.1875
    expected = raw / raw.abs().max()
    levels = _decode_e4m3(shq_lut(bits, 1.75, -0.1875)).double()
    assert torch.all((levels - expected).abs() <= 0.04)
    indices = torch.arange(64, dtype=torch.uint8).reshape(4, 16) % (1 << bits)
    assert torch.equal(_unpack_indices(_pack_indices(indices, bits), bits), indices)


def test_shq_mirror_and_fp8_magnitude_are_separate_and_state_roundtrips():
    lut = shq_lut(4, 1.75, -0.1875)
    indices = torch.arange(16, dtype=torch.uint8).reshape(1, 1, 16).repeat(2, 1, 1)
    scales = torch.tensor([[0x38], [0xB8]], dtype=torch.uint8)  # E4M3 +/-1
    artifact = SHQArtifact(_pack_indices(indices, 4), scales, lut, torch.tensor(2.0), (2, 16), 4)
    decoded = shq_dequantize(artifact)
    torch.testing.assert_close(decoded[0], _decode_e4m3(lut) * 2)
    torch.testing.assert_close(decoded[1], -decoded[0])
    fitted = shq_quantize(decoded)
    assert fitted.scales[0, 0].bitwise_xor(fitted.scales[1, 0]).item() & 0x80
    buffer = io.BytesIO()
    torch.save(fitted.state_dict(), buffer)
    buffer.seek(0)
    restored = SHQArtifact.from_state_dict(torch.load(buffer, weights_only=True))
    assert torch.equal(restored.indices, fitted.indices)
    assert torch.equal(restored.scales, fitted.scales)
    torch.testing.assert_close(shq_dequantize(restored), shq_dequantize(fitted), rtol=0, atol=0)
    incomplete = {**fitted.state_dict(), "version": 2}
    with pytest.raises(ValueError, match="unsupported"):
        SHQArtifact.from_state_dict(incomplete)


def test_shq_partial_blocks_and_explicit_module_state():
    torch.manual_seed(4)
    weight = torch.randn(5, 19)
    artifact = shq_quantize(weight, channel_rms=torch.arange(1, 20).float())
    source = torch.nn.Linear(19, 5, bias=False).requires_grad_(False)
    module = SHQLinear.from_linear(source, artifact)
    clone = SHQLinear.from_linear(source, artifact)
    clone.load_state_dict(module.state_dict())
    x = torch.randn(3, 19, requires_grad=True)
    expected = x @ shq_dequantize(artifact).T
    torch.testing.assert_close(module(x), expected)
    torch.testing.assert_close(clone(x), expected)
    module(x).sum().backward()
    assert x.grad is not None and not any(p.requires_grad for p in module.parameters())


@pytest.mark.parametrize("rank", [0, 1, 3])
def test_prism_eigenspace_ky_fan_wy_and_invariance(rank):
    torch.manual_seed(91)
    x = torch.randn(37, 12, dtype=torch.float64) @ torch.diag(torch.arange(1, 13, dtype=torch.float64))
    state = prism_fit(x, group_size=4, rank=rank)
    d = x.shape[1]
    identity = torch.eye(d, dtype=x.dtype)
    sequential = identity
    for h in state.y.T:
        sequential = (identity - 2 * h[:, None] @ h[None, :]) @ sequential
    g = identity - state.w @ state.y.T
    torch.testing.assert_close(g, sequential, rtol=1e-9, atol=1e-9)
    rotation = prism_rotate(identity, state).T
    torch.testing.assert_close(rotation.T @ rotation, identity, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(prism_rotate(prism_rotate(x, state), state, inverse=True), x, rtol=1e-9, atol=1e-9)
    weight = torch.randn(7, d, dtype=x.dtype)
    torch.testing.assert_close(prism_rotate(x, state) @ prism_rotate(weight, state).T, x @ weight.T,
                               rtol=1e-9, atol=1e-9)
    moment = x.T @ x / x.shape[0]
    eigenvalues, eigenvectors = torch.linalg.eigh(moment)
    targets = torch.zeros((d, rank), dtype=x.dtype)
    for i in range(rank):
        targets[i * 4:(i + 1) * 4, i] = 0.5
    if rank:
        mapped = rotation @ eigenvectors[:, -rank:].flip(-1)
        torch.testing.assert_close(mapped, targets, rtol=1e-8, atol=1e-8)
    objective = torch.trace(targets.T @ rotation @ moment @ rotation.T @ targets)
    torch.testing.assert_close(objective, eigenvalues[-rank:].sum() if rank else objective.new_zeros(()),
                               rtol=1e-8, atol=1e-8)


def test_prism_asymmetric_offsets_gradients_and_module_state():
    torch.manual_seed(5)
    samples = torch.randn(20, 8)
    state = prism_fit(samples, group_size=4, rank=2)
    restored = PrismRotation.from_state_dict(state.state_dict())
    torch.testing.assert_close(restored.w, state.w)
    with pytest.raises(ValueError, match="orthogonal"):
        PrismRotation(state.w * 2, state.y, state.group_size).validate()
    constant = torch.full((2, 8), 3.25)
    torch.testing.assert_close(prism_affine_int4(constant, 4), constant, rtol=0, atol=0)
    weight = torch.randn(3, 8)
    x = torch.randn(5, 8, requires_grad=True)
    a = torch.randn(8, 2, requires_grad=True)
    b = torch.randn(2, 3, requires_grad=True)
    loss = (prism_linear(x, weight, state) + x @ a @ b).square().mean()
    grads = torch.autograd.grad(loss, (x, a, b))
    assert all(torch.isfinite(grad).all() for grad in grads)
    linear = torch.nn.Linear(8, 3, bias=False).requires_grad_(False)
    module = PrismLinear.from_linear(linear, state)
    clone = PrismLinear.from_linear(linear, state)
    clone.load_state_dict(module.state_dict())
    torch.testing.assert_close(module(x), clone(x), rtol=0, atol=0)


def test_exact_e2m1_codes_including_signed_zero():
    codes = torch.arange(16, dtype=torch.uint8)
    expected = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.int8)
    assert torch.equal(doubled_e2m1(codes), expected)


def test_mx_partial_blocks_nonuniform_groups_and_adapter_gradients():
    torch.manual_seed(13)
    payload = _payload()
    x = torch.randn(5, 33, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    a = torch.randn(3, 33, 2, requires_grad=True)
    b = torch.randn(3, 2, 7, requires_grad=True)
    ar, br = a.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()
    ends = torch.tensor([2, 2, 5], dtype=torch.int32)
    actual = grouped_int8_mxfp4(x, payload, ends) + torch.cat((x[:2] @ a[0] @ b[0], x[2:] @ a[2] @ b[2]))
    expected = torch.cat((_manual_input(xr[:2]) @ _manual_weights(payload, 0).T + (xr[:2] @ ar[0] @ br[0]).double(),
                          _manual_input(xr[2:]) @ _manual_weights(payload, 2).T + (xr[2:] @ ar[2] @ br[2]).double())).float()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    gradients = torch.autograd.grad(actual.square().mean(), (x, a, b))
    references = torch.autograd.grad(expected.square().mean(), (xr, ar, br))
    for actual_grad, expected_grad in zip(gradients, references):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-5)
    empty = torch.empty(0, 33, requires_grad=True)
    grouped_int8_mxfp4(empty, payload, torch.tensor([0, 0, 0])).sum().backward()
    assert empty.grad.shape == empty.shape


def test_mx_each_scale_is_applied_before_combining_and_extreme_exponents():
    payload = _payload(n=1, k=64, groups=1)
    codes = torch.ones((1, 2, 32), dtype=torch.uint8)
    scales = torch.tensor([[254, 0]], dtype=torch.uint8)
    payload = GroupedFP4Payload(_pack_nibbles(codes), scales, payload.global_scales, payload.meta)
    x = torch.cat((torch.full((1, 32), 2.0 ** -100), torch.full((1, 32), 2.0 ** 100)), dim=1)
    actual = grouped_int8_mxfp4(x, payload, torch.tensor([1]))
    expected = (_manual_input(x) @ _manual_weights(payload, 0).T).float()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert actual.item() > 0


def test_mx_overflowing_float32_scale_products_can_cancel_to_finite_output():
    original = _payload(n=1, k=64, groups=1)
    codes = torch.full((1, 2, 32), 7, dtype=torch.uint8)
    scales = torch.full((1, 2), 254, dtype=torch.uint8)
    payload = GroupedFP4Payload(_pack_nibbles(codes), scales, original.global_scales, original.meta)
    x = torch.cat((torch.full((1, 32), 2.0 ** 100), torch.full((1, 32), -(2.0 ** 100))), dim=1)
    result = grouped_int8_mxfp4(x, payload, torch.tensor([1]))
    assert torch.isfinite(result).all() and result.item() == 0


def test_mx_native_selection_rejects_cpu_without_fallback():
    payload = _payload()
    with pytest.raises(RuntimeError, match="SM80 or SM86"):
        grouped_int8_mxfp4(torch.zeros(1, 33), payload, torch.tensor([1, 1, 1]), native=True)


def test_mode_is_default_off_and_rejects_other_quantizers():
    assert TrainingConfig.from_dict({}).memory.quant_grid_rotation_mode == "off"
    assert MoEOptimizationPolicy().quant_grid_rotation_mode == "off"
    for invalid in ("shq", "prism", "anything"):
        with pytest.raises(ValueError):
            MoEOptimizationPolicy(quant_grid_rotation_mode=invalid)
    with pytest.raises(ValueError):
        TrainingConfig.from_dict({"memory": {"quant_grid_rotation_mode": "int8_mxfp4_ref"}})
    memory = {"frozen_weight_quantization": "mxfp4", "frozen_weight_quantization_strategy": "compressed_weights",
              "expert_weight_access": "active_dequant", "moe_gemm_backend_forward": "grouped_fp8_fp4_ref",
              "quant_grid_rotation_mode": "int8_mxfp4_ref"}
    config = TrainingConfig.from_dict({"memory": memory})
    assert MoEOptimizationPolicy.from_memory_config(config.memory).quant_grid_rotation_mode == "int8_mxfp4_ref"
    with pytest.raises(ValueError):
        TrainingConfig.from_dict({"memory": {**memory, "frozen_weight_quantization": "nvfp4"}})


def test_full_int8_mx_routed_mlp_and_gradient_contract():
    torch.manual_seed(47)
    host = CompressedGroupedExperts.from_empty(num_experts=3, quant_format="mxfp4", expert_weight_access="active_dequant")
    weights = {key: torch.randn(3, 32, 32) / 8 for key in ("w1", "w2", "w3")}
    payloads = {}
    for key, weight in weights.items():
        host.load_dense_weight(key, weight)
        parts = [quantize_microscaling("mxfp4", row) for row in weight]
        payloads[key] = GroupedFP4Payload(torch.stack([p[0] for p in parts]), torch.stack([p[1] for p in parts]),
                                          torch.stack([p[2] for p in parts]), parts[0][3])
    adapter = host.attach_expert_lora(tensor_name="w1", adapter_name="default", rank=2, alpha=2)
    with torch.no_grad():
        adapter.lora_a.normal_(0, 0.1)
        adapter.lora_b.normal_(0, 0.1)
    x = torch.randn(5, 32, requires_grad=True)
    scores = torch.randn(5, 2, requires_grad=True)
    indices = torch.tensor([[0, 2], [2, 0], [0, 2], [2, 0], [2, 0]])
    xr, sr = x.detach().clone().requires_grad_(), scores.detach().clone().requires_grad_()
    ar, br = adapter.lora_a.detach().clone().requires_grad_(), adapter.lora_b.detach().clone().requires_grad_()
    policy = MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref", quant_grid_rotation_mode="int8_mxfp4_ref")
    default_policy = MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref")
    explicit_off = MoEOptimizationPolicy(moe_gemm_backend_forward="grouped_fp8_fp4_ref", quant_grid_rotation_mode="off")
    with active_moe_optimization_policy(default_policy):
        default_result = host.run_direct_routed(x, scores, indices)
    with active_moe_optimization_policy(explicit_off):
        off_result = host.run_direct_routed(x, scores, indices)
    torch.testing.assert_close(default_result, off_result, rtol=0, atol=0)
    with active_moe_optimization_policy(policy):
        actual = host.run_direct_routed(x, scores, indices)

    def project(rows, key, expert):
        result = (_manual_input(rows) @ _manual_weights(payloads[key], expert).T).float()
        return result + F.linear(F.linear(rows, ar[expert]), br[expert]) if key == "w1" else result

    expected = torch.zeros_like(xr)
    for expert in (0, 2):
        token_ids, slots = torch.where(indices == expert)
        rows = xr.index_select(0, token_ids)
        hidden = F.silu(project(rows, "w1", expert)) * project(rows, "w3", expert)
        projected = project(hidden, "w2", expert)
        expected = expected.index_add(0, token_ids, projected * sr[token_ids, slots].unsqueeze(-1))
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    loss, reference_loss = actual.square().mean(), expected.square().mean()
    for actual_grad, expected_grad in zip(torch.autograd.grad(loss, (x, scores, adapter.lora_a, adapter.lora_b)),
                                          torch.autograd.grad(reference_loss, (xr, sr, ar, br))):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=3e-5, atol=3e-5)


def test_mx_forward_saves_no_decoded_bf16_weight():
    payload = _payload(k=32)
    x = torch.randn(3, 32, dtype=torch.bfloat16, requires_grad=True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        result = grouped_int8_mxfp4(x, payload, torch.tensor([1, 1, 3]))
    assert not any(t.dtype == torch.bfloat16 and tuple(t.shape) == (7, 32) for t in saved)
    result.float().sum().backward()
    assert x.grad is not None


def test_reconstruction_mse_and_logit_kl_against_fixed_baselines():
    torch.manual_seed(73)
    weight = torch.randn(16, 16)
    activations = torch.randn(24, 16)
    shq = shq_dequantize(shq_quantize(weight))
    nvfp4 = dequantize_microscaling(*quantize_microscaling("nvfp4", weight), dtype=torch.float32, device=weight.device)
    nf4 = torch.tensor([-1., -.6961928, -.5250731, -.3949175, -.2844414, -.1847734, -.09105, 0.,
                        .0795803, .1609302, .2461123, .3379152, .4407098, .562617, .7229568, 1.])
    scale = weight.abs().amax(dim=1, keepdim=True)
    nf = nf4[((weight / scale).unsqueeze(-1) - nf4).abs().argmin(dim=-1)] * scale
    identity = torch.eye(16)
    rotation = prism_rotate(identity, PrismRotation(identity[:, :0], identity[:, :0], 16))
    rotated = weight @ rotation
    intscale = rotated.abs().amax(dim=-1, keepdim=True) / 127
    int8 = (torch.round(rotated / intscale).clamp(-127, 127) * intscale) @ rotation.T
    target_logits = activations @ weight.T
    metrics = {}
    for name, candidate in {"shq": shq, "nvfp4": nvfp4, "nf4": nf, "rotated_int8": int8}.items():
        mse = (weight - candidate).square().mean()
        kl = F.kl_div(F.log_softmax(activations @ candidate.T, dim=-1),
                      F.softmax(target_logits, dim=-1), reduction="batchmean")
        metrics[name] = (mse, kl)
    assert all(torch.isfinite(v) and v >= -1e-6 for pair in metrics.values() for v in pair)
