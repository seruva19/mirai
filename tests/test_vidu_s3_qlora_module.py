import copy
from collections import Counter
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from mirai.core.models.compressed_weights.execution.active_expert_lora import ActiveExpertLoRA
from mirai.core.models.vidu_s3 import ops, qlora
from mirai.core.models.vidu_s3.backbone import (
    ViduS3BackboneConfig,
    ViduS3MoEBackbone,
    _FloatExperts,
)
from mirai.core.models.vidu_s3.pipeline import ViduS3Pipeline
from test_vidu_s3_w4a8_backward import _fill, _cuda_triton


def _backbone(backend="w4a8"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        model = ViduS3MoEBackbone(
            ViduS3BackboneConfig(
                hidden_size=64,
                num_heads=4,
                head_dim=16,
                num_layers=2,
                dense_ffn_dim=64,
                num_experts=4,
                top_k=2,
                expert_hidden_dim=32,
                caption_dim=12,
                caption_length=3,
                latent_channels=4,
                tp_size=4,
                gemm_backend=backend,
            ),
            dtype=torch.bfloat16 if backend == "bf16" else torch.float32,
        )
        for module in model.modules():
            if isinstance(module, ops._SignMagProjection):
                _fill(module, torch.random.default_generator)
    return model


def _inputs(model):
    weight = next(model.parameters())
    rng = torch.Generator().manual_seed(578)
    return (
        torch.randn(1, 4, 2, 2, 2, generator=rng).to(weight),
        0.42,
        torch.randn(1, 3, 12, generator=rng).to(weight),
    )


def _inject_all(model, **kwargs):
    return qlora.inject_vidu_s3_qlora(
        model,
        rank=3,
        target_preset="all_with_experts",
        train_router=True,
        **kwargs,
    )


def _exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def _nonzero_factors(module):
    rng = torch.Generator().manual_seed(107)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if parameter.requires_grad:
                parameter.copy_(torch.randn(parameter.shape, generator=rng) * 0.09)


@pytest.mark.parametrize(
    "preset,targets,train_router,expected",
    [
        ("attention_only", None, False, (7, 0, 0)),
        ("attention_and_dense", None, False, (11, 0, 0)),
        ("all_with_experts", None, False, (11, 1, 0)),
        ("all_with_experts", None, True, (11, 1, 1)),
        (
            "attention_only",
            ("c_mlp.linear_fc1", "x_mlp.linear_fc1", "x_mlp.experts", "router"),
            False,
            (2, 1, 1),
        ),
    ],
)
def test_injection(preset, targets, train_router, expected):
    model = _backbone()
    base_params = tuple(model.parameters())
    spec = qlora.inject_vidu_s3_qlora(
        model,
        rank=3,
        target_preset=preset,
        target_modules=targets,
        train_router=train_router,
    )
    assert spec.alpha == 3
    types = Counter(type(m) for m in qlora.iter_vidu_s3_adapter_modules(model))
    assert (
        tuple(
            types[t]
            for t in (qlora.ViduS3LoRALinear, qlora.ViduS3ExpertLoRA, qlora.ViduS3RouterLoRA)
        )
        == expected
    )
    assert all(not parameter.requires_grad for parameter in base_params)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == expected[0] * 2 + sum(expected[1:]) * 4
    assert all(name.endswith(("lora_a", "lora_b")) for name in trainable)
    if expected[1]:
        expert = model.vidu_blocks[1].x_mlp.experts
        a, b = expert.fc1_lora, expert.fc2_lora
        assert isinstance(a, ActiveExpertLoRA) and isinstance(b, ActiveExpertLoRA)
        first = expert.base_layer.shards[0].fc1
        e, r, h, width = (
            first.num_experts,
            spec.rank,
            first.in_features,
            expert.base_layer.expert_hidden_dim,
        )
        assert [p.shape for p in (a.lora_a, a.lora_b, b.lora_a, b.lora_b)] == [
            (e, r, h),
            (e, width, r),
            (e, r, width),
            (e, h, r),
        ]
        assert sum(p.numel() for p in (*a.parameters(), *b.parameters())) == 2 * e * r * (h + width)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rank": 0},
        {"alpha": float("nan")},
        {"alpha": -1},
        {"target_preset": "unknown"},
        {"target_modules": ()},
        {"target_modules": ("unknown",)},
    ],
)
def test_bad_injection_preserves_base(kwargs):
    model = _backbone()
    with pytest.raises(ValueError):
        qlora.inject_vidu_s3_qlora(model, **kwargs)
    assert all(p.requires_grad for p in model.parameters())


def test_explicit_linear_preserves_base_weight_access():
    model = _backbone()
    inputs = _inputs(model)
    with torch.no_grad():
        expected = model(*inputs)
        qlora.inject_vidu_s3_qlora(model, target_modules=("timestep_embed.linear1",))
        _exact(model(*inputs), expected)


@pytest.mark.parametrize(
    "backend,device",
    [
        ("w4a8", "cpu"),
        ("bf16", "cpu"),
        ("w4a8", "cuda"),
        ("bf16", "cuda"),
    ],
)
def test_backbone_zero_parity_and_two_steps(backend, device):
    if device == "cuda":
        _cuda_triton()
    model = _backbone(backend).to(device)
    inputs = _inputs(model)
    with torch.no_grad():
        expected = model(*inputs)
    _inject_all(model)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert all(p.dtype == dtype and p.device.type == device for p in trainable.values())
    if backend == "bf16":
        assert isinstance(model.vidu_blocks[1].x_mlp.experts.base_layer, _FloatExperts)
    with torch.no_grad():
        _exact(model(*inputs), expected)
    optimizer = torch.optim.AdamW(trainable.values(), lr=0.05, weight_decay=0)
    upstream = torch.randn(expected.shape, generator=torch.Generator().manual_seed(91)).to(expected)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        model(*inputs).backward(upstream)
        for name, p in trainable.items():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert bool(p.grad.count_nonzero()) == (step > 0 or name.endswith("lora_b")), name
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        optimizer.step()
    with torch.no_grad():
        assert not torch.equal(model(*inputs), expected)
        qlora.set_vidu_s3_lora_scale(model, 0)
        _exact(model(*inputs), expected)


def _expert_reference(layer, x, ids, weights):
    first, second = layer.fc1_lora, layer.fc2_lora
    base = layer.base_layer
    outputs = []
    for row, experts in enumerate(ids.tolist()):
        terms = []
        for slot, expert in enumerate(experts):
            a1, b1 = first.lora_a[expert], first.lora_b[expert]
            a2, b2 = second.lora_a[expert], second.lora_b[expert]
            token = x[row : row + 1]
            z1 = F.linear(token.to(a1.dtype), a1)
            acts = []
            result = 0
            for i, shard in enumerate(base.shards):
                part = slice(i * layer.local_hidden, (i + 1) * layer.local_hidden)
                pre = shard.fc1.forward_expert(token, expert)
                delta = F.linear(z1, b1[part]) * (first.lora_alpha / first.rank)
                delta = delta * first.active_expert_mask[expert].to(delta.dtype)
                if layer.local_hidden < layer.padded_local_hidden:
                    padded = F.pad(
                        delta.to(pre.dtype), (0, layer.padded_local_hidden - layer.local_hidden)
                    )
                    act = F.gelu(pre + padded)
                    valid = act[..., : layer.local_hidden]
                else:
                    act = F.gelu(pre + delta.to(pre.dtype))
                    valid = act
                acts.append(valid)
                result = result + shard.fc2.forward_expert(act, expert, output_dtype=torch.float32)
            latent = F.linear(torch.cat(acts, dim=-1).to(a2.dtype), a2)
            delta = F.linear(latent, b2) * (second.lora_alpha / second.rank)
            delta = delta * second.active_expert_mask[expert].to(delta.dtype)
            terms.append((result + delta.to(result.dtype)) * weights[row, slot])
        outputs.append(sum(terms))
    return torch.cat(outputs)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_expert_math_and_gradients(device):
    if device == "cuda":
        _cuda_triton()
    model = _backbone().to(device)
    _inject_all(model, adapter_dtype=torch.float32)
    layer = model.vidu_blocks[1].x_mlp.experts
    _nonzero_factors(layer)
    layer.fc1_lora.set_active_experts([0, 2])
    layer.fc2_lora.set_active_experts([0])
    x = torch.linspace(-1, 1, 5 * 64, device=device).reshape(5, 64).requires_grad_()
    ids = torch.tensor([[2, 0], [1, 2], [0, 2], [1, 0], [0, 1]], device=device)
    weights = torch.full((5, 2), 0.5, device=device, requires_grad=True)
    leaves = (x, weights, *(p for p in layer.parameters() if p.requires_grad))
    actual = layer(x, ids, weights)
    expected = _expert_reference(layer, x, ids, weights)
    rtol, atol = 2e-5, 3e-7
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    upstream = torch.linspace(-0.2, 0.3, actual.numel(), device=device).reshape_as(actual)
    grads = torch.autograd.grad(actual, leaves, upstream)
    ref_grads = torch.autograd.grad(expected, leaves, upstream)
    for grad, ref in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(grad, ref, rtol=rtol, atol=atol)
    for grad in grads[2:]:
        assert not grad[3].count_nonzero()

    with torch.no_grad():
        if device == "cuda":
            mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
        try:
            inference = layer(x, ids, weights)
        finally:
            if device == "cuda":
                torch.cuda.set_sync_debug_mode(mode)
        _exact(inference, actual)


def test_router_math_and_gradients():
    base = ops.TP4EmulatedRouter(16, 5, num_experts=4, top_k=2, tp_size=4)
    layer = qlora.ViduS3RouterLoRA(base, rank=3, alpha=2, use_rslora=True)
    _nonzero_factors(layer)
    x = torch.linspace(-1, 1, 3 * 16).reshape(3, 16).requires_grad_()
    ids, weights, logits = layer(x)
    scale = 2 / 3**0.5
    proj = torch.cat([p.weight for p in base.proj_r])
    gate = torch.cat(tuple(base.gate_r), dim=1)
    act = F.gelu(F.linear(x, proj + scale * (layer.proj_lora_b @ layer.proj_lora_a)))
    ref = F.linear(act, gate + scale * (layer.gate_lora_b @ layer.gate_lora_a))
    scores = ref.sigmoid()
    ref_ids = (scores + base.expert_bias).topk(base.top_k, dim=-1).indices
    ref_weights = scores.gather(-1, ref_ids)
    ref_weights = ref_weights / ref_weights.sum(dim=-1, keepdim=True)
    _exact(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights)
    torch.testing.assert_close(logits, ref)
    leaves = (x, *(p for p in layer.parameters() if p.requires_grad))
    for grad, ref_grad in zip(
        torch.autograd.grad((logits.square().sum() + weights.square().sum()), leaves),
        torch.autograd.grad((ref.square().sum() + ref_weights.square().sum()), leaves),
        strict=True,
    ):
        torch.testing.assert_close(grad, ref_grad, atol=2e-7, rtol=2e-5)


def test_adapter_state_and_safetensors_roundtrip(tmp_path):
    model = _backbone()
    spec = _inject_all(model)
    _nonzero_factors(model)
    expert = model.vidu_blocks[1].x_mlp.experts
    expert.fc2_lora.set_active_experts([0, 2])
    lineage = qlora.build_vidu_s3_adapter_lineage(model, spec, checkpoint_fingerprint="fixture")
    payload = qlora.extract_vidu_s3_adapter_state(model, lineage=lineage)
    assert not any(
        t in name
        for name in payload
        for t in (
            "base_layer",
            "qweight",
            "group_scale",
            "channel_scale",
            "inv_smooth",
        )
    )
    inputs = _inputs(model)
    with torch.no_grad():
        expected = model(*inputs)
    fresh = _backbone()
    fresh_spec = _inject_all(fresh)
    want = qlora.build_vidu_s3_adapter_lineage(fresh, fresh_spec, checkpoint_fingerprint="fixture")
    qlora.load_vidu_s3_adapter_state(fresh, payload, expected_lineage=want)
    with torch.no_grad():
        _exact(fresh(*inputs), expected)
    path = qlora.save_vidu_s3_adapter_file(model, tmp_path / "adapter.safetensors", lineage=lineage)
    fresh = _backbone()
    _inject_all(fresh)
    qlora.load_vidu_s3_adapter_file(fresh, path, expected_lineage=want)
    with torch.no_grad():
        _exact(fresh(*inputs), expected)
    for mismatch in (
        replace(spec, rank=4),
        replace(spec, target_preset="attention_only"),
    ):
        bad = qlora.build_vidu_s3_adapter_lineage(model, mismatch, checkpoint_fingerprint="fixture")
        with pytest.raises(ValueError, match="adapter"):
            qlora.load_vidu_s3_adapter_state(fresh, payload, expected_lineage=bad)
    bad = {**want, "architecture": {**want["architecture"], "hidden_size": 128}}
    with pytest.raises(ValueError, match="architecture"):
        qlora.load_vidu_s3_adapter_state(fresh, payload, expected_lineage=bad)
    missing = {name: value for name, value in payload.items() if not name.startswith("__")}
    with pytest.raises(ValueError, match="lineage"):
        qlora.load_vidu_s3_adapter_state(fresh, missing, expected_lineage=want)
    name = next(iter(missing))
    with pytest.raises(ValueError, match="keys"):
        qlora.load_vidu_s3_adapter_state(
            fresh, {**payload, "base_layer.qweight": payload[name]}, expected_lineage=want
        )
    with pytest.raises(ValueError, match="shape"):
        qlora.load_vidu_s3_adapter_state(
            fresh, {**payload, name: torch.empty(0)}, expected_lineage=want
        )


def test_runtime_dropout():
    model = _backbone()
    _inject_all(model)
    _nonzero_factors(model)
    inputs = _inputs(model)
    with torch.no_grad():
        expected = model.eval()(*inputs)
        qlora.set_vidu_s3_adapter_runtime(model, rank_dropout=1.0, lora_parameter_dropout=0.25)
        _exact(model(*inputs), expected)
        assert not torch.equal(model.train()(*inputs), expected)


@pytest.mark.parametrize("strategy", ["stream_disk", "block_swap"])
def test_adapter_residency_and_checkpointing(strategy, tmp_path):
    device = _cuda_triton()
    model = _backbone()
    _inject_all(model)
    _nonzero_factors(model)
    native = copy.deepcopy(model).to(device)
    model.gradient_checkpointing = True
    pipe = ViduS3Pipeline(transformer=model, dtype=torch.float32)
    pipe.set_weight_residency_strategy(
        strategy=strategy,
        blocks_to_swap=2,
        mode="sync",
        offload_dir=str(tmp_path) if strategy == "stream_disk" else None,
    )
    pipe.place_offloaded_modules(device=device, strategy=strategy)
    inputs = _inputs(native)

    def run(backbone):
        out = backbone(*inputs)
        out.square().sum().backward()
        return out

    try:
        frozen = model.vidu_blocks[1].x_mlp.experts.base_layer.shards[0].fc1
        assert frozen.qweight.device.type == "cpu"
        params = [p for p in model.parameters() if p.requires_grad]
        assert all(p.device.type == "cuda" for p in params)
        expected = run(native)
        actual = run(model)
        _exact(actual, expected)
        assert all(p.device.type == "cuda" and torch.isfinite(p.grad).all() for p in params)
        for p, ref in zip(params, (p for p in native.parameters() if p.requires_grad), strict=True):
            _exact(p.grad, ref.grad)
        assert frozen.qweight.device.type == "cpu"
        kinds = {(event.kind, event.block_idx) for event in pipe._block_swap_manager.events}
        assert {(kind, i) for kind in ("swap_in", "swap_out") for i in range(2)} <= kinds
    finally:
        pipe.release_base_transformer()


def test_padded_tp4_adapters_match_logical_width_reference():
    rng = torch.Generator().manual_seed(77)
    tp_size = 2
    hidden = 8
    logical_width = 12
    padded_width = tp_size * ops.pad_w4_shard_width(logical_width, tp_size)
    assert padded_width > logical_width

    # Dense caption FFN with padded TP4 shards vs logical unsharded reference.
    fc1 = ops.TP4EmulatedW4A8Linear(
        hidden,
        padded_width,
        tp_mode="column",
        tp_size=tp_size,
        logical_out_features=logical_width,
    )
    fc2 = ops.TP4EmulatedW4A8Linear(
        padded_width,
        hidden,
        tp_mode="row",
        tp_size=tp_size,
        logical_in_features=logical_width,
    )
    lora_fc1 = qlora.ViduS3LoRALinear(fc1, rank=2, alpha=4.0, adapter_dtype=torch.float32)
    lora_fc2 = qlora.ViduS3LoRALinear(fc2, rank=2, alpha=4.0, adapter_dtype=torch.float32)
    assert lora_fc1.lora_b.shape == (logical_width, 2)
    assert lora_fc2.lora_a.shape == (2, logical_width)
    with torch.no_grad():
        lora_fc1.lora_b.normal_(0.0, 0.2, generator=rng)
        lora_fc2.lora_b.normal_(0.0, 0.2, generator=rng)

    x_tp = torch.randn(3, hidden, generator=rng, requires_grad=True)
    x_ref = x_tp.detach().clone().requires_grad_(True)
    a1_ref = lora_fc1.lora_a.detach().clone().requires_grad_(True)
    b1_ref = lora_fc1.lora_b.detach().clone().requires_grad_(True)
    a2_ref = lora_fc2.lora_a.detach().clone().requires_grad_(True)
    b2_ref = lora_fc2.lora_b.detach().clone().requires_grad_(True)

    y_tp = lora_fc2(torch.nn.functional.gelu(lora_fc1(x_tp)))
    scale = 4.0 / 2
    h_ref = torch.nn.functional.gelu(
        torch.nn.functional.linear(torch.nn.functional.linear(x_ref, a1_ref), b1_ref) * scale
    )
    y_ref = torch.nn.functional.linear(torch.nn.functional.linear(h_ref, a2_ref), b2_ref) * scale
    upstream = torch.randn_like(y_tp)
    y_tp.backward(upstream)
    y_ref.backward(upstream)
    torch.testing.assert_close(y_tp, y_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(x_tp.grad, x_ref.grad, atol=1e-6, rtol=1e-5)
    for actual, expected in (
        (lora_fc1.lora_a.grad, a1_ref.grad),
        (lora_fc1.lora_b.grad, b1_ref.grad),
        (lora_fc2.lora_a.grad, a2_ref.grad),
        (lora_fc2.lora_b.grad, b2_ref.grad),
    ):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    # Routed TP4 W4A8 experts with padded width (logical 12 vs padded 2*128=256) vs logical width.
    experts_tp = ops.TP4EmulatedGroupedW4A8MLP(hidden, logical_width, num_experts=4, tp_size=tp_size)
    lora_exp = qlora.ViduS3ExpertLoRA(experts_tp, rank=2, alpha=4.0, adapter_dtype=torch.float32)
    assert lora_exp.fc1_lora.lora_b.shape == (4, logical_width, 2)
    assert lora_exp.fc2_lora.lora_a.shape == (4, 2, logical_width)
    with torch.no_grad():
        lora_exp.fc1_lora.lora_b.normal_(0.0, 0.2, generator=rng)
        lora_exp.fc2_lora.lora_b.normal_(0.0, 0.2, generator=rng)

    xe_tp = torch.randn(1, 3, hidden, generator=rng, requires_grad=True)
    xe_ref = xe_tp.detach().clone().requires_grad_(True)
    idx = torch.tensor([[[0, 2], [1, 3], [0, 1]]], dtype=torch.long)
    w = torch.tensor([[[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]]], dtype=torch.float32)
    ea1 = lora_exp.fc1_lora.lora_a.detach().clone().requires_grad_(True)
    eb1 = lora_exp.fc1_lora.lora_b.detach().clone().requires_grad_(True)
    ea2 = lora_exp.fc2_lora.lora_a.detach().clone().requires_grad_(True)
    eb2 = lora_exp.fc2_lora.lora_b.detach().clone().requires_grad_(True)

    out_tp = lora_exp(xe_tp, idx, w)
    out_ref = torch.zeros_like(xe_ref)
    for tok in range(3):
        for slot in range(2):
            e = int(idx[0, tok, slot])
            z1 = torch.nn.functional.linear(xe_ref[0, tok], ea1[e])
            h = torch.nn.functional.gelu(torch.nn.functional.linear(z1, eb1[e]) * scale)
            z2 = torch.nn.functional.linear(h, ea2[e])
            out_ref[0, tok] = out_ref[0, tok] + w[0, tok, slot] * (
                torch.nn.functional.linear(z2, eb2[e]) * scale
            )
    up_e = torch.randn_like(out_tp)
    out_tp.backward(up_e)
    out_ref.backward(up_e)
    torch.testing.assert_close(out_tp, out_ref, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(xe_tp.grad, xe_ref.grad, atol=1e-6, rtol=1e-5)
    for actual, expected in (
        (lora_exp.fc1_lora.lora_a.grad, ea1.grad),
        (lora_exp.fc1_lora.lora_b.grad, eb1.grad),
        (lora_exp.fc2_lora.lora_a.grad, ea2.grad),
        (lora_exp.fc2_lora.lora_b.grad, eb2.grad),
    ):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
