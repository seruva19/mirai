import copy
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from mirai.core.models.vidu_s3 import ops
from mirai.core.models.vidu_s3.backbone import ViduS3BackboneConfig, ViduS3MoEBackbone
from mirai.core.models.vidu_s3.pipeline import ViduS3Pipeline


def _fill(projection, rng, *, shared_smooth=None):
    weight = torch.randn((*projection.qweight.shape[:-1], projection.in_features), generator=rng)
    smooth = torch.rand(projection.inv_smooth.shape, generator=rng) + 0.5
    projection._load_float(
        weight * (0.25 / projection.in_features**0.5),
        None,
        smooth if shared_smooth is None else shared_smooth,
    )
    if projection.bias is not None:
        projection.bias.copy_(torch.randn(projection.bias.shape, generator=rng) * 0.05)


def _packed(projection, expert=None):
    buffers = projection.qweight, projection.group_scale, projection.channel_scale
    if expert is not None:
        buffers = tuple(buffer[expert] for buffer in buffers)
    return buffers


def _unpacked(projection, expert=None):
    smooth = projection.inv_smooth if expert is None else projection.inv_smooth[expert]
    weight = ops.unpack_signmag_w4_planar_k128(*_packed(projection, expert), projection.group_size)
    return weight[:, : projection.in_features], smooth


def _assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _layout(module):
    return [
        (name, tuple(sorted(vars(child))), tuple(child.state_dict()))
        for name, child in module.named_modules()
    ]


def _assert_packed_only(module, before):
    assert _layout(module) == before
    for child in module.modules():
        if isinstance(child, ops._SignMagProjection):
            assert not list(child.parameters())
            assert set(child._buffers) == {
                "qweight",
                "group_scale",
                "channel_scale",
                "inv_smooth",
                "bias",
            }
            assert child.qweight.dtype == child.group_scale.dtype == torch.uint8
            for scale in (child.channel_scale, child.inv_smooth):
                assert scale.ndim <= 2 and scale.dtype == torch.float32


def _watch_unpack(monkeypatch, experts):
    expected = {}
    for projection, active in experts:
        for index in active:
            buffer = projection.qweight[index]
            expected[buffer.data_ptr()] = (buffer.shape, projection.out_features)
    calls = Counter()
    unpack = ops.unpack_signmag_w4_planar_k128

    def checked(qweight, *args):
        pointer = qweight.data_ptr()
        shape, out_features = expected[pointer]
        assert qweight.ndim == 2 and qweight.shape == shape
        result = unpack(qweight, *args)
        assert result.shape == (out_features, shape[-1] * 2)
        calls[pointer] += 1
        return result

    monkeypatch.setattr(ops, "unpack_signmag_w4_planar_k128", checked)
    return calls, Counter({pointer: 1 for pointer in expected})


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.device("cuda")


def _cuda_triton():
    device = _cuda()
    if not ops._triton_enabled(torch.empty(0, device=device), True):
        pytest.skip("Requires Triton and CUDA SM80+")
    return device


@pytest.mark.parametrize(
    "device,dtype", [("cpu", torch.float32), ("cpu", torch.bfloat16), ("cuda", torch.bfloat16)]
)
def test_linear_transpose_and_saves(device, dtype):
    if device == "cuda":
        _cuda_triton()
    rng = torch.Generator().manual_seed(7)
    module = ops.SignMagW4A8Linear(19, 7, bias=True)
    _fill(module, rng)
    module.to(device)
    before = _layout(module)
    x = torch.randn(2, 3, 19, generator=rng).to(device, dtype).requires_grad_()
    saved = []

    def record(tensor):
        saved.append(tensor.data_ptr())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        actual = module(x)
    assert saved == [t.data_ptr() for t in (*_packed(module), module.inv_smooth)]
    with torch.no_grad():
        _assert_exact(actual, module(x))
    _assert_exact(actual, module(x.detach()))
    upstream = torch.randn(2, 3, 7, generator=rng).to(device, dtype)
    (dx,) = torch.autograd.grad(actual, x, upstream)
    weight, smooth = _unpacked(module)
    compute = dtype if device == "cuda" else torch.float32
    expected = ((upstream.to(compute) @ weight.to(compute)).float() * smooth).to(dtype)
    _assert_exact(dx, expected)
    _assert_packed_only(module, before)


def test_linear_transpose_finite_difference_of_continuous_reference():
    rng = torch.Generator().manual_seed(11)
    module = ops.SignMagW4A8Linear(19, 7)
    _fill(module, rng)
    x = torch.randn(2, 19, generator=rng, dtype=torch.float64).requires_grad_()
    upstream = torch.randn(2, 7, generator=rng, dtype=torch.float64)
    (dx,) = torch.autograd.grad(module(x), x, upstream)
    weight, smooth = _unpacked(module)
    direction = torch.randn(x.shape, generator=rng, dtype=x.dtype)
    epsilon = 1e-5

    def objective(value):
        return (F.linear(value * smooth.double(), weight.double()) * upstream).sum()

    # The continuous transpose is the surrogate for the discrete INT8 forward.
    finite_difference = objective(x + epsilon * direction) - objective(x - epsilon * direction)
    torch.testing.assert_close(
        (dx * direction).sum(), finite_difference / (2 * epsilon), atol=1e-7, rtol=1e-6
    )


@pytest.mark.parametrize("mode,shared", [("column", True), ("column", False), ("row", False)])
def test_tensor_parallel_linear(mode, shared, monkeypatch):
    rng = torch.Generator().manual_seed(17)
    model = ops.TP4EmulatedW4A8Linear(20, 12, mode, bias=True)
    smooth = torch.rand(20, generator=rng) + 0.5 if shared else None
    for shard in model.shards:
        _fill(shard, rng, shared_smooth=smooth)
    model.bias.copy_(torch.rand(12, generator=rng))
    before = _layout(model)
    x = torch.randn(2, 3, 20, generator=rng, requires_grad=True)
    upstream = torch.randn(2, 3, 12, generator=rng)
    with torch.no_grad():
        no_grad = model(x)
    calls = []
    quantize = ops.dynamic_quantize_activation_int8

    def counted(*args):
        calls.append(None)
        return quantize(*args)

    monkeypatch.setattr(ops, "dynamic_quantize_activation_int8", counted)
    out = model(x)
    assert len(calls) == (1 if shared else 4)
    reference = model.forward_reference(x)
    _assert_exact(out, no_grad)
    _assert_exact(out, reference)
    (dx,) = torch.autograd.grad(out, x, upstream)
    (dx_reference,) = torch.autograd.grad(reference, x, upstream)
    _assert_exact(dx, dx_reference)
    parts = upstream.chunk(4, dim=-1) if mode == "column" else [upstream] * 4
    expected_parts = [
        (part @ weight) * smooth
        for part, (weight, smooth) in zip(parts, map(_unpacked, model.shards))
    ]
    expected = sum(expected_parts) if mode == "column" else torch.cat(expected_parts, dim=-1)
    torch.testing.assert_close(dx, expected, atol=1e-7, rtol=1e-6)
    _assert_packed_only(model, before)


@pytest.mark.parametrize("path", ["expert", "grouped", "empty", "triton"])
def test_grouped_linear_active_experts(path, monkeypatch):
    device = _cuda_triton() if path == "triton" else torch.device("cpu")
    rng = torch.Generator().manual_seed(19)
    module = ops.GroupedSignMagW4A8Linear(5, 23, 9, bias=True)
    _fill(module, rng)
    module.to(device)
    before = _layout(module)
    count = 0 if path == "empty" else 7
    x = torch.randn(count, 23, generator=rng).to(device).requires_grad_()
    upstream = torch.randn(count, 9, generator=rng).to(device)

    if path == "expert":
        segments = [(3, 0, count)]

        def project():
            return module.forward_expert(x, 3)
    else:
        segments = [] if path == "empty" else [(3, 0, 4), (1, 4, count)]
        ids = torch.tensor([3, 4, 1], device=device)
        offsets = torch.tensor([0, min(4, count), min(4, count), count], device=device)

        def project():
            return module.forward_grouped(x, ids, offsets)

    expected = torch.empty_like(x)
    for expert, start, stop in segments:
        weight, smooth = _unpacked(module, expert)
        expected[start:stop] = (upstream[start:stop] @ weight) * smooth
    calls, active = _watch_unpack(monkeypatch, [(module, [expert for expert, _, _ in segments])])
    with torch.no_grad():
        no_grad = project()
    actual = project()
    _assert_exact(actual, no_grad)
    assert not calls
    (dx,) = torch.autograd.grad(actual, x, upstream)
    if path == "triton":
        torch.testing.assert_close(dx, expected, rtol=1e-5, atol=1e-7)
        assert not calls
    else:
        _assert_exact(dx, expected)
        assert calls == active
    _assert_packed_only(module, before)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_scheduled_grouped_transpose(monkeypatch, dtype):
    rng = torch.Generator().manual_seed(411)
    layer = ops.GroupedSignMagW4A8Linear(5, 23, 9)
    _fill(layer, rng)
    ids = torch.tensor([3, 4, 1, 3])
    counts = torch.tensor([17, 0, 2, 1])
    rows = ids.repeat_interleave(counts)
    schedule = ops._build_grouped_tile_schedule(counts, len(ids), len(rows))
    x = torch.randn(len(rows), 23, generator=rng, dtype=dtype, requires_grad=True)
    dy = torch.randn(len(rows), 9, generator=rng)
    compute = torch.bfloat16 if dtype == torch.bfloat16 else torch.float32
    expected = torch.empty_like(x)
    for expert, start, stop in [(3, 0, 17), (1, 17, 19), (3, 19, 20)]:
        weight, smooth = _unpacked(layer, expert)
        expected[start:stop] = (dy[start:stop].to(compute) @ weight.to(compute)).float() * smooth

    calls = []

    def launch(grad, packed, offsets, tile_offsets, segments, expert_ids, output):
        calls.append(grad.dtype)
        assert expert_ids is ids
        assert all(a is b for a, b in zip((offsets, tile_offsets, segments), schedule))
        weight = ops.unpack_signmag_w4_planar_k128(*packed[:3]).to(grad.dtype)
        for tile, segment in enumerate(segments):
            if segment >= len(ids):
                continue
            start = offsets[segment] + (tile - tile_offsets[segment]) * 16
            sl = slice(start, min(start + 16, offsets[segment + 1]))
            expert = expert_ids[segment]
            output[sl] = (grad[sl] @ weight[expert, :, :23]).float() * packed[3][expert]

    monkeypatch.setattr(ops, "_launch_grouped_w4_dx", launch, raising=False)
    original = layer._triton_grouped_scheduled
    monkeypatch.setattr(layer, "_triton_grouped_scheduled", lambda x, **kw: dy.clone())
    y = original(x, rows, *schedule, expert_ids=ids)
    assert y.dtype == torch.float32
    with monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "tolist", lambda self: pytest.fail("host routing read"))
        (dx,) = torch.autograd.grad(y, x, dy)
    assert calls == [compute]
    if dtype == torch.float32:
        torch.testing.assert_close(dx, expected, rtol=1e-6, atol=1e-8)
    else:
        _assert_exact(dx, expected)


def test_tp4_scheduled_fc2_reduces_in_fp32(monkeypatch):
    model = ops.TP4EmulatedGroupedW4A8MLP(16, 32, 3)
    monkeypatch.setattr(ops, "_triton_enabled", lambda *_: True)
    monkeypatch.setattr(ops, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b))

    class Dot:
        def __getitem__(self, grid):
            return lambda x, w, g, dots, *args, **kw: dots.fill_(1)

    monkeypatch.setattr(ops, "_quantized_dot_grouped_tiles", Dot(), raising=False)
    scheduled = ops.GroupedSignMagW4A8Linear._triton_grouped_scheduled
    outputs = []

    def project(layer, x, *args, **kwargs):
        result = scheduled(layer, x, *args, **kwargs)
        if torch.is_grad_enabled() and layer in [part.fc2 for part in model.shards]:
            outputs.append((x.dtype, result.dtype))
        return result

    monkeypatch.setattr(ops.GroupedSignMagW4A8Linear, "_triton_grouped_scheduled", project)
    x = torch.ones(2, 16, dtype=torch.bfloat16, requires_grad=True)
    model(x, torch.tensor([[2], [0]]), torch.ones(2, 1))
    assert outputs == [(torch.bfloat16, torch.float32)] * 4


def _continuous_mlp(model, x, ids, mix):
    # Evaluate each packed primal with the independent continuous linear Jacobian.
    # This keeps the GELU evaluation point and router-weight gradient quantized.
    def project(projection, value, expert, output_dtype):
        weight, smooth = _unpacked(projection, expert)
        continuous = F.linear(value.float() * smooth, weight)
        with torch.no_grad():
            quantized = projection.forward_expert(value, expert, output_dtype=output_dtype)
        return quantized + (continuous - continuous.detach()).to(output_dtype)

    return torch.stack(
        [
            sum(
                coefficients[j]
                * sum(
                    project(
                        shard.fc2,
                        F.gelu(project(shard.fc1, row[None], expert, row.dtype)),
                        expert,
                        torch.float32,
                    ).squeeze(0)
                    for shard in model.shards
                )
                for j, expert in enumerate(row_ids)
            )
            for row, row_ids, coefficients in zip(x, ids.tolist(), mix)
        ]
    )


@pytest.mark.parametrize("backend", ["cpu", "triton-fp32", "triton-bf16"])
def test_grouped_mlp_input_and_mix_gradients(backend, monkeypatch):
    device = _cuda_triton() if backend != "cpu" else torch.device("cpu")
    dtype = torch.bfloat16 if backend == "triton-bf16" else torch.float32
    rng = torch.Generator().manual_seed(23)
    model = ops.TP4EmulatedGroupedW4A8MLP(19, 32, 5)
    shared_smooth = torch.rand((5, 19), generator=rng) + 0.5
    for shard in model.shards:
        _fill(shard.fc1, rng, shared_smooth=shared_smooth)
        _fill(shard.fc2, rng)
    cpu_x = torch.randn(3, 19, generator=rng, dtype=dtype).requires_grad_()
    cpu_mix = torch.randn(3, 2, generator=rng, requires_grad=True)
    cpu_ids = torch.tensor([[2, 0], [0, 2], [2, 0]])
    cpu_upstream = torch.randn(3, 19, generator=rng).to(dtype)
    oracle = _continuous_mlp(model, cpu_x, cpu_ids, cpu_mix).to(dtype)
    oracle_dx, oracle_dm = torch.autograd.grad(oracle, (cpu_x, cpu_mix), cpu_upstream)

    model.to(device)
    for shard in model.shards[1:]:
        shard.fc1.inv_smooth = model.shards[0].fc1.inv_smooth
    before = _layout(model)
    x, mix = (v.detach().to(device).requires_grad_() for v in (cpu_x, cpu_mix))
    ids, upstream = cpu_ids.to(device), cpu_upstream.to(device)
    reference = model.forward_reference(x, ids, mix, use_triton=False)
    ref_dx, ref_dm = torch.autograd.grad(reference, (x, mix), upstream)
    expert_layers = [
        (projection, [0, 2]) for shard in model.shards for projection in (shard.fc1, shard.fc2)
    ]
    calls, active = _watch_unpack(monkeypatch, expert_layers)

    with torch.no_grad():
        no_grad = model(x, ids, mix)
    if device.type == "cuda":
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            actual = model(x, ids, mix)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
    else:
        actual = model(x, ids, mix)
    _assert_exact(actual, no_grad)
    _assert_exact(actual, reference)
    assert not calls
    with monkeypatch.context() as guard:
        if device.type == "cuda":
            guard.setattr(torch.Tensor, "tolist", lambda self: pytest.fail("host routing read"))
        dx, dm = torch.autograd.grad(actual, (x, mix), upstream)
    if device.type == "cpu":
        _assert_exact(dx, ref_dx)
        assert calls == active
    else:
        assert not calls
        torch.testing.assert_close(dx, ref_dx, rtol=0.03 if dtype == torch.bfloat16 else 1e-5,
                                   atol=3e-4 if dtype == torch.bfloat16 else 1e-7)
    _assert_exact(dm, ref_dm)
    if dtype == torch.bfloat16:
        # CPU and CUDA round the transpose at different points in BF16.
        torch.testing.assert_close(dx.cpu(), oracle_dx, rtol=0.03, atol=3e-4)
    else:
        torch.testing.assert_close(dx.cpu(), oracle_dx, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(dm.cpu(), oracle_dm, rtol=1e-5, atol=1e-7)
    _assert_packed_only(model, before)


@pytest.mark.parametrize("with_source", [False, True])
@pytest.mark.parametrize("residency", ["resident", "block_swap", "stream_disk"])
def test_backbone_checkpoint_parity(with_source, residency, tmp_path):
    device = torch.device("cpu") if residency == "resident" else _cuda()
    rng = torch.Generator().manual_seed(29)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(29)
        model = ViduS3MoEBackbone(
            ViduS3BackboneConfig(
                hidden_size=32,
                num_heads=2,
                head_dim=16,
                num_layers=2,
                dense_ffn_dim=32,
                num_experts=3,
                top_k=2,
                expert_hidden_dim=16,
                caption_dim=12,
                caption_length=3,
                latent_channels=4,
                tp_size=2,
            ),
            dtype=torch.float32,
        )
    for module in model.modules():
        if isinstance(module, ops._SignMagProjection):
            _fill(module, rng)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(
            any(part in name for part in ("patch_embed", "final_layer", ".router."))
        )
    replay = copy.deepcopy(model)
    model.to(device)
    replay.gradient_checkpointing = True
    pipe = None
    if residency == "resident":
        replay.to(device)
    else:
        pipe = ViduS3Pipeline(transformer=replay, dtype=torch.float32)
        pipe.set_weight_residency_strategy(
            strategy=residency,
            blocks_to_swap=2,
            mode="sync",
            offload_dir=str(tmp_path) if residency == "stream_disk" else None,
        )
        pipe.place_offloaded_modules(device=device, strategy=residency)

    inputs = [torch.randn(1, 4, 2, 2, 2, generator=rng), torch.randn(1, 3, 12, generator=rng)]
    if with_source:
        inputs.append(torch.randn(inputs[0].shape, generator=rng))
    upstream = torch.randn(inputs[0].shape, generator=rng).to(device)

    def run(backbone):
        x, caption, *source = [value.to(device).detach().requires_grad_() for value in inputs]
        out = backbone(x, 0.42, caption, *source)
        out.backward(upstream)
        gradients = [value.grad for value in (x, caption, *source)]
        gradients.extend(p.grad for p in backbone.parameters() if p.requires_grad)
        assert all(
            g is not None and torch.isfinite(g).all() and g.count_nonzero() for g in gradients
        )
        return out, gradients

    try:
        expected, expected_grads = run(model)
        actual, actual_grads = run(replay)
        _assert_exact(actual, expected)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            _assert_exact(actual_grad, expected_grad)
        if pipe is not None:
            manager = pipe._block_swap_manager
            assert manager is not None and manager._backward_active
            for index in range(2):
                for event_kind in ("swap_in", "swap_out"):
                    assert (
                        sum(
                            event.kind == event_kind and event.block_idx == index
                            for event in manager.events
                        )
                        == 4
                    )
    finally:
        if pipe is not None:
            pipe.release_base_transformer()
