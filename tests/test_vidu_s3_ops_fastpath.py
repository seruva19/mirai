import ast
import inspect
import itertools
import textwrap

import pytest
import torch

from mirai.core.models.vidu_s3 import ops


def _fill(projection, rng):
    shape = (*projection.qweight.shape[:-1], projection.in_features)
    projection._load_float(torch.randn(shape, generator=rng), None, None)


def _assert_exact(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert (actual.float() - expected.float()).abs().max().item() == 0.0


def _quantization_spy(monkeypatch):
    calls = []
    quantize = ops.dynamic_quantize_activation_int8

    def counted(x, inv_smooth=None):
        calls.append(tuple(x.shape))
        return quantize(x, inv_smooth)

    monkeypatch.setattr(ops, "dynamic_quantize_activation_int8", counted)
    return calls


@pytest.mark.parametrize("mode", ["column", "row"])
@pytest.mark.parametrize("sharing", ["alias", "equal", "different", "mutated", "replaced"])
def test_tp_linear_quantization_parity_and_count(mode, sharing, monkeypatch):
    rng = torch.Generator().manual_seed(7)
    model = ops.TP4EmulatedW4A8Linear(36, 12, mode, bias=True)
    model.bias.copy_(torch.randn(12, generator=rng))
    for shard in model.shards:
        _fill(shard, rng)
    first, last = model.shards[0], model.shards[-1]
    if sharing == "alias":
        for shard in model.shards[1:]:
            shard.inv_smooth = first.inv_smooth
    if sharing == "different":
        last.inv_smooth[0] = 3
    x = torch.randn(2, 5, 36, generator=rng).bfloat16()
    if sharing in {"mutated", "replaced"}:
        _assert_exact(model(x), model.forward_reference(x))
        if sharing == "mutated":
            last.inv_smooth[0].mul_(3)
        else:
            setattr(last, "inv_smooth", last.inv_smooth.roll(1) + 1)
    expected = model.forward_reference(x, output_dtype=torch.float32)
    calls = _quantization_spy(monkeypatch)
    _assert_exact(model(x, output_dtype=torch.float32), expected)
    assert len(calls) == (1 if mode == "column" and sharing in {"alias", "equal"} else 4)


def _make_mlp(num_experts, rng):
    model = ops.TP4EmulatedGroupedW4A8MLP(19, 64, num_experts)
    for shard in model.shards:
        _fill(shard.fc1, rng)
        _fill(shard.fc2, rng)
    return model


@pytest.mark.parametrize("num_experts,top_k", [(1, 1), (4, 2), (7, 3)])
@pytest.mark.parametrize("sharing", ["alias", "equal", "different", "mutated"])
def test_grouped_mlp_shared_fc1(num_experts, top_k, sharing, monkeypatch):
    rng = torch.Generator().manual_seed(29)
    model = _make_mlp(num_experts, rng)
    first, last = model.shards[0].fc1, model.shards[-1].fc1
    if sharing == "alias":
        for shard in model.shards[1:]:
            shard.fc1.inv_smooth = first.inv_smooth
    if sharing == "different":
        last.inv_smooth[0, 0] = 2
    x = torch.randn(2, 10, 19, generator=rng).bfloat16()
    ids = torch.arange(top_k).expand(2, 10, top_k).clone()
    ids[-1, -1, -1] = num_experts - 1
    weights = torch.randn(ids.shape, generator=rng)
    if sharing == "mutated":
        _assert_exact(model(x, ids, weights), model.forward_reference(x, ids, weights))
        last.inv_smooth[0, 0].mul_(2)
    expected = model.forward_reference(x, ids, weights)
    calls = _quantization_spy(monkeypatch)
    _assert_exact(model(x, ids, weights), expected)
    fc1_calls = [shape for shape in calls if shape[-1] == x.shape[-1]]
    if sharing in {"alias", "equal"}:
        assert fc1_calls == [(ids.numel(), 19)]
    else:
        assert len(fc1_calls) == 4 * len(set(ids.flatten().tolist()))


def test_grouped_mlp_empty_input():
    model = ops.TP4EmulatedGroupedW4A8MLP(19, 64, 3)
    x = torch.empty(0, 19)
    ids = torch.empty(0, 2, dtype=torch.int64)
    weights = torch.empty(0, 2)
    assert torch.equal(model(x, ids, weights), model.forward_reference(x, ids, weights))


@pytest.mark.parametrize(
    "counts",
    [(), (0,), (1,), (16,), (17,), (33,), (0, 1, 16, 17, 0, 33)]
    + list(itertools.product((0, 1, 15, 16, 17), repeat=3)),
)
def test_grouped_tile_schedule(counts):
    total = sum(counts)
    offsets, tile_offsets, segments, max_tiles = ops._build_grouped_tile_schedule(
        torch.tensor(counts, dtype=torch.int64), len(counts), total
    )
    assert max_tiles == total // 16 + min(len(counts), total)
    assert offsets.tolist() == [0, *itertools.accumulate(counts)]
    tile_counts = [(count + 15) // 16 for count in counts]
    assert tile_offsets.tolist() == [0, *itertools.accumulate(tile_counts)]
    expected = [
        (expert, start, min(start + 16, end))
        for expert, (begin, end) in enumerate(zip(offsets.tolist(), offsets.tolist()[1:]))
        for start in range(begin, end, 16)
    ]
    actual = []
    for tile, expert in enumerate(segments.tolist()):
        if tile >= len(expected):
            assert expert == len(counts)
        else:
            start = offsets[expert].item() + 16 * (tile - tile_offsets[expert].item())
            actual.append((expert, start, min(start + 16, offsets[expert + 1].item())))
    assert len(segments) == max_tiles
    assert actual == expected


@pytest.mark.parametrize(
    "function",
    [
        ops.GroupedSignMagW4A8Linear._triton_grouped_scheduled,
        ops.GroupedSignMagW4A8Linear._triton_grouped,
        ops.TP4EmulatedGroupedW4A8MLP._forward_merged_tp4_triton,
        ops._route_assignments_device,
    ],
)
def test_device_routing_has_no_host_reads(function):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    forbidden = {"tolist", "item", "unique_consecutive", "nonzero", "synchronize"}
    assert (
        not {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        & forbidden
    )


@pytest.mark.parametrize(
    "ids,bounds,error",
    [
        ([0], [1, 3], ValueError),
        ([0], [0, 2], ValueError),
        ([0, 1], [0, 4, 3], ValueError),
        ([0, 1], [0, 3], ValueError),
        ([-1], [0, 3], IndexError),
        ([2], [0, 3], IndexError),
    ],
)
def test_grouped_cpu_validation(ids, bounds, error):
    projection = ops.GroupedSignMagW4A8Linear(2, 19, 7)
    with pytest.raises(error):
        projection.forward_grouped(torch.zeros(3, 19), torch.tensor(ids), torch.tensor(bounds))


@pytest.fixture
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda")
    if ops.triton is None or torch.cuda.get_device_capability(device)[0] < 8:
        pytest.skip("Requires Triton and CUDA SM80+")
    return device


def test_cuda_grouped_tiles_match_per_expert_dots(cuda_device):
    rng = torch.Generator().manual_seed(31)
    projection = ops.GroupedSignMagW4A8Linear(4, 265, 35, bias=True)
    _fill(projection, rng)
    projection.bias.copy_(torch.randn(4, 35, generator=rng))
    projection.inv_smooth.copy_(torch.rand(4, 265, generator=rng) + 0.5)
    projection.to(cuda_device)
    x = torch.randn(51, 265, generator=rng).to(cuda_device)
    ids = torch.tensor([3, 0, 1, 3], device=cuda_device)
    offsets = torch.tensor([0, 17, 17, 18, 51], device=cuda_device)
    expected_ref = projection.forward_grouped(x, ids, offsets, use_triton=False)
    expected_triton = torch.cat(
        [
            projection.forward_expert(x[:17], 3, use_triton=True),
            projection.forward_expert(x[17:18], 1, use_triton=True),
            projection.forward_expert(x[18:], 3, use_triton=True),
        ]
    )
    _assert_exact(projection.forward_grouped(x, ids, offsets, use_triton=True), expected_triton)
    _assert_exact(projection.forward_grouped(x, ids, offsets, use_triton=True), expected_ref)
    with pytest.raises(ValueError, match="Offsets must delimit"):
        projection.forward_grouped(
            x[:3],
            torch.tensor([0], device=cuda_device),
            torch.tensor([1, 4], device=cuda_device),
            use_triton=True,
        )
    with pytest.raises(IndexError, match="Expert ID out of range"):
        projection.forward_grouped(
            x[:3],
            torch.tensor([4], device=cuda_device),
            torch.tensor([0, 3], device=cuda_device),
            use_triton=True,
        )
    counts = offsets.diff()
    schedule_offsets, tile_offsets, tile_segment, max_tiles = ops._build_grouped_tile_schedule(
        counts, ids.shape[0], x.shape[0]
    )
    row_experts = ids.repeat_interleave(counts, output_size=x.shape[0])
    prior = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        actual = projection._triton_grouped_scheduled(
            x, row_experts, schedule_offsets, tile_offsets, tile_segment, max_tiles, expert_ids=ids
        )
    finally:
        torch.cuda.set_sync_debug_mode(prior)
    _assert_exact(actual, expected_ref)


def test_cuda_mlp_device_route_and_cache(cuda_device, monkeypatch):
    rng = torch.Generator().manual_seed(41)
    model = _make_mlp(4, rng).to(cuda_device)
    # Alias fc1.inv_smooth across shards as direct-shard residency does on CUDA.
    shared_smooth = model.shards[0].fc1.inv_smooth
    for shard in model.shards[1:]:
        shard.fc1._buffers["inv_smooth"] = shared_smooth
    x = torch.randn(35, 19, generator=rng).to(cuda_device)
    ids = torch.tensor([[2, 0]] * 34 + [[2, 3]], device=cuda_device)
    weights = torch.randn(ids.shape, generator=rng).to(cuda_device)
    expected_ref = model.forward_reference(x, ids, weights, use_triton=False)
    calls = _quantization_spy(monkeypatch)
    prior = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        actual = model(x, ids, weights, use_triton=True)
    finally:
        torch.cuda.set_sync_debug_mode(prior)
    _assert_exact(actual, expected_ref)
    assert calls.count((70, 19)) == 1
    model.shards[-1].fc1._buffers["inv_smooth"] = shared_smooth.clone()
    model.shards[-1].fc1.inv_smooth[2, 0].mul_(2)
    expected_distinct = model.forward_reference(x, ids, weights, use_triton=False)
    calls.clear()
    try:
        torch.cuda.set_sync_debug_mode("error")
        actual_distinct = model(x, ids, weights, use_triton=True)
    finally:
        torch.cuda.set_sync_debug_mode(prior)
    _assert_exact(actual_distinct, expected_distinct)
    assert calls.count((70, 19)) == 4


def test_grouped_forward_rejects_non_integer_indices():
    projection = ops.GroupedSignMagW4A8Linear(2, 16, 8)
    x = torch.randn(3, 16)
    with pytest.raises(TypeError, match="integer dtypes"):
        projection.forward_grouped(
            x,
            torch.tensor([0.5]),
            torch.tensor([0, 3]),
            use_triton=False,
        )
    with pytest.raises(TypeError, match="integer dtypes"):
        projection.forward_grouped(
            x,
            torch.tensor([0]),
            torch.tensor([0.0, 3.0]),
            use_triton=False,
        )


def test_w4a8_tile_selector_shapes_and_overrides():
    assert ops.select_w4a8_tile_config(8, 32, packed=True)[:2] == (16, 32)
    assert ops.select_w4a8_tile_config(8, 128, packed=True)[:2] == (16, 64)
    assert ops.select_w4a8_tile_config(32, 64, packed=True)[:2] == (32, 64)
    assert ops.select_w4a8_tile_config(64, 64, packed=True) == (64, 64, 4, 2)
    assert ops.select_w4a8_tile_config(64, 64, packed=True, tile_override=(64, 64)) == (
        64,
        64,
        4,
        2,
    )
    assert ops.select_w4a8_tile_config(1024, 3072, packed=True)[:2] == (64, 128)
    assert ops.select_w4a8_tile_config(256, 64, packed=True)[:2] == (128, 64)
    assert ops.select_w4a8_tile_config(16, 32, packed=False)[:2] == (16, 32)
    assert ops.select_w4a8_tile_config(64, 128, packed=False)[:2] == (32, 64)
    assert ops.select_w4a8_tile_config(128, 128, packed=True, tile_override=(16, 32))[:2] == (16, 32)
    assert ops.select_w4a8_tile_config(128, 128, packed=True, tile_override=(64, 128))[:2] == (
        64,
        128,
    )
    assert ops.select_grouped_w4a8_tile_config(32)[:2] == (16, 32)
    assert ops.select_grouped_w4a8_tile_config(128)[:2] == (16, 64)
    with pytest.raises(ValueError, match="Unsupported W4A8 tile shape"):
        ops.select_w4a8_tile_config(64, 64, packed=True, tile_override=(24, 48))


def test_grouped_tile_schedule_custom_block_m():
    counts = torch.tensor([0, 1, 32, 33], dtype=torch.int64)
    offsets, tile_offsets, segments, max_tiles = ops._build_grouped_tile_schedule(
        counts, 4, 66, block_m=32
    )
    assert offsets.tolist() == [0, 0, 1, 33, 66]
    assert tile_offsets.tolist() == [0, 0, 1, 2, 4]
    assert max_tiles == 66 // 32 + 4
    assert segments[:4].tolist() == [1, 2, 3, 3]
    assert all(seg == 4 for seg in segments[4:].tolist())


def test_tp4_row_backward_matches_reference_on_cpu():
    rng = torch.Generator().manual_seed(73)
    model = ops.TP4EmulatedW4A8Linear(64, 24, "row", bias=True)
    model.bias.copy_(torch.randn(24, generator=rng))
    for i, shard in enumerate(model.shards):
        _fill(shard, rng)
        shard.inv_smooth.copy_(torch.rand(16, generator=rng) + 0.5 + i * 0.25)
    x_ref = torch.randn(5, 64, generator=rng, dtype=torch.float32, requires_grad=True)
    x_fn = x_ref.detach().clone().requires_grad_(True)
    # Give each TP rank a distinct dynamic scale to verify independent quantization.
    with torch.no_grad():
        x_ref[:, 16:32].mul_(15.0)
        x_ref[:, 48:64].mul_(0.05)
        x_fn.copy_(x_ref)
    out_ref = model.forward_reference(x_ref, output_dtype=torch.float32)
    out_ref.sum().backward()
    out_fwd = model(x_fn, output_dtype=torch.float32)
    out_fwd.sum().backward()
    _assert_exact(out_fwd, out_ref)
    assert torch.allclose(x_fn.grad, x_ref.grad, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("tile_override", [(16, 32), (32, 64), (64, 64), (64, 128), (128, 64)])
def test_cuda_w4a8_tile_overrides_bit_exact(cuda_device, tile_override):
    rng = torch.Generator().manual_seed(91)
    proj = ops.SignMagW4A8Linear.from_float(torch.randn(195, 256, generator=rng)).to(cuda_device)
    x = torch.randn(137, 256, generator=rng).to(cuda_device)
    q, rs = proj._quantize(x, proj.inv_smooth)
    ref = ops._quant_matmul(
        q, proj.qweight, proj.group_scale, proj.group_size, packed=True, use_triton=False
    )
    actual = ops._quant_matmul(
        q,
        proj.qweight,
        proj.group_scale,
        proj.group_size,
        packed=True,
        use_triton=True,
        tile_override=tile_override,
    )
    _assert_exact(actual, ref)


@pytest.mark.parametrize("mode", ["column", "row"])
def test_cuda_tp4_merged_linear_matches_reference_with_outliers(cuda_device, mode):
    rng = torch.Generator().manual_seed(103)
    in_dim = 512 if mode == "row" else 256
    out_dim = 256 if mode == "column" else 192
    model = ops.TP4EmulatedW4A8Linear(in_dim, out_dim, mode, bias=True)
    model.bias.copy_(torch.randn(out_dim, generator=rng))
    for i, shard in enumerate(model.shards):
        _fill(shard, rng)
        shard.inv_smooth.copy_(torch.rand(shard.in_features, generator=rng) + 0.5 + i * 0.2)
    if mode == "column":
        shared = model.shards[0].inv_smooth.clone()
        for shard in model.shards:
            shard._buffers["inv_smooth"] = shared
    model.to(cuda_device)
    x = torch.randn(73, in_dim, generator=rng, dtype=torch.bfloat16).to(cuda_device)
    if mode == "row":
        chunk = in_dim // 4
        x[:, chunk : 2 * chunk] *= 25.0
        x[:, 3 * chunk :] *= 0.02
    ref = model.forward_reference(x, use_triton=False, output_dtype=torch.float32)
    actual = model(x, use_triton=True, output_dtype=torch.float32)
    _assert_exact(actual, ref)

    # Verify autograd input gradients match reference under merged TP4 forward.
    x_ref = x.detach().float().requires_grad_(True)
    x_opt = x.detach().float().requires_grad_(True)
    loss_ref = model.forward_reference(x_ref, use_triton=False, output_dtype=torch.float32).pow(2).mean()
    loss_ref.backward()
    loss_opt = model(x_opt, use_triton=True, output_dtype=torch.float32).pow(2).mean()
    loss_opt.backward()
    assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


def test_tp4_merge_guard_rejects_unaligned_k_local(monkeypatch):
    # in_features=1152 -> k_local=288 (not divisible by 128): must reject merged TP4 kernel.
    model = ops.TP4EmulatedW4A8Linear(1152, 64, "row", bias=False)
    x = torch.zeros(4, 1152, dtype=torch.bfloat16)
    monkeypatch.setattr(ops, "_triton_enabled", lambda *_args, **_kwargs: True)
    assert model._can_merge_tp4_triton(x, True) is False


def test_cuda_w4a8_int64_accum_exact_cancellation_counterexample(cuda_device):
    # Codex P0-2 counterexample: first 128-col tile = +17,002,125 (exceeds FP32 exact integer
    # range 2^24 = 16,777,216), second tile = -17,002,124; exact integer sum = +1, whereas
    # FP32 Kahan rounds the first tile before subtracting and returns 0.
    x = torch.zeros((1, 256), dtype=torch.int8, device=cuda_device)
    x[0, :75] = 127
    x[0, 128 : 128 + 75] = -127
    x[0, 128 + 75] = 1

    # Construct nibbles: +7 everywhere in active columns (nibble=7), +1 at col 128+75.
    nibbles = torch.zeros((1, 256), dtype=torch.uint8, device=cuda_device)
    nibbles[0, :75] = 7
    nibbles[0, 128 : 128 + 75] = 7
    nibbles[0, 128 + 75] = 1
    low, high = nibbles.unflatten(-1, (-1, 128)).chunk(2, dim=-1)
    qweight = (low | (high << 4)).flatten(-2).contiguous()

    # Group scales: 255 on active groups (cols 0..79 and 128..207), 1 on col 128+75's group?
    # Col 128+75 = 203 is in group 12 (cols 192..207), so put +1 at col 208 (group 13, scale=1).
    x[0, 128 + 75] = 0
    nibbles[0, 128 + 75] = 0
    x[0, 208] = 1
    nibbles[0, 208] = 1
    low, high = nibbles.unflatten(-1, (-1, 128)).chunk(2, dim=-1)
    qweight = (low | (high << 4)).flatten(-2).contiguous()

    group_scale = torch.full((1, 16), 255, dtype=torch.uint8, device=cuda_device)
    group_scale[0, 13] = 1

    ref = ops._quant_matmul(x, qweight, group_scale, 16, packed=True, use_triton=False)
    actual = ops._quant_matmul(x, qweight, group_scale, 16, packed=True, use_triton=True)
    assert ref.item() == 1.0
    _assert_exact(actual, ref)


@pytest.mark.parametrize("output_dtype", [torch.float32, torch.bfloat16])
def test_cuda_tp4_merged_row_bf16_and_cancellation(cuda_device, output_dtype):
    rng = torch.Generator().manual_seed(209)
    model = ops.TP4EmulatedW4A8Linear(512, 128, "row", bias=True)
    model.bias.copy_(torch.randn(128, generator=rng))
    for i, shard in enumerate(model.shards):
        _fill(shard, rng)
        shard.inv_smooth.copy_(torch.rand(shard.in_features, generator=rng) + 0.5 + i * 0.1)
    model.to(cuda_device)
    x = torch.randn(37, 512, generator=rng, dtype=torch.bfloat16).to(cuda_device)
    # Create opposing magnitudes across TP4 ranks to stress FMA vs non-FMA rounding.
    x[:, 0:128] *= 40.0
    x[:, 128:256] = -x[:, 0:128]
    ref = model.forward_reference(x, use_triton=False, output_dtype=output_dtype)
    actual = model(x, use_triton=True, output_dtype=output_dtype)
    assert actual.dtype == output_dtype
    _assert_exact(actual, ref)


@pytest.mark.parametrize("shared_smooth", [True, False])
def test_cuda_grouped_tp4_merged_matches_reference(cuda_device, shared_smooth):
    rng = torch.Generator().manual_seed(311 if shared_smooth else 317)
    mlp = ops.TP4EmulatedGroupedW4A8MLP(
        hidden_size=256,
        expert_hidden_dim=512,
        num_experts=8,
        tp_size=4,
    )
    for i, shard in enumerate(mlp.shards):
        _fill(shard.fc1, rng)
        _fill(shard.fc2, rng)
        shard.fc1.inv_smooth.copy_(torch.rand(8, 256, generator=rng) + 0.5 + i * 0.1)
        shard.fc2.inv_smooth.copy_(torch.rand(8, 128, generator=rng) + 0.5 + i * 0.1)
    if shared_smooth:
        shared = mlp.shards[0].fc1.inv_smooth.clone()
        for shard in mlp.shards:
            shard.fc1._buffers["inv_smooth"] = shared
    mlp.to(cuda_device)

    x = torch.randn(29, 256, generator=rng, dtype=torch.bfloat16).to(cuda_device)
    # Skewed routing with empty experts (experts 0, 4, 7 unused; expert 2 heavy).
    topk_idx = torch.tensor(
        [[1, 2], [2, 3], [2, 5], [2, 6]] * 7 + [[2, 2]],
        dtype=torch.int64,
        device=cuda_device,
    )
    topk_idx[-1, 1] = 3
    topk_weights = torch.softmax(torch.randn(29, 2, generator=rng), dim=-1).to(cuda_device)
    ref = mlp.forward_reference(x, topk_idx, topk_weights, use_triton=False)
    actual = mlp(x, topk_idx, topk_weights, use_triton=True)
    assert actual.dtype == x.dtype
    _assert_exact(actual, ref)


@pytest.mark.parametrize("with_bias", [False, True])
def test_nvfp4_linear_cpu_parity_and_autograd(with_bias):
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling,
        quantize_microscaling,
    )

    rng = torch.Generator().manual_seed(401 if with_bias else 403)
    weight = torch.randn(48, 64, generator=rng) * 0.25
    bias = torch.randn(48, generator=rng) * 0.1 if with_bias else None
    layer = ops.NVFP4Linear.from_float(weight, bias=bias)

    x = (torch.randn(2, 5, 64, generator=rng) * 0.5).requires_grad_(True)
    out = layer(x, use_native=False)
    assert out.shape == (2, 5, 48)
    assert out.dtype == x.dtype

    # Exact parity against explicit microscaling quantize/dequantize matmul.
    x_q = dequantize_microscaling(
        *quantize_microscaling("nvfp4", x.detach().reshape(-1, 64)),
        dtype=torch.float32,
        device=x.device,
    )
    w_q = layer.dequantize(dtype=torch.float32)
    expected = (x_q @ w_q.t() + (bias.float() if bias is not None else 0.0)).reshape(2, 5, 48)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

    # Bounded quantization error vs unquantized float linear.
    float_ref = torch.nn.functional.linear(x.detach(), weight, bias)
    cos = torch.nn.functional.cosine_similarity(out.detach().flatten(), float_ref.flatten(), dim=0)
    assert float(cos) > 0.96

    # Input gradient matches exact frozen-weight STE without storing FP weights in autograd.
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    torch.testing.assert_close(x.grad, grad_out @ w_q, rtol=1e-5, atol=1e-5)

    # Device/dtype conversion must preserve FP32 scale/bias buffers and skip None bias.
    layer_bf16 = layer.to("cpu").to(dtype=torch.bfloat16)
    assert layer_bf16.global_scale.dtype == torch.float32
    if with_bias:
        assert layer_bf16.bias is not None and layer_bf16.bias.dtype == torch.float32
    else:
        assert layer_bf16.bias is None

    # Empty batch and guardrails.
    empty = layer(torch.empty(0, 64))
    assert empty.shape == (0, 48)
    with pytest.raises(ValueError, match="divisible by 16"):
        ops.NVFP4Linear(24, 32)
    with pytest.raises(RuntimeError):
        layer(x.detach(), use_native=True)


def test_grouped_nvfp4_mlp_cpu_parity_empty_and_autograd():
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling,
        quantize_microscaling,
    )

    rng = torch.Generator().manual_seed(409)
    num_experts, hidden, expert_dim = 6, 32, 48
    fc1 = torch.randn(num_experts, expert_dim, hidden, generator=rng) * 0.25
    fc2 = torch.randn(num_experts, hidden, expert_dim, generator=rng) * 0.25
    mlp = ops.GroupedNVFP4MLP.from_float(fc1, fc2)

    x = (torch.randn(2, 7, hidden, generator=rng) * 0.5).requires_grad_(True)
    # Skewed routing with empty experts (0, 4 unused) and multi-token experts.
    topk_idx = torch.tensor(
        [[[1, 2], [2, 3], [5, 1], [3, 5], [2, 5], [1, 3], [5, 2]],
         [[2, 1], [3, 2], [5, 3], [1, 5], [2, 3], [3, 1], [5, 5]]],
        dtype=torch.int64,
    )
    topk_idx[1, -1, 1] = 2
    topk_weights = torch.softmax(torch.randn(2, 7, 2, generator=rng), dim=-1)

    out = mlp(x, topk_idx, topk_weights, use_native=False)
    assert out.shape == x.shape and out.dtype == x.dtype

    # Independent per-expert NVFP4 reference.
    flat = x.detach().reshape(-1, hidden)
    idx_flat = topk_idx.reshape(-1, 2)
    w_flat = topk_weights.reshape(-1, 2)
    ref_flat = torch.zeros_like(flat)
    for expert in range(num_experts):
        token_pos, slot_pos = (idx_flat == expert).nonzero(as_tuple=True)
        if token_pos.numel() == 0:
            continue
        tok = flat.index_select(0, token_pos)
        tok_q = dequantize_microscaling(
            *quantize_microscaling("nvfp4", tok), dtype=torch.float32, device=x.device
        )
        w1_q = dequantize_microscaling(
            mlp.fc1_codes[expert],
            mlp.fc1_scales[expert],
            mlp.fc1_global_scales[expert],
            mlp.fc1_meta,
            dtype=torch.float32,
            device=x.device,
        )
        h = torch.nn.functional.gelu(tok_q @ w1_q.t())
        h_q = dequantize_microscaling(
            *quantize_microscaling("nvfp4", h), dtype=torch.float32, device=x.device
        )
        w2_q = dequantize_microscaling(
            mlp.fc2_codes[expert],
            mlp.fc2_scales[expert],
            mlp.fc2_global_scales[expert],
            mlp.fc2_meta,
            dtype=torch.float32,
            device=x.device,
        )
        y = h_q @ w2_q.t()
        ref_flat.index_add_(0, token_pos, y * w_flat[token_pos, slot_pos].unsqueeze(-1))
    torch.testing.assert_close(out.detach(), ref_flat.reshape_as(x), rtol=1e-5, atol=1e-5)

    # Autograd STE check.
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert float(x.grad.abs().max()) > 0.0

    # Device/dtype conversion preserves FP32 global scales.
    mlp_bf16 = mlp.to("cpu").to(dtype=torch.bfloat16)
    assert mlp_bf16.fc1_global_scales.dtype == torch.float32
    assert mlp_bf16.fc2_global_scales.dtype == torch.float32

    # Empty input and validation checks.
    empty = mlp(torch.empty(0, hidden), torch.empty(0, 2, dtype=torch.int64), torch.empty(0, 2))
    assert empty.shape == (0, hidden)
    with pytest.raises(TypeError, match="integer"):
        mlp(x.detach(), topk_idx.float(), topk_weights)
    with pytest.raises(IndexError, match="out of range"):
        bad_idx = topk_idx.clone()
        bad_idx[0, 0, 0] = num_experts
        mlp(x.detach(), bad_idx, topk_weights)
    with pytest.raises(RuntimeError):
        mlp(x.detach(), topk_idx, topk_weights, use_native=True)


@pytest.mark.parametrize("with_bias", [False, True])
def test_cuda_nvfp4_linear_native_parity(cuda_device, with_bias: bool):
    from mirai.core.moe.runtime.gemm import probe_backend

    if not probe_backend("scaled_mm_fp4", device=cuda_device).available:
        pytest.skip("Native scaled_mm_fp4 backend unavailable on this CUDA device")
    rng = torch.Generator().manual_seed(419 if with_bias else 421)
    weight = torch.randn(128, 128, generator=rng, dtype=torch.bfloat16).to(cuda_device) * 0.25
    bias = (
        torch.randn(128, generator=rng, dtype=torch.float32).to(cuda_device) * 0.1
        if with_bias
        else None
    )
    linear = ops.NVFP4Linear.from_float(weight, bias=bias).to(cuda_device)
    x_ref = (torch.randn(16, 128, generator=rng, dtype=torch.bfloat16).to(cuda_device) * 0.5).requires_grad_(True)
    x_nat = x_ref.detach().clone().requires_grad_(True)
    ref_linear = linear(x_ref, use_native=False)
    actual_linear = linear(x_nat, use_native=True)
    assert actual_linear.dtype == x_nat.dtype
    torch.testing.assert_close(actual_linear, ref_linear, rtol=2e-2, atol=2e-2)
    grad_out = torch.randn_like(actual_linear)
    ref_linear.backward(grad_out)
    actual_linear.backward(grad_out)
    assert x_nat.grad is not None and torch.isfinite(x_nat.grad).all()
    torch.testing.assert_close(x_nat.grad, x_ref.grad, rtol=2e-2, atol=2e-2)
    empty = linear(torch.empty(0, 128, dtype=torch.bfloat16, device=cuda_device), use_native=True)
    assert empty.shape == (0, 128)


def test_cuda_grouped_nvfp4_mlp_native_parity(cuda_device):
    from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import (
        probe_sm120_native_fp4_support,
    )

    if not probe_sm120_native_fp4_support(cuda_device).flashinfer_nvfp4_available:
        pytest.skip("Native SM120 FlashInfer grouped NVFP4 kernel unavailable on this CUDA device")
    rng = torch.Generator().manual_seed(423)
    fc1 = torch.randn(4, 128, 128, generator=rng, dtype=torch.bfloat16).to(cuda_device) * 0.25
    fc2 = torch.randn(4, 128, 128, generator=rng, dtype=torch.bfloat16).to(cuda_device) * 0.25
    mlp = ops.GroupedNVFP4MLP.from_float(fc1, fc2).to(cuda_device)
    x_ref = (torch.randn(16, 128, generator=rng, dtype=torch.bfloat16).to(cuda_device) * 0.5).requires_grad_(True)
    x_nat = x_ref.detach().clone().requires_grad_(True)
    topk_idx = torch.tensor([[0, 2], [2, 3], [1, 2], [3, 0]] * 4, dtype=torch.int64, device=cuda_device)
    topk_w = torch.softmax(torch.randn(16, 2, generator=rng), dim=-1).to(cuda_device)
    ref_mlp = mlp(x_ref, topk_idx, topk_w, use_native=False)
    actual_mlp = mlp(x_nat, topk_idx, topk_w, use_native=True)
    assert actual_mlp.dtype == x_nat.dtype
    torch.testing.assert_close(actual_mlp, ref_mlp, rtol=2e-2, atol=2e-2)
    grad_out = torch.randn_like(actual_mlp)
    ref_mlp.backward(grad_out)
    actual_mlp.backward(grad_out)
    assert x_nat.grad is not None and torch.isfinite(x_nat.grad).all()
    torch.testing.assert_close(x_nat.grad, x_ref.grad, rtol=5e-2, atol=5e-2)
    empty = mlp(
        torch.empty(0, 128, dtype=torch.bfloat16, device=cuda_device),
        torch.empty(0, 2, dtype=torch.int64, device=cuda_device),
        torch.empty(0, 2, dtype=torch.float32, device=cuda_device),
        use_native=True,
    )
    assert empty.shape == (0, 128)


@pytest.mark.parametrize("low", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_rotary_training_triton(dtype, low):
    from mirai.core.models.vidu_s3.rotary import apply_rotary_emb_3d

    x = torch.randn(2, 7, 3, 32, dtype=dtype, device="cuda", requires_grad=True)
    if not ops._triton_enabled(x, True):
        pytest.skip("requires Triton SM80+")
    phase = torch.randn(1 if low else 7, 16, device=x.device)
    args = (x, phase.cos(), phase.sin())
    y = apply_rotary_emb_3d(*args, low_precision=low, use_triton=True)
    assert "TritonRotary" in type(y.grad_fn).__name__
    ref = apply_rotary_emb_3d(*args, low_precision=low, use_triton=False)
    dy = torch.randn_like(y).transpose(0, 1).contiguous().transpose(0, 1)
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(torch.autograd.grad(y, x, dy)[0], torch.autograd.grad(ref, x, dy)[0])
    c = phase.cos().requires_grad_()
    z = apply_rotary_emb_3d(x, c, phase.sin(), use_triton=True)
    assert torch.autograd.grad(z.sum(), c)[0].isfinite().all()


def test_rotary_training_cpu_fallback():
    from mirai.core.models.vidu_s3.rotary import apply_rotary_emb_3d

    x = torch.randn(2, 7, 3, 32, requires_grad=True)
    phase = torch.randn(2, 7, 16, requires_grad=True)
    y = apply_rotary_emb_3d(x, phase.cos(), phase.sin(), use_triton=True)
    assert all(g.isfinite().all() for g in torch.autograd.grad(y.sum(), (x, phase)))
