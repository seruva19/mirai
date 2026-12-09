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
