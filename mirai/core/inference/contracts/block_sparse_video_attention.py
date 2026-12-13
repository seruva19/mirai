"""Behavioral contracts for the video block-sparse reference."""

import math
import os

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.basa_attention import BasaLayout, BasaSample
from mirai.core.models.block_sparse_video_attention import (
    ABPicker,
    BlockSparsePlan,
    BlockSparsePolicy,
    BlockSparseRequest,
    BlockSparseRow,
    HVAPicker,
    HVAState,
    SPADEPicker,
    SpadeHeadPolicy,
    block_sparse_attention,
    inclusion_probabilities,
    systematic_sample,
)


def _layout(device="cpu"):
    def indices(start, stop):
        return torch.arange(start, stop, device=device)

    return BasaLayout((
        BasaSample(indices(0, 12), indices(12, 15), indices(12, 14), (2, 3, 2)),
        BasaSample(indices(15, 21), indices(21, 23), indices(21, 23), (1, 2, 3)),
    ), 23)


def _inputs(device="cpu", dtype=torch.float32):
    generator = torch.Generator(device=device).manual_seed(410)
    return tuple(torch.randn(23, heads, 4, device=device, dtype=dtype, generator=generator)
                 for heads in (4, 2, 2))


def _dense(q, k, v, layout, *, mask=None, causal=False, scale=None, sink=None, softcap=0.0):
    output = torch.empty_like(q)
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    for sample in layout.samples:
        queries = torch.cat((sample.video, sample.global_queries))
        keys = torch.cat((sample.video, sample.global_keys))
        for head in range(q.shape[1]):
            kh = head // (q.shape[1] // k.shape[1])
            logits = q[queries, head].to(dtype) @ k[keys, kh].to(dtype).T
            logits = logits * (scale if scale is not None else q.shape[-1] ** -0.5)
            if softcap:
                logits = softcap * torch.tanh(logits / softcap)
            if mask is not None:
                selected = (mask if mask.ndim == 2 else mask[head])[queries[:, None], keys[None, :]]
                logits = logits.masked_fill(~selected, -torch.inf) if selected.dtype == torch.bool else logits + selected
            if causal:
                logits = logits.masked_fill(keys[None, :] > queries[:, None], -torch.inf)
            if sink is not None:
                logits = torch.cat((logits, sink[:, head].to(dtype).expand(queries.numel(), -1)), dim=-1)
            probability = torch.nan_to_num(logits.softmax(-1), nan=0.0)[:, :keys.numel()]
            output[queries, head] = (probability @ v[keys, kh].to(dtype)).to(q.dtype)
    return output


@pytest.mark.parametrize("kind", ["ab", "hva", "spade"])
@pytest.mark.parametrize("causal,mask_kind", [(False, "none"), (True, "bool"), (False, "additive")])
def test_full_density_matches_dense_with_padding_masks_and_sink(kind, causal, mask_kind):
    q, k, v = _inputs(dtype=torch.float64)
    layout = _layout()
    request = BlockSparseRequest(q, k, layout, density=1.0, scale=0.31, clip="clip")
    pickers = {
        "ab": ABPicker(query_block=5, key_block=4),
        "hva": HVAPicker(HVAState("clip", max_entries=16, max_tokens=200), block=(1, 2, 2)),
        "spade": SPADEPicker(candidates=((1, 2, 2), (2, 1, 2))),
    }
    mask = None
    if mask_kind == "bool":
        mask = torch.ones(23, 23, dtype=torch.bool)
        mask[:, 2] = False
    elif mask_kind == "additive":
        mask = torch.zeros(4, 23, 23, dtype=torch.float64)
        mask[:, :, 3] = -1.2
    sink = torch.tensor([[0.2, -0.4, 0.1, 0.7]], dtype=q.dtype)
    actual = block_sparse_attention(request, v, pickers[kind], attn_mask=mask,
                                    is_causal=causal, sink_logits=sink, softcap=1.7)
    expected = _dense(q, k, v, layout, mask=mask, causal=causal, scale=0.31, sink=sink, softcap=1.7)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    assert actual.dtype == q.dtype


def test_systematic_pps_unbiased_totals_and_biased_ratio():
    probabilities = inclusion_probabilities(torch.tensor([3.0, 8.0, 1.0]), 2)
    torch.testing.assert_close(probabilities, torch.tensor([0.75, 1.0, 0.25], dtype=torch.float64))
    mass = torch.tensor([1.0, 3.0, 10.0], dtype=torch.float64)
    numerator = mass * torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
    totals, ratios = [], []
    for offset in (0.125, 0.375, 0.625, 0.875):
        selected = systematic_sample(probabilities, offset)
        denominator_hat = (mass[selected] / probabilities[selected]).sum()
        numerator_hat = (numerator[selected] / probabilities[selected]).sum()
        totals.append(torch.stack((numerator_hat, denominator_hat)))
        ratios.append(numerator_hat / denominator_hat)
    torch.testing.assert_close(torch.stack(totals).mean(0), torch.stack((numerator.sum(), mass.sum())))
    assert not math.isclose(float(torch.stack(ratios).mean()), float(numerator.sum() / mass.sum()))


def test_ab_requires_owned_rng_and_dense_does_not_consume_it():
    q, k, v = _inputs()
    generator = torch.Generator().manual_seed(19)
    before = generator.get_state().clone()
    picker = ABPicker(query_block=4, key_block=2, generator=generator)
    block_sparse_attention(BlockSparseRequest(q, k, _layout(), density=1), v, picker)
    assert torch.equal(generator.get_state(), before)
    with pytest.raises(ValueError, match="explicit generator"):
        ABPicker(key_block=2)(BlockSparseRequest(q, k, _layout(), density=0.5))
    first = ABPicker(key_block=2, generator=torch.Generator().manual_seed(9))
    second = ABPicker(key_block=2, generator=torch.Generator().manual_seed(9))
    request = BlockSparseRequest(q, k, _layout(), density=0.5)
    torch.testing.assert_close(block_sparse_attention(request, v, first), block_sparse_attention(request, v, second))


@pytest.mark.parametrize("density", [0.8, 1.0])
def test_ab_full_budget_skips_sampling_and_preserves_key_order(monkeypatch, density):
    q, k, v = _inputs(dtype=torch.float64)
    original = _layout()
    layout = BasaLayout(tuple(BasaSample(sample.video.flip(0), sample.global_queries.flip(0),
                                         sample.global_keys.flip(0), sample.grid)
                              for sample in original.samples), original.tokens)
    request = BlockSparseRequest(q, k, layout, density=density)

    def unexpected(*args, **kwargs):
        raise AssertionError("Full-budget AB must not compute pooled scores or sample.")

    with monkeypatch.context() as patched:
        patched.setattr(torch, "stack", unexpected)
        patched.setattr(torch, "rand", unexpected)
        patched.setattr("mirai.core.models.block_sparse_video_attention._centroids", unexpected)
        patched.setattr("mirai.core.models.block_sparse_video_attention.inclusion_probabilities", unexpected)
        patched.setattr("mirai.core.models.block_sparse_video_attention.systematic_sample", unexpected)
        plan = ABPicker(query_block=5, key_block=4)(request)

    for sample_id, sample in enumerate(layout.samples):
        full_keys = torch.cat((sample.video, sample.global_keys))
        for head in range(q.shape[1]):
            rows = [row for row in plan.rows if row.sample == sample_id and row.head == head]
            query_tiles = (*sample.video.split(5), sample.global_queries)
            assert len(rows) == len(query_tiles)
            for row, queries in zip(rows, query_tiles):
                assert torch.equal(row.queries, queries)
                assert torch.equal(row.keys, full_keys)
                assert torch.equal(row.log_weights, torch.zeros(full_keys.numel()))
    actual = block_sparse_attention(request, v, lambda _: plan, query_chunk=2)
    torch.testing.assert_close(actual, _dense(q, k, v, layout), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("offset, selected_blocks", [(0.1, (0, 1)), (0.6, (0, 2)), (0.9, (1, 2))])
def test_ab_sampled_ragged_blocks_preserve_keys_weights_and_gradients(monkeypatch, offset, selected_blocks):
    q, k, v = (tensor[:12].requires_grad_() for tensor in _inputs(dtype=torch.float64))
    sample = BasaSample(torch.tensor([8, 2, 7, 0, 9, 3, 6, 1, 5, 4]),
                        torch.tensor([10, 11]), torch.tensor([11]), (1, 2, 5))
    layout = BasaLayout((sample,), 12)
    request = BlockSparseRequest(q, k, layout, density=2 / 3)
    inclusion = torch.tensor([0.7, 0.8, 0.5], dtype=torch.float64, requires_grad=True)
    monkeypatch.setattr("mirai.core.models.block_sparse_video_attention.inclusion_probabilities",
                        lambda scores, budget: inclusion)
    plan = ABPicker(query_block=4, key_block=4, offset=offset)(request)

    blocks = sample.video.split(4)
    expected_keys = torch.cat((*(blocks[index] for index in selected_blocks), sample.global_keys))
    expected_weights = torch.cat((*(-inclusion[index].log().expand(blocks[index].numel())
                                    for index in selected_blocks), inclusion.new_zeros(1))).float()
    for head in range(q.shape[1]):
        rows = [row for row in plan.rows if row.head == head]
        assert len(rows) == 4
        for row, queries in zip(rows[:-1], sample.video.split(4)):
            assert torch.equal(row.queries, queries)
            assert torch.equal(row.keys, expected_keys)
            torch.testing.assert_close(row.log_weights, expected_weights)
        assert torch.equal(rows[-1].queries, sample.global_queries)
        assert torch.equal(rows[-1].keys, torch.cat((sample.video, sample.global_keys)))
        assert torch.count_nonzero(rows[-1].log_weights) == 0

    actual = block_sparse_attention(request, v, lambda _: plan)
    expected = torch.empty_like(q)
    full_keys = torch.cat((sample.video, sample.global_keys))
    for head in range(q.shape[1]):
        kh = head // (q.shape[1] // k.shape[1])
        logits = q[sample.video, head] @ k[expected_keys, kh].T * 0.5 + expected_weights
        expected[sample.video, head] = logits.softmax(-1) @ v[expected_keys, kh]
        global_logits = q[sample.global_queries, head] @ k[full_keys, kh].T * 0.5
        expected[sample.global_queries, head] = global_logits.softmax(-1) @ v[full_keys, kh]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    actual_grads = torch.autograd.grad(actual.square().sum(), (q, k, v, inclusion), retain_graph=True)
    expected_grads = torch.autograd.grad(expected.square().sum(), (q, k, v, inclusion))
    for actual_grad, expected_grad in zip(actual_grads[:3], expected_grads[:3]):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(actual_grads[3], expected_grads[3], rtol=1e-5, atol=1e-6)


def test_scheduler_reorders_rows_without_changing_results():
    q, k, v = _inputs()
    request = BlockSparseRequest(q, k, _layout(), density=0.5)
    picker = ABPicker(query_block=4, key_block=2, offset=0.31)
    original = block_sparse_attention(request, v, picker)
    reverse = block_sparse_attention(request, v, picker, scheduler=lambda plan: tuple(reversed(range(len(plan.rows)))))
    torch.testing.assert_close(original, reverse)
    with pytest.raises(ValueError, match="permutation"):
        block_sparse_attention(request, v, picker, scheduler=lambda plan: (0,))


def test_fully_masked_queries_have_zero_output_and_finite_gradients():
    q, k, v = (tensor.requires_grad_() for tensor in _inputs())
    mask = torch.zeros(23, 23, dtype=torch.bool)
    request = BlockSparseRequest(q, k, _layout())
    output = block_sparse_attention(request, v, ABPicker(), attn_mask=mask, query_chunk=2)
    assert torch.equal(output, torch.zeros_like(output))
    output.sum().backward()
    assert all(tensor.grad is not None and torch.isfinite(tensor.grad).all() for tensor in (q, k, v))
    assert all(torch.equal(tensor.grad, torch.zeros_like(tensor)) for tensor in (q, k, v))


def test_plan_rejects_cross_sample_missing_global_and_corrected_global():
    q, k, v = _inputs()
    request = BlockSparseRequest(q, k, _layout())
    valid = ABPicker()(request)
    original = valid.rows[0]
    assert original.sample == 0
    for keys, weights in (
        (torch.cat((original.keys, torch.tensor([15]))), torch.cat((original.log_weights, torch.zeros(1)))),
        (original.keys[:-1], original.log_weights[:-1]),
        (original.keys, torch.where(original.keys == 12, 1.0, original.log_weights)),
    ):
        bad = BlockSparseRow(0, original.head, original.queries, keys, weights)
        invalid_plan = BlockSparsePlan((bad, *valid.rows[1:]))
        with pytest.raises(ValueError):
            block_sparse_attention(request, v, lambda _, plan=invalid_plan: plan)
    text_row = next(row for row in valid.rows if row.sample == 0 and bool((row.queries == 12).any()))
    corrected = BlockSparseRow(text_row.sample, text_row.head, text_row.queries, text_row.keys,
                               torch.where(text_row.keys == 0, 1.0, text_row.log_weights))
    rows = tuple(corrected if row is text_row else row for row in valid.rows)
    with pytest.raises(ValueError, match="without correction"):
        block_sparse_attention(request, v, lambda _: BlockSparsePlan(rows))


def test_hva_clip_step_branch_lineage_and_bounded_rollback():
    q, k, v = _inputs()
    layout = _layout()
    state = HVAState("clip-a", max_entries=len(layout.samples) * (q.shape[1] + k.shape[1]),
                     max_tokens=200)
    picker = HVAPicker(state, block=(1, 2, 2), anchor_interval=2, subset_fraction=0.25)
    make = lambda step, branch="cond", clip="clip-a": BlockSparseRequest(  # noqa: E731
        q + step * 0.01, k, layout, density=0.5, step=step, branch=branch, clip=clip)
    block_sparse_attention(make(0), v, picker)
    first = state._states[("cond", 0, 0, 0, "q")]
    assert 0 < first.subset.numel() < first.labels.numel()
    block_sparse_attention(make(1), v, picker)
    assert state._states[("cond", 0, 0, 0, "q")].step == 1
    block_sparse_attention(make(2), v, picker)
    with pytest.raises(ValueError, match="did not advance"):
        block_sparse_attention(make(2), v, picker)
    before_topology_change = dict(state._states)
    changed_topology = BlockSparseRequest(q + 0.03, k[:, :1], layout, density=0.5,
                                          step=3, branch="cond", clip="clip-a")
    with pytest.raises(ValueError, match="lineage changed"):
        block_sparse_attention(changed_topology, v[:, :1], picker)
    assert state._states == before_topology_change
    with pytest.raises(ValueError, match="clip lineage"):
        block_sparse_attention(make(3, clip="clip-b"), v, picker)
    before = dict(state._states)
    with pytest.raises(ValueError, match="entry limit"):
        block_sparse_attention(make(0, branch="uncond"), v, picker)
    assert state._states == before
    state.clear()
    assert not state._states
    bounded = HVAState("clip-a", max_entries=16, max_tokens=200, max_bytes=1)
    with pytest.raises(ValueError, match="byte limit"):
        block_sparse_attention(make(0), v, HVAPicker(bounded))
    assert not bounded._states


def test_hva_gqa_shares_k_clustering_and_preserves_anchor_cadence(monkeypatch):
    q, k, _ = _inputs()
    layout = _layout()
    state = HVAState("clip", max_entries=64, max_tokens=1000)
    picker = HVAPicker(state, block=(1, 2, 2), anchor_interval=4, subset_fraction=0.25)
    cdist = torch.cdist
    distances = []

    def record_cdist(left, right, *args, **kwargs):
        distances.append((left.shape[0], right.shape[0]))
        return cdist(left, right, *args, **kwargs)

    monkeypatch.setattr(torch, "cdist", record_cdist)
    for step, anchor in ((0, True), (1, False), (3, True), (4, True), (5, False)):
        request = BlockSparseRequest(q + step * 0.01, k, layout, density=0.5, step=step,
                                     branch="cond", clip="clip", layer=2)
        start = len(distances)
        picker(request)
        expected = []
        for sample in layout.samples:
            tokens = sample.video.numel()
            rows = tokens if anchor else math.ceil(0.25 * tokens)
            expected.extend([(rows, math.ceil(sample.grid[0] / 1) *
                              math.ceil(sample.grid[1] / 2) * math.ceil(sample.grid[2] / 2))]
                            * (q.shape[1] + k.shape[1]))
        assert distances[start:] == expected

    cond_keys = {key for key in state._states if key[:2] == ("cond", 2)}
    expected_cond_keys = {
        ("cond", 2, sample_id, head, "q")
        for sample_id in range(len(layout.samples)) for head in range(q.shape[1])
    } | {
        ("cond", 2, sample_id, kv_head, "k")
        for sample_id in range(len(layout.samples)) for kv_head in range(k.shape[1])
    }
    assert cond_keys == expected_cond_keys
    assert all(state._states[key].step == 5 for key in cond_keys)


def test_hva_triton_policy_uses_mocked_anchor_dispatch_and_matches_torch(monkeypatch):
    from mirai.core.models import block_sparse_video_attention as bsa
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    q, k, v = _inputs()
    layout = _layout()
    calls = []

    def mocked_assign(data, centers, *, grid, block):
        calls.append((grid, block))
        dims = tuple(math.ceil(grid[index] / block[index]) for index in range(3))
        axes = [torch.arange(size, device=data.device) for size in dims]
        center_coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        axes = [torch.arange(size, device=data.device) for size in grid]
        token_coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
        home = torch.div(token_coords, torch.tensor(block, device=data.device), rounding_mode="floor")
        local = (home[:, None, :] - center_coords[None, :, :]).abs().amax(-1) <= 1
        distances = torch.cdist(data, centers).masked_fill(~local, float("inf"))
        labels = distances.argmin(-1)
        if centers.shape[0] > 1:
            nearest = distances.topk(2, largest=False).values
            first, second = nearest[:, 0], nearest[:, 1]
        else:
            first = distances[:, 0]
            second = torch.full_like(first, float("inf"))
        return labels, first, second

    monkeypatch.setattr(bsa, "_dispatch_hva_anchor_triton", mocked_assign)
    torch_run = BlockSparseRun(BlockSparsePolicy("hva"), seed=13)
    triton_run = BlockSparseRun(BlockSparsePolicy("hva", hva_anchor_backend="triton"), seed=13)
    for step in (0, 1, 3, 4, 5):
        outputs = []
        for run in (torch_run, triton_run):
            run.begin_branch(step, "cond")
            try:
                outputs.append(run.attention(q + step * 0.01, k, v, layout=layout, layer=2))
            finally:
                run.end_branch()
        assert torch.equal(outputs[0], outputs[1])
        assert torch_run.state._states.keys() == triton_run.state._states.keys()
        for key in torch_run.state._states:
            reference = torch_run.state._states[key]
            candidate = triton_run.state._states[key]
            assert torch.equal(reference.labels, candidate.labels)
            assert torch.equal(reference.subset, candidate.subset)
            assert torch.equal(reference.centers, candidate.centers)
            assert reference.step == candidate.step == step

    # Steps 0, 3 (gap), and 4 (interval) are anchors; steps 1 and 5 reuse subsets.
    assert len(calls) == 3 * len(layout.samples) * (q.shape[1] + k.shape[1])
    assert BlockSparsePolicy("hva", hva_anchor_backend="triton").hva_anchor_backend == "triton"
    with pytest.raises(ValueError, match="require HVA mode"):
        BlockSparsePolicy("spade", hva_anchor_backend="triton")
    with pytest.raises(ValueError, match="without a selector"):
        BlockSparsePolicy("hva", selector="park", hva_anchor_backend="triton")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_spade_adaptive_mass_reserves_true_neighbors_and_caps_rows(device):
    video = torch.arange(12, device=device)
    global_ids = torch.tensor([12], device=device)
    layout = BasaLayout((BasaSample(video, global_ids, global_ids, (2, 2, 3)),), 13)
    q = torch.zeros(13, 1, 1, device=device)
    k = torch.zeros_like(q)
    q[2] = 1
    k[3] = 10  # Next flattened token starts a new row.
    k[8] = 20  # Same spatial point in the next frame.
    request = BlockSparseRequest(q, k, layout, density=1/3)
    picker = SPADEPicker(candidates=((1, 1, 1),), mass_target=0.9)
    rows = picker(request).rows
    assert rows[2].keys.tolist() == [2, 8, 12]
    assert rows[0].keys.tolist() == [0, 1, 2, 3, 12]
    assert rows[-1].keys.tolist() == list(range(13))
    for i, row in enumerate(rows[:-1]):
        assert i in row.keys and row.keys[-1] == 12 and len(row.keys) <= 5
    v = torch.arange(13, device=device, dtype=torch.float32).view_as(q)
    actual = block_sparse_attention(request, v, picker)
    for row in rows:
        logits = q[row.queries, 0] @ k[row.keys, 0].T
        torch.testing.assert_close(actual[row.queries, 0], logits.softmax(-1) @ v[row.keys, 0])


def test_spade_adaptive_mass_runtime_preserves_full_density_and_rejects_conflicts():
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    q, k, v = _inputs()
    layout = _layout()
    run = BlockSparseRun(BlockSparsePolicy("spade", density=1, spade_mass_target=0.01), seed=13)
    run.begin_branch(0, "cond")
    try:
        torch.testing.assert_close(run.attention(q, k, v, layout=layout, layer=0), _dense(q, k, v, layout))
    finally:
        run.end_branch()
    with pytest.raises(ValueError, match="spade_mass_target"):
        BlockSparsePolicy("hva", spade_mass_target=0.8)
    with pytest.raises(ValueError, match="spade_mass_target"):
        BlockSparsePolicy("spade", selector="park", spade_mass_target=0.8)


def test_hva_triton_dispatch_fails_closed_and_picker_rolls_back(monkeypatch):
    import builtins

    from mirai.core.models import block_sparse_video_attention as bsa

    with pytest.raises(ValueError, match="require CUDA"):
        bsa._require_hva_triton_device(torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (7, 5))
    with pytest.raises(ValueError, match="SM80"):
        bsa._require_hva_triton_device(torch.device("cuda"))

    original_import = builtins.__import__

    def missing_kernel(name, *args, **kwargs):
        if name == "mirai.core.models.hva_anchor_triton":
            raise ImportError("mock missing Triton kernel")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_kernel)
    with pytest.raises(RuntimeError, match="assignment is unavailable"):
        bsa._load_hva_anchor_assign()
    monkeypatch.setattr(builtins, "__import__", original_import)

    monkeypatch.setattr(bsa, "_require_hva_triton_device", lambda _device: None)
    data = torch.zeros(2, 3)
    centers = torch.zeros(1, 3)

    def sentinel_labels(*_args, **_kwargs):
        return (torch.full((2,), -1, dtype=torch.long), torch.ones(2), torch.full((2,), float("inf")))

    monkeypatch.setattr(bsa, "_load_hva_anchor_assign", lambda: sentinel_labels)
    with pytest.raises(ValueError, match="outside the center range"):
        bsa._dispatch_hva_anchor_triton(data, centers, grid=(1, 1, 2), block=(1, 1, 1))

    def valid_infinite_second(*_args, **_kwargs):
        return (torch.zeros(2, dtype=torch.long), torch.ones(2), torch.full((2,), float("inf")))

    monkeypatch.setattr(bsa, "_load_hva_anchor_assign", lambda: valid_infinite_second)
    _, _, second = bsa._dispatch_hva_anchor_triton(data, centers, grid=(1, 1, 2), block=(1, 1, 1))
    assert torch.isinf(second).all()

    q, k, _ = _inputs()
    layout = _layout()
    state = HVAState("clip", max_entries=64, max_tokens=1000)
    picker = HVAPicker(state, block=(1, 2, 2), anchor_interval=2, anchor_backend="triton")
    calls = 0
    fail = False

    def fail_after_partial_update(data, centers, *, grid, block):
        nonlocal calls, fail
        calls += 1
        if fail and calls == 3:
            raise RuntimeError("mock kernel failure")
        labels = torch.zeros(data.shape[0], dtype=torch.long, device=data.device)
        first = torch.ones(data.shape[0], dtype=torch.float32, device=data.device)
        second = torch.full_like(first, 2.0)
        return labels, first, second

    monkeypatch.setattr(bsa, "_dispatch_hva_anchor_triton", fail_after_partial_update)
    request = BlockSparseRequest(q, k, layout, step=0, branch="cond", clip="clip")
    picker(request)
    before = dict(state._states)
    assert before and all(entry.step == 0 for entry in before.values())
    calls = 0
    fail = True
    request = BlockSparseRequest(q, k, layout, step=2, branch="cond", clip="clip")
    with pytest.raises(RuntimeError, match="mock kernel failure"):
        picker(request)
    assert state._states == before
    assert all(entry.step == 0 for entry in state._states.values())


def test_hva_gqa_state_isolated_by_branch_layer_sample_and_head():
    q, k, _ = _inputs()
    layout = _layout()
    state = HVAState("clip", max_entries=128, max_tokens=2000)
    picker = HVAPicker(state, block=(1, 2, 2))
    for layer, branch, keys in ((2, "cond", k), (2, "uncond", -k), (3, "cond", k)):
        request = BlockSparseRequest(q, keys, layout, density=0.5, step=0,
                                     branch=branch, clip="clip", layer=layer)
        picker(request)

    def keys_for(branch, layer):
        return {key for key in state._states if key[:2] == (branch, layer)}

    cond = keys_for("cond", 2)
    uncond = keys_for("uncond", 2)
    other_layer = keys_for("cond", 3)
    expected = {
        (branch, layer, sample_id, head, "q")
        for branch, layer in (("cond", 2), ("uncond", 2), ("cond", 3))
        for sample_id in range(len(layout.samples)) for head in range(q.shape[1])
    } | {
        (branch, layer, sample_id, kv_head, "k")
        for branch, layer in (("cond", 2), ("uncond", 2), ("cond", 3))
        for sample_id in range(len(layout.samples)) for kv_head in range(k.shape[1])
    }
    assert cond | uncond | other_layer == expected
    assert len(cond) == len(uncond) == len(other_layer) == len(layout.samples) * (q.shape[1] + k.shape[1])
    assert cond.isdisjoint(uncond) and cond.isdisjoint(other_layer) and uncond.isdisjoint(other_layer)
    assert {key[-1] for key in cond} == {"q", "k"}
    assert len([key for key in cond if key[-1] == "q"]) == len(layout.samples) * q.shape[1]
    assert len([key for key in cond if key[-1] == "k"]) == len(layout.samples) * k.shape[1]
    cond_k = state._states[("cond", 2, 0, 0, "k")]
    uncond_k = state._states[("uncond", 2, 0, 0, "k")]
    assert cond_k is not uncond_k
    assert not torch.equal(cond_k.centers, uncond_k.centers)


def test_hva_gqa_plan_and_attention_match_expanded_k_with_modifiers():
    q, k, v = _inputs()
    layout = _layout()
    repeat = q.shape[1] // k.shape[1]
    expanded_v = v.repeat_interleave(repeat, dim=1)
    native_picker = HVAPicker(HVAState("clip", max_entries=64, max_tokens=1000),
                              block=(1, 2, 2), anchor_interval=2, subset_fraction=0.5)
    expanded_picker = HVAPicker(HVAState("clip", max_entries=64, max_tokens=1000),
                                block=(1, 2, 2), anchor_interval=2, subset_fraction=0.5)
    sink = torch.tensor([[0.2, -0.4, 0.1, 0.7], [-0.3, 0.6, -0.5, 0.1]])
    mask = torch.zeros(4, q.shape[0], k.shape[0])
    mask[:, :, 3] = -0.8
    for step in range(3):
        query = q + step * 0.01
        key = k + step * 0.02
        expanded_k = key.repeat_interleave(repeat, dim=1)
        native_request = BlockSparseRequest(query, key, layout, density=0.5, scale=0.31,
                                            step=step, branch="cond", clip="clip", layer=4)
        expanded_request = BlockSparseRequest(query, expanded_k, layout, density=0.5, scale=0.31,
                                              step=step, branch="cond", clip="clip", layer=4)
        native_plan = native_picker(native_request)
        expanded_plan = expanded_picker(expanded_request)
        assert len(native_plan.rows) == len(expanded_plan.rows)
        for native_row, expanded_row in zip(native_plan.rows, expanded_plan.rows):
            assert (native_row.sample, native_row.head) == (expanded_row.sample, expanded_row.head)
            assert torch.equal(native_row.queries, expanded_row.queries)
            assert torch.equal(native_row.keys, expanded_row.keys)
            assert torch.equal(native_row.log_weights, expanded_row.log_weights)

        native = block_sparse_attention(native_request, v, lambda _request, plan=native_plan: plan,
                                         attn_mask=mask, is_causal=True, sink_logits=sink,
                                         softcap=1.3, query_chunk=3)
        expanded = block_sparse_attention(expanded_request, expanded_v,
                                          lambda _request, plan=expanded_plan: plan,
                                          attn_mask=mask, is_causal=True, sink_logits=sink,
                                          softcap=1.3, query_chunk=3)
        torch.testing.assert_close(native, expanded, rtol=1e-6, atol=1e-6)


def test_hva_cfg_branches_have_independent_state():
    q, k, v = _inputs()
    state = HVAState("clip", max_entries=32, max_tokens=400)
    picker = HVAPicker(state, block=(1, 2, 2))
    for step, branch in ((0, "cond"), (0, "uncond"), (1, "cond")):
        request = BlockSparseRequest(q, k, _layout(), density=0.5, step=step, branch=branch, clip="clip")
        block_sparse_attention(request, v, picker)
    assert state._states[("cond", 0, 0, 0, "q")].step == 1
    assert state._states[("uncond", 0, 0, 0, "q")].step == 0


def test_spade_policy_is_evaluated_per_head_with_inference_state():
    q, k, v = _inputs()
    calls = []

    def policy(*, head, score, request):
        calls.append((head, request.layer, request.step, request.branch, score))
        return SpadeHeadPolicy(local_blocks=0, keep_fraction=1.0 if head == 0 else 0.25)

    request = BlockSparseRequest(q, k, _layout(), density=0.5, layer=3, step=4, branch="uncond")
    plan = SPADEPicker(candidates=((1, 2, 2), (2, 1, 2)), policy=policy)(request)
    assert {call[0] for call in calls} == set(range(4))
    assert all(call[1:4] == (3, 4, "uncond") for call in calls)
    sample = _layout().samples[0]
    dense = [row for row in plan.rows if row.sample == 0 and row.head == 0 and bool(torch.isin(row.queries, sample.video).all())]
    sparse = [row for row in plan.rows if row.sample == 0 and row.head == 1 and bool(torch.isin(row.queries, sample.video).all())]
    assert all(row.keys.numel() == 14 for row in dense)
    assert all(row.keys.numel() < 14 for row in sparse)


def test_config_defaults_and_reference_modes():
    from mirai.config.schema import ConfigError, TrainingConfig

    assert TrainingConfig.from_dict({}).inference.sparse_attention_mode == "dense"
    for mode in ("ab_sparse", "hva", "spade"):
        cfg = TrainingConfig.from_dict({"inference": {"sparse_attention_mode": mode,
                                                       "sparse_attention_density": 0.25}})
        assert cfg.inference.sparse_attention_mode == mode
        assert cfg.inference.sparse_attention_density == 0.25
    for inference in (
        {"sparse_attention_mode": "hva_triton"},
        {"sparse_attention_mode": "spade", "sparse_attention_layout": "1d"},
        {"sparse_attention_density": 0},
        {"sparse_attention_density": float("nan")},
    ):
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict({"inference": inference})


@pytest.mark.parametrize("mode", ["ab_sparse", "hva", "spade"])
def test_lingbot_binding_dense_parity_and_exception_cleanup(mode):
    from types import SimpleNamespace

    from mirai.core.models.lingbot_video.basa import (
        bind_lingbot_block_sparse, bind_lingbot_block_sparse_run, lingbot_basa_layout,
    )
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoAttention

    torch.manual_seed(81)
    attention = LingBotVideoAttention(16, 2, 1e-6, False, True).eval()
    hidden = torch.randn(1, 7, 16)
    rotary = torch.ones(1, 7, 4, dtype=torch.complex64)
    transformer = SimpleNamespace(blocks=[SimpleNamespace(attn=attention)])
    with torch.inference_mode():
        dense = attention(hidden, rotary)
        assert not hasattr(attention, "_mirai_block_sparse_policy")
        bind_lingbot_block_sparse(transformer, BlockSparsePolicy(mode, density=1.0))
        attention._mirai_basa_layout = lingbot_basa_layout((1, 2, 3), [1], 1, None, device="cpu")
        with pytest.raises(ValueError, match="clip-scoped"):
            attention(hidden, rotary)
        with pytest.raises(RuntimeError, match="interrupt"):
            with bind_lingbot_block_sparse_run(transformer, 42) as run:
                run.begin_branch(0, "cond")
                actual = attention(hidden, rotary)
                run.end_branch()
                raise RuntimeError("interrupt")
        torch.testing.assert_close(actual, dense, rtol=2e-5, atol=2e-5)
        assert not hasattr(attention, "_mirai_block_sparse_run")
        assert not hasattr(transformer, "_mirai_block_sparse_run")
        assert not run.state._states and not run.generators


def test_unsupported_provider_policies_fail_before_binding():
    from types import SimpleNamespace

    from mirai.core.models.agnes_video.pipeline import AgnesVideoPipeline
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    policy = BlockSparsePolicy("hva")
    for selector in ("park", "gsrs", "icats", "mc_sparse", "psa", "eg_sparse"):
        layers = [SimpleNamespace(attention=SimpleNamespace(backend="auto")) for _ in range(2)]
        agnes_transformer = SimpleNamespace(block=SimpleNamespace(layers=layers))
        agnes = SimpleNamespace(transformer=agnes_transformer,
                                 model_config=SimpleNamespace(attention_backend="auto"))
        selected = BlockSparsePolicy("hva", selector=selector)
        AgnesVideoPipeline.configure_sparse_attention(agnes, selected)
        assert agnes_transformer._mirai_block_sparse_policy is selected
        assert all(layer.attention._mirai_block_sparse_policy is selected for layer in layers)
        assert all(layer.attention._mirai_block_sparse_layer == index
                   for index, layer in enumerate(layers))

    agnes_attention = SimpleNamespace(backend="auto")
    agnes_transformer = SimpleNamespace(block=SimpleNamespace(layers=[SimpleNamespace(attention=agnes_attention)]))
    agnes = SimpleNamespace(transformer=agnes_transformer, model_config=SimpleNamespace(attention_backend="auto"))
    agnes.model_config.attention_backend = "flex"
    with pytest.raises(ValueError, match="automatic backend"):
        AgnesVideoPipeline.configure_sparse_attention(agnes, policy)
    assert not hasattr(agnes_transformer, "_mirai_basa_layout_factory")
    attention = SimpleNamespace(_mirai_attention_backend=None)
    transformer = SimpleNamespace(block=SimpleNamespace(layers=[SimpleNamespace(attention=attention)]))
    pipeline = SimpleNamespace(transformer=transformer, model_config=SimpleNamespace(attention_backend="auto"))
    pipeline._sampler_graph_mode = "full"
    with pytest.raises(ValueError, match="sampler graph off"):
        Magi2PreviewPipeline.configure_sparse_attention(pipeline, BlockSparsePolicy("hva", selector="park"))
    pipeline._sampler_graph_mode = "off"
    assert not hasattr(transformer, "_mirai_basa_layout_factory")
    pipeline.model_config.attention_backend = "flex"
    with pytest.raises(ValueError, match="automatic backend"):
        Magi2PreviewPipeline.configure_sparse_attention(pipeline, policy)
    assert not hasattr(transformer, "_mirai_basa_layout_factory")


def test_agnes_native_selector_uses_active_release_sigmas_and_matches_dense(monkeypatch):
    from mirai.core.models.agnes_video import sampler as agnes_sampler

    pipeline = _agnes_sparse_pipeline()
    noise = torch.randn(1, 1, 4, 4, generator=torch.Generator().manual_seed(11))
    context = (torch.randn(1, 3, 6, generator=torch.Generator().manual_seed(12)),
               torch.randn(1, 2, 6, generator=torch.Generator().manual_seed(13)))
    options = dict(noise=noise, context=context[0], context_null=context[1], denoise_steps=3,
                   guidance_scale=2.0, solver_name="unipc", cfg_mode="sequential")

    original_build = agnes_sampler.build_agnes_solver
    active_schedules = []

    def build_post_slice(**kwargs):
        solver = original_build(**kwargs)
        solver.set_begin_index(1)
        active_schedules.append(solver.timesteps.detach().clone())
        return solver

    monkeypatch.setattr(agnes_sampler, "build_agnes_solver", build_post_slice)
    dense = pipeline.sample_native_preview(generator=torch.Generator().manual_seed(17), **options)
    expected_sigmas = active_schedules[-2]

    pipeline.configure_sparse_attention(BlockSparsePolicy("hva", density=1.0, selector="park"))
    visits, configured = [], []
    with pipeline.block_sparse_attention_run(17) as run:
        original_configure = run.configure_timesteps
        original_attention = run.selector.attention

        def capture_timesteps(timesteps):
            configured.append(timesteps.detach().clone())
            return original_configure(timesteps)

        def capture_attention(request, value, *, scheduler=None):
            visits.append((request.step, request.branch, request.layer, request.clip))
            return original_attention(request, value, scheduler=scheduler)

        monkeypatch.setattr(run, "configure_timesteps", capture_timesteps)
        monkeypatch.setattr(run.selector, "attention", capture_attention)
        sparse = pipeline.sample_native_preview(generator=torch.Generator().manual_seed(17),
                                                block_sparse_run=run, **options)
        torch.testing.assert_close(sparse.video, dense.video, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(sparse.audio, dense.audio, rtol=1e-2, atol=1e-2)
        assert len(configured) == 1
        torch.testing.assert_close(configured[0], expected_sigmas, rtol=0, atol=0)
        assert [(step, branch, layer) for step, branch, layer, _ in visits] == [
            (step, branch, layer) for step in range(len(expected_sigmas))
            for branch in ("cond", "uncond") for layer in range(2)]
        assert {clip for _, _, _, clip in visits} == {run.clip}
    assert not run.selector.states and not run.selector.schedule


def _agnes_sparse_pipeline():
    from types import SimpleNamespace

    from mirai.core.models.agnes_video.pipeline import AgnesVideoPipeline
    from mirai.vendors.agnes_video.dit import AgnesDiT, AgnesDiTConfig

    config = AgnesDiTConfig(num_layers=2, hidden_size=32, head_dim=8, num_query_groups=2,
                            video_in_channels=4, audio_in_channels=2, text_in_channels=6,
                            mm_layers=(0, 1), sparse_moe_layers=(), gelu7_layers=())
    model = SimpleNamespace(dtype="bf16", params=SimpleNamespace(family_params={}), attention_backend="auto")
    pipeline = AgnesVideoPipeline(model, transformer=AgnesDiT(config)).eval()
    pipeline._assets = SimpleNamespace(audio_geometry=lambda: (30, 1, 2), offload_audio_vae=lambda: None)
    pipeline.prepare_inference_runtime()
    return pipeline


def _agnes_west_pipeline(monkeypatch):
    pipeline = _agnes_sparse_pipeline()
    pipeline.model_config.params.flow_shift = 3.0
    monkeypatch.setattr(pipeline, "preview_latent_geometry", lambda **kwargs: (1, 1, 4, 4))
    monkeypatch.setattr(pipeline, "load_text_encoder", lambda **kwargs: None)
    monkeypatch.setattr(pipeline, "offload_text_encoder", lambda: None)
    monkeypatch.setattr(pipeline, "encode_prompt", lambda text, **kwargs:
                        torch.full((1, 3 if text == "positive" else 2, 6),
                                   1.0 if text == "positive" else -1.0))
    return pipeline


def _agnes_west_session(pipeline):
    from types import SimpleNamespace

    cfg = SimpleNamespace(inference=SimpleNamespace(), model=SimpleNamespace(type="agnes-video", path=""),
                          memory=SimpleNamespace(frozen_weight_packed_state_path=""))
    return SimpleNamespace(cfg=cfg, use_native=True, pipeline=pipeline)


def test_agnes_west_capture_preserves_packed_attention_and_gqa(monkeypatch):
    from mirai.core.models.agnes_video.basa import AgnesWestCaptureConsumer
    from mirai.core.models.bsa_selectors import WestCalibrationAccumulator
    from mirai.core.training.preview.preview import run_native_denoise_loop

    torch.manual_seed(101)
    pipeline = _agnes_west_pipeline(monkeypatch)
    consumer = AgnesWestCaptureConsumer(pipeline)
    geometry = (1, 32, 32)
    solver = consumer.calibration_solver(sampler="unipc", steps=3, geometry=geometry,
                                         cfg_scale=2., device="cpu")
    sigmas = tuple(float(value) for value in solver.timesteps.tolist())
    accumulator = WestCalibrationAccumulator(
        model_sha256=consumer.source_fingerprint(), calibration_sha256="b" * 64,
        sigmas=sigmas, block_size=2, branches=("cond", "uncond"), sampler="unipc",
        geometry=geometry, cfg_scale=2., adapter_sha256=consumer.adapter_signature())
    grid, heads = consumer.capture_shape(geometry)
    accumulator.preflight(grid, heads)
    observed = []
    observe = accumulator.observe

    def capture(request):
        observed.append((request.step, request.branch, request.layer, request.query.shape,
                         request.key.shape, request.layout.tokens, request.layout.samples[0].grid))
        observe(request)

    monkeypatch.setattr(accumulator, "observe", capture)
    kwargs = dict(pipeline=pipeline, prompt="positive", negative_prompt="negative", cfg_scale=2.,
                  seed=21, step=0, denoise_steps=3, scheduler="unipc", solver_name="unipc",
                  frame_count=1, height=32, width=32, cfg_mode="sequential")
    dense, _ = run_native_denoise_loop(**kwargs)
    with consumer.bind(accumulator, 21) as run:
        captured, _ = run_native_denoise_loop(**kwargs, block_sparse_run=run)
        run.finish()
    assert torch.equal(dense.video, captured.video)
    assert torch.equal(dense.audio, captured.audio)
    assert [(step, branch, layer) for step, branch, layer, *_ in observed] == [
        (step, branch, layer) for step in range(3) for branch in ("cond", "uncond") for layer in range(2)]
    assert all(q[1] == 4 and k[1] == 2 and shape == (1, 2, 2)
               for _, _, _, q, k, _, shape in observed)
    assert {tokens for _, _, _, _, _, tokens, _ in observed} == {7, 8}
    assert not hasattr(pipeline.transformer, "_mirai_block_sparse_run")
    assert not hasattr(pipeline.transformer, "_mirai_basa_layout_factory")
    assert all(not hasattr(layer.attention, "_mirai_west_capture_run")
               for layer in pipeline.transformer.block.layers)
    with consumer.bind(accumulator, 21) as run:
        with pytest.raises(ValueError, match="order"):
            run.begin_branch(0, "cond")
        with pytest.raises(ValueError, match="incomplete"):
            run.finish()
    with pytest.raises(RuntimeError, match="interrupt"):
        with consumer.bind(accumulator, 21):
            raise RuntimeError("interrupt")
    assert not hasattr(pipeline.transformer, "_mirai_block_sparse_policy")


def test_agnes_west_native_calibration_lineage_and_runtime_rejections(tmp_path, monkeypatch):
    from dataclasses import replace

    from mirai.core.models.agnes_video.basa import AgnesWestCaptureConsumer
    from mirai.core.models.agnes_video.sampler import _agnes_schedule
    from mirai.core.models.bsa_selectors import fingerprint_west_model
    from mirai.core.training.calibration.west import WestCalibrationRequest, calibrate_native_west
    from mirai.core.training.preview.preview import run_native_denoise_loop

    torch.manual_seed(103)
    pipeline = _agnes_west_pipeline(monkeypatch)
    request = WestCalibrationRequest("positive", "negative", 21, 3, 2., 1, 32, 32, "unipc")
    path = tmp_path / "agnes-west.json"
    result = calibrate_native_west(_agnes_west_session(pipeline), requests=[request],
                                   output_path=path, block_size=2)
    prior = result.prior
    expected_sigmas, _ = _agnes_schedule(3, shift=3., device="cpu")
    assert prior.sigmas == tuple(float(value) for value in expected_sigmas.tolist())
    assert prior.block_size == 2 and prior.grid == (1, 2, 2) and result.observations == 12
    assert set(prior.maps) == {f"{branch}:{layer}:{step}" for branch in ("cond", "uncond")
                               for layer in range(2) for step in range(3)}
    pipeline.configure_sparse_attention(BlockSparsePolicy("hva", density=1., selector="west",
                                                          west_prior_path=str(path)))
    kwargs = dict(pipeline=pipeline, prompt="positive", negative_prompt="negative", cfg_scale=2.,
                  seed=21, step=0, denoise_steps=3, scheduler="unipc", solver_name="unipc",
                  frame_count=1, height=32, width=32, cfg_mode="sequential")
    with pipeline.block_sparse_attention_run(21) as run:
        run_native_denoise_loop(**kwargs, block_sparse_run=run)
        assert run.selector.block_size == 2
        pipeline.options["fps"] = 24
        with pytest.raises(ValueError, match="settings changed"):
            run.west_adapter_guard()
        pipeline.options["fps"] = 30
    assert not run.selector.states and not run.selector.schedule
    with pipeline.block_sparse_attention_run(21) as run:
        with pytest.raises(ValueError, match="geometry"):
            run_native_denoise_loop(**{**kwargs, "height": 64}, block_sparse_run=run)
    with pipeline.block_sparse_attention_run(21) as run:
        with pytest.raises(ValueError, match="schedule"):
            run_native_denoise_loop(**{**kwargs, "denoise_steps": 2}, block_sparse_run=run)
    pipeline.options["fps"] = 24
    with pytest.raises(ValueError, match="fingerprint"):
        with pipeline.block_sparse_attention_run(21):
            pass
    pipeline.options["fps"] = 30
    replace(prior, model_sha256="a" * 64).save(path)
    with pytest.raises(ValueError, match="fingerprint"):
        with pipeline.block_sparse_attention_run(21):
            pass
    replace(prior, model_sha256=fingerprint_west_model(pipeline.transformer)).save(path)
    with pytest.raises(ValueError, match="fingerprint"):
        with pipeline.block_sparse_attention_run(21):
            pass
    legacy_maps = {f"{layer}:{step}": prior.maps[f"cond:{layer}:{step}"]
                   for layer in range(2) for step in range(3)}
    replace(prior, maps=legacy_maps, branches=(), sampler="", geometry=(),
            cfg_scale=None, adapter_sha256="").save(path)
    with pytest.raises(ValueError, match="family or attention topology"):
        with pipeline.block_sparse_attention_run(21):
            pass

    consumer = AgnesWestCaptureConsumer(pipeline)
    pipeline.options.update(audio_guidance_scale=1., guidance_low_scale=1.)
    with pytest.raises(ValueError, match="branch inventory"):
        consumer.calibration_solver(sampler="unipc", steps=4, geometry=(1, 32, 32), cfg_scale=2., device="cpu")
    with pytest.raises(ValueError, match="CFG"):
        consumer.calibration_solver(sampler="unipc", steps=3, geometry=(1, 32, 32), cfg_scale=.5, device="cpu")


def test_agnes_west_incomplete_capture_is_not_published(tmp_path, monkeypatch):
    from mirai.core.models.agnes_video.basa import AgnesWestCaptureRun
    from mirai.core.training.calibration.west import WestCalibrationRequest, calibrate_native_west

    pipeline = _agnes_west_pipeline(monkeypatch)
    original = AgnesWestCaptureRun.observe

    def omit_layer(self, query, key, *, layout, layer):
        if layer != 1:
            original(self, query, key, layout=layout, layer=layer)

    monkeypatch.setattr(AgnesWestCaptureRun, "observe", omit_layer)
    path = tmp_path / "incomplete.json"
    request = WestCalibrationRequest("positive", "negative", 21, 2, 2., 1, 32, 32, "unipc")
    with pytest.raises(ValueError, match="order|incomplete"):
        calibrate_native_west(_agnes_west_session(pipeline), requests=[request], output_path=path, block_size=2)
    assert not path.exists()
    assert not hasattr(pipeline.transformer, "_mirai_block_sparse_run")
    assert all(not hasattr(layer.attention, "_mirai_west_capture_run")
               for layer in pipeline.transformer.block.layers)


def test_agnes_west_modality_adapter_scale_is_in_lineage(monkeypatch):
    from mirai.core.models.agnes_video.basa import AgnesWestCaptureConsumer
    from mirai.core.models.agnes_video.lora import ModalityLoRALinear

    pipeline = _agnes_west_pipeline(monkeypatch)
    attention = pipeline.transformer.block.layers[0].attention
    attention.linear_qkv = ModalityLoRALinear(attention.linear_qkv, rank=2, alpha=2.).eval()
    consumer = AgnesWestCaptureConsumer(pipeline)
    signature, fingerprint = consumer.adapter_signature(), consumer.source_fingerprint()
    attention.linear_qkv.runtime_scale = .5
    assert consumer.adapter_signature() != signature
    assert consumer.source_fingerprint() != fingerprint


@pytest.mark.parametrize("mode", ["ab_sparse", "hva", "spade"])
def test_agnes_native_packed_dense_parity_and_exception_cleanup(mode):
    from mirai.core.models.agnes_video.packing import pack_inputs

    torch.manual_seed(29)
    pipeline = _agnes_sparse_pipeline()
    model = pipeline.transformer
    packed = pack_inputs(torch.randn(2, 1, 1, 4, 4), torch.randn(2, 2, 2), torch.randn(2, 3, 6),
                         audio_lengths=torch.tensor([2, 1]), text_lengths=torch.tensor([3, 2]))
    args = packed.tokens, packed.coordinates, packed.modalities, packed.cu_seqlens
    with torch.inference_mode():
        dense = model(*args)
        pipeline.configure_sparse_attention(BlockSparsePolicy(mode, density=1.0))
        with pytest.raises(ValueError, match="clip-scoped"):
            model(*args)
        with pytest.raises(RuntimeError, match="interrupt"):
            with pipeline.block_sparse_attention_run(17) as run:
                run.begin_branch(0, "cond")
                actual = model(*args)
                run.end_branch()
                changed = packed.tokens.clone()
                changed[int(packed.cu_seqlens[1]):] += 5
                run.begin_branch(1, "cond")
                isolated = model(changed, *args[1:])
                run.end_branch()
                torch.testing.assert_close(actual[:int(packed.cu_seqlens[1])],
                                           isolated[:int(packed.cu_seqlens[1])], rtol=0, atol=0)
                if mode == "hva":
                    assert run.state._states and {state.step for state in run.state._states.values()} == {1}
                raise RuntimeError("interrupt")
        torch.testing.assert_close(actual, dense, rtol=3e-2, atol=3e-2)
    assert not hasattr(model, "_mirai_block_sparse_run")
    assert all(not hasattr(layer.attention, "_mirai_block_sparse_run") for layer in model.block.layers)
    assert not run.state._states and not run.generators and run.branch is None


@pytest.mark.parametrize("mode", ["ab_sparse", "hva", "spade"])
def test_agnes_native_conditioned_preview_scopes_seed_steps_and_branches(mode, monkeypatch):
    from mirai.core.inference.conditioning import PreparedInferenceConditioning
    from mirai.core.training.preview.preview import run_native_denoise_loop

    torch.manual_seed(31)
    pipeline = _agnes_sparse_pipeline()
    pipeline.configure_sparse_attention(BlockSparsePolicy(mode, density=0.5))
    monkeypatch.setattr(pipeline, "preview_latent_geometry", lambda **kwargs: (1, 1, 8, 16))
    prepared = PreparedInferenceConditioning(task="text_to_video",
                                              forward_media={"audio_noise": torch.randn(1, 1, 2)})
    monkeypatch.setattr(pipeline, "prepare_inference_conditioning", lambda *a, **k: prepared)
    context = (torch.randn(1, 3, 6), torch.randn(1, 2, 6))
    visits = []
    with pipeline.block_sparse_attention_run(73) as run:
        original = run.attention

        def capture(query, key, value, *, layout, layer, **kwargs):
            visits.append((run.seed, run.step, run.branch, layer, layout.tokens,
                           query.shape[1], key.shape[1]))
            return original(query, key, value, layout=layout, layer=layer, **kwargs)

        monkeypatch.setattr(run, "attention", capture)
        output, stats = run_native_denoise_loop(
            pipeline=pipeline, prompt="p", negative_prompt="n", cfg_scale=2., seed=73, step=0,
            denoise_steps=2, scheduler="unipc", solver_name="unipc", cfg_mode="sequential",
            frame_count=1, height=32, width=32, encoded_context=context, block_sparse_run=run,
        )
        assert output.video.shape == (1, 1, 8, 16) and output.audio.shape == (1, 2) and stats == []
        assert [(step, branch, layer) for _, step, branch, layer, *_ in visits] == [
            (step, branch, layer) for step in range(2) for branch in ("cond", "uncond") for layer in range(2)]
        assert all(seed == 73 and qheads == 4 and kheads == 2 for seed, _, _, _, _, qheads, kheads in visits)
        assert {tokens for _, _, _, _, tokens, _, _ in visits} == {35, 36}
        if mode == "hva":
            assert {key[0] for key in run.state._states} == {"cond", "uncond"}
    assert not hasattr(pipeline.transformer, "_mirai_block_sparse_run")
    assert not run.state._states and not run.generators and run.branch is None


def test_agnes_sparse_rejects_training_batched_cfg_and_clears_failed_branch(monkeypatch):
    pipeline = _agnes_sparse_pipeline()
    pipeline.configure_sparse_attention(BlockSparsePolicy("hva"))
    kwargs = dict(noise=torch.randn(1, 1, 4, 4), context=torch.randn(1, 3, 6),
                  context_null=torch.randn(1, 2, 6), denoise_steps=2, guidance_scale=2.,
                  generator=torch.Generator().manual_seed(7), solver_name="unipc")
    with pipeline.block_sparse_attention_run(7) as run:
        with pytest.raises(ValueError, match="sequential"):
            pipeline.sample_native_preview(**kwargs, cfg_mode="batched", block_sparse_run=run)
        pipeline.train()
        with pytest.raises(ValueError, match="inference"):
            pipeline.sample_native_preview(**kwargs, block_sparse_run=run)
        pipeline.eval()

        def fail(*args, **kwargs):
            assert (run.step, run.branch) == (0, "cond")
            raise RuntimeError("interrupt")

        monkeypatch.setattr(pipeline.transformer, "forward", fail)
        with pytest.raises(RuntimeError, match="interrupt"):
            pipeline.sample_native_preview(**kwargs, block_sparse_run=run)
        assert run.branch is None and run.step is None
    assert not hasattr(pipeline.transformer, "_mirai_block_sparse_run")
    assert all(not hasattr(layer.attention, "_mirai_block_sparse_run")
               for layer in pipeline.transformer.block.layers)


def test_agnes_sparse_rejects_more_than_1024_packed_tokens():
    from mirai.core.models.agnes_video.packing import pack_inputs

    pipeline = _agnes_sparse_pipeline()
    pipeline.configure_sparse_attention(BlockSparsePolicy("spade"))
    packed = pack_inputs(torch.randn(1, 1, 1, 64, 64), torch.randn(1, 1, 2), torch.randn(1, 1, 6))
    with torch.inference_mode(), pipeline.block_sparse_attention_run(7) as run:
        run.begin_branch(0, "cond")
        with pytest.raises(ValueError, match="1024"):
            pipeline.transformer(packed.tokens, packed.coordinates, packed.modalities, packed.cu_seqlens)
        run.end_branch()


@pytest.mark.parametrize("mode", ["ab_sparse", "hva", "spade"])
@pytest.mark.parametrize("softcap", [-1.0, 1.7])
def test_magi2_binding_dense_parity_and_clip_cleanup(mode, softcap):
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.basa import (
        bind_magi2_block_sparse, bind_magi2_block_sparse_run,
    )

    q, k, v = _inputs(dtype=torch.float64)
    layout = _layout()
    sink = torch.tensor([[0.2, -0.4, 0.1, 0.7]], dtype=q.dtype)
    attention = SimpleNamespace(_mirai_attention_backend=None, sinks=sink,
                                config=SimpleNamespace(attn_softcap=softcap))
    transformer = SimpleNamespace(block=SimpleNamespace(layers=[SimpleNamespace(attention=attention)]))
    bind_magi2_block_sparse(transformer, BlockSparsePolicy(mode, density=1.0, execution_planner="wavealign"))
    with torch.inference_mode():
        with pytest.raises(ValueError, match="clip-scoped"):
            attention._mirai_basa_execute(attention, q[None], k[None], v[None], layout, torch.tensor([23]))
        with pytest.raises(RuntimeError, match="interrupt"):
            with bind_magi2_block_sparse_run(transformer, 42) as run:
                for branch in ("cond", "uncond"):
                    run.begin_branch(0, branch)
                    actual = attention._mirai_basa_execute(
                        attention, q[None], k[None], v[None], layout, torch.tensor([23]))
                    run.end_branch()
                    torch.testing.assert_close(actual, _dense(q, k, v, layout, sink=sink,
                                               softcap=max(softcap, 0.0)), rtol=1e-10, atol=1e-10)
                if mode == "hva":
                    assert {key[0] for key in run.state._states} == {"cond", "uncond"}
                raise RuntimeError("interrupt")
    assert not hasattr(transformer, "_mirai_block_sparse_run")
    assert not hasattr(attention, "_mirai_block_sparse_run")
    assert not run.state._states and not run.generators and run.branch is None


def _magi2_native_schedulers(steps=2):
    from mirai.vendors.magi2_preview.pipeline.sampler import FlowUniPCMultistepScheduler

    video, audio = FlowUniPCMultistepScheduler(), FlowUniPCMultistepScheduler()
    for scheduler in (video, audio):
        scheduler.set_timesteps(steps, device="cpu", shift=3.0)
    return video, audio


def test_magi2_native_preview_passes_scheduler_sigmas_to_selector(monkeypatch):
    from types import SimpleNamespace

    from mirai.core.models.block_sparse_video_attention import BlockSparseRun
    from mirai.core.models.bsa_selectors import SelectorRun
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.vendors.magi2_preview.pipeline import sampler as sampler_module

    run = BlockSparseRun(BlockSparsePolicy("spade", selector="icats"), 4)
    run.selector = SelectorRun("icats", run.clip)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = torch.nn.Identity()
    pipeline.transformer._mirai_block_sparse_policy = run.policy
    pipeline.transformer._mirai_block_sparse_run = run
    pipeline.options = SimpleNamespace(audio_tokens=1)
    pipeline.runtime_config = SimpleNamespace(evaluation_config=SimpleNamespace(
        shift=3., use_cfg_trick=False, cfg_trick_start_frame=0, cfg_trick_value=0.,
        use_dynamic_cfg=False, dynamic_cfg_start_t=0, dynamic_cfg_cutoff_value=0.,
        audio_txt_guidance_scale=1., use_ref_for_uncond=False, use_skimmed_cfg_linear=False,
        skimmed_cfg_scale=0., cfg_rescale=0.))

    class Proxy:
        def __init__(self, config=None):
            self.config = config

    class Sampler:
        def __init__(self, **kwargs):
            pass

        def sample(self, inputs):
            assert run.selector.schedule == tuple(float(s) for s in inputs.video_scheduler.sigmas[:-1])
            assert torch.equal(inputs.video_scheduler.sigmas, inputs.audio_scheduler.sigmas)
            assert len(run.selector.schedule) == len(inputs.video_t_list) == 2
            return inputs.latent, inputs.audio_latent

    pipeline.data_proxy = Proxy()
    monkeypatch.setattr(sampler_module, "Magi2PreviewSampler", Sampler)
    noise = torch.zeros(48, 1, 1, 1)
    output = pipeline.sample_native_preview(
        noise=noise, context=torch.zeros(1, 1, 1), context_null=torch.zeros(1, 1, 1),
        denoise_steps=2, guidance_scale=2., generator=torch.Generator(), block_sparse_run=run)
    torch.testing.assert_close(output, noise)


@pytest.mark.parametrize("selector", ["park", "gsrs", "icats", "mc_sparse", "psa", "eg_sparse"])
def test_magi2_modular_selector_schedule_cfg_layers_and_dense_parity(selector):
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.basa import (
        bind_magi2_block_sparse, bind_magi2_block_sparse_run, configure_magi2_selector_schedule,
    )

    q, k, v = _inputs(dtype=torch.float64)
    layout = _layout()
    sink = torch.tensor([[.2, -.4, .1, .7], [-.3, .5, -.8, .2]], dtype=q.dtype)
    attentions = [SimpleNamespace(_mirai_attention_backend=None, sinks=sink,
                                  config=SimpleNamespace(attn_softcap=1.7)) for _ in range(2)]
    transformer = SimpleNamespace(block=SimpleNamespace(
        layers=[SimpleNamespace(attention=attention) for attention in attentions]))
    bind_magi2_block_sparse(transformer, BlockSparsePolicy("spade", density=1., selector=selector))
    video, audio = _magi2_native_schedulers()
    expected_sigmas = tuple(float(s) for s in video.sigmas[:-1].tolist())
    with torch.inference_mode(), bind_magi2_block_sparse_run(transformer, 3) as run:
        configure_magi2_selector_schedule(run, video, audio, 2)
        assert run.selector.schedule == expected_sigmas
        assert expected_sigmas[1] != float(video.timesteps[1]) / 1000
        with pytest.raises(ValueError, match="set once"):
            configure_magi2_selector_schedule(run, video, audio, 2)
        for step in range(2):
            for branch in ("cond", "uncond"):
                run.begin_branch(step, branch)
                try:
                    for attention in attentions:
                        actual = attention._mirai_basa_execute(
                            attention, q[None], k[None], v[None], layout, torch.tensor([23]))
                        torch.testing.assert_close(actual, _dense(q, k, v, layout, sink=sink, softcap=1.7),
                                                   rtol=1e-10, atol=1e-10)
                finally:
                    run.end_branch()
        assert set(run.selector.states) == {(branch, layer) for branch in ("cond", "uncond")
                                            for layer in (0, 1)}
        run.begin_branch(1, "cond")
        try:
            with pytest.raises(ValueError, match="step did not advance"):
                attentions[0]._mirai_basa_execute(attentions[0], q[None], k[None], v[None],
                                                  layout, torch.tensor([23]))
        finally:
            run.end_branch()
    assert not run.selector.states and not run.selector.schedule
    assert not hasattr(transformer, "_mirai_block_sparse_run")
    assert all(not hasattr(attention, "_mirai_block_sparse_run") for attention in attentions)


def test_magi2_partial_park_gqa_sinks_and_softcap():
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.basa import (
        bind_magi2_block_sparse, bind_magi2_block_sparse_run, configure_magi2_selector_schedule,
    )

    sample = BasaSample(torch.arange(32), torch.arange(32, 34), torch.tensor([32]), (1, 1, 32))
    layout = BasaLayout((sample,), 34)
    q = torch.ones(34, 4, 2)
    k = torch.zeros(34, 2, 2)
    k[:16], k[16:32] = 4., -4.
    v = torch.arange(k.numel(), dtype=q.dtype).reshape_as(k) / 10
    sink = torch.tensor([[.2, -.4, .1, .7], [-.3, .5, -.8, .2]])
    attention = SimpleNamespace(_mirai_attention_backend=None, sinks=sink,
                                config=SimpleNamespace(attn_softcap=1.7))
    transformer = SimpleNamespace(block=SimpleNamespace(layers=[SimpleNamespace(attention=attention)]))
    bind_magi2_block_sparse(transformer, BlockSparsePolicy("spade", density=.5, selector="park"))
    mask = torch.ones(34, 34, dtype=torch.bool)
    mask[:32, 16:32] = False
    video, audio = _magi2_native_schedulers(1)
    with torch.inference_mode(), bind_magi2_block_sparse_run(transformer, 8) as run:
        configure_magi2_selector_schedule(run, video, audio, 1)
        run.begin_branch(0, "cond")
        try:
            actual = attention._mirai_basa_execute(attention, q[None], k[None], v[None],
                                                   layout, torch.tensor([34]))
        finally:
            run.end_branch()
    torch.testing.assert_close(actual, _dense(q, k, v, layout, mask=mask, sink=sink, softcap=1.7))
    assert not torch.allclose(actual, _dense(q, k, v, layout, sink=sink, softcap=1.7))


def test_magi2_selector_rejects_mismatched_or_started_schedules():
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.basa import (
        bind_magi2_block_sparse, bind_magi2_block_sparse_run, configure_magi2_selector_schedule,
    )

    attention = SimpleNamespace(_mirai_attention_backend=None, sinks=torch.zeros(1, 2),
                                config=SimpleNamespace(attn_softcap=1.0))
    transformer = SimpleNamespace(block=SimpleNamespace(layers=[SimpleNamespace(attention=attention)]))
    bind_magi2_block_sparse(transformer, BlockSparsePolicy("spade", selector="icats"))
    with bind_magi2_block_sparse_run(transformer, 1) as run:
        video, audio = _magi2_native_schedulers()
        audio.sigmas[1] *= .9
        with pytest.raises(ValueError, match="schedules must match"):
            configure_magi2_selector_schedule(run, video, audio, 2)
        video, audio = _magi2_native_schedulers()
        audio.sigmas = audio.sigmas.double()
        with pytest.raises(ValueError, match="FP32"):
            configure_magi2_selector_schedule(run, video, audio, 2)
        video, audio = _magi2_native_schedulers()
        audio.set_begin_index(0)
        with pytest.raises(ValueError, match="unstarted"):
            configure_magi2_selector_schedule(run, video, audio, 2)
        video, audio = _magi2_native_schedulers()
        audio.sigmas[-1] = -1
        with pytest.raises(ValueError, match="flow sigmas"):
            configure_magi2_selector_schedule(run, video, audio, 2)
        assert not run.selector.schedule and not run.selector.states


def test_magi2_binding_rejects_bad_geometry_and_parallel_layout():
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.basa import (
        bind_magi2_block_sparse, bind_magi2_block_sparse_run, magi2_basa_layout,
    )

    attention = SimpleNamespace(_mirai_attention_backend=None, sinks=torch.zeros(1, 4),
                                config=SimpleNamespace(attn_softcap=1.0))
    transformer = SimpleNamespace(block=SimpleNamespace(layers=[SimpleNamespace(attention=attention)]))
    bind_magi2_block_sparse(transformer, BlockSparsePolicy("spade"))
    with pytest.raises(ValueError, match="unshared"):
        bind_magi2_block_sparse(transformer, BlockSparsePolicy("spade"))
    with pytest.raises(ValueError, match="rectangular"):
        magi2_basa_layout(torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]]),
                          torch.tensor([0, 0]), torch.tensor([0, 2]))
    q, k, v = _inputs()
    with torch.inference_mode(), bind_magi2_block_sparse_run(transformer, 3) as run:
        run.begin_branch(0, "cond")
        with pytest.raises(ValueError, match="single-device"):
            attention._mirai_basa_execute(attention, q[None], k[None], v[None], _layout(), torch.tensor([12, 11]))
        large = BasaLayout((BasaSample(torch.arange(1025), torch.empty(0, dtype=torch.long),
                                       torch.empty(0, dtype=torch.long), (1, 1, 1025)),), 1025)
        oversized = torch.zeros(1, 1025, 1, 4)
        with pytest.raises(ValueError, match="1024"):
            attention._mirai_basa_execute(attention, oversized, oversized, oversized, large, torch.tensor([1025]))
        run.end_branch()


def test_magi2_spade_mass_budget_keeps_local_window_and_global_conditioning():
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.basa import (
        bind_magi2_block_sparse, bind_magi2_block_sparse_run, magi2_basa_layout,
    )

    coords = torch.tensor([[0, 0, i, 1, 1, 48] for i in range(48)] + [[0, 0, 0, 1, 1, 1]] * 2)
    layout = magi2_basa_layout(coords, torch.tensor([0] * 48 + [1, 2]), torch.tensor([0, 50]))
    q, k = torch.zeros(1, 50, 2, 4), torch.zeros(1, 50, 1, 4)
    v = torch.arange(50.).view(1, 50, 1, 1).expand_as(k).contiguous()
    attention = SimpleNamespace(_mirai_attention_backend=None, sinks=torch.zeros(1, 2),
                                config=SimpleNamespace(attn_softcap=-1.0))
    transformer = SimpleNamespace(block=SimpleNamespace(layers=[SimpleNamespace(attention=attention)]))
    bind_magi2_block_sparse(transformer, BlockSparsePolicy("spade", density=1/3, spade_mass_target=0.1))
    with torch.inference_mode(), bind_magi2_block_sparse_run(transformer, 3) as run:
        run.begin_branch(0, "cond")
        out = attention._mirai_basa_execute(attention, q, k, v, layout, torch.tensor([50]))
        run.end_branch()
    # First two four-token blocks, two global keys and the softmax sink.
    torch.testing.assert_close(out[0], torch.full_like(out[0], (sum(range(8)) + 48 + 49) / 11))


def test_magi2_binding_keeps_audio_and_text_sample_local():
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.basa import (
        bind_magi2_block_sparse, bind_magi2_block_sparse_run, magi2_basa_layout,
    )

    coords = torch.tensor([[0, 0, 0, 1, 1, 2], [0, 0, 1, 1, 1, 2],
                           [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]] * 2)
    layout = magi2_basa_layout(coords, torch.tensor([0, 0, 1, 2] * 2), torch.tensor([0, 4, 8]))
    q, k = torch.zeros(1, 8, 2, 4), torch.zeros(1, 8, 1, 4)
    value = torch.zeros_like(k)
    attention = SimpleNamespace(_mirai_attention_backend=None, sinks=torch.zeros(1, 2),
                                config=SimpleNamespace(attn_softcap=-1.0))
    transformer = SimpleNamespace(block=SimpleNamespace(layers=[SimpleNamespace(attention=attention)]))
    bind_magi2_block_sparse(transformer, BlockSparsePolicy("spade", density=1.0))
    with torch.inference_mode(), bind_magi2_block_sparse_run(transformer, 3) as run:
        run.begin_branch(0, "cond")
        baseline = attention._mirai_basa_execute(attention, q, k, value, layout, torch.tensor([8]))
        changed = value.clone()
        changed[:, 0] = 1.0
        changed[:, 2] = 2.0
        changed[:, 3] = 3.0
        actual = attention._mirai_basa_execute(attention, q, k, changed, layout, torch.tensor([8]))
        run.end_branch()
    assert torch.all(actual[:4] > baseline[:4])
    torch.testing.assert_close(actual[4:], baseline[4:], rtol=0, atol=0)


def test_native_loop_scopes_step_and_cfg_branch_even_on_failure():
    from mirai.core.training.preview.preview import run_native_denoise_loop

    class Run:
        def __init__(self):
            self.current = None
            self.visits = []

        def begin_branch(self, step, branch):
            assert self.current is None
            self.current = (step, branch)
            self.visits.append(self.current)

        def end_branch(self):
            self.current = None

    class Pipeline:
        def __init__(self, run):
            self.model, self.run = torch.nn.Linear(1, 1), run
            self.fail = False

        def get_training_model(self): return self.model
        def load_text_encoder(self, *, device): pass
        def offload_text_encoder(self): pass
        def encode_prompt(self, prompt, *, device): return torch.ones(1, 1, 1, device=device)
        def preview_latent_geometry(self, **kwargs): return (1, 1, 1, 1)
        def resolve_flow_shift_for_latent_shape(self, shape): return 1.0

        def forward(self, sample, timestep, text):
            assert self.run.current is not None
            if self.fail:
                raise RuntimeError("interrupt")
            return sample * 0 + text["t5"].mean()

    run = Run()
    pipeline = Pipeline(run)
    kwargs = dict(pipeline=pipeline, prompt="a", negative_prompt="b", cfg_scale=2,
                  seed=2, step=0, denoise_steps=2, scheduler="euler", solver_name="euler",
                  frame_count=1, height=8, width=8, cfg_mode="sequential", block_sparse_run=run)
    run_native_denoise_loop(**kwargs)
    assert run.visits == [(0, "cond"), (0, "uncond"), (1, "cond"), (1, "uncond")]
    assert run.current is None
    pipeline.fail = True
    with pytest.raises(RuntimeError, match="interrupt"):
        run_native_denoise_loop(**kwargs)
    assert run.current is None


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
def test_cuda_dense_reference_with_lease():
    from pathlib import Path
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        q, k, v = _inputs("cuda", torch.bfloat16)
        layout = _layout("cuda")
        actual = block_sparse_attention(BlockSparseRequest(q, k, layout), v, ABPicker())
        for sample in layout.samples:
            queries = torch.cat((sample.video, sample.global_queries))
            keys = torch.cat((sample.video, sample.global_keys))
            dense = F.scaled_dot_product_attention(q[queries].transpose(0, 1),
                                                  k[keys].repeat_interleave(2, 1).transpose(0, 1),
                                                  v[keys].repeat_interleave(2, 1).transpose(0, 1))
            torch.testing.assert_close(actual[queries], dense.transpose(0, 1), rtol=0.03, atol=0.03)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
@pytest.mark.parametrize("mode", ["ab_sparse", "hva", "spade"])
def test_magi2_cuda_dense_reference_with_lease(mode):
    from pathlib import Path
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.basa import bind_magi2_block_sparse, bind_magi2_block_sparse_run
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path
    from mirai.vendors.magi2_preview.model.magi2_preview import _torch_varlen_attention_with_sink

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        q, k, v = _inputs("cuda", torch.bfloat16)
        original = _layout("cuda")
        samples = tuple(BasaSample(sample.video, sample.global_queries, sample.global_queries, sample.grid)
                        for sample in original.samples)
        layout = BasaLayout(samples, 23)
        sink = torch.tensor([[0.2, -0.4, 0.1, 0.7]], device="cuda")
        attention = SimpleNamespace(_mirai_attention_backend=None, sinks=sink,
                                    config=SimpleNamespace(attn_softcap=1.7))
        transformer = SimpleNamespace(block=SimpleNamespace(layers=[SimpleNamespace(attention=attention)]))
        offsets = torch.tensor([0, 15, 23], dtype=torch.int32, device="cuda")
        with torch.inference_mode():
            expected = _torch_varlen_attention_with_sink(
                q[None], k.repeat_interleave(2, dim=1)[None], v.repeat_interleave(2, dim=1)[None],
                cu_seqlens_q=offsets, cu_seqlens_k=offsets, softcap=1.7, sink=sink)
            bind_magi2_block_sparse(transformer, BlockSparsePolicy(mode, density=1.0))
            with bind_magi2_block_sparse_run(transformer, 3) as run:
                run.begin_branch(0, "cond")
                try:
                    actual = attention._mirai_basa_execute(
                        attention, q[None], k[None], v[None], layout, torch.tensor([23], device="cuda"))
                finally:
                    run.end_branch()
            torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
