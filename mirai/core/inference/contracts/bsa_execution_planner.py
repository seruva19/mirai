"""Behavioral contracts for bounded block-sparse execution planning."""

from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import torch

from mirai.core.models.basa_attention import BasaLayout, BasaSample
from mirai.core.models.block_sparse_video_attention import (
    BlockSparsePlan, BlockSparsePolicy, BlockSparseRequest, _blocks, _global_row, _row, block_sparse_attention,
)
from mirai.core.models.bsa_execution_planner import (
    BSAExecutionPlanner, CalibrationMeasurement, CalibrationProfile, PhysicalSpec, capture_tiled_profile,
    execution_architecture, map_flex_plan, map_physical_plan, tiled_workload_signature,
)


def _case(device="cpu"):
    generator = torch.Generator(device=device).manual_seed(389)
    q = torch.randn(15, 2, 4, device=device, generator=generator)
    k = torch.randn(15, 1, 4, device=device, generator=generator)
    v = torch.randn(15, 1, 4, device=device, generator=generator)
    sample = BasaSample(torch.arange(12, device=device), torch.arange(12, 15, device=device),
                        torch.arange(12, 14, device=device), (2, 3, 2))
    request = BlockSparseRequest(q, k, BasaLayout((sample,), 15), density=.5, clip="clip")
    rows = []
    blocks = _blocks(sample.video, sample.grid, (1, 2, 2))
    for head in range(2):
        for i, block in enumerate(blocks):
            start = 4 * ((i + head) % 2)
            keys = torch.cat((sample.video[start:start + 4], sample.global_keys))
            rows.append(_row(0, head, block, keys))
        rows.extend(_global_row(0, head, sample))
    mask = torch.ones(2, 15, 15, device=device, dtype=torch.bool)
    mask[0, :7, 0] = False
    mask[1, 3:12, 7] = False
    mask[1, 12, 3] = False
    return request, v, BlockSparsePlan(tuple(rows)), mask


def _triton_csr_case(device="cuda", *, head_dim=32):
    generator = torch.Generator(device=device).manual_seed(941)
    query = torch.randn(10, 4, head_dim, device=device, generator=generator)
    key = torch.randn(10, 2, head_dim, device=device, generator=generator)
    value = torch.randn(10, 2, head_dim, device=device, generator=generator)
    samples = (
        BasaSample(torch.tensor([0, 2, 4, 6], device=device), torch.tensor([8], device=device),
                   torch.tensor([8], device=device), (1, 1, 4)),
        BasaSample(torch.tensor([1, 3, 5, 7], device=device), torch.tensor([9], device=device),
                   torch.tensor([9], device=device), (1, 1, 4)),
    )
    request = BlockSparseRequest(query, key, BasaLayout(samples, 10), density=.5, scale=.13,
                                 clip="triton-csr")
    rows = []
    selected_positions = torch.tensor([0, 2], device=device)
    video_weights = torch.tensor([.55, -.25], device=device)
    for sample_index, sample in enumerate(samples):
        selected = sample.video.index_select(0, selected_positions)
        keys = torch.cat((selected, sample.global_keys))
        weights = torch.cat((video_weights, torch.zeros(sample.global_keys.numel(), device=device)))
        for head in range(query.shape[1]):
            rows.append(_row(sample_index, head, sample.video.flip(0), keys, weights))
            rows.extend(_global_row(sample_index, head, sample))
    return request, value, BlockSparsePlan(tuple(reversed(rows)))


def _shape(plan):
    return len(plan.rows), sum(row.queries.numel() for row in plan.rows), sum(row.keys.numel() for row in plan.rows)


def _tiled_planner(request, value, plan, spec, *, attn_mask=None, is_causal=False,
                   sink_logits=None, softcap=0.0, query_chunk=128, latency=1., baseline=2.):
    signature = tiled_workload_signature(request, value, plan, attn_mask=attn_mask, is_causal=is_causal,
                                         sink_logits=sink_logits, softcap=softcap, query_chunk=query_chunk)
    architecture = execution_architecture(request.query.device)
    measurement = CalibrationMeasurement(spec, *_shape(plan), latency, signature, baseline)
    return BSAExecutionPlanner("tessera", architecture,
                               profile=CalibrationProfile(architecture, "torch_tiles", (measurement,)))


def _tiled_select(planner, request, value, plan, *, attn_mask=None, is_causal=False,
                  sink_logits=None, softcap=0.0, query_chunk=128):
    return planner.select_tiles(request, value, plan, attn_mask=attn_mask, is_causal=is_causal,
                                sink_logits=sink_logits, softcap=softcap, query_chunk=query_chunk)


def test_wavealign_asymmetric_head_specific_masks_preserve_results_and_skip_dense():
    request, value, plan, mask = _case()
    planner = BSAExecutionPlanner("wavealign", "cpu", wave_size=2)
    identity = tuple(range(len(plan.rows)))
    order = planner(plan)
    assert sorted(order) == list(identity)
    assert order != identity
    planner.clear()
    assert planner(plan) == order
    original = block_sparse_attention(request, value, lambda _: plan, attn_mask=mask)
    actual = block_sparse_attention(request, value, lambda _: plan, attn_mask=mask, scheduler=planner)
    torch.testing.assert_close(actual, original, rtol=1e-5, atol=1e-5)
    dense_keys = torch.cat((request.layout.samples[0].video, request.layout.samples[0].global_keys))
    dense = BlockSparsePlan(tuple(replace(row, keys=dense_keys, log_weights=torch.zeros_like(dense_keys, dtype=torch.float))
                                  for row in plan.rows))
    assert planner(dense) == identity
    oversized = BlockSparsePlan(plan.rows * 820)
    assert planner(oversized) == tuple(range(len(oversized.rows)))


def test_physical_mapping_preserves_all_edges_and_log_weights_with_partial_tiles():
    _, _, plan, _ = _case()
    physical = map_physical_plan(plan, PhysicalSpec(query_tile=3, key_tile=4, tiles_per_task=2))
    assert sorted(i for task in physical.tasks for i in task.tiles) == list(range(len(physical.tiles)))
    for row_index, row in enumerate(plan.rows):
        expected = {(int(q), int(k)): float(w) for q in row.queries for k, w in zip(row.keys, row.log_weights)}
        actual = {}
        for tile in physical.tiles:
            if tile.row != row_index:
                continue
            for q in row.queries[tile.query_start:tile.query_stop]:
                for k, w in zip(row.keys[tile.key_start:tile.key_stop],
                                row.log_weights[tile.key_start:tile.key_stop]):
                    edge = (int(q), int(k))
                    assert edge not in actual
                    actual[edge] = float(w)
        assert actual == expected
    with pytest.raises(ValueError, match="tile limit"):
        map_physical_plan(plan, PhysicalSpec(query_tile=1, key_tile=1), max_tiles=2)


def test_tessera_selects_only_executor_supported_candidates_and_binds_architecture():
    _, _, plan, _ = _case()
    rows, queries, keys = _shape(plan)
    original, wave = PhysicalSpec(), PhysicalSpec(row_order="wavealign")
    tiled = PhysicalSpec(query_tile=1, key_tile=2, tiles_per_task=3)
    observations = tuple(CalibrationMeasurement(spec, rows, queries, keys, latency)
                         for spec, latency in ((original, 4.), (wave, 2.), (tiled, .01)))
    profile = CalibrationProfile("test-sm90", "eager_rows", observations)
    planner = BSAExecutionPlanner("tessera", "test-sm90", profile=profile, wave_size=2, max_cache=2)
    assert planner.select(plan, (original, tiled, wave)).spec == wave
    physical = planner.select(plan, (original, tiled, wave))
    assert len(physical.tiles) == len(plan.rows) == len(physical.tasks)
    assert planner(plan) == BSAExecutionPlanner("wavealign", "test-sm90", wave_size=2)(plan)
    assert tuple(tile.row for tile in physical.tiles) == planner(plan)
    assert len(planner._cache) == 1
    with pytest.raises(ValueError, match="supported"):
        planner.select(plan, (tiled, PhysicalSpec(tiles_per_task=2)))
    with pytest.raises(ValueError, match="architecture"):
        BSAExecutionPlanner("tessera", "test-sm80", profile=profile)
    incomplete = CalibrationProfile("test-sm90", "eager_rows", (observations[1],))
    assert BSAExecutionPlanner("tessera", "test-sm90", profile=incomplete).select(plan, (original, wave)).spec == original
    with pytest.raises(ValueError, match="profile"):
        CalibrationProfile("test-sm90", "eager_rows", observations * 34)


def test_profile_file_schema_and_limits(tmp_path):
    path = tmp_path / "profile.json"
    data = {"version": 1, "architecture": "cpu", "executor": "eager_rows", "measurements": [{
        "spec": {"query_tile": None, "key_tile": None, "tiles_per_task": 1, "row_order": "original"},
        "rows": 1, "queries": 2, "keys": 3, "latency_ms": 1.0,
    }]}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert CalibrationProfile.load(str(path)).measurements[0].spec == PhysicalSpec()
    data["measurements"][0]["latency_ms"] = float("nan")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="measurement"):
        CalibrationProfile.load(str(path))
    path.write_text("x" * 65537, encoding="utf-8")
    with pytest.raises(ValueError, match="64 KiB"):
        CalibrationProfile.load(str(path))


def _weighted_reordered_plan(request, plan):
    rows = []
    for row in plan.rows:
        sample = request.layout.samples[row.sample]
        if bool(torch.isin(row.queries, sample.global_queries).any()):
            weights = row.log_weights
        else:
            weights = torch.arange(row.keys.numel(), device=row.keys.device, dtype=torch.float32) * .17
            weights = weights.masked_fill(torch.isin(row.keys, sample.global_keys), 0)
        rows.append(replace(row, queries=row.queries.flip(0), keys=row.keys.flip(0), log_weights=weights.flip(0)))
    return BlockSparsePlan(tuple(rows))


@pytest.mark.parametrize("mask_kind,causal,use_sink,softcap", [
    ("none", False, False, 0.), ("bool", True, True, 1.7), ("additive", False, False, .9),
    ("additive_mixed", False, True, .9),
])
def test_tiled_weighted_gqa_outputs_loss_and_gradients(mask_kind, causal, use_sink, softcap):
    original, value, plan, bool_mask = _case()
    plan = _weighted_reordered_plan(original, plan)
    mask = None
    if mask_kind == "bool":
        mask = bool_mask
        mask[:, 4, :] = False
    elif mask_kind in {"additive", "additive_mixed"}:
        mask = torch.zeros(15, 15, dtype=torch.float64)
        mask[:, 2] = -1.3
        mask[4, :] = -torch.inf
    dtype = torch.float32 if mask_kind == "additive_mixed" else torch.float64
    inputs = tuple(t.to(dtype) for t in (original.query, original.key, value))

    def run(tiled):
        q, k, v = (tensor.detach().clone().requires_grad_() for tensor in inputs)
        request = replace(original, query=q, key=k, scale=.37)
        sink = torch.tensor([[.2, -.4], [-.7, .3]], dtype=q.dtype, requires_grad=True) if use_sink else None
        options = dict(attn_mask=mask, is_causal=causal, sink_logits=sink, softcap=softcap, query_chunk=3)
        planner = _tiled_planner(request, v, plan, PhysicalSpec(2, 2, 2, "wavealign"), **options) if tiled else None
        output = block_sparse_attention(request, v, lambda _: plan, scheduler=planner, **options)
        if tiled:
            physical = _tiled_select(planner, request, v, plan, **options)
            assert len(physical.tasks) < len(physical.tiles)
        loss = output.square().mean() + (output * torch.linspace(-.3, .7, output.numel()).reshape_as(output)).sum()
        tensors = (q, k, v, sink) if sink is not None else (q, k, v)
        gradients = torch.autograd.grad(loss, tensors)
        return output, loss, gradients

    reference, reference_loss, reference_grads = run(False)
    actual, actual_loss, actual_grads = run(True)
    tolerance = 1e-5 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(actual, reference, rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(actual_loss, reference_loss, rtol=tolerance, atol=tolerance)
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        assert bool(torch.isfinite(actual_grad).all())
        torch.testing.assert_close(actual_grad, reference_grad, rtol=10 * tolerance, atol=tolerance)


@pytest.mark.parametrize("spec", [PhysicalSpec(2, 2, 2), PhysicalSpec(3, 3, 3), PhysicalSpec(2, 2, 1)])
def test_tiled_task_coalescing_preserves_ragged_scores_and_gradients(spec, monkeypatch):
    import mirai.core.models.bsa_execution_planner as execution

    original, value, plan, _ = _case()
    plan = _weighted_reordered_plan(original, plan)
    inputs = tuple(t.to(torch.float64) for t in (original.query, original.key, value))
    score_calls = []
    score = execution._block_sparse_scores

    def counted(request, row, queries, keys, weights, **options):
        score_calls.append((row, queries, keys))
        return score(request, row, queries, keys, weights, **options)

    def run(tiled):
        q, k, v = (tensor.detach().clone().requires_grad_() for tensor in inputs)
        request = replace(original, query=q, key=k, scale=.37)
        rows = tuple(replace(row, log_weights=row.log_weights.detach().clone().requires_grad_()) for row in plan.rows)
        selected = BlockSparsePlan(rows)
        mask = torch.zeros(15, 15, dtype=q.dtype)
        mask[:, 2] = -1.3
        mask[4, :] = -torch.inf
        mask.requires_grad_()
        sink = torch.tensor([[.2, -.4], [-.7, .3]], dtype=q.dtype, requires_grad=True)
        options = dict(attn_mask=mask, is_causal=True, sink_logits=sink, softcap=.9, query_chunk=3)
        planner = _tiled_planner(request, v, selected, spec, **options) if tiled else None
        physical = _tiled_select(planner, request, v, selected, **options) if tiled else None
        output = block_sparse_attention(request, v, lambda _: selected, scheduler=planner, **options)
        loss = output.square().sum()
        gradients = torch.autograd.grad(loss, (q, k, v, mask, sink, *(row.log_weights for row in rows)))
        return output, loss, gradients, selected, physical

    expected, expected_loss, expected_grads, _, _ = run(False)
    monkeypatch.setattr(execution, "_block_sparse_scores", counted)
    actual, actual_loss, actual_grads, selected, physical = run(True)
    assert len(score_calls) == len(physical.tasks)
    assert len(physical.tasks) > 1
    if spec.tiles_per_task > 1:
        assert any(len(task.tiles) > 1 for task in physical.tasks)
        assert any(len(task.tiles) < spec.tiles_per_task for task in physical.tasks)
    for (row, queries, keys), task in zip(score_calls, physical.tasks):
        first, last = (physical.tiles[task.tiles[index]] for index in (0, -1))
        assert row is selected.rows[first.row]
        assert torch.equal(queries, row.queries[first.query_start:first.query_stop])
        assert torch.equal(keys, row.keys[first.key_start:last.key_stop])
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-10, atol=1e-10)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert bool(torch.isfinite(actual_grad).all())
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)


def test_tiled_task_workspace_splits_groups_and_preserves_single_tile_fallback(monkeypatch):
    import mirai.core.models.bsa_execution_planner as execution

    request, value, plan, mask = _case()
    spec = PhysicalSpec(2, 2, 3)
    options = dict(attn_mask=mask, is_causal=True, sink_logits=None, softcap=.7, query_chunk=3)
    planner = _tiled_planner(request, value, plan, spec, **options)
    physical = _tiled_select(planner, request, value, plan, **options)
    expected = block_sparse_attention(request, value, lambda _: plan, **options)
    score_calls = []
    score = execution._block_sparse_scores

    def counted(request, row, queries, keys, weights, **kwargs):
        score_calls.append((queries.numel(), keys.numel()))
        return score(request, row, queries, keys, weights, **kwargs)

    monkeypatch.setattr(execution, "_block_sparse_scores", counted)
    budget = execution._coalesced_workspace_bytes(2, 4, value, mask, torch.float32)
    monkeypatch.setattr(execution, "_MAX_COALESCED_WORKSPACE_BYTES", budget)
    actual = block_sparse_attention(request, value, lambda _: plan, scheduler=planner, **options)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert len(physical.tasks) < len(score_calls) < len(physical.tiles)
    assert all(execution._coalesced_workspace_bytes(q, k, value, mask, torch.float32) <= budget
               for q, k in score_calls if k > spec.key_tile)
    score_calls.clear()
    monkeypatch.setattr(execution, "_MAX_COALESCED_WORKSPACE_BYTES", 0)
    actual = block_sparse_attention(request, value, lambda _: plan, scheduler=planner, **options)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert len(score_calls) == len(physical.tiles)


def test_tiled_task_noncontiguous_and_unbounded_tiles_use_ordered_fallback(monkeypatch):
    import mirai.core.models.bsa_execution_planner as execution

    request, value, plan, _ = _case()
    physical = map_physical_plan(plan, PhysicalSpec(2, 2, 3))
    first = physical.tasks[0]
    assert len(first.tiles) == 3
    tasks = (replace(first, tiles=(first.tiles[0], first.tiles[2], first.tiles[1])), *physical.tasks[1:])
    reordered = replace(physical, tasks=tasks)
    unbounded = replace(reordered, spec=PhysicalSpec(tiles_per_task=3))
    score_calls = []
    score = execution._block_sparse_scores

    def counted(request, row, queries, keys, weights, **options):
        score_calls.append(keys.clone())
        return score(request, row, queries, keys, weights, **options)

    monkeypatch.setattr(execution, "_block_sparse_scores", counted)
    options = dict(attn_mask=None, is_causal=False, sink_logits=None, softcap=0.)
    expected = execution._execute_physical(request, value, plan, unbounded, **options)
    assert len(score_calls) == len(physical.tiles)
    score_calls.clear()
    actual = execution._execute_physical(request, value, plan, reordered, **options)
    row = plan.rows[physical.tiles[first.tiles[0]].row]
    for keys, index in zip(score_calls[:3], tasks[0].tiles):
        tile = physical.tiles[index]
        assert torch.equal(keys, row.keys[tile.key_start:tile.key_stop])
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_tiled_executor_revision_invalidates_previous_measurements():
    import hashlib
    import mirai.core.models.bsa_execution_planner as execution

    request, value, plan, _ = _case()
    logical, _ = execution._logical_signature(plan)
    device_type = request.query.device.type
    previous_details = (
        logical, execution._tensor_signature(request.query), execution._tensor_signature(request.key),
        execution._tensor_signature(value), None, None, request.scale, False, 0., 128,
        torch.is_grad_enabled(), torch.is_inference_mode_enabled(), torch.is_autocast_enabled(device_type),
        str(torch.get_autocast_dtype(device_type)), torch.get_float32_matmul_precision(),
        torch.are_deterministic_algorithms_enabled(), torch.get_num_threads(), torch.get_num_interop_threads(),
        torch.__version__, torch.version.cuda,
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    )
    previous = hashlib.sha256(repr(previous_details).encode("ascii")).hexdigest()
    current = tiled_workload_signature(request, value, plan)
    assert current != previous
    measurement = CalibrationMeasurement(PhysicalSpec(2, 2, 2), *_shape(plan), 1., previous, 2.)
    planner = BSAExecutionPlanner("tessera", "cpu", profile=CalibrationProfile("cpu", "torch_tiles", (measurement,)))
    assert _tiled_select(planner, request, value, plan) is None
    planner.profile = CalibrationProfile("cpu", "torch_tiles", (replace(measurement, signature=current),))
    assert _tiled_select(planner, request, value, plan) is not None


@pytest.mark.parametrize("use_sink", [False, True])
def test_tiled_extreme_logits_empty_tiles_and_all_masked_gradients(use_sink):
    original, value, plan, _ = _case()
    mask = torch.full((15, 15), -torch.inf)
    mask[0, 2:4] = torch.tensor([-1000., -1001.])

    def run(tiled):
        q, k, v = (tensor.detach().clone().requires_grad_() for tensor in (original.query, original.key, value))
        request = replace(original, query=q, key=k)
        sink = torch.full((1, 2), -1200., requires_grad=True) if use_sink else None
        options = dict(attn_mask=mask, sink_logits=sink, query_chunk=3)
        planner = _tiled_planner(request, v, plan, PhysicalSpec(2, 2, 2), **options) if tiled else None
        output = block_sparse_attention(request, v, lambda _: plan, scheduler=planner, **options)
        loss = output.square().sum()
        inputs = (q, k, v, sink) if sink is not None else (q, k, v)
        return output, loss, torch.autograd.grad(loss, inputs)

    expected, expected_loss, expected_grads = run(False)
    actual, actual_loss, actual_grads = run(True)
    assert torch.equal(actual[1], torch.zeros_like(actual[1]))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-5)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert bool(torch.isfinite(actual_grad).all())
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-5)


def test_tiled_attention_preserves_adapter_gradients():
    from mirai.core.models.adapters.lora import LoRALinear

    original, _, plan, mask = _case()
    generator = torch.Generator().manual_seed(74)
    features = torch.randn(15, 4, generator=generator)
    adapters = torch.nn.ModuleList([LoRALinear(torch.nn.Linear(4, width), rank=2, alpha=2.)
                                    for width in (8, 4, 4)])
    with torch.no_grad():
        for module in adapters:
            module.lora_b.normal_(generator=generator)
    copied = deepcopy(adapters)

    def run(modules, tiled):
        q = modules[0](features).reshape(15, 2, 4)
        k = modules[1](features).reshape(15, 1, 4)
        value = modules[2](features).reshape(15, 1, 4)
        request = replace(original, query=q, key=k)
        planner = _tiled_planner(request, value, plan, PhysicalSpec(2, 2, 3), attn_mask=mask) if tiled else None
        output = block_sparse_attention(request, value, lambda _: plan, attn_mask=mask, scheduler=planner)
        loss = output.square().mean()
        parameters = tuple(parameter for module in modules for parameter in (module.lora_a, module.lora_b))
        return output, loss, torch.autograd.grad(loss, parameters)

    expected, expected_loss, expected_grads = run(adapters, False)
    actual, actual_loss, actual_grads = run(copied, True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-5, atol=1e-5)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert bool(torch.isfinite(actual_grad).all())
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-5)


def test_tiled_profile_requires_matching_connectivity_and_a_faster_candidate(tmp_path, monkeypatch):
    request, value, plan, _ = _case()
    spec = PhysicalSpec(2, 3, 2)
    planner = _tiled_planner(request, value, plan, spec)
    first = _tiled_select(planner, request, value, plan)
    assert first is _tiled_select(planner, request, value, plan)
    assert len(planner._physical_cache) == 1
    different = BlockSparsePlan((replace(plan.rows[0], queries=plan.rows[0].queries.flip(0)), *plan.rows[1:]))
    assert _shape(different) == _shape(plan)
    assert _tiled_select(planner, request, value, different) is None
    assert _tiled_select(planner, request, value, plan, is_causal=True) is None
    slow = _tiled_planner(request, value, plan, spec, latency=3., baseline=2.)
    assert _tiled_select(slow, request, value, plan) is None
    path = tmp_path / "tiled.json"
    planner.profile.save(str(path))
    assert CalibrationProfile.load(str(path)) == planner.profile
    with pytest.raises(FileExistsError):
        planner.profile.save(str(path))
    with pytest.raises(ValueError, match="Tiled profiles"):
        CalibrationProfile("cpu", "torch_tiles", (CalibrationMeasurement(spec, *_shape(plan), 1.),))
    import mirai.core.models.bsa_execution_planner as execution

    def unexpected(*args, **kwargs):
        raise AssertionError("physical execution was not selected")

    monkeypatch.setattr(execution, "_execute_physical", unexpected)
    baseline = block_sparse_attention(request, value, lambda _: different)
    fallback = block_sparse_attention(request, value, lambda _: different, scheduler=planner)
    torch.testing.assert_close(fallback, baseline, rtol=0, atol=0)
    assert torch.equal(block_sparse_attention(request, value, lambda _: plan),
                       block_sparse_attention(request, value, lambda _: plan, scheduler=slow))
    planner.clear()
    assert not planner._physical_cache and not planner._cache


def test_capture_profile_uses_exact_operations_and_rejects_context_changes(tmp_path):
    request, value, plan, _ = _case()
    specs = (PhysicalSpec(2, 3, 2), PhysicalSpec(3, 2, 1, "wavealign"))
    results = iter((5., 3., 4.))
    outputs = []

    def measure(operation):
        outputs.append(operation())
        return next(results)

    profile = capture_tiled_profile(request, value, plan, specs, measure, query_chunk=4)
    assert [item.baseline_ms for item in profile.measurements] == [5., 5.]
    assert [item.latency_ms for item in profile.measurements] == [3., 4.]
    torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-5, atol=1e-5)
    planner = BSAExecutionPlanner("tessera", "cpu", profile=profile)
    assert _tiled_select(planner, request, value, plan, query_chunk=4).spec == specs[0]
    path = tmp_path / "capture.json"
    profile.save(str(path))
    assert CalibrationProfile.load(str(path)) == profile
    with pytest.raises(ValueError, match="execute"):
        capture_tiled_profile(request, value, plan, specs, lambda _: 1.)

    def change_context(operation):
        with torch.no_grad():
            operation()
        return 1.

    with pytest.raises(ValueError, match="did not match"):
        capture_tiled_profile(request, value, plan, specs, change_context)


def test_tiled_plan_cache_is_bounded_and_profile_scoped():
    request, value, plan, _ = _case()
    variants = [plan]
    for index in (0, 1):
        rows = list(plan.rows)
        rows[index] = replace(rows[index], queries=rows[index].queries.flip(0))
        variants.append(BlockSparsePlan(tuple(rows)))
    spec = PhysicalSpec(2, 3, 2)
    measurements = tuple(CalibrationMeasurement(spec, *_shape(item), 1.,
                                                tiled_workload_signature(request, value, item), 2.)
                         for item in variants)
    profile = CalibrationProfile("cpu", "torch_tiles", measurements)
    planner = BSAExecutionPlanner("tessera", "cpu", profile=profile, max_cache=2)
    first = _tiled_select(planner, request, value, variants[0])
    _tiled_select(planner, request, value, variants[1])
    _tiled_select(planner, request, value, variants[2])
    assert len(planner._physical_cache) == 2
    reloaded = _tiled_select(planner, request, value, variants[0])
    assert reloaded is not first
    planner.profile = CalibrationProfile("cpu", "torch_tiles", (replace(measurements[0], baseline_ms=3.),))
    assert _tiled_select(planner, request, value, variants[0]) is not reloaded
    assert len(planner._physical_cache) == 2


def test_config_planner_gate():
    from mirai.config.schema import ConfigError, TrainingConfig

    assert TrainingConfig.from_dict({}).inference.bsa_execution_planner == "off"
    cfg = TrainingConfig.from_dict({"inference": {"sparse_attention_mode": "spade",
                                                   "bsa_execution_planner": "wavealign"}})
    assert cfg.inference.bsa_execution_planner == "wavealign"
    flex = TrainingConfig.from_dict({"inference": {"sparse_attention_mode": "spade",
                                                    "bsa_execution_planner": "flex"}})
    assert flex.inference.bsa_execution_planner == "flex"
    for inference in ({"bsa_execution_planner": "wavealign"},
                      {"bsa_execution_planner": "flex"},
                      {"sparse_attention_mode": "hva", "bsa_execution_planner": "bad"},
                      {"sparse_attention_mode": "hva", "bsa_execution_planner": "flex",
                       "bsa_execution_profile_path": "profile.json"},
                      {"sparse_attention_mode": "hva", "bsa_execution_planner": "wavealign",
                       "bsa_execution_profile_path": "profile.json"},
                      {"sparse_attention_mode": "hva", "bsa_execution_planner": "tessera",
                       "bsa_execution_profile_path": "\tprofile.json"}):
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict({"inference": inference})


def test_triton_csr_config_is_explicit_default_off_and_requires_builtin_selection():
    from mirai.config.schema import ConfigError, TrainingConfig

    assert TrainingConfig.from_dict({}).inference.bsa_execution_planner == "off"
    enabled = TrainingConfig.from_dict({"inference": {
        "sparse_attention_mode": "spade",
        "bsa_execution_planner": "triton_csr",
    }})
    assert enabled.inference.bsa_execution_planner == "triton_csr"
    for inference in (
        {"bsa_execution_planner": "triton_csr"},
        {"sparse_attention_mode": "spade", "sparse_attention_selector": "psa",
         "bsa_execution_planner": "triton_csr"},
        {"sparse_attention_mode": "hva", "bsa_execution_planner": "triton_csr",
         "bsa_execution_profile_path": "profile.json"},
    ):
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict({"inference": inference})


def test_triton_csr_requires_cuda_without_eager_fallback(monkeypatch):
    request, value, plan, _ = _case()
    planner = BSAExecutionPlanner("triton_csr", execution_architecture(request.query.device))

    def fallback(*_args, **_kwargs):
        pytest.fail("Triton CSR must not fall back to row scheduling.")

    monkeypatch.setattr(BSAExecutionPlanner, "__call__", fallback)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        block_sparse_attention(request, value, lambda _: plan, scheduler=planner)


def test_triton_csr_builtin_ab_failure_restores_rng(monkeypatch):
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    request, value, _, _ = _case()
    run = BlockSparseRun(BlockSparsePolicy("ab_sparse", density=.5, execution_planner="triton_csr"), 17)
    run.begin_branch(0, "cond")
    generator_key = ("cond", 0, str(request.query.device))
    run.generators[generator_key] = torch.Generator(device=request.query.device).manual_seed(7)
    generator_before = run.generators[generator_key].get_state().clone()

    def fail_launch(*_args, **_kwargs):
        raise RuntimeError("fake Triton CSR launch failure")

    monkeypatch.setattr(BSAExecutionPlanner, "execute_tiles", fail_launch)
    with pytest.raises(RuntimeError, match="fake Triton CSR launch failure"):
        run.attention(request.query, request.key, value, layout=request.layout, layer=0)
    assert torch.equal(run.generators[generator_key].get_state(), generator_before)
    assert run.state._states == {}


def test_triton_csr_builtin_hva_failure_restores_state(monkeypatch):
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    request, value, _, _ = _case()
    run = BlockSparseRun(BlockSparsePolicy("hva", execution_planner="triton_csr"), 17)
    run.begin_branch(0, "cond")
    state_before = run.state._states.copy()

    def fail_launch(*_args, **_kwargs):
        raise RuntimeError("fake Triton CSR launch failure")

    monkeypatch.setattr(BSAExecutionPlanner, "execute_tiles", fail_launch)
    with pytest.raises(RuntimeError, match="fake Triton CSR launch failure"):
        run.attention(request.query, request.key, value, layout=request.layout, layer=0)
    assert run.state._states == state_before


def test_triton_csr_large_builtin_preflight_admits_bounded_selectors(monkeypatch):
    import mirai.core.models.bsa_execution_planner as planner
    from mirai.core.models.block_sparse_video_attention import _admit_triton_csr_selector

    request, _, _ = _large_flex_case()
    monkeypatch.setattr(planner, "_require_triton_csr_device", lambda _device: None)
    for mode in ("ab_sparse", "hva", "spade"):
        _admit_triton_csr_selector(request, mode)


def test_triton_csr_large_capacity_rejects_before_validation_or_scheduler(monkeypatch):
    import mirai.core.models.bsa_execution_planner as planner
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    tokens = 8193
    query = torch.empty((tokens, 1, 16), device="meta")
    video = torch.empty((tokens,), dtype=torch.long, device="meta")
    empty = torch.empty((0,), dtype=torch.long, device="meta")
    sample = BasaSample(video, empty, empty, (1, 1, tokens))
    layout = BasaLayout((sample,), tokens)
    run = BlockSparseRun(BlockSparsePolicy("spade", execution_planner="triton_csr"), 1)
    run.begin_branch(0, "cond")
    marker = object()
    run.state._states[("uncond", 0)] = marker
    monkeypatch.setattr(BlockSparseRequest, "validate",
                        lambda *_: pytest.fail("layout validation preceded CSR admission"))
    monkeypatch.setattr(planner, "execution_architecture",
                        lambda *_: pytest.fail("scheduler initialized before CSR admission"))

    with pytest.raises(ValueError, match="Triton CSR selector exceeds its bounded"):
        run.attention(query, query, query, layout=layout, layer=0)
    assert run.scheduler is None
    assert run.state._states == {("uncond", 0): marker}
    assert not run.generators


def test_triton_csr_large_hva_merge_work_rejects_before_state_update(monkeypatch):
    import mirai.core.models.bsa_execution_planner as planner
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    tokens = 1025
    query = torch.empty((tokens, 1, 16), device="meta")
    video = torch.empty((1024,), dtype=torch.long, device="meta")
    global_token = torch.empty((1,), dtype=torch.long, device="meta")
    sample = BasaSample(video, global_token, global_token, (1, 16, 64))
    layout = BasaLayout((sample,), tokens)
    run = BlockSparseRun(BlockSparsePolicy("hva", execution_planner="triton_csr"), 1)
    run.begin_branch(0, "cond")
    marker = object()
    run.state._states[("uncond", 0)] = marker
    monkeypatch.setattr(BlockSparseRequest, "validate",
                        lambda *_: pytest.fail("layout validation preceded CSR admission"))
    monkeypatch.setattr(planner, "execution_architecture",
                        lambda *_: pytest.fail("scheduler initialized before HVA merge admission"))

    with pytest.raises(ValueError, match="Triton CSR selector exceeds its bounded"):
        run.attention(query, query, query, layout=layout, layer=0)
    assert run.scheduler is None
    assert run.state._states == {("uncond", 0): marker}


def test_triton_csr_large_backend_rejects_before_selector_state_or_validation(monkeypatch):
    import mirai.core.models.bsa_execution_planner as planner
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    request, value, _ = _large_flex_case()
    run = BlockSparseRun(BlockSparsePolicy("ab_sparse", density=.4, execution_planner="triton_csr"), 3)
    run.begin_branch(0, "cond")
    marker = object()
    run.state._states[("uncond", 0)] = marker
    monkeypatch.setattr(BlockSparseRequest, "validate",
                        lambda *_: pytest.fail("CPU rejection followed layout allocation"))
    monkeypatch.setattr(planner, "execution_architecture",
                        lambda *_: pytest.fail("scheduler initialized before CUDA validation"))

    with pytest.raises(ValueError, match="requires a CUDA device"):
        run.attention(request.query, request.key, value, layout=request.layout, layer=0)
    assert run.scheduler is None
    assert run.state._states == {("uncond", 0): marker}
    assert not run.generators


def test_triton_csr_large_plan_rejects_before_plan_validation_allocation(monkeypatch):
    import mirai.core.models.bsa_execution_planner as planner
    import mirai.core.models.block_sparse_video_attention as attention

    request, value, plan = _large_flex_case()
    oversized = BlockSparsePlan(plan.rows * 500)
    monkeypatch.setattr(planner, "_require_triton_csr_device", lambda _device: None)
    monkeypatch.setattr(attention, "_validate_plan",
                        lambda *_: pytest.fail("plan validation allocated before CSR capacity check"))
    with pytest.raises(ValueError, match="Triton CSR shape or metadata limits"):
        block_sparse_attention(request, value, lambda _: oversized,
                               scheduler=BSAExecutionPlanner("triton_csr", "cpu"))


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
def test_cuda_triton_csr_missing_runtime_fails_closed_with_lease(monkeypatch):
    import sys
    from mirai.core.models import bsa_csr_triton
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0), torch.no_grad():
        if torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("Triton CSR attention requires CUDA SM80 or newer")
        request, value, plan = _triton_csr_case("cuda")
        planner = BSAExecutionPlanner("triton_csr", execution_architecture(request.query.device))
        bsa_csr_triton._triton_kernel.cache_clear()
        monkeypatch.setitem(sys.modules, "triton", None)

        def fallback(*_args, **_kwargs):
            pytest.fail("Unavailable Triton runtime must not fall back to eager attention.")

        monkeypatch.setattr(BSAExecutionPlanner, "__call__", fallback)
        with pytest.raises(RuntimeError, match="requires Triton"):
            block_sparse_attention(request, value, lambda _: plan, scheduler=planner)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
@pytest.mark.parametrize("head_dim", [16, 32, 64, 128, 256])
def test_cuda_triton_csr_supported_head_dimensions_with_lease(head_dim):
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0), torch.no_grad():
        if torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("Triton CSR attention requires CUDA SM80 or newer")
        request, value, plan = _triton_csr_case("cuda", head_dim=head_dim)
        assert request.query.shape[0] * request.query.shape[1] <= 1_048_576
        assert len(plan.rows) <= 8192
        assert sum(row.keys.numel() for row in plan.rows) <= 1_048_576
        assert any(bool((row.log_weights != 0).any()) for row in plan.rows)
        planner = BSAExecutionPlanner("triton_csr", execution_architecture(request.query.device))
        expected = block_sparse_attention(request, value, lambda _: plan)
        actual = block_sparse_attention(request, value, lambda _: plan, scheduler=planner)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
@pytest.mark.parametrize("mask_kind,is_causal,use_sink,softcap", [
    ("none", False, False, 0.0),
    ("boolean", True, True, 1.3),
    ("additive", False, True, 0.8),
    ("all_masked", True, False, 1.1),
])
def test_cuda_triton_csr_mask_causal_softcap_sink_parity_with_lease(
        mask_kind, is_causal, use_sink, softcap):
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0), torch.no_grad():
        if torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("Triton CSR attention requires CUDA SM80 or newer")
        request, value, plan = _triton_csr_case("cuda")
        mask = None
        if mask_kind == "boolean":
            backing = torch.ones((4, 10, 20), dtype=torch.bool, device="cuda")
            mask = backing[..., ::2]
            mask[0, 0, :] = False
            mask[2, :, 1::3] = False
        elif mask_kind == "additive":
            backing = torch.zeros((4, 10, 20), dtype=torch.float32, device="cuda")
            mask = backing[..., ::2]
            mask[..., 1] = -0.45
            mask[1, 3, :] = float("-inf")
            mask[3, :, 7] = -1.2
        elif mask_kind == "all_masked":
            backing = torch.zeros((4, 10, 20), dtype=torch.bool, device="cuda")
            mask = backing[..., ::2]
        if mask is not None:
            assert mask.shape == (4, 10, 10)
            assert not mask.is_contiguous()
        sink = (torch.tensor([[-.7, .2, 1.1, -.4], [.3, .8, -.2, .5]], device="cuda")
                if use_sink else None)
        options = dict(attn_mask=mask, is_causal=is_causal, sink_logits=sink, softcap=softcap)
        planner = BSAExecutionPlanner("triton_csr", execution_architecture(request.query.device))
        expected = block_sparse_attention(request, value, lambda _: plan, **options)
        actual = block_sparse_attention(request, value, lambda _: plan, scheduler=planner, **options)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
        if mask_kind == "all_masked":
            assert torch.equal(actual, torch.zeros_like(actual))
        if use_sink:
            without_sink = block_sparse_attention(
                request, value, lambda _: plan, **{**options, "sink_logits": None})
            assert not torch.allclose(actual, without_sink, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
@pytest.mark.parametrize("mode", ["ab_sparse", "hva", "spade"])
def test_cuda_triton_csr_large_builtin_parity_with_lease(mode, monkeypatch):
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0), torch.no_grad():
        if torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("Triton CSR attention requires CUDA SM80 or newer")
        request, _, _ = _large_flex_case("cuda", torch.bfloat16)
        generator = torch.Generator(device="cuda").manual_seed(417)
        query = torch.randn(request.query.shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        key = torch.randn(request.key.shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        value = torch.randn(request.key.shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        request = replace(request, query=query, key=key)
        sink = torch.tensor([[.2, -.3], [-.8, .7]], device="cuda")
        run = BlockSparseRun(BlockSparsePolicy(mode, density=.4, execution_planner="triton_csr"), 41)
        selected = []
        execute = BSAExecutionPlanner.execute_tiles

        def capture(self, selected_request, selected_value, plan, **kwargs):
            selected.append((selected_request, plan))
            return execute(self, selected_request, selected_value, plan, **kwargs)

        monkeypatch.setattr(BSAExecutionPlanner, "execute_tiles", capture)
        run.begin_branch(0, "cond")
        actual = run.attention(query, key, value, layout=request.layout, layer=0,
                               sink_logits=sink, softcap=.8)
        run.end_branch()
        selected_request, plan = selected[-1]
        expected = block_sparse_attention(selected_request, value, lambda _: plan,
                                          sink_logits=sink, softcap=.8)
        torch.testing.assert_close(actual, expected, rtol=.03, atol=.03)

        mask = torch.ones((2, request.layout.tokens, request.layout.tokens), dtype=torch.bool, device="cuda")
        mask[0, :, 7::11] = False
        mask[1, :, 5::13] = False
        options = dict(attn_mask=mask, is_causal=True, sink_logits=sink, softcap=.8)
        expected = block_sparse_attention(selected_request, value, lambda _: plan, **options)
        actual = block_sparse_attention(selected_request, value, lambda _: plan,
                                        scheduler=run.scheduler, **options)
        torch.testing.assert_close(actual, expected, rtol=.03, atol=.03)
        run.clear()


@pytest.mark.parametrize("selector", [False, True])
def test_lingbot_passes_scheduler_to_both_normal_branches(selector, monkeypatch):
    from mirai.core.models.bsa_selectors import SelectorRun
    from mirai.core.models.lingbot_video.basa import LingBotBlockSparseRun

    request, value, _, _ = _case()
    calls = []
    original = BSAExecutionPlanner.__call__

    def observe(self, plan):
        calls.append(plan)
        return original(self, plan)

    monkeypatch.setattr(BSAExecutionPlanner, "__call__", observe)

    def execute(mode):
        run = LingBotBlockSparseRun(BlockSparsePolicy("spade", density=.5, execution_planner=mode), 41)
        if selector:
            run.selector = SelectorRun("psa", run.clip, block_size=2)
            run.selector.configure_schedule((1.,))
        run.begin_branch(0, "cond")
        return run.attention(request.query, request.key, value, layout=request.layout, layer=0)

    baseline = execute("off")
    assert not calls
    candidate = execute("wavealign")
    assert calls
    torch.testing.assert_close(candidate, baseline, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("selector", [False, True])
def test_lingbot_uses_matching_tiled_profile_for_native_and_modular_selection(selector, tmp_path, monkeypatch):
    import mirai.core.models.bsa_execution_planner as execution
    from mirai.core.models.block_sparse_video_attention import SPADEPicker
    from mirai.core.models.bsa_selectors import SelectorRun
    from mirai.core.models.lingbot_video.basa import LingBotBlockSparseRun

    request, value, _, _ = _case()
    request = replace(request, clip="probe")
    if selector:
        picker = SelectorRun("psa", request.clip, block_size=2)
        picker.configure_schedule((1.,))
        plan, _ = picker._plan(request, value, None)
    else:
        plan = SPADEPicker()(request)
    profile = _tiled_planner(request, value, plan, PhysicalSpec(2, 3, 2)).profile
    path = tmp_path / "native-profile.json"
    profile.save(str(path))
    calls = []
    original = execution._execute_physical

    def observe(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(execution, "_execute_physical", observe)

    def run(mode):
        policy = BlockSparsePolicy("spade", density=.5, execution_planner=mode,
                                   execution_profile_path=str(path) if mode == "tessera" else "")
        session = LingBotBlockSparseRun(policy, 41)
        if selector:
            session.selector = SelectorRun("psa", session.clip, block_size=2)
            session.selector.configure_schedule((1.,))
        session.begin_branch(0, "cond")
        output = session.attention(request.query, request.key, value, layout=request.layout, layer=0)
        if mode == "off":
            assert session.scheduler is None
        return output

    expected = run("off")
    assert not calls
    actual = run("tessera")
    assert calls
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
def test_cuda_scheduler_parity_with_lease():
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        request, value, plan, mask = _case("cuda")
        baseline = block_sparse_attention(request, value, lambda _: plan, attn_mask=mask)
        actual = block_sparse_attention(request, value, lambda _: plan, attn_mask=mask,
                                        scheduler=BSAExecutionPlanner("wavealign", "cuda-test", wave_size=2))
        torch.testing.assert_close(actual, baseline, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
def test_cuda_tiled_attention_gradients_with_lease():
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        original, value, plan, mask = _case("cuda")
        plan = _weighted_reordered_plan(original, plan)

        def run(tiled):
            q, k, v = (tensor.detach().to(torch.bfloat16).requires_grad_()
                       for tensor in (original.query, original.key, value))
            request = replace(original, query=q, key=k)
            sink = torch.tensor([[.2, -.3]], device=q.device, dtype=q.dtype, requires_grad=True)
            options = dict(attn_mask=mask, is_causal=True, sink_logits=sink, softcap=1.2, query_chunk=3)
            planner = _tiled_planner(request, v, plan, PhysicalSpec(2, 2, 2, "wavealign"), **options) if tiled else None
            output = block_sparse_attention(request, v, lambda _: plan, scheduler=planner, **options)
            loss = output.float().square().mean()
            return output, loss, torch.autograd.grad(loss, (q, k, v, sink))

        expected, expected_loss, expected_grads = run(False)
        actual, actual_loss, actual_grads = run(True)
        torch.testing.assert_close(actual, expected, rtol=.03, atol=.03)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=.03, atol=.03)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            assert bool(torch.isfinite(actual_grad).all())
            torch.testing.assert_close(actual_grad, expected_grad, rtol=.03, atol=.03)


def _flex_case(device="cpu", dtype=torch.float32):
    generator = torch.Generator(device=device).manual_seed(518)
    q = torch.randn(300, 2, 32, device=device, dtype=dtype, generator=generator)
    k = torch.randn(300, 1, 32, device=device, dtype=dtype, generator=generator)
    value = torch.randn(300, 1, 32, device=device, dtype=dtype, generator=generator)
    samples = tuple(BasaSample(torch.arange(start, start + 144, device=device),
                               torch.arange(start + 144, start + 150, device=device),
                               torch.arange(start + 144, start + 149, device=device), (3, 6, 8))
                    for start in (0, 150))
    request = BlockSparseRequest(q, k, BasaLayout(samples, 300), density=.35, scale=.13, clip="flex")
    rows = []
    for sample_index, sample in enumerate(samples):
        for head in range(2):
            for index, queries in enumerate(sample.video.split(36)):
                start = (29 * index + 37 * head) % 113
                selected = sample.video[start:start + 32].flip(0)
                keys = torch.cat((selected, sample.global_keys))
                weights = torch.cat((torch.linspace(.1, 1.3, 32, device=device),
                                     torch.zeros(sample.global_keys.numel(), device=device)))
                rows.append(_row(sample_index, head, queries.flip(0), keys, weights))
            rows.extend(_global_row(sample_index, head, sample))
    return request, value, BlockSparsePlan(tuple(reversed(rows)))


def _flex_full_tile_case(device="cpu", dtype=torch.float32, tokens=256):
    generator = torch.Generator(device=device).manual_seed(613)
    q = torch.randn(tokens, 2, 16, device=device, dtype=dtype, generator=generator)
    k = torch.randn(tokens, 1, 16, device=device, dtype=dtype, generator=generator)
    value = torch.randn(tokens, 1, 16, device=device, dtype=dtype, generator=generator)
    video = torch.arange(tokens, device=device)
    empty = torch.empty(0, dtype=torch.long, device=device)
    sample = BasaSample(video, empty, empty, (1, 1, tokens))
    request = BlockSparseRequest(q, k, BasaLayout((sample,), tokens), density=.35, scale=.13, clip="flex")
    rows = []
    for head in range(2):
        if tokens == 256:
            row_keys = torch.arange(256, device=device)
            rows.append(_row(0, head, torch.arange(0, 64, device=device), row_keys,
                             torch.linspace(-.2, .2, 256, device=device)))
            mixed_keys = torch.cat((torch.arange(0, 128, device=device),
                                    torch.arange(128, 160, device=device)))
            rows.append(_row(0, head, torch.arange(64, 128, device=device), mixed_keys,
                             torch.linspace(-.15, .15, mixed_keys.numel(), device=device)))
            key_block = torch.arange(128, 256, device=device)
            rows.append(_row(0, head, key_block, key_block,
                             torch.linspace(-.1, .1, key_block.numel(), device=device)))
        elif tokens == 260:
            first = torch.arange(0, 128, device=device)
            middle = torch.arange(128, 256, device=device)
            edge = torch.arange(256, 260, device=device)
            rows.append(_row(0, head, first, first))
            rows.append(_row(0, head, middle, torch.arange(128, 260, device=device)))
            rows.append(_row(0, head, edge, edge))
        else:
            raise ValueError("The Flex full-tile contract fixture supports 256 or 260 tokens.")
    return request, value, BlockSparsePlan(tuple(rows))


def test_flex_plan_preserves_row_membership_weights_and_block_unions():
    request, _, plan = _flex_case()
    mapped = map_flex_plan(request, plan)
    assert mapped.query_rows.shape == (2, 300)
    assert mapped.kv_indices.shape == (1, 2, 3, 3)
    assert bool((mapped.kv_num_blocks < 3).any())
    for index, row in enumerate(plan.rows):
        assert bool((mapped.query_rows[row.head, row.queries] == index).all())
        begin, end = int(mapped.offsets[index]), int(mapped.offsets[index + 1])
        actual = dict(zip(mapped.keys[begin:end].tolist(), mapped.weights[begin:end].tolist()))
        expected = dict(zip(row.keys.tolist(), row.log_weights.tolist()))
        assert actual == expected
        for query in row.queries.tolist():
            block = query // 128
            count = int(mapped.kv_num_blocks[0, row.head, block])
            present = set(mapped.kv_indices[0, row.head, block, :count].tolist())
            assert {key // 128 for key in expected} <= present
    for head in range(2):
        for query_block in range(3):
            expected = {int(key) // 128 for row in plan.rows if row.head == head
                        and any(int(q) // 128 == query_block for q in row.queries)
                        for key in row.keys}
            count = int(mapped.kv_num_blocks[0, head, query_block])
            assert set(mapped.kv_indices[0, head, query_block, :count].tolist()) == expected


def test_flex_mapper_classifies_full_tiles_by_intersection_and_keeps_mixed_tiles_partial():
    request, _, plan = _flex_full_tile_case()
    default = map_flex_plan(request, plan)
    mapped = map_flex_plan(request, plan, classify_full_blocks=True)
    assert default.full_kv_num_blocks is None
    assert default.full_kv_indices is None
    for head in range(2):
        partial_q0 = int(mapped.kv_num_blocks[0, head, 0])
        full_q0 = int(mapped.full_kv_num_blocks[0, head, 0])
        assert mapped.kv_indices[0, head, 0, :partial_q0].tolist() == [1]
        assert mapped.full_kv_indices[0, head, 0, :full_q0].tolist() == [0]
        assert set(mapped.kv_indices[0, head, 0, :partial_q0].tolist()).isdisjoint(
            mapped.full_kv_indices[0, head, 0, :full_q0].tolist())
        assert int(mapped.kv_num_blocks[0, head, 1]) == 0
        assert mapped.full_kv_indices[0, head, 1, :int(mapped.full_kv_num_blocks[0, head, 1])].tolist() == [1]
        assert int(default.kv_num_blocks[0, head, 0]) == 2
        assert int(default.kv_num_blocks[0, head, 1]) == 1


def test_flex_mapper_excludes_truncated_query_and_key_tiles_from_full_metadata():
    request, _, plan = _flex_full_tile_case(tokens=260)
    mapped = map_flex_plan(request, plan, classify_full_blocks=True)
    for head in range(2):
        assert mapped.full_kv_indices[0, head, 0, :int(mapped.full_kv_num_blocks[0, head, 0])].tolist() == [0]
        assert mapped.full_kv_indices[0, head, 1, :int(mapped.full_kv_num_blocks[0, head, 1])].tolist() == [1]
        assert mapped.kv_indices[0, head, 1, :int(mapped.kv_num_blocks[0, head, 1])].tolist() == [2]
        assert int(mapped.full_kv_num_blocks[0, head, 2]) == 0
        assert mapped.kv_indices[0, head, 2, :int(mapped.kv_num_blocks[0, head, 2])].tolist() == [2]


def test_flex_full_block_metadata_is_disabled_for_boolean_masks_and_causality():
    from mirai.core.models.bsa_execution_planner import _flex_full_block_metadata_enabled

    request, _, _ = _flex_full_tile_case()
    assert _flex_full_block_metadata_enabled(request, attn_mask=None, is_causal=False)
    assert _flex_full_block_metadata_enabled(
        request, attn_mask=torch.zeros((256, 256)), is_causal=False)
    assert not _flex_full_block_metadata_enabled(
        request, attn_mask=torch.ones((256, 256), dtype=torch.bool), is_causal=False)
    assert not _flex_full_block_metadata_enabled(request, attn_mask=None, is_causal=True)

    video = torch.arange(64)
    empty = torch.empty(0, dtype=torch.long)
    small = replace(request, query=request.query[:64], layout=BasaLayout(
        (BasaSample(video, empty, empty, (1, 1, 64)),), 64))
    assert not _flex_full_block_metadata_enabled(small, attn_mask=None, is_causal=False)

    from mirai.core.models.bsa_execution_planner import _flex_shape_capacity
    wide_video = torch.arange(65_536)
    wide_empty = torch.empty(0, dtype=torch.long)
    wide_sample = BasaSample(wide_video, wide_empty, wide_empty, (1, 1, 65_536))
    wide_query = torch.empty(1, 1, 16).expand(65_536, 1, 16)
    wide_key = torch.empty(1, 1, 16).expand(65_536, 1, 16)
    over_budget = BlockSparseRequest(wide_query, wide_key, BasaLayout((wide_sample,), 65_536), density=.35)
    with pytest.raises(ValueError, match="metadata capacity"):
        _flex_shape_capacity(over_budget, include_full_blocks=True)
    assert not _flex_full_block_metadata_enabled(over_budget, attn_mask=None, is_causal=False)


def test_flex_modifiers_apply_exact_selection_softcap_correction_and_masks():
    from mirai.core.models.bsa_execution_planner import _flex_modifiers

    request, _, plan = _flex_case()
    physical = map_flex_plan(request, plan)
    keys = torch.arange(300)
    scores = torch.full((300,), .6)
    masks, modify = _flex_modifiers(physical, device=torch.device("cpu"), tokens=300,
                                    attn_mask=None, is_causal=False, softcap=1.3)
    for row in plan.rows:
        for query in (int(row.queries[0]), int(row.queries[-1])):
            queries = torch.full_like(keys, query)
            assert torch.equal(masks(None, row.head, queries, keys), torch.isin(keys, row.keys))
            expected = 1.3 * torch.tanh(scores[row.keys] / 1.3) + row.log_weights
            torch.testing.assert_close(modify(scores, None, row.head, queries, keys)[row.keys], expected)
    row = plan.rows[-1]
    query = int(row.queries[0])
    queries = torch.full_like(keys, query)
    boolean = torch.ones((2, 300, 300), dtype=torch.bool)
    boolean[row.head, query, row.keys[0]] = False
    masks, _ = _flex_modifiers(physical, device=torch.device("cpu"), tokens=300,
                               attn_mask=boolean, is_causal=True, softcap=0.)
    expected_mask = torch.isin(keys, row.keys) & (keys <= query) & boolean[row.head, query]
    assert torch.equal(masks(None, row.head, queries, keys), expected_mask)
    additive = torch.zeros((1, 300, 300))
    additive[0, query, row.keys] = -.7
    _, modify = _flex_modifiers(physical, device=torch.device("cpu"), tokens=300,
                                attn_mask=additive, is_causal=False, softcap=0.)
    torch.testing.assert_close(modify(scores, None, row.head, queries, keys)[row.keys],
                               scores[row.keys] + row.log_weights - .7)


def test_flex_execution_rejects_cpu_and_oversized_metadata_without_fallback():
    request, value, plan = _flex_case()
    scheduler = BSAExecutionPlanner("flex", "cpu")
    with pytest.raises(ValueError, match="requires a CUDA"):
        block_sparse_attention(request, value, lambda _: plan, scheduler=scheduler)
    with pytest.raises(ValueError, match="metadata capacity"):
        map_flex_plan(request, BlockSparsePlan(plan.rows * 600))
    with pytest.raises(RuntimeError, match="cannot fall back"):
        scheduler(plan)


def _large_flex_case(device="cpu", dtype=torch.float32):
    tokens = 1032
    q = torch.zeros(tokens, 2, 16, device=device, dtype=dtype)
    k = torch.zeros(tokens, 1, 16, device=device, dtype=dtype)
    value = torch.zeros_like(k)
    samples = tuple(BasaSample(torch.arange(start, start + 512, device=device),
                               torch.arange(start + 512, start + 516, device=device),
                               torch.arange(start + 512, start + 515, device=device), (1, 16, 32))
                    for start in (0, 516))
    request = BlockSparseRequest(q, k, BasaLayout(samples, tokens), density=.4, clip="flex")
    rows = []
    for sample_index, sample in enumerate(samples):
        for head in range(2):
            for index, queries in enumerate(sample.video.split(128)):
                selected = sample.video[index * 32:index * 32 + 32].flip(0)
                keys = torch.cat((selected, sample.global_keys))
                weights = torch.cat((torch.linspace(.1, 1.1, 32, device=device),
                                     torch.zeros(sample.global_keys.numel(), device=device)))
                rows.append(_row(sample_index, head, queries, keys, weights))
            rows.extend(_global_row(sample_index, head, sample))
    return request, value, BlockSparsePlan(tuple(rows))


def _large_psa_case(video_tokens=1024, *, density=.0001, device="cpu", dtype=torch.float32,
                    global_query=True):
    global_count = int(global_query)
    tokens = video_tokens + global_count
    query = torch.zeros(tokens, 1, 16, device=device, dtype=dtype)
    key = torch.zeros_like(query)
    video = torch.arange(video_tokens, device=device)
    globals_ = (torch.tensor([video_tokens], dtype=torch.long, device=device)
                if global_query else torch.empty(0, dtype=torch.long, device=device))
    sample = BasaSample(video, globals_, globals_, (1, 1, video_tokens))
    request = BlockSparseRequest(query, key, BasaLayout((sample,), tokens), density=density, clip="psa")
    return request, torch.zeros_like(key)


def test_flex_large_metadata_preserves_segments_and_weighted_rows():
    from mirai.core.models.block_sparse_video_attention import _admit_flex_selector

    request, _, plan = _large_flex_case()
    for mode in ("ab_sparse", "hva", "spade"):
        _admit_flex_selector(request, mode)
    mapped = map_flex_plan(request, plan)
    assert mapped.query_rows.shape == (2, 1032)
    assert mapped.kv_indices.shape == (1, 2, 9, 9)
    for index, row in enumerate(plan.rows):
        assert bool((mapped.query_rows[row.head, row.queries] == index).all())
        start, end = int(mapped.offsets[index]), int(mapped.offsets[index + 1])
        assert dict(zip(mapped.keys[start:end].tolist(), mapped.weights[start:end].tolist())) == dict(
            zip(row.keys.tolist(), row.log_weights.tolist()))
        sample = request.layout.samples[row.sample]
        assert bool(torch.isin(mapped.keys[start:end], torch.cat((sample.video, sample.global_keys))).all())


def test_flex_hva_preflight_counts_native_kv_head_clustering(monkeypatch):
    import mirai.core.models.bsa_execution_planner as planner
    from mirai.core.models.block_sparse_video_attention import _admit_flex_selector

    tokens = 16
    video = torch.arange(tokens)
    empty = torch.empty(0, dtype=torch.long)
    sample = BasaSample(video, empty, empty, (1, 1, tokens))
    request = BlockSparseRequest(torch.zeros(tokens, 4, 16), torch.zeros(tokens, 2, 16),
                                 BasaLayout((sample,), tokens), clip="flex")
    monkeypatch.setattr(planner, "_MAX_FLEX_BUILD_WORK", 448)
    _admit_flex_selector(request, "hva")
    monkeypatch.setattr(planner, "_MAX_FLEX_BUILD_WORK", 447)
    with pytest.raises(ValueError, match="build work capacity"):
        _admit_flex_selector(request, "hva")


def test_flex_capacity_rejects_before_validation_or_mapping_allocation(monkeypatch):
    import mirai.core.models.block_sparse_video_attention as attention
    from mirai.core.models.bsa_execution_planner import _flex_plan_capacity, _flex_shape_capacity

    request, value, plan = _large_flex_case()
    row = replace(plan.rows[0], queries=torch.zeros(1, dtype=torch.long).expand(1_048_577))
    oversized = BlockSparsePlan((row,))
    monkeypatch.setattr(attention, "_validate_plan", lambda *_: pytest.fail("allocated validation before admission"))
    with pytest.raises(ValueError, match="metadata capacity"):
        block_sparse_attention(request, value, lambda _: oversized, scheduler=BSAExecutionPlanner("flex", "cpu"))
    with pytest.raises(ValueError, match="metadata capacity"):
        map_flex_plan(request, oversized)
    with pytest.raises(ValueError, match="metadata capacity"):
        map_flex_plan(request, BlockSparsePlan(plan.rows * 600))
    with pytest.raises(ValueError, match="metadata capacity"):
        _flex_shape_capacity(replace(request, layout=BasaLayout((), 65_537)))
    expanded = torch.zeros(1, 1, 16).expand(32_768, 1, 16)
    wide_request = replace(request, query=expanded, layout=BasaLayout((), 32_768))
    indices = torch.zeros(1024, dtype=torch.long)
    wide_row = replace(plan.rows[0], queries=indices, keys=indices, log_weights=indices.float())
    with pytest.raises(ValueError, match="metadata build work"):
        _flex_plan_capacity(wide_request, BlockSparsePlan((wide_row,) * 1024))


def test_large_run_rejects_eager_modular_and_custom_executors():
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    request, value, _ = _large_flex_case()
    for planner in ("off", "wavealign"):
        run = BlockSparseRun(BlockSparsePolicy("spade", execution_planner=planner), 1)
        run.begin_branch(0, "cond")
        with pytest.raises(ValueError, match="1024"):
            run.attention(request.query, request.key, value, layout=request.layout, layer=0)
    run = BlockSparseRun(BlockSparsePolicy("spade", execution_planner="flex"), 1)
    run.selector = object()
    run.begin_branch(0, "cond")
    with pytest.raises(ValueError, match="1024"):
        run.attention(request.query, request.key, value, layout=request.layout, layer=0)
    run.selector = None
    run.scheduler, run.scheduler_device = object(), request.query.device
    with pytest.raises(ValueError, match="supported built-in executor"):
        run.attention(request.query, request.key, value, layout=request.layout, layer=0)


@pytest.mark.parametrize("selector,planner", [("park", "flex"), ("psa", "off"), ("psa", "wavealign")])
def test_large_modular_selectors_keep_the_1024_token_limit(selector, planner):
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun
    from mirai.core.models.bsa_selectors import SelectorRun

    request, value = _large_psa_case()
    run = BlockSparseRun(
        BlockSparsePolicy("spade", density=request.density, selector=selector, execution_planner=planner), 1)
    run.selector = SelectorRun(selector, run.clip)
    run.selector.configure_schedule((1.,))
    run.begin_branch(0, "cond")
    with pytest.raises(ValueError, match="1024"):
        run.attention(request.query, request.key, value, layout=request.layout, layer=0)
    assert run.scheduler is None


def test_large_psa_capacity_preflight_precedes_scheduler_or_selector_state(monkeypatch):
    import mirai.core.models.bsa_selectors as selectors
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun
    from mirai.core.models.bsa_selectors import SelectorRun

    request, value = _large_psa_case(8193, global_query=False)
    run = BlockSparseRun(
        BlockSparsePolicy("spade", density=request.density, selector="psa", execution_planner="flex"), 1)
    run.selector = SelectorRun("psa", run.clip)
    run.selector.configure_schedule((1.,))
    run.begin_branch(0, "cond")
    block_state = object()
    selector_state = {"signature": "retained", "step": 0}
    run.state._states[("uncond", 0)] = block_state
    run.selector.states[("uncond", 0)] = selector_state
    monkeypatch.setattr(selectors, "_periodic_axis_counts",
                        lambda *_: pytest.fail("periodic construction preceded row admission"))
    import mirai.core.models.bsa_execution_planner as planner
    monkeypatch.setattr(planner, "execution_architecture",
                        lambda *_: pytest.fail("scheduler initialized before PSA admission"))

    with pytest.raises(ValueError, match="metadata capacity"):
        run.attention(request.query, request.key, value, layout=request.layout, layer=0)
    assert run.scheduler is None
    assert run.state._states == {("uncond", 0): block_state}
    assert run.selector.states == {("uncond", 0): selector_state}


def test_large_psa_flex_execution_failure_keeps_clip_branch_state(monkeypatch):
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun
    from mirai.core.models.bsa_selectors import SelectorRun

    request, value = _large_psa_case()
    run = BlockSparseRun(
        BlockSparsePolicy("spade", density=request.density, selector="psa", execution_planner="flex"), 3)
    run.selector = SelectorRun("psa", run.clip)
    run.selector.configure_schedule((1.,))
    run.begin_branch(0, "cond")
    block_state = object()
    selector_state = {"signature": "retained", "step": 0}
    run.state._states[("uncond", 0)] = block_state
    run.selector.states[("uncond", 0)] = selector_state

    def fail(*_args, **_kwargs):
        raise ValueError("planned execution failure")

    monkeypatch.setattr(BSAExecutionPlanner, "execute_tiles", fail)
    with pytest.raises(ValueError, match="planned execution failure"):
        run.attention(request.query, request.key, value, layout=request.layout, layer=0)
    assert type(run.scheduler) is BSAExecutionPlanner and run.scheduler.mode == "flex"
    assert not run.scheduler._cache and not run.scheduler._physical_cache
    assert run.state._states == {("uncond", 0): block_state}
    assert run.selector.states == {("uncond", 0): selector_state}


def test_flex_hva_token_center_admission_rejects_before_state_update():
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun

    tokens = 4097
    q = torch.zeros(tokens, 1, 16)
    empty = torch.empty(0, dtype=torch.long)
    sample = BasaSample(torch.arange(tokens), empty, empty, (1, 1, tokens))
    request = BlockSparseRequest(q, q, BasaLayout((sample,), tokens), clip="flex")
    run = BlockSparseRun(BlockSparsePolicy("hva", execution_planner="flex"), 1)
    run.begin_branch(0, "cond")
    marker = object()
    run.state._states[("uncond", 0)] = marker
    with pytest.raises(ValueError, match="token-center capacity"):
        run.attention(q, q, q, layout=request.layout, layer=0)
    assert run.state._states == {("uncond", 0): marker}
    assert not run.generators


@pytest.mark.parametrize("mode", ["ab_sparse", "hva"])
@pytest.mark.parametrize("stage", ["capacity", "execution"])
def test_flex_large_failure_restores_branch_state_and_rng(monkeypatch, mode, stage):
    from mirai.core.models.block_sparse_video_attention import ABPicker, BlockSparseRun, HVAPicker

    request, value, plan = _large_flex_case()
    run = BlockSparseRun(BlockSparsePolicy(mode, density=.4, execution_planner="flex"), 17)
    run.begin_branch(0, "cond")
    marker = object()
    run.state._states[("uncond", 0)] = marker
    generator_key = ("cond", 0, "cpu")
    run.generators[generator_key] = torch.Generator().manual_seed(7)
    generator_before = run.generators[generator_key].get_state().clone()
    if stage == "capacity":
        oversized = torch.zeros(1, dtype=torch.long).expand(1_048_577)
        plan = BlockSparsePlan((replace(plan.rows[0], queries=oversized),))

    def fake_ab(self, _request):
        torch.rand((), generator=self.generator)
        return plan

    def fake_hva(self, _request):
        self.state._states[("cond", 0)] = object()
        return plan

    def fail(*_args, **_kwargs):
        raise ValueError("planned execution failure")

    monkeypatch.setattr(ABPicker, "__call__", fake_ab)
    monkeypatch.setattr(HVAPicker, "__call__", fake_hva)
    monkeypatch.setattr(BSAExecutionPlanner, "execute_tiles", fail)
    with pytest.raises(ValueError, match="metadata capacity|planned execution failure"):
        run.attention(request.query, request.key, value, layout=request.layout, layer=0)
    assert run.state._states == {("uncond", 0): marker}
    assert torch.equal(run.generators[generator_key].get_state(), generator_before)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_kind", ["none", "boolean", "additive", "fully_masked"])
def test_cuda_flex_weighted_plan_parity_with_lease(dtype, mask_kind):
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0), torch.no_grad():
        request, value, plan = _flex_case("cuda", dtype)
        mask = None
        if mask_kind in ("boolean", "fully_masked"):
            mask = torch.ones((2, 300, 300), dtype=torch.bool, device="cuda")
            mask[0, :, 7::11] = False
            mask[1, 25:70, 30:65] = False
            mask[0, 11] = False
        elif mask_kind == "additive":
            mask = torch.zeros((2, 300, 300), dtype=torch.float32, device="cuda")
            mask[0, :, 7::11] = -1.7
            mask[1, 25:70, 30:65] = float("-inf")
            mask[0, 11] = float("-inf")
        sink = None if mask_kind == "fully_masked" else torch.tensor(
            [[-.7, .2], [1.1, -.4], [.3, .8]], device="cuda")
        options = dict(attn_mask=mask, is_causal=True, sink_logits=sink, softcap=1.3)
        expected = block_sparse_attention(request, value, lambda _: plan, **options)
        actual = block_sparse_attention(request, value, lambda _: plan,
                                        scheduler=BSAExecutionPlanner("flex", "cuda-test"), **options)
        tolerance = .03 if dtype == torch.bfloat16 else .001
        assert bool(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        if mask_kind in ("boolean", "additive", "fully_masked"):
            assert torch.count_nonzero(actual[11, 0]) == 0


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
def test_cuda_flex_full_tile_metadata_matches_reference_with_lease():
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0), torch.no_grad():
        request, value, plan = _flex_full_tile_case("cuda", torch.bfloat16)
        mapped = map_flex_plan(request, plan, classify_full_blocks=True)
        assert int(mapped.full_kv_num_blocks.sum()) > 0
        additive = torch.zeros((2, 256, 256), dtype=torch.float32, device="cuda")
        additive[0, :64, :128] = -.3
        additive[0, :128, 128:] = -.2
        additive[1, 128:, 128:] = -.25
        additive[1, 64:128, 128:160] = -.4
        options = dict(attn_mask=additive, softcap=.8)
        expected = block_sparse_attention(request, value, lambda _: plan, **options)
        actual = block_sparse_attention(request, value, lambda _: plan,
                                        scheduler=BSAExecutionPlanner("flex", "cuda-test"), **options)
        torch.testing.assert_close(actual, expected, rtol=.03, atol=.03)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
@pytest.mark.parametrize("selector", ["ab_sparse", "hva", "spade"])
def test_cuda_flex_selector_plan_parity_with_lease(selector):
    from mirai.core.models.block_sparse_video_attention import ABPicker, HVAPicker, HVAState, SPADEPicker
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0), torch.no_grad():
        request, value, _ = _flex_case("cuda", torch.bfloat16)
        pickers = {
            "ab_sparse": ABPicker(query_block=64, key_block=8, clusters=2, offset=.37),
            "hva": HVAPicker(HVAState("flex", max_entries=64, max_tokens=2000), block=(1, 3, 4),
                             query_tile=32, key_tile=32),
            "spade": SPADEPicker(candidates=((1, 3, 4), (1, 2, 6))),
        }
        plan = pickers[selector](request)
        sink = torch.tensor([[.2, -.3], [-.8, .7]], device="cuda")
        options = dict(sink_logits=sink, softcap=.8)
        expected = block_sparse_attention(request, value, lambda _: plan, **options)
        actual = block_sparse_attention(request, value, lambda _: plan,
                                        scheduler=BSAExecutionPlanner("flex", "cuda-test"), **options)
        torch.testing.assert_close(actual, expected, rtol=.03, atol=.03)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
@pytest.mark.parametrize("mode", ["ab_sparse", "hva", "spade"])
def test_cuda_flex_large_builtin_run_parity_with_lease(monkeypatch, mode):
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0), torch.no_grad():
        request, _, _ = _large_flex_case("cuda", torch.bfloat16)
        generator = torch.Generator(device="cuda").manual_seed(411)
        q = torch.randn(request.query.shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        k = torch.randn(request.key.shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        value = torch.randn(request.key.shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        sink = torch.tensor([[.2, -.3], [-.8, .7]], device="cuda")
        run = BlockSparseRun(BlockSparsePolicy(mode, density=.4, execution_planner="flex"), 41)
        captured = []
        execute = BSAExecutionPlanner.execute_tiles

        def capture(self, selected_request, selected_value, plan, **kwargs):
            captured.append((selected_request, plan))
            return execute(self, selected_request, selected_value, plan, **kwargs)

        monkeypatch.setattr(BSAExecutionPlanner, "execute_tiles", capture)
        for step, branch in ((0, "cond"), (0, "uncond"), (1, "cond")):
            run.begin_branch(step, branch)
            actual = run.attention(q, k, value, layout=request.layout, layer=0, sink_logits=sink, softcap=.8)
            run.end_branch()
            selected_request, plan = captured[-1]
            expected = block_sparse_attention(selected_request, value, lambda _, plan=plan: plan,
                                              sink_logits=sink, softcap=.8)
            torch.testing.assert_close(actual, expected, rtol=.03, atol=.03)
        if mode == "hva":
            assert run.state._states[("cond", 0, 0, 0, "q")].step == 1
            assert run.state._states[("uncond", 0, 0, 0, "q")].step == 0
        if mode == "ab_sparse":
            assert any(bool((row.log_weights != 0).any()) for row in plan.rows)
            mask = torch.ones((1032, 1032), dtype=torch.bool, device="cuda")
            mask[:, 7::11] = False
            options = dict(attn_mask=mask, is_causal=True, sink_logits=sink, softcap=.8)
            expected = block_sparse_attention(selected_request, value, lambda _: plan, **options)
            actual = block_sparse_attention(selected_request, value, lambda _: plan,
                                            scheduler=run.scheduler, **options)
            torch.testing.assert_close(actual, expected, rtol=.03, atol=.03)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
def test_cuda_flex_large_psa_admission_and_eager_parity_with_lease():
    from mirai.core.models.block_sparse_video_attention import BlockSparseRun
    from mirai.core.models.bsa_selectors import SelectorRun
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0), torch.no_grad():
        base, _ = _large_psa_case(device="cuda", dtype=torch.bfloat16)
        generator = torch.Generator(device="cuda").manual_seed(411)
        query = torch.randn(base.query.shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        key = torch.randn(base.key.shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        value = torch.randn(base.key.shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        request = replace(base, query=query, key=key)
        reference_selector = SelectorRun("psa", request.clip)
        reference_selector.configure_schedule((1.,))
        plan, _ = reference_selector._plan(request, value, None)
        expected = block_sparse_attention(request, value, lambda _: plan)

        run = BlockSparseRun(
            BlockSparsePolicy("spade", density=request.density, selector="psa", execution_planner="flex"), 41)
        run.selector = SelectorRun("psa", run.clip)
        run.selector.configure_schedule((1.,))
        run.begin_branch(0, "cond")
        actual = run.attention(query, key, value, layout=request.layout, layer=0)
        run.end_branch()
        torch.testing.assert_close(actual, expected, rtol=.03, atol=.03)
        assert run.selector.states[("cond", 0)]["step"] == 0
        run.clear()


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
def test_cuda_flex_rejects_unsupported_inputs_with_lease():
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0):
        request, value, plan = _flex_case("cuda")
        planner = BSAExecutionPlanner("flex", "cuda-test")
        requiring_grad = replace(request, query=request.query.requires_grad_())
        with pytest.raises(ValueError, match="without gradients"):
            block_sparse_attention(requiring_grad, value, lambda _: plan, scheduler=planner)
        with torch.no_grad():
            double = replace(request, query=request.query.double(), key=request.key.double())
            with pytest.raises(ValueError, match="head dimension"):
                block_sparse_attention(double, value.double(), lambda _: plan, scheduler=planner)
            mask = torch.zeros((300, 300), device="cuda")
            mask[0, 0] = float("inf")
            with pytest.raises(ValueError, match="positive infinity"):
                block_sparse_attention(request, value, lambda _: plan, scheduler=planner, attn_mask=mask)


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_BSA_GPU") != "1" or not torch.cuda.is_available(),
                    reason="requires an exclusive GPU lease")
def test_cuda_hva_anchor_assignment_matches_local_reference_with_lease():
    from mirai.core.models.hva_anchor_triton import hva_anchor_assign
    from mirai.core.training.runtime.gpu_lease import acquire_gpu_lease, resolve_lease_lock_path

    root = Path(__file__).resolve().parents[4]
    with acquire_gpu_lease(lock_path=str(resolve_lease_lock_path(root)), timeout_seconds=0), torch.no_grad():
        if torch.cuda.get_device_capability()[0] < 8:
            pytest.skip("HVA anchor Triton assignment requires SM80 or newer")

        def reference(data, centers, grid, block):
            cell_grid = tuple((size + tile - 1) // tile for size, tile in zip(grid, block))
            center_axes = [torch.arange(size, device="cuda") for size in cell_grid]
            center_coords = torch.stack(torch.meshgrid(*center_axes, indexing="ij"), dim=-1).reshape(-1, 3)
            token_axes = [torch.arange(size, device="cuda") for size in grid]
            token_coords = torch.stack(torch.meshgrid(*token_axes, indexing="ij"), dim=-1).reshape(-1, 3)
            home = torch.div(token_coords, torch.tensor(block, device="cuda"), rounding_mode="floor")
            local = (home[:, None, :] - center_coords[None, :, :]).abs().amax(-1) <= 1
            assert int(local.sum(dim=-1).max()) <= 27
            distances = torch.cdist(data, centers).masked_fill(~local, float("inf"))
            labels = distances.argmin(-1)
            ordered = distances.topk(min(2, centers.shape[0]), largest=False).values
            nearest = ordered[:, 0]
            second = (ordered[:, 1] if centers.shape[0] > 1
                      else torch.full_like(nearest, float("inf")))
            return labels, nearest, second

        ragged_grid, ragged_block, features = (5, 5, 5), (2, 2, 2), 5
        cell_grid = tuple((size + tile - 1) // tile for size, tile in zip(ragged_grid, ragged_block))
        center_count = cell_grid[0] * cell_grid[1] * cell_grid[2]
        feature_offsets = torch.arange(features, device="cuda", dtype=torch.float32) * 0.125
        centers = (torch.arange(center_count, device="cuda", dtype=torch.float32)[:, None] * 0.5
                   + feature_offsets[None, :]).contiguous()
        token_axes = [torch.arange(size, device="cuda") for size in ragged_grid]
        token_coords = torch.stack(torch.meshgrid(*token_axes, indexing="ij"), dim=-1).reshape(-1, 3)
        home = torch.div(token_coords, torch.tensor(ragged_block, device="cuda"), rounding_mode="floor")
        home_index = (home[:, 0] * cell_grid[1] + home[:, 1]) * cell_grid[2] + home[:, 2]
        noise = ((torch.arange(home_index.numel(), device="cuda", dtype=torch.float32) % 3) + 1)[:, None] * 0.0625
        ragged_data = (centers[home_index] + noise).contiguous()

        singleton_grid, singleton_block = (1, 1, 1), (2, 2, 2)
        singleton_data = torch.tensor([[0.25, -0.5, 0.75]], device="cuda", dtype=torch.float32)
        singleton_centers = torch.zeros((1, 3), device="cuda", dtype=torch.float32)

        tie_grid, tie_block = (1, 1, 2), (1, 1, 1)
        tie_data = torch.ones((2, 1), device="cuda", dtype=torch.float32)
        tie_centers = torch.tensor([[0.0], [2.0]], device="cuda", dtype=torch.float32)

        cases = (
            (ragged_data, centers, ragged_grid, ragged_block, home_index),
            (singleton_data, singleton_centers, singleton_grid, singleton_block, None),
            (tie_data, tie_centers, tie_grid, tie_block, torch.zeros((2,), device="cuda", dtype=torch.long)),
        )
        outputs = []
        for data, centers, grid, block, expected_labels in cases:
            labels, nearest, second = hva_anchor_assign(data, centers, grid=grid, block=block)
            reference_labels, reference_nearest, reference_second = reference(data, centers, grid, block)
            assert torch.equal(labels, reference_labels)
            torch.testing.assert_close(nearest, reference_nearest, rtol=1e-5, atol=5e-4)
            torch.testing.assert_close(second, reference_second, rtol=1e-5, atol=5e-4)
            if expected_labels is not None:
                assert torch.equal(labels, expected_labels)
            outputs.append((labels, nearest, second))
        tie_labels, tie_nearest, tie_second = outputs[2]
        assert torch.equal(tie_labels, torch.zeros((2,), device="cuda", dtype=torch.long))
        assert torch.equal(tie_nearest, torch.ones((2,), device="cuda", dtype=torch.float32))
        assert torch.equal(tie_second, torch.ones((2,), device="cuda", dtype=torch.float32))
        assert torch.isposinf(outputs[1][2]).all()
