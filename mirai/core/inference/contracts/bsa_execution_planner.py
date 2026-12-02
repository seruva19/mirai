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
    execution_architecture, map_physical_plan, tiled_workload_signature,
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
    for inference in ({"bsa_execution_planner": "wavealign"},
                      {"sparse_attention_mode": "hva", "bsa_execution_planner": "bad"},
                      {"sparse_attention_mode": "hva", "bsa_execution_planner": "wavealign",
                       "bsa_execution_profile_path": "profile.json"},
                      {"sparse_attention_mode": "hva", "bsa_execution_planner": "tessera",
                       "bsa_execution_profile_path": "\tprofile.json"}):
        with pytest.raises(ConfigError):
            TrainingConfig.from_dict({"inference": inference})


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
