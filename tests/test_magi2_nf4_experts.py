"""Behavioral contract for NF4-packed MAGI-2 Preview routed experts."""

from __future__ import annotations

import dataclasses
import gc
import weakref

import pytest
import torch
from torch.nn.utils import parametrize

from mirai.core.models.magi2_preview import grouped_moe
from mirai.core.models.magi2_preview import quantized_experts
from mirai.core.models.magi2_preview.grouped_moe import (
    _CONSUMED_POLICY_FIELDS,
    _MemoryBoundedSwiGlu7,
    _QUANTIZED_CONSUMED_POLICY_FIELDS,
    _memory_bounded_swiglu7,
    _memory_bounded_swiglu7_backward,
    Magi2GroupedMoEBackend,
    Magi2GroupedMoEPlan,
    Magi2GroupedMoEPolicyError,
    Magi2QuantizedGroupedMoEBackend,
    attach_grouped_moe_backend,
    magi2_grouped_mm_alignment_violations,
    resolve_magi2_moe_execution,
    run_segmented_grouped_expert_mlp,
    run_segmented_grouped_linear,
)
from mirai.core.models.magi2_preview.pipeline import LowRankWeight, Magi2PreviewPipeline
from mirai.core.models.magi2_preview.packed_experts import (
    load_magi2_nf4_packed_state,
    save_magi2_nf4_packed_state,
)
from mirai.core.models.magi2_preview.quantized_experts import (
    MAGI2_ROUTED_EXPERT_TENSOR_NAMES,
    Magi2Nf4ExpertStore,
    Magi2QuantizedExpertError,
    install_magi2_nf4_expert_stores,
    magi2_expert_store,
    quantize_magi2_experts_in_place,
)
from mirai.core.models.magi2_preview.triton_swiglu import (
    triton_swiglu7,
    triton_swiglu7_backward,
)
from mirai.core.moe.runtime.gemm import grouped_mm_stride_violations, grouped_mm_operand, probe_backend
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy


_CUDA = torch.cuda.is_available()


def _has_bitsandbytes() -> bool:
    try:
        import bitsandbytes.functional  # noqa: F401
    except Exception:  # pragma: no cover - optional dependency
        return False
    return True


_NF4 = _CUDA and _has_bitsandbytes()
_requires_nf4 = pytest.mark.skipif(not _NF4, reason="NF4 storage requires CUDA and bitsandbytes")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _CUDA, reason="requires CUDA"))])
def test_grouped_fallback_combines_in_fixed_slot_order(monkeypatch, device):
    from types import SimpleNamespace

    backend = Magi2GroupedMoEBackend(Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"))
    module = SimpleNamespace(num_experts=3)
    rows = torch.arange(30, device=device, dtype=torch.float32).reshape(5, 2, 3).requires_grad_()
    selected = torch.tensor([[[2, 0], [1, 1], [0, 2], [0, 1], [2, 1]]] * 2, device=device)
    probs = torch.full_like(selected, 0.5, dtype=torch.float32, requires_grad=True)

    def features(_module, inputs, sorted_rows, experts, order, offsets, forward, dx):
        return inputs.flatten(0, 1)[sorted_rows] * (experts[order, None] + 1)

    monkeypatch.setattr(backend, "_grouped_branch_features", features)
    monkeypatch.setattr(backend, "_resolve", lambda *args: ("bmm", "bmm"))
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        actual = backend._execute_routed_chunk(module, rows, probs, selected)
        again = backend._execute_routed_chunk(module, rows, probs, selected)
        factors = selected + torch.arange(2, device=device)[:, None, None] * module.num_experts + 1
        expected = (rows.transpose(0, 1)[:, :, None, :] * (factors * probs)[..., None]).sum(2).transpose(0, 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, again, rtol=0, atol=0)
        for got, want in zip(
            torch.autograd.grad(actual.sum(), (rows, probs)),
            torch.autograd.grad(expected.sum(), (rows, probs)),
            strict=True,
        ):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_grouped_routing_fixed_boundaries_keep_order_and_masked_slots(monkeypatch, index_dtype):
    from types import SimpleNamespace

    backend = Magi2GroupedMoEBackend(Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"))
    module = SimpleNamespace(num_experts=3)
    rows = torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)
    probs = torch.full((2, 3, 2), 0.5)
    calls = []
    monkeypatch.setattr(backend, "_resolve", lambda *args: ("bmm", "bmm"))

    def features(_module, inputs, sorted_rows, experts, order, offsets, _forward, _dx):
        calls.append((sorted_rows.clone(), experts.clone(), order.clone(), offsets.clone()))
        factors = experts.index_select(0, order).to(inputs.dtype) + 1
        return inputs.flatten(0, 1).index_select(0, sorted_rows) * factors[:, None]

    monkeypatch.setattr(backend, "_grouped_branch_features", features)
    cases = (
        ([[[2, 0], [1, 1], [0, 2]], [[1, 2], [0, 0], [2, 1]]], [2, 4, 6, 8, 10, 12]),
        ([[[0, 0], [0, 0], [0, 0]], [[2, 2], [2, 2], [2, 2]]], [6, 6, 6, 6, 6, 12]),
    )
    for route, expected_ends in cases:
        indices = torch.tensor(route, dtype=index_dtype)
        actual = backend.execute(module, rows, probs, indices)
        sorted_rows, experts, order, ends = calls[-1]
        flat = [int(indices[head, token, slot]) + head * 3
                for head in range(2) for token in range(3) for slot in range(2)]
        assignment_rows = [token * 2 + head for head in range(2) for token in range(3) for _ in range(2)]
        expected_order = sorted(range(len(flat)), key=flat.__getitem__)
        assert experts.tolist() == flat
        assert order.tolist() == expected_order
        assert sorted_rows.tolist() == [assignment_rows[i] for i in expected_order]
        assert ends.shape == (6,) and ends.dtype == torch.int32
        assert ends.tolist() == expected_ends
        direct = backend._grouped_offsets(torch.tensor(flat, dtype=index_dtype), 6)
        assert direct.dtype == torch.int32 and direct.tolist() == expected_ends
        expected = torch.zeros_like(rows)
        for head in range(2):
            for token in range(3):
                for slot in range(2):
                    factor = int(indices[head, token, slot]) + head * 3 + 1
                    expected[token, head] += rows[token, head] * factor * 0.5
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    plan = backend.plan_branches(module, rows, probs, indices)
    mask = torch.tensor([True, False, True, False, False, True, False, True, False, True, False, True])
    for selected_mask in (mask, torch.zeros_like(mask)):
        actual = plan.compute_branch_features(selected_mask)
        sorted_rows, experts, order, ends = calls[-1]
        selected = selected_mask.nonzero(as_tuple=True)[0]
        assert experts.tolist() == plan.flat_experts.index_select(0, selected).tolist()
        assert order.tolist() == sorted(range(selected.numel()), key=experts.tolist().__getitem__)
        assert sorted_rows.tolist() == plan.rows.index_select(0, selected).index_select(0, order).tolist()
        counts = [experts.tolist().count(group) for group in range(6)]
        assert ends.shape == (6,) and ends.dtype == torch.int32
        assert ends.tolist() == [sum(counts[:group + 1]) for group in range(6)]
        expected = torch.zeros((12, 3))
        for slot in selected.tolist():
            expected[slot] = rows.flatten(0, 1)[plan.rows[slot]] * (int(plan.flat_experts[slot]) + 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("indices", [[-1, 0], [0, 6]])
def test_grouped_routing_rejects_out_of_range_group_ids(indices):
    with pytest.raises((IndexError, RuntimeError)):
        Magi2GroupedMoEBackend._grouped_offsets(torch.tensor(indices), 6)


def test_grouped_routing_rejects_non_integer_group_ids():
    with pytest.raises(TypeError, match="integer dtype"):
        Magi2GroupedMoEBackend._grouped_offsets(torch.tensor([0.0]), 6)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
def test_grouped_routing_capture_replays_changed_expert_counts(monkeypatch):
    from types import SimpleNamespace

    device = torch.device("cuda", torch.cuda.current_device())
    backend = Magi2GroupedMoEBackend(Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"))
    module = SimpleNamespace(num_experts=3)
    rows = torch.arange(18, device=device, dtype=torch.float32).reshape(3, 2, 3)
    probs = torch.full((2, 3, 2), 0.5, device=device)
    routes = (
        ([[[2, 0], [1, 1], [0, 2]], [[1, 2], [0, 0], [2, 1]]], [2, 4, 6, 8, 10, 12]),
        ([[[0, 0], [0, 0], [0, 0]], [[2, 2], [2, 2], [2, 2]]], [6, 6, 6, 6, 6, 12]),
    )
    static_indices = torch.tensor(routes[0][0], device=device)
    captured = {}
    monkeypatch.setattr(backend, "_resolve", lambda *args: ("bmm", "bmm"))

    def features(_module, inputs, sorted_rows, experts, order, offsets, _forward, _dx):
        captured["order"] = order
        captured["ends"] = offsets
        factors = experts.index_select(0, order).to(inputs.dtype) + 1
        return inputs.flatten(0, 1).index_select(0, sorted_rows) * factors[:, None]

    monkeypatch.setattr(backend, "_grouped_branch_features", features)
    warm = torch.cuda.Stream(device=device)
    warm.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(warm):
        backend.execute(module, rows, probs, static_indices)
    torch.cuda.current_stream(device).wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = backend.execute(module, rows, probs, static_indices)
    addresses = (captured["order"].data_ptr(), captured["ends"].data_ptr(), output.data_ptr())

    for route, expected_ends in routes:
        static_indices.copy_(torch.tensor(route, device=device))
        graph.replay()
        flat = [route[head][token][slot] + head * 3
                for head in range(2) for token in range(3) for slot in range(2)]
        expected_order = torch.tensor(sorted(range(len(flat)), key=flat.__getitem__), device=device)
        assert (captured["order"].data_ptr(), captured["ends"].data_ptr(), output.data_ptr()) == addresses
        assert captured["ends"].shape == (6,) and captured["ends"].dtype == torch.int32
        torch.testing.assert_close(captured["order"], expected_order, rtol=0, atol=0)
        torch.testing.assert_close(captured["ends"], torch.tensor(expected_ends, device=device, dtype=torch.int32),
                                   rtol=0, atol=0)
        expected = torch.zeros_like(rows)
        for head in range(2):
            for token in range(3):
                for slot in range(2):
                    factor = route[head][token][slot] + head * 3 + 1
                    expected[token, head] += rows[token, head] * factor * 0.5
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("normalize", [False, True])
def test_triton_expert_router_matches_sigmoid_selection_and_normalization(normalize):
    import sys

    if sys.platform != "linux" or not torch.cuda.is_available():
        pytest.skip("requires Linux CUDA Triton")
    pytest.importorskip("triton")
    from mirai.core.models.magi2_preview.router_triton import sigmoid_topk

    torch.manual_seed(91)
    logits = torch.randn(2, 19, 127, device="cuda")
    bias = torch.randn(2, 127, device="cuda") * 0.1
    logits[:, 0].zero_()
    bias[:, :6] = 2
    logits[0, 1, 90] = float("nan")
    # Equal logits and equal winning biases force deterministic index ordering.
    scores = logits.sigmoid()
    expected_ids = (scores + bias[:, None]).argsort(dim=-1, descending=True, stable=True)[..., :6]
    expected_probs = scores.gather(-1, expected_ids)
    if normalize:
        expected_probs = torch.nn.functional.normalize(expected_probs, p=1, dim=-1)
    probs, ids = sigmoid_topk(logits, bias, top_k=6, normalize=normalize)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(probs, expected_probs, rtol=1e-5, atol=1e-6, equal_nan=True)


# ---------------------------------------------------------------------------
# Segmented grouped execution (device-independent reference parity)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _CUDA, reason="requires CUDA"))])
def test_grouped_save_trace_deduplicates_views_without_owning_storage(device):
    import weakref

    from mirai.core.models.compressed_weights.packed.packed_trace import (
        PackedTraceOverflow, capture_packed_traffic, packed_phase, packed_route, summarize_grouped_saves,
    )

    saves = []
    with capture_packed_traffic(max_rows=4, saves=saves), packed_phase("replay", 3, 5):
        x = torch.randn(4, 48, device=device, requires_grad=True)
        storage = weakref.ref(x.untyped_storage())
        gate, up, _ = x.chunk(3, dim=1)
        with torch.no_grad(), packed_route(None):
            _MemoryBoundedSwiGlu7.apply(gate, up, x.dtype)
        assert not saves
        with packed_route(None):
            output = _MemoryBoundedSwiGlu7.apply(gate, up, x.dtype)
            another = _MemoryBoundedSwiGlu7.apply(gate, up, x.dtype)
            with pytest.raises(PackedTraceOverflow, match="max_rows"):
                _MemoryBoundedSwiGlu7.apply(gate, up, x.dtype)
        assert len(saves) == 4 and len({r.storage_id for r in saves}) == 1
        assert all((r.phase, r.layer, r.microbatch) == ("replay", 3, 5) for r in saves)
        volume = summarize_grouped_saves(saves)["replay", "swiglu7", "activation", str(x.device)]
        assert volume.logical_bytes == 4 * gate.numel() * gate.element_size()
        assert volume.storage_bytes == x.numel() * x.element_size()
        (output + another).sum().backward()
        del gate, up, _, output, another, x
        assert storage() is None


def test_memory_bounded_swiglu7_matches_reference_output_and_gradients() -> None:
    from mirai.vendors.magi2_preview.model.magi2_preview import _swiglu7_clamp

    torch.manual_seed(2)
    gate = (torch.randn(4101, 32) * 4.0).to(torch.bfloat16).requires_grad_()
    up = (torch.randn(4101, 32) * 4.0).to(torch.bfloat16).requires_grad_()
    reference_gate = gate.detach().clone().requires_grad_()
    reference_up = up.detach().clone().requires_grad_()
    grad_output = torch.randn_like(gate)

    actual = _MemoryBoundedSwiGlu7.apply(gate, up, torch.bfloat16)
    gate_fp32, up_fp32 = _swiglu7_clamp(reference_gate.float(), reference_up.float(), 7.0)
    expected = (gate_fp32 * torch.sigmoid(1.702 * gate_fp32) * (up_fp32 + 1.0)).to(torch.bfloat16)
    actual_grads = torch.autograd.grad(actual, (gate, up), grad_output)
    expected_grads = torch.autograd.grad(expected, (reference_gate, reference_up), grad_output)

    assert torch.equal(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        assert torch.allclose(actual_grad, expected_grad, atol=0.0625, rtol=0.01)


@_requires_nf4
def test_gate_up_probe_compares_both_files_and_recomputed_kernel(tmp_path, monkeypatch):
    import os
    from scripts.agent import probe_moe_runtime as probe
    from mirai.core.models.magi2_preview import triton_swiglu

    calls = []
    real = triton_swiglu.project_pair_swiglu7

    def observe(*args, **kwargs):
        calls.append("grad_hidden" in kwargs)
        return real(*args, **kwargs)

    def verify(step, **kwargs):
        assert all(item.isfinite().all() for item in step())
        return {}

    monkeypatch.setattr(triton_swiglu, "project_pair_swiglu7", observe)
    monkeypatch.setattr(probe, "_measure_operation", verify)
    monkeypatch.setenv("MIRAI_MAGI_FUSED_SWIGLU7", "0")
    report = probe.benchmark_gate_up(torch.device("cuda"), directory=tmp_path / "compare", groups=5,
                                     inputs=256, hidden=256, tokens=173, warmup=0, iterations=1)
    assert list(report) == ["separate", "paired", "kernel"]
    assert all(r["shard_bytes"] > 0 for r in report.values())
    assert calls == [False, False, True, True] * 2
    assert os.environ["MIRAI_MAGI_FUSED_SWIGLU7"] == "0"


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("counts", [[0, 3, 0, 65, 33, 0], [32]])
@torch.no_grad()
def test_project_pair_swiglu7_matches_rounded_gemm_and_clamp_vjp(dtype, counts):
    pytest.importorskip("triton")
    from mirai.core.models.magi2_preview.triton_swiglu import project_pair_swiglu7

    torch.manual_seed(27)
    rows = torch.randn(sum(counts), 35, device="cuda", dtype=dtype)
    weight = torch.randn(len(counts), 35, 134, device="cuda", dtype=dtype)
    # Exactly representable endpoints distinguish inclusive clamp derivatives.
    rows[:, 0] = 1
    for offset in (0, 67):
        weight[:, :, offset:offset + 4] = 0
        weight[:, 0, offset:offset + 4] = rows.new_tensor([-8, -7, 7, 8])
    ends = torch.tensor(counts, device="cuda").cumsum(0)
    projected = torch.cat([x @ w for x, w in zip(rows.split(counts), weight, strict=True)])
    gate, up = projected.chunk(2, dim=-1)
    grad = torch.randn_like(gate)
    expected = triton_swiglu7(gate, up, output_dtype=dtype)
    pair = torch.cat(triton_swiglu7_backward(gate, up, grad), dim=-1)
    actual = project_pair_swiglu7(rows, weight, ends)
    actual_pair = project_pair_swiglu7(rows, weight, ends, grad_hidden=grad)
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
    torch.testing.assert_close(actual_pair, pair, atol=0.01, rtol=0.01)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
def test_triton_swiglu7_matches_reference_output_and_gradients() -> None:
    pytest.importorskip("triton")
    torch.manual_seed(19)
    gate = (torch.randn(4101, 32, device="cuda") * 4.0).to(torch.bfloat16)
    up = (torch.randn_like(gate) * 4.0).to(torch.bfloat16)
    grad_output = torch.randn_like(gate)

    expected = _memory_bounded_swiglu7(gate, up, output_dtype=torch.bfloat16)
    actual = triton_swiglu7(gate, up, output_dtype=torch.bfloat16)
    expected_grads = _memory_bounded_swiglu7_backward(gate, up, grad_output)
    actual_grads = triton_swiglu7_backward(gate, up, grad_output)

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("backend", ["torch", pytest.param("triton", marks=pytest.mark.skipif(
    not _CUDA, reason="requires CUDA"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_paired_swiglu_gradient_writes_interleaved_rows(backend, dtype):
    if backend == "triton":
        pytest.importorskip("triton")
    device = "cuda" if backend == "triton" else "cpu"
    torch.manual_seed(238)
    with torch.no_grad():
        for rows, width in ((0, 37), (1, 128), (4113, 37)):
            pair = torch.randn(rows, 2 * width, device=device, dtype=dtype) * 5
            gate, up = pair.chunk(2, dim=-1)
            grad = torch.randn(rows, width, device=device, dtype=dtype)
            expected = torch.cat(grouped_moe._swiglu7_backward(
                gate.contiguous(), up.contiguous(), grad, backend=backend,
            ), dim=-1)
            actual = grouped_moe._paired_swiglu7_backward(gate, up, grad, backend=backend)
            assert actual.is_contiguous() and torch.equal(actual, expected)
            if backend == "triton" and rows:
                direct = triton_swiglu7(gate, up, output_dtype=dtype)
                assert torch.equal(direct, triton_swiglu7(gate.contiguous(), up.contiguous(), output_dtype=dtype))
                assert torch.equal(torch.cat(triton_swiglu7_backward(gate, up, grad), dim=-1), expected)
                with pytest.raises(ValueError, match="overlap"):
                    triton_swiglu7_backward(gate, up, grad, paired_out=pair)
                out = torch.empty_like(pair)
                triton_swiglu7_backward(gate.contiguous(), up.contiguous(), grad, paired_out=out)
                assert torch.equal(out, expected)


def _sorted_layout(*, groups: int, rows_per_group: list[int], columns: int, dtype: torch.dtype):
    offsets = torch.tensor(list(torch.tensor(rows_per_group).cumsum(0).tolist()), dtype=torch.int32)
    total = int(offsets[-1])
    x_sorted = torch.randn(total, columns, dtype=dtype)
    return x_sorted, offsets, [int(value) for value in offsets.tolist()], groups


@pytest.mark.parametrize("span", [1, 2, 3, 5, 16])
def test_packed_segment_metadata_matches_full_host_layout(span: int) -> None:
    from mirai.core.moe.runtime.gemm import grouped_mm_segments

    counts = torch.tensor([0, 0, 5, 1, 0, 0, 0, 0, 2, 7, 0], dtype=torch.int32)
    offsets = counts.cumsum(0, dtype=torch.int32)
    reference = grouped_mm_segments(offsets.tolist(), max_groups=span)
    metadata = grouped_moe._packed_group_segments(offsets, max_groups=span, routed=True)
    assert tuple(segment for segment, _ in metadata) == reference
    assert [maximum for _, maximum in metadata] == [
        int(counts[segment.group_start : segment.group_stop].max())
        for segment in reference
    ]
    assert grouped_moe._packed_group_segments(offsets[:0], max_groups=span, routed=True) == ()


@pytest.mark.parametrize("use_lease", [False, True])
@pytest.mark.parametrize("routed", [False, True])
def test_segmented_backward_releases_weights_after_their_last_use(monkeypatch, use_lease, routed) -> None:
    from contextlib import contextmanager

    weights = {
        "W_gate": torch.randn(1, 8, 16),
        "W_up": torch.randn(1, 8, 16),
        "W_down": torch.randn(1, 16, 8),
    }
    materialized = {}

    class Store:
        has_fused_gate_up = False

        def segment_group_span(self):
            return 1

        def materialize_segment(self, key, start, stop, *, dtype, device):
            weight = weights[key][start:stop].to(dtype=dtype, device=device).clone()
            materialized[key] = weakref.ref(weight)
            return weight

    if use_lease:
        @contextmanager
        def borrow_segment(self, key, start, stop, *, dtype, device):
            weight = self.materialize_segment(key, start, stop, dtype=dtype, device=device)
            try:
                yield weight
            finally:
                weight.fill_(float("nan"))

        Store.borrow_segment = borrow_segment

    linear_dx = grouped_moe._grouped_linear_dx
    swiglu_dx = grouped_moe._swiglu7_backward
    intermediates = {}

    def observe_swiglu(gate, up, grad_hidden, *, backend):
        intermediates.update(gate=weakref.ref(gate), up=weakref.ref(up), hidden_dx=weakref.ref(grad_hidden))
        grads = swiglu_dx(gate, up, grad_hidden, backend=backend)
        intermediates["gate_dx"] = weakref.ref(grads[0])
        return grads

    monkeypatch.setattr(grouped_moe, "_swiglu7_backward", observe_swiglu)

    def check_lifetimes(rows, weight, offsets, backend, boundaries=None):
        if weight is materialized["W_gate"]():
            assert materialized["W_down"]() is None
            assert all(intermediates[name]() is None for name in ("gate", "up", "hidden_dx"))
        if weight is materialized["W_up"]():
            assert materialized["W_gate"]() is None
            assert intermediates["gate_dx"]() is None
        return linear_dx(rows, weight, offsets, backend, boundaries=boundaries)

    monkeypatch.setattr(grouped_moe, "_grouped_linear_dx", check_lifetimes)
    x = torch.randn(3, 8, requires_grad=True)
    offsets = torch.tensor([3], dtype=torch.int32)
    if routed:
        def project(rows, weight, offsets, *, gather_rows=None, max_group_rows=None):
            if gather_rows is not None:
                rows = rows.index_select(0, gather_rows)
            elif weight._base is not None and weight._base is materialized["W_gate"]():
                assert materialized["W_down"]() is None
                assert all(intermediates[name]() is None for name in ("gate", "up", "hidden_dx"))
            elif weight._base is not None and weight._base is materialized["W_up"]():
                assert materialized["W_gate"]() is None
                assert intermediates["gate_dx"]() is None
            return grouped_moe._grouped_linear(rows, weight, offsets, "bmm")

        monkeypatch.setattr(grouped_moe, "_segment_routed_projection", project)
        output = grouped_moe._SegmentedRoutedQuantizedExpertMlp.apply(
            x, offsets, torch.arange(3), Store(), "torch"
        )
    else:
        output = grouped_moe._SegmentedQuantizedExpertMlp.apply(x, offsets, Store(), "bmm", "bmm", "torch")
    output.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(reference() is None for reference in materialized.values())


def test_segmented_grouped_linear_reproduces_the_unsegmented_result() -> None:
    """Segmenting the group axis is a pure execution schedule, not new math."""
    torch.manual_seed(3)
    groups = 7
    rows_per_group = [3, 0, 5, 1, 0, 4, 2]
    x_sorted, offsets, boundaries, _ = _sorted_layout(
        groups=groups, rows_per_group=rows_per_group, columns=6, dtype=torch.float32
    )
    weight = torch.randn(groups, 6, 5)

    def materialize(start: int, stop: int) -> torch.Tensor:
        return weight[start:stop].contiguous()

    whole = run_segmented_grouped_linear(
        x_sorted,
        offsets,
        boundaries=boundaries,
        materialize=materialize,
        backend="bmm",
        max_groups=groups,
        columns=5,
    )
    for span in (1, 2, 3, groups, groups + 4):
        chunked = run_segmented_grouped_linear(
            x_sorted,
            offsets,
            boundaries=boundaries,
            materialize=materialize,
            backend="bmm",
            max_groups=span,
            columns=5,
        )
        assert torch.equal(whole, chunked), span


def test_segmented_grouped_dx_reproduces_the_unsegmented_result() -> None:
    torch.manual_seed(5)
    groups = 5
    rows_per_group = [2, 4, 0, 3, 1]
    grad_output, offsets, boundaries, _ = _sorted_layout(
        groups=groups, rows_per_group=rows_per_group, columns=5, dtype=torch.float32
    )
    weight = torch.randn(groups, 6, 5)

    def materialize(start: int, stop: int) -> torch.Tensor:
        return weight[start:stop].contiguous()

    whole = run_segmented_grouped_linear(
        grad_output,
        offsets,
        boundaries=boundaries,
        materialize=materialize,
        backend="bmm",
        max_groups=groups,
        columns=6,
        transposed=True,
    )
    for span in (1, 2, groups):
        chunked = run_segmented_grouped_linear(
            grad_output,
            offsets,
            boundaries=boundaries,
            materialize=materialize,
            backend="bmm",
            max_groups=span,
            columns=6,
            transposed=True,
        )
        assert torch.equal(whole, chunked), span


def test_segmented_execution_visits_every_group_exactly_once() -> None:
    """Segments partition the group axis; no group is skipped or replayed."""
    torch.manual_seed(11)
    groups = 9
    rows_per_group = [1] * groups
    x_sorted, offsets, boundaries, _ = _sorted_layout(
        groups=groups, rows_per_group=rows_per_group, columns=4, dtype=torch.float32
    )
    weight = torch.randn(groups, 4, 4)
    visited: list[tuple[int, int]] = []

    def materialize(start: int, stop: int) -> torch.Tensor:
        visited.append((start, stop))
        segment = weight[start:stop].contiguous()
        # A materialized segment is a fresh contiguous buffer, so the grouped
        # stride precondition is decided on it exactly as on a stored tensor.
        assert segment.is_contiguous()
        return segment

    run_segmented_grouped_linear(
        x_sorted,
        offsets,
        boundaries=boundaries,
        materialize=materialize,
        backend="bmm",
        max_groups=4,
        columns=4,
    )
    assert visited == [(0, 4), (4, 8), (8, 9)]


def test_segmented_expert_mlp_matches_projection_wide_schedule() -> None:
    """Fusing the three projections by group range retains the released math."""
    from contextlib import contextmanager

    torch.manual_seed(13)
    groups = 7
    rows_per_group = [3, 0, 5, 1, 0, 4, 2]
    x_sorted, offsets, boundaries, _ = _sorted_layout(
        groups=groups, rows_per_group=rows_per_group, columns=6, dtype=torch.float32
    )
    weights = {
        "W_gate": torch.randn(groups, 6, 10),
        "W_up": torch.randn(groups, 6, 10),
        "W_down": torch.randn(groups, 10, 6),
    }

    def project(key: str, values: torch.Tensor) -> torch.Tensor:
        return run_segmented_grouped_linear(
            values,
            offsets,
            boundaries=boundaries,
            materialize=lambda start, stop: weights[key][start:stop].contiguous(),
            backend="bmm",
            max_groups=3,
            columns=int(weights[key].shape[-1]),
        )

    gate = project("W_gate", x_sorted).float().clamp(max=7.0)
    up = project("W_up", x_sorted).float().clamp(min=-7.0, max=7.0)
    hidden = gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
    expected = project("W_down", hidden)
    visits: list[tuple[str, int, int]] = []

    def materialize(key: str, start: int, stop: int) -> torch.Tensor:
        visits.append((key, start, stop))
        return weights[key][start:stop].contiguous()

    actual = run_segmented_grouped_expert_mlp(
        x_sorted,
        offsets,
        boundaries=boundaries,
        materialize=materialize,
        backend="bmm",
        max_groups=3,
        output_columns=6,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert visits == [
        (key, start, stop)
        for start, stop in ((0, 3), (3, 6), (6, 7))
        for key in ("W_gate", "W_up", "W_down")
    ]
    weights["W_gate_up"] = torch.cat((weights["W_gate"], weights["W_up"]), dim=-1)
    live = False

    @contextmanager
    def borrow(key, start, stop):
        nonlocal live
        assert not live
        live = True
        weight = weights[key][start:stop].clone()
        try:
            yield weight
        finally:
            weight.fill_(float("nan"))
            live = False

    borrowed = run_segmented_grouped_expert_mlp(
        x_sorted, offsets, boundaries=boundaries, materialize=materialize,
        backend="bmm", max_groups=3, output_columns=6, fused_gate_up=True, borrow=borrow,
    )
    torch.testing.assert_close(borrowed, expected)
    assert not live


def test_dequantized_segment_layout_satisfies_the_grouped_precondition() -> None:
    """A freshly dequantized segment buffer is an aligned grouped_mm operand."""
    segment = torch.empty(4, 256, 1280, dtype=torch.bfloat16, device="meta")
    assert segment.is_contiguous()
    assert (
        grouped_mm_stride_violations((grouped_mm_operand(segment, label="dequantized segment"),))
        == ()
    )


# ---------------------------------------------------------------------------
# Policy surface
# ---------------------------------------------------------------------------


def test_quantized_storage_adds_exactly_four_consumed_policy_fields() -> None:
    assert _QUANTIZED_CONSUMED_POLICY_FIELDS - _CONSUMED_POLICY_FIELDS == {
        "frozen_weight_backward_precision",
        "expert_weight_access",
        "expert_dequant_chunk_size",
        "quantize_experts_on_load",
        "moe_packed_backward",
        "moe_activation_quant",
        "moe_packed_autotune_warmup",
        "moe_capture_packed_compute_island",
        "moe_packed_graph_ring_depth",
    }


# One non-default value per policy field that stays unconsumed once the routed
# experts are packed. The sweep is exhaustive by construction against the
# dataclass, so a field added to the shared policy fails closed here.
_QUANTIZED_NON_DEFAULT_POLICY_VALUES: dict[str, dict[str, object]] = {
    "moe_permutation_elision": {"moe_permutation_elision": True},
    "moe_tile_skip_null_experts": {"moe_tile_skip_null_experts": True},
    "expert_device_cache_gib": {"expert_device_cache_gib": 1.0},
    "expert_device_cache_policy": {"expert_device_cache_policy": "routing_frequency"},
    "expert_transfer_profile_path": {"expert_transfer_profile_path": "transfer_profile.json"},
    "device_residency_budget_gib": {"device_residency_budget_gib": 1.0},
    "router_quantization_calibration_path": {
        "router_quantization": "int8_per_channel",
        "router_quantization_calibration_path": "calibration.pt",
    },
    "packed_state_preload": {"packed_state_preload": "ram"},
    "packed_stream_cache_gib": {
        "packed_state_preload": "off",
        "packed_stream_cache_gib": 1.0,
    },
    "packed_stream_backend": {
        "packed_state_preload": "off",
        "packed_stream_backend": "gds",
    },
    "packed_stream_prefetch_depth": {"packed_stream_prefetch_depth": 2},
    "moe_dispatch": {"moe_dispatch": "legacy"},
    "moe_dispatch_preprocess": {"moe_dispatch_preprocess": "device"},
    "moe_gemm_backend_dw": {"moe_gemm_backend_dw": "bmm"},
    "moe_batched_dequant": {"moe_batched_dequant": False},
    "moe_pair_dequant": {"moe_pair_dequant": False},
    "moe_batched_gather": {"moe_batched_gather": True},
    "packed_shard_size_mb": {"packed_shard_size_mb": 512},
    "int8_workspace_mb": {"int8_workspace_mb": 64},
    "expert_device_cache_hysteresis_ratio": {
        "expert_device_cache_gib": 1.0,
        "expert_device_cache_policy": "routing_frequency",
        "expert_device_cache_hysteresis_ratio": 1.25,
    },
    "expert_device_cache_hysteresis_margin": {
        "expert_device_cache_gib": 1.0,
        "expert_device_cache_policy": "routing_frequency",
        "expert_device_cache_hysteresis_margin": 4.0,
    },
    "expert_device_cache_hot_fraction": {
        "expert_device_cache_gib": 1.0,
        "expert_device_cache_policy": "mira_hot_stage",
        "expert_device_cache_cost_profile_path": "cost_profile.json",
        "expert_device_cache_hot_fraction": 0.25,
    },
    "expert_device_cache_cost_profile_path": {
        "expert_device_cache_gib": 1.0,
        "expert_device_cache_policy": "mira_hot_stage",
        "expert_device_cache_cost_profile_path": "cost_profile.json",
    },
    "expert_cpu_offload_policy": {
        "expert_cpu_offload_policy": "roofline",
        "expert_cpu_roofline_profile_path": "roofline.json",
    },
    "expert_cpu_roofline_profile_path": {
        "expert_cpu_offload_policy": "roofline",
        "expert_cpu_roofline_profile_path": "roofline.json",
    },
    "expert_cpu_fp8_library_path": {
        "expert_cpu_offload_policy": "roofline",
        "expert_cpu_roofline_profile_path": "roofline.json",
        "expert_cpu_fp8_library_path": "fp8.so",
    },
    "flashinfer_graph_max_tokens": {
        "kernel_backend": "flashinfer",
        "flashinfer_graph_max_tokens": 64,
    },
    "packed_bitplane_streaming": {"packed_bitplane_streaming": True},
    "moe_dispatch_counting_sort": {
        "moe_dispatch_preprocess": "device",
        "moe_dispatch_counting_sort": True,
    },
    "sharq_activation_decomp": {"sharq_activation_decomp": True},
    "sharq_selector": {"sharq_selector": "pair48"},
    "quant_grid_rotation_mode": {"quant_grid_rotation_mode": "int8_mxfp4_ref"},
    "moe_fused_gated_mlp": {"moe_fused_gated_mlp": True},
    "moe_fused_gated_mlp_backend": {
        "moe_fused_gated_mlp": True,
        "moe_fused_gated_mlp_backend": "cudnn",
    },
    "pact_nvfp4_dataflow": {"pact_nvfp4_dataflow": True},
    "pact_nvfp4_compiled_backward": {
        "pact_nvfp4_dataflow": True,
        "pact_nvfp4_compiled_backward": True,
    },
    "pytorch_grouped_mm_dw": {"pytorch_grouped_mm_dw": True},
    "pytorch_scaled_addmm": {"pytorch_scaled_addmm": True},
}


def test_quantized_policy_rejection_covers_every_unconsumed_field() -> None:
    declared = {field.name for field in dataclasses.fields(MoEOptimizationPolicy)}
    assert (
        set(_QUANTIZED_NON_DEFAULT_POLICY_VALUES) | set(_QUANTIZED_CONSUMED_POLICY_FIELDS)
        == declared
    )


@pytest.mark.parametrize("field_name", sorted(_QUANTIZED_NON_DEFAULT_POLICY_VALUES))
def test_quantized_policy_rejects_every_unconsumed_field(field_name: str) -> None:
    kwargs = {"kernel_backend": "grouped", **_QUANTIZED_NON_DEFAULT_POLICY_VALUES[field_name]}
    policy = MoEOptimizationPolicy(**kwargs)
    with pytest.raises(Magi2GroupedMoEPolicyError):
        resolve_magi2_moe_execution(policy, quantized_experts=True)


def test_magi2_grouped_plan_accepts_policy_for_a_bound_packed_stream() -> None:
    policy = MoEOptimizationPolicy(
        expert_weight_access="active_group_dequant", packed_state_preload="off",
        packed_stream_backend="io_uring", packed_stream_cache_gib=1.0,
        packed_stream_prefetch_depth=2,
    )
    assert resolve_magi2_moe_execution(policy, quantized_experts=True, packed_stream_bound=True)
    with pytest.raises(Magi2GroupedMoEPolicyError, match="packed_state_preload"):
        resolve_magi2_moe_execution(policy, quantized_experts=True)


def test_expert_access_keys_are_consumed_only_for_packed_experts() -> None:
    policy = MoEOptimizationPolicy(
        kernel_backend="grouped",
        expert_weight_access="chunked_dequant",
        expert_dequant_chunk_size=8,
        quantize_experts_on_load=True,
    )
    with pytest.raises(Magi2GroupedMoEPolicyError, match="expert_weight_access"):
        resolve_magi2_moe_execution(policy)
    plan = resolve_magi2_moe_execution(policy, quantized_experts=True)
    assert plan == Magi2GroupedMoEPlan(forward_backend="auto", dx_backend="auto")


def test_segmented_expert_autograd_is_explicit_and_packed_only() -> None:
    policy = MoEOptimizationPolicy(
        kernel_backend="grouped",
        moe_expert_autograd="segmented_recompute",
    )
    with pytest.raises(Magi2GroupedMoEPolicyError, match="moe_expert_autograd"):
        resolve_magi2_moe_execution(policy)
    assert resolve_magi2_moe_execution(policy, quantized_experts=True) == (
        Magi2GroupedMoEPlan(forward_backend="auto", dx_backend="auto")
    )
    with pytest.raises(ValueError, match="moe_expert_autograd"):
        MoEOptimizationPolicy(moe_expert_autograd="automatic")


def test_moe_activation_backend_is_explicit() -> None:
    policy = MoEOptimizationPolicy(
        kernel_backend="grouped",
        moe_activation_backend="triton",
    )
    assert resolve_magi2_moe_execution(policy) == Magi2GroupedMoEPlan(
        forward_backend="auto",
        dx_backend="auto",
    )
    with pytest.raises(ValueError, match="moe_activation_backend"):
        MoEOptimizationPolicy(moe_activation_backend="automatic")


def test_packed_experts_leave_no_reference_loop_to_fall_back_to() -> None:
    """``auto`` must resolve to grouped execution and ``torch`` must be rejected."""
    plan = resolve_magi2_moe_execution(MoEOptimizationPolicy(), quantized_experts=True)
    assert plan == Magi2GroupedMoEPlan(forward_backend="auto", dx_backend="auto")
    with pytest.raises(Magi2GroupedMoEPolicyError, match="reference loop"):
        resolve_magi2_moe_execution(
            MoEOptimizationPolicy(kernel_backend="torch"), quantized_experts=True
        )
    assert resolve_magi2_moe_execution(MoEOptimizationPolicy()) is None


def test_packed_experts_admit_default_off_routed_fusion_policy() -> None:
    assert resolve_magi2_moe_execution(
        MoEOptimizationPolicy(kernel_backend="grouped", moe_routed_gemm="triton"),
        quantized_experts=True,
    ) == Magi2GroupedMoEPlan(
        forward_backend="auto", dx_backend="auto", routed_gemm="triton"
    )
    assert resolve_magi2_moe_execution(
        MoEOptimizationPolicy(kernel_backend="grouped", moe_routed_gemm="auto"),
        quantized_experts=True,
    ) == Magi2GroupedMoEPlan(
        forward_backend="auto", dx_backend="auto", routed_gemm="auto"
    )


# ---------------------------------------------------------------------------
# Store contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("expert_autograd", ["standard", "segmented_recompute"])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("lossless_pages", [False, True])
def test_active_groups_decode_only_routed_weights_and_preserve_backward(
    monkeypatch, expert_autograd, training, tmp_path, lossless_pages
) -> None:
    from mirai.core.models.magi2_preview import packed_experts

    generator = torch.Generator().manual_seed(29)
    store = Magi2Nf4ExpertStore(num_groups=5)
    store._meta = quantized_experts._Nf4Meta(
        blocksize=64, nested_blocksize=256,
        nested_dtype=torch.float32, weight_dtype=torch.float32,
    )
    decoded = []
    dense_weights = []

    def dequantize(fields, *args, **kwargs):
        group = int(fields["offset"])
        decoded.append(group)
        return dense_weights[int(fields["packed"].flatten()[0])][group]

    monkeypatch.setattr(quantized_experts, "_nf4_dequantize", dequantize)
    for index, (key, shape) in enumerate({"W_gate": (8, 16), "W_up": (8, 16), "W_down": (16, 8)}.items()):
        store._shapes[key] = (5, *shape)
        store._dtypes[key] = torch.float32
        dense_weights.append(torch.randn(5, *shape, generator=generator))
        store._set_buffer(f"{key}_nf4", torch.full((5, 64), index, dtype=torch.uint8))
        store._set_buffer(f"{key}_nf4_absmax", torch.zeros(5, 2, dtype=torch.uint8))
        store._set_buffer(f"{key}_nf4_nabsmax", torch.ones(5, 1))
        store._set_buffer(f"{key}_nf4_offset", torch.arange(5, dtype=torch.float32))
        store._set_buffer(f"{key}_nf4_code", torch.zeros(16))
        store._set_buffer(f"{key}_nf4_ncode", torch.zeros(256))

    offsets = torch.tensor([0, 2, 2, 2, 5], dtype=torch.int32)
    inputs = torch.randn(5, 8, generator=generator)
    backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(), expert_autograd=expert_autograd
    )
    monkeypatch.setattr(type(backend), "_store", lambda self, module: store)

    def run(access):
        store.set_expert_weight_access_policy(
            expert_weight_access=access, expert_dequant_chunk_size=3
        )
        with torch.set_grad_enabled(training):
            x = inputs.clone().requires_grad_(training)
            output = backend.branch_features(
                object(), x.unsqueeze(1), torch.arange(5), offsets, "bmm", "bmm"
            )
            if training:
                return output.detach(), torch.autograd.grad(output.square().sum(), x)[0]
            return (output,)

    expected = run("chunked_dequant")
    decoded.clear()
    actual = run("active_group_dequant")
    visits = 6 if training else 3
    assert sorted(decoded) == [1] * visits + [4] * visits
    for observed, reference in zip(actual, expected):
        torch.testing.assert_close(observed, reference)

    source = store
    model = torch.nn.Module()
    model.local_num_heads, model.num_experts, model.local_flatten_num_experts = 1, 5, 5
    model.d_head, model.d_expert = 8, 16
    monkeypatch.setattr(packed_experts, "iter_magi2_moe_layers", lambda _: [("layer", model)])
    monkeypatch.setattr(packed_experts, "magi2_expert_store", lambda _: source)
    legacy_path = save_magi2_nf4_packed_state(tmp_path / "separate", model)
    store = load_magi2_nf4_packed_state(legacy_path, model, blocksize=64)["layer"]
    assert not store.has_fused_gate_up
    for observed, reference in zip(run("active_group_dequant"), expected):
        torch.testing.assert_close(observed, reference)

    path = save_magi2_nf4_packed_state(tmp_path / "packed", model, fuse_gate_up=True)
    if lossless_pages:
        from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages

        for shard in path.glob("*.safetensors"):
            prepare_packed_pages(shard, rows_per_page=2)
    store = load_magi2_nf4_packed_state(
        path, model, blocksize=64, range_read_backend="staged", stream_lossless_pages=lossless_pages,
    )["layer"]
    assert store.has_fused_gate_up
    from mirai.core.models.compressed_weights.packed import packed_stream

    with monkeypatch.context() as arena:
        _, rows, columns = store.expert_weight_shape("W_gate_up")
        arena.setattr(packed_stream, "_MAX_RANGE_BYTES", 2 * rows * columns * 4 * 2)
        arena.setattr(store._packed_range_reader.reader, "_raw_staging", True)
        store.set_expert_weight_access_policy(expert_weight_access="full_dequant", expert_dequant_chunk_size=0)
        assert store.cuda_arena_group_span(torch.float32) == 2
        assert store.cuda_arena_group_span(torch.bfloat16) == 4
        assert store.segment_group_span() == 5
    assert all(name.endswith(("_nf4_code", "_nf4_ncode")) for name, _ in store.named_buffers())
    assert not hasattr(store, "W_gate_nf4")
    materialize = store.materialize_segment
    requested = []

    def record_materialization(key, *args, **kwargs):
        requested.append(key)
        return materialize(key, *args, **kwargs)

    monkeypatch.setattr(store, "materialize_segment", record_materialization)
    for observed, reference in zip(run("active_group_dequant"), expected):
        torch.testing.assert_close(observed, reference)
    assert requested[:2] == ["W_gate_up", "W_down"]
    passes = 2 if training else 1
    assert sorted(requested) == ["W_down"] * passes + ["W_gate_up"] * passes
    store._packed_range_reader.reader.close()


def test_store_rejects_access_policies_it_has_no_operand_for() -> None:
    store = Magi2Nf4ExpertStore(num_groups=8)
    assert store.expert_weight_access == "full_dequant"
    assert store.segment_group_span() == 8
    store.set_expert_weight_access_policy(
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=3
    )
    assert store.segment_group_span() == 3
    for access in ("active_dequant", "fused_kernel"):
        with pytest.raises(Magi2QuantizedExpertError, match="expert_weight_access"):
            store.set_expert_weight_access_policy(expert_weight_access=access)
    with pytest.raises(Magi2QuantizedExpertError, match="chunk_size"):
        store.set_expert_weight_access_policy(
            expert_weight_access="chunked_dequant", expert_dequant_chunk_size=0
        )


def _reduced_moe(
    *,
    device: torch.device,
    dtype: torch.dtype,
    hidden_size: int = 256,
    expert_intermediate_size: int = 128,
    num_heads: int = 2,
    num_experts: int = 4,
    top_k: int = 2,
    routed_weight_device: str | None = None,
) -> torch.nn.Module:
    from mirai.vendors.magi2_preview.model.magi2_preview import (
        CoreMultiHeadMoE,
        CoreMultiHeadMoEConfig,
    )

    torch.manual_seed(0)
    module = CoreMultiHeadMoE(
        CoreMultiHeadMoEConfig(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_experts=num_experts,
            top_k=top_k,
            expert_intermediate_size=expert_intermediate_size,
            num_layers=1,
            params_dtype=dtype,
            score_func="sigmoid",
            route_norm=True,
            route_scale=4.9,
        ),
        routed_weight_device=routed_weight_device,
    )
    with torch.no_grad():
        for tensor in (module.gate, module.W_gate, module.W_up, module.W_down):
            tensor.normal_(std=0.1)
        module.router.expert_bias.normal_(std=0.05)
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module if routed_weight_device == "meta" else module.to(device=device)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("scoped", [False, True])
def test_layerwise_compact_route_replays_native_output_and_gradients(device, scoped):
    from types import SimpleNamespace
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_route_histograms, packed_phase
    from mirai.core.models.magi2_preview.layerwise_adapter import Magi2LayerwiseAdapter

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.moe = _reduced_moe(device=torch.device(device), dtype=torch.float32)
            self.projection = torch.nn.Linear(256, 256, bias=False, device=device)

        def forward(self, x, *_):
            return self.moe(self.projection(x))

    layer = Layer()
    block = SimpleNamespace(layers=[layer])
    pipeline = SimpleNamespace(transformer=SimpleNamespace(block=block, pre_adapter=torch.nn.Identity()))
    trainer = SimpleNamespace(config=SimpleNamespace(training=SimpleNamespace(
        noise_offset=0, layerwise_scoped_weight_borrow=scoped,
    )))
    adapter = Magi2LayerwiseAdapter(pipeline, trainer)
    cond = SimpleNamespace(rope=None, varlen=None, dispatcher=None, cp_split_sizes=None)
    x = torch.randn(13, 256, requires_grad=True, device=device)
    expected, _ = adapter.forward_layer(0, x, cond)
    grads = torch.autograd.grad(expected.square().mean(), (x, layer.projection.weight))
    cond.timestep_tensor = torch.tensor([0.75], device=device)
    with torch.no_grad():
        _, untraced = adapter.forward_layer(0, x, cond, record_routing=True)
    with torch.no_grad(), capture_route_histograms(bins=4, max_cells=4096) as hist, packed_phase("forward", 0, 2):
        _, routing = adapter.forward_layer(0, x, cond, record_routing=True)
    assert torch.equal(untraced.expert_indices[0], routing.expert_indices[0])
    assert not untraced.trace_route_ids and not routing.trace_route_ids
    assert len(hist) == 1
    assert (hist[0].layer, hist[0].module, hist[0].microbatch, hist[0].timestep_bin) == (0, 0, 2, 3)
    for head, ids in enumerate(routing.expert_indices[0]):
        assert list(hist[0].counts[head]) == torch.bincount(ids.long().flatten(), minlength=layer.moe.num_experts).tolist()
    cond.timestep_tensor = torch.tensor([0.01, 1.0], device=device)
    with torch.no_grad(), capture_route_histograms(bins=4, max_cells=4096) as mixed:
        adapter.forward_layer(0, x, cond, record_routing=True)
    assert mixed[0].timestep_bin == -1
    with torch.no_grad(), pytest.raises(OverflowError), capture_route_histograms(bins=4, max_cells=1):
        adapter.forward_layer(0, x, cond, record_routing=True)
    assert routing.expert_indices[0].dtype == torch.uint8
    assert routing.expert_indices[0].device.type == "cpu"
    actual, _ = adapter.forward_layer(0, x, cond, replay_routing=routing)
    replay_grads = torch.autograd.grad(actual.square().mean(), (x, layer.projection.weight))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(replay_grads, grads, rtol=0, atol=0)


def _container(module: torch.nn.Module) -> torch.nn.Module:
    holder = torch.nn.Module()
    holder.moe_mlp = module
    container = torch.nn.Module()
    container.mlp = holder
    return container


def test_magi2_working_set_replays_optimizer_windows_and_preserves_eval_routes(tmp_path) -> None:
    from mirai.core.models.magi2_preview.working_set import Magi2ExpertWorkingSet

    experts = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32, num_experts=8)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = torch.nn.Module()
    pipeline.transformer.block = torch.nn.Module()
    pipeline.transformer.block.layers = torch.nn.ModuleList([_container(experts)])
    policy = Magi2ExpertWorkingSet(fraction=0.25, hold_steps=4, anneal_steps=8)
    pipeline._expert_working_set = policy
    pipeline._expert_working_set_window = None
    rows = torch.randn(5, 2, experts.d_head, requires_grad=True)
    baseline = experts._route(rows)

    assert pipeline.supports_router_subset_progress()
    pipeline.set_router_subset_progress(step=0, seed=13)
    first = experts._mirai_router_candidates
    assert first.shape == (2, 2)
    pipeline.set_router_subset_progress(step=3, seed=13)
    assert experts._mirai_router_candidates is first
    weights, routes = experts._route(rows)
    assert (routes[..., None] == first[:, None, None, :]).any(dim=-1).all()
    torch.testing.assert_close(weights.sum(dim=-1), torch.full((2, 5), experts.config.route_scale))
    assert torch.isfinite(torch.autograd.grad(weights.square().sum(), rows)[0]).all()

    source = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32, num_experts=8))
    quantize_magi2_experts_in_place(source, quant_format="fp8")
    artifact = save_magi2_nf4_packed_state(tmp_path / "packed", source)
    target = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32, num_experts=8))
    store = load_magi2_nf4_packed_state(
        artifact, target, blocksize=64, quant_format="fp8",
        range_read_backend="staged", stream_cache_bytes=1 << 20,
    )["mlp.moe_mlp"]
    reader = store._packed_range_reader.reader
    try:
        head_base = torch.arange(2)[:, None, None] * experts.num_experts
        groups = (routes + head_base).unique()
        options = dict(device="cpu", dtype=torch.float32)
        store.materialize_segment("W_gate", 0, len(groups), group_ids=groups, **options)
        first_read = reader.snapshot()["read_bytes"]
        assert first_read > 0
        _, next_routes = experts._route(-rows)
        groups = (next_routes + head_base).unique()
        store.materialize_segment("W_gate", 0, len(groups), group_ids=groups, **options)
        assert reader.snapshot()["read_bytes"] == first_read
    finally:
        reader.close()

    experts.eval()
    for actual, expected in zip(experts._route(rows), baseline):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    experts.train()
    pipeline.set_router_subset_progress(step=4, seed=13)
    second = experts._mirai_router_candidates
    assert second.shape == (2, 5)
    pipeline._expert_working_set_window = None
    pipeline.set_router_subset_progress(step=7, seed=13)
    torch.testing.assert_close(experts._mirai_router_candidates, second)
    assert not any("candidates" in name for name in experts.state_dict())
    pipeline.set_router_subset_progress(step=8, seed=13)
    assert experts._mirai_router_candidates is None


def test_installing_stores_removes_the_dense_expert_state() -> None:
    """The dense stack must be gone before any checkpoint tensor is read."""
    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    container = _container(module)
    before = set(container.state_dict())
    assert {"mlp.moe_mlp.W_gate", "mlp.moe_mlp.W_up", "mlp.moe_mlp.W_down"} <= before

    stores = install_magi2_nf4_expert_stores(container)
    assert set(stores) == {"mlp.moe_mlp"}
    assert magi2_expert_store(module) is stores["mlp.moe_mlp"]
    after = set(container.state_dict())
    for tensor_name in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
        assert f"mlp.moe_mlp.{tensor_name}" not in after
    # The router projection and its bias are untouched.
    assert "mlp.moe_mlp.gate" in after
    assert "mlp.moe_mlp.router.expert_bias" in after
    # NF4 payload buffers are derived at load time, not adapter state.
    assert not any(key.startswith("mlp.moe_mlp.mirai_nf4_experts") for key in after)
    # Installing twice is idempotent rather than a second, empty store.
    assert install_magi2_nf4_expert_stores(container)["mlp.moe_mlp"] is stores["mlp.moe_mlp"]


def test_expert_tensor_specs_describe_the_router_and_three_routed_tensors() -> None:
    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = _container(module)

    specs = {spec.name: spec for spec in pipeline.get_expert_tensor_specs()}
    assert set(specs) == {
        "mlp.moe_mlp.gate",
        "mlp.moe_mlp.W_gate",
        "mlp.moe_mlp.W_up",
        "mlp.moe_mlp.W_down",
    }
    router = specs["mlp.moe_mlp.gate"]
    assert router.router and not router.routed and router.quantizable
    assert router.adapter_targetable
    assert router.dtype == str(torch.float32)
    groups = int(module.local_flatten_num_experts)
    for name, role in (
        ("W_gate", "gate"),
        ("W_up", "up"),
        ("W_down", "down"),
    ):
        spec = specs[f"mlp.moe_mlp.{name}"]
        assert spec.role == role
        assert spec.routed and spec.quantizable and not spec.adapter_targetable
        assert spec.layout == ("expert", "out", "in")
        assert spec.shape[0] == groups
    assert specs["mlp.moe_mlp.W_gate"].shape == (groups, 128, 128)
    assert specs["mlp.moe_mlp.W_down"].shape == (groups, 128, 128)


def test_quantized_backend_refuses_a_layer_without_packed_experts() -> None:
    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan())
    with pytest.raises(Magi2GroupedMoEPolicyError, match="packed NF4 experts"):
        backend.inspect_expert_layout(module)


# ---------------------------------------------------------------------------
# NF4 numerics (CUDA + bitsandbytes)
# ---------------------------------------------------------------------------


def _attach_router_lora(module: torch.nn.Module) -> LowRankWeight:
    torch.manual_seed(23)
    low_rank = LowRankWeight(tuple(module.gate.shape), rank=2, alpha=2.0).to(
        device=module.gate.device
    )
    parametrize.register_parametrization(module, "gate", low_rank)
    module.parametrizations["gate"].original.requires_grad_(False)
    adapter = module.parametrizations["gate"][0]
    with torch.no_grad():
        adapter.lora_b.normal_(std=0.1)
    return adapter


def _run(module: torch.nn.Module, adapter: LowRankWeight, hidden_size: int):
    torch.manual_seed(7)
    hidden = torch.randn(16, hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    output = module._forward_impl(hidden)
    loss = output.float().square().mean()
    loss.backward()
    return (
        output.detach().float(),
        hidden.grad.detach().float().clone(),
        adapter.lora_a.grad.detach().float().clone(),
        adapter.lora_b.grad.detach().float().clone(),
    )


def _dense_from_store(store: Magi2Nf4ExpertStore, key: str) -> torch.Tensor:
    groups = store.num_groups
    return store.materialize_segment(
        key, 0, groups, dtype=torch.bfloat16, device=torch.device("cuda")
    )


@pytest.mark.parametrize("criterion", ["reap", "aimer", "diet"])
def test_magi2_pruning_remaps_each_head_and_preserves_top_k(tmp_path, criterion) -> None:
    from mirai.core.models.magi2_preview.expert_pruning import (
        Magi2ExpertPruningPlan, apply_magi2_expert_pruning, build_magi2_diet_pruning_plan,
        build_magi2_expert_pruning_plan,
    )
    from mirai.vendors.magi2_preview.model.magi2_preview import _mh_moe_compute_topk

    layer = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32, hidden_size=32,
                        expert_intermediate_size=16, num_heads=2, num_experts=4, top_k=2)
    model = _container(layer)
    name = "mlp.moe_mlp"
    scores = torch.tensor([[9., 3., 8., 1.], [3., 9., 1., 8.]])
    if criterion == "diet":
        plan = build_magi2_diet_pruning_plan(model, {name: ((0, 1, 2), (0, 1, 3))})
    else:
        plan = build_magi2_expert_pruning_plan(
            model, {name: scores}, criterion=criterion, keep_fraction=0.75,
        )
    expected_ids = (1, 2, 3, 4, 6, 7) if criterion == "aimer" else (0, 1, 2, 4, 5, 7)
    snapshot = {key: getattr(layer, key).clone() for key in ("gate", "W_gate", "W_up", "W_down")}
    bias = layer.router.expert_bias.clone()
    path = tmp_path / "pruning.json"
    plan.save(path)
    parsed = Magi2ExpertPruningPlan.load(path)
    assert parsed == plan
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline

    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._expert_pruning_digest = plan.topology_digest()
    metadata = {"__mirai_magi2_pruning_digest__": torch.tensor(
        list(parsed.topology_digest()), dtype=torch.uint8,
    )}
    pipeline.validate_adapter_payload({"adapter_state": metadata})
    with pytest.raises(ValueError, match="pruning topology"):
        pipeline.validate_adapter_payload({})
    pipeline._expert_pruning_digest = dataclasses.replace(
        plan, kept_by_head={name: ((0, 1, 3), (0, 1, 2))},
    ).topology_digest()
    with pytest.raises(ValueError, match="pruning topology"):
        pipeline.validate_adapter_payload(metadata)
    bad_plan = dataclasses.replace(parsed, kept_by_head={name: ((0,), (1,))})
    with pytest.raises(ValueError, match="below top-k"):
        apply_magi2_expert_pruning(model, bad_plan)
    torch.testing.assert_close(layer.gate, snapshot["gate"])
    apply_magi2_expert_pruning(model, parsed)
    ids = torch.tensor(expected_ids)
    for key, weight in snapshot.items():
        torch.testing.assert_close(getattr(layer, key), weight[ids])
    x = torch.randn(3, 2, 16)
    logits = torch.einsum("shd,hed->hse", x, snapshot["gate"][ids].view(2, 3, 16))
    probabilities, indices = _mh_moe_compute_topk(
        router_logits=logits, top_k=2, score_func=layer.config.score_func,
        expert_bias=bias[ids].view(2, 3), route_norm=layer.config.route_norm,
    )
    actual_probs, actual_ids = layer._route(x)
    torch.testing.assert_close(actual_ids, indices)
    torch.testing.assert_close(actual_probs, probabilities * layer.config.route_scale)
    assert layer.local_flatten_num_experts == 6 and layer.topk == 2
    hidden = x.reshape(3, 32).requires_grad_()
    layer._forward_impl(hidden).sum().backward()
    assert torch.isfinite(hidden.grad).all()


def test_aimer_pruning_ranks_dense_projections_within_each_head(tmp_path) -> None:
    from copy import deepcopy
    import json

    from safetensors.torch import save_file

    from mirai.core.models.magi2_preview.expert_pruning import (
        build_magi2_aimer_pruning_plan, build_magi2_aimer_pruning_plan_from_shards,
        verify_magi2_pruning_source,
    )

    layer = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    transformer = _container(layer)
    nonzeros = (1, 2, 4, 8, 8, 4, 2, 1)
    with torch.no_grad():
        for weight in (layer.W_gate, layer.W_up, layer.W_down):
            weight.zero_()
            for group, count in enumerate(nonzeros):
                weight[group].view(-1)[:count] = 1
        layer.router.expert_bias.fill_(-2)
        layer.router.expert_bias_ema.fill_(3)
    tensors = transformer.state_dict()
    save_file({key: value.double() for key, value in tensors.items() if key.endswith("W_up")},
              str(tmp_path / "a.safetensors"))
    save_file({key: value for key, value in tensors.items() if not key.endswith("W_up")},
              str(tmp_path / "b.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {key: "a.safetensors" if key.endswith("W_up") else "b.safetensors" for key in tensors},
    }), encoding="utf-8")
    skeleton = deepcopy(transformer).to("meta")
    with torch.no_grad():
        layer.router.expert_bias.copy_(layer.router.expert_bias_ema)
    plan = build_magi2_aimer_pruning_plan(transformer, keep_fraction=0.5, max_block_elements=1)
    sharded = build_magi2_aimer_pruning_plan_from_shards(
        skeleton, tmp_path, keep_fraction=0.5, max_block_elements=1,
    )
    assert sharded == plan
    assert plan.criterion == "aimer"
    assert plan.kept_by_head == {"mlp.moe_mlp": ((0, 1), (2, 3))}
    assert verify_magi2_pruning_source(transformer, plan) == plan.topology_digest()
    with torch.no_grad():
        layer.W_down[0, 0, 0] = 2
    with pytest.raises(ValueError, match="fingerprint"):
        verify_magi2_pruning_source(transformer, plan)


def test_magi2_mixture_basis_preserves_packed_down_and_selected_group_order(tmp_path) -> None:
    from safetensors.torch import save_file

    from mirai.core.models.magi2_preview.basis_experts import (
        Magi2MixtureBasisExpertStore, stream_factorize_magi2_mixture_basis_experts,
    )
    from mirai.core.models.magi2_preview.quantized_experts import MAGI2_NF4_STORE_ATTR
    from mirai.core.models.compressed_weights.factorization.mixture_basis import (
        MixtureBasisBlockSource, factorize_mixture_basis_experts,
    )

    layer = _reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, hidden_size=16,
        expert_intermediate_size=16, num_heads=1, num_experts=2, top_k=1,
    )
    save_file(_container(layer).state_dict(), str(tmp_path / "model.safetensors"))
    gate = layer.W_gate.transpose(-1, -2)
    reads = []

    def read(groups, rows):
        reads.append((groups.stop - groups.start, rows.stop - rows.start))
        return gate[groups, rows]

    options = dict(rank=2, basis_count=2, optimization_steps=1, expert_batch_size=1, row_chunk_size=5)
    bounded = factorize_mixture_basis_experts(MixtureBasisBlockSource(tuple(gate.shape), read), **options)
    dense = factorize_mixture_basis_experts(gate, **options)
    assert reads and all(groups <= 1 and rows <= 5 for groups, rows in reads)
    torch.testing.assert_close(bounded.transforms, dense.transforms, rtol=0, atol=0)
    torch.testing.assert_close(bounded.bases, dense.bases, rtol=0, atol=0)
    skeleton = _container(_reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, hidden_size=16,
        expert_intermediate_size=16, num_heads=1, num_experts=2, top_k=1,
        routed_weight_device="meta",
    ))
    streamed = stream_factorize_magi2_mixture_basis_experts(
        skeleton, checkpoint_dir=str(tmp_path), rank=2, basis_count=2,
        optimization_steps=1, down_format="fp8", blocksize=64,
    )["mlp.moe_mlp"]
    assert streamed.is_fully_loaded()
    assert not hasattr(skeleton.mlp.moe_mlp, "W_gate")
    store = Magi2MixtureBasisExpertStore(num_groups=2, down_format="fp8")
    for key in ("W_gate", "W_up", "W_down"):
        store.factorize_projection(
            key, getattr(layer, key), rank=2, basis_count=2, optimization_steps=1,
            checkpoint_interval=1, factor_dtype="float32",
        )
        del layer._parameters[key]
        kwargs = dict(device="cpu", dtype=torch.float32)
        whole = store.materialize_segment(key, 0, 2, **kwargs)
        selected = store.materialize_segment(key, 0, 3, group_ids=torch.tensor([1, 0, 1]), **kwargs)
        torch.testing.assert_close(selected, whole[[1, 0, 1]])
        if key == "W_down":
            torch.testing.assert_close(whole, store.down.materialize_segment(key, 0, 2, **kwargs), rtol=0, atol=0)
    assert store.is_fully_loaded()
    layer.add_module(MAGI2_NF4_STORE_ATTR, store)
    artifact = save_magi2_nf4_packed_state(tmp_path / "mixture", _container(layer))
    with pytest.raises(ValueError, match="Invalid MAGI-2 mixture-basis factors"):
        load_magi2_nf4_packed_state(
            artifact, skeleton, blocksize=64, quant_format="mixture_basis",
            expected_mixture_basis=(3, 2, "fp8"),
        )
    restored = load_magi2_nf4_packed_state(
        artifact, skeleton, blocksize=64, quant_format="mixture_basis",
        expected_mixture_basis=(2, 2, "fp8"),
    )["mlp.moe_mlp"]
    assert dict(restored.named_buffers()).keys() == dict(store.named_buffers()).keys()
    for name, value in store.named_buffers():
        torch.testing.assert_close(dict(restored.named_buffers())[name], value, rtol=0, atol=0)
    streamed_restore = load_magi2_nf4_packed_state(
        artifact, skeleton, blocksize=64, quant_format="mixture_basis",
        expected_mixture_basis=(2, 2, "fp8"), range_read_backend="staged", stream_prefetch_depth=2,
    )["mlp.moe_mlp"]
    assert set(dict(streamed_restore.named_buffers())) == {"W_gate_bases", "W_up_bases"}
    for key in ("W_gate", "W_up", "W_down"):
        options = dict(device="cpu", dtype=torch.float32, group_ids=torch.tensor([1, 0, 1]))
        streamed_restore.prefetch_segment(key, 0, 3, **options)
        torch.testing.assert_close(
            streamed_restore.materialize_segment(key, 0, 3, **options),
            restored.materialize_segment(key, 0, 3, **options), rtol=0, atol=0,
        )
    assert streamed_restore._packed_range_reader.snapshot()["prefetch_consumed"] == 6
    _check_scoped_basis_reuse(streamed_restore, "W_gate")
    x = torch.randn(3, 1, 16, requires_grad=True)
    backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"))
    output = backend.execute(layer, x, *layer._route(x))
    torch.testing.assert_close(
        backend.execute(skeleton.mlp.moe_mlp, x, *layer._route(x)), output, rtol=0, atol=0,
    )
    assert torch.isfinite(output).all()
    assert torch.isfinite(torch.autograd.grad(output.sum(), x)[0]).all()


def _check_scoped_basis_reuse(store, key):
    from mirai.core.models.compressed_weights.packed.packed_stream import reuse_packed_rows

    options = dict(device="cpu", dtype=torch.float64, group_ids=torch.tensor([1, 0]))
    expected = store.materialize_segment(key, 0, 2, **options)
    with reuse_packed_rows(1 << 20) as cache:
        for _ in range(2):
            actual = store.materialize_segment(key, 0, 2, **options)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(cache.shared) == 1 and cache.hits == 1
        assert cache.saved_bytes == (1 << 20) - cache.remaining
    assert not cache.shared


def test_magi2_shared_basis_reconstructs_selected_native_groups(tmp_path) -> None:
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from mirai.core.models.magi2_preview.basis_experts import (
        Magi2SharedBasisExpertStore, factorize_magi2_shared_basis_experts,
        fingerprint_magi2_basis_checkpoint,
        stream_factorize_magi2_shared_basis_experts,
    )

    generator = torch.Generator().manual_seed(7)
    store = Magi2SharedBasisExpertStore(num_groups=4)
    for key, shape in {"W_gate": (8, 16), "W_up": (8, 16), "W_down": (16, 8)}.items():
        if shape[0] < shape[1]:
            source = torch.randn(4, 8, 2, generator=generator) @ torch.randn(2, 16, generator=generator)
        else:
            source = torch.randn(16, 2, generator=generator) @ torch.randn(4, 2, 8, generator=generator)
        store.factorize_projection(key, source, rank=2, factor_dtype="float32")
        actual = store.materialize_segment(
            key, 1, 4, dtype=torch.float32, device="cpu", group_ids=torch.tensor([0, 3, 1, 3]),
        )
        torch.testing.assert_close(actual, source[[3, 1, 3]], rtol=2e-5, atol=1e-5)
    assert store.is_fully_loaded()
    assert store.payload_bytes() < 3 * 4 * 8 * 16 * 4
    blocks = []
    long_source = source.repeat(5, 1, 1)

    def read_block(start, stop):
        blocks.append((start, stop))
        return long_source[start:stop]

    bounded = Magi2SharedBasisExpertStore(num_groups=20)
    bounded.factorize_projection_blocks(
        "W_down", read_block, shape=tuple(long_source.shape), source_dtype=torch.float32,
        rank=2, factor_dtype="float32",
    )
    assert blocks == [(0, 8), (8, 16), (16, 20)] * 2
    torch.testing.assert_close(
        bounded.materialize_segment("W_down", 15, 18, dtype=torch.float32, device="cpu"),
        long_source[15:18], rtol=2e-5, atol=1e-5,
    )
    layer = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    transformer = _container(layer)
    save_file(transformer.state_dict(), str(tmp_path / "model.safetensors"))
    skeleton = _container(_reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, routed_weight_device="meta",
    ))
    streamed = stream_factorize_magi2_shared_basis_experts(
        skeleton, checkpoint_dir=str(tmp_path), rank=2,
    )["mlp.moe_mlp"]
    installed = factorize_magi2_shared_basis_experts(transformer, rank=2)["mlp.moe_mlp"]
    assert installed.is_fully_loaded()
    assert not hasattr(skeleton.mlp.moe_mlp, "W_gate")
    for key, value in installed.named_buffers():
        torch.testing.assert_close(dict(streamed.named_buffers())[key], value, rtol=0, atol=0)
    artifact = save_magi2_nf4_packed_state(tmp_path / "basis", transformer)
    target = _container(_reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, routed_weight_device="meta",
    ))
    with pytest.raises(ValueError, match="Invalid shared-basis factors"):
        load_magi2_nf4_packed_state(
            artifact, target, blocksize=64, quant_format="shared_basis", expected_shared_basis_rank=3,
        )
    assert target.mlp.moe_mlp.W_gate.is_meta
    loaded = load_magi2_nf4_packed_state(
        artifact, target, blocksize=64, quant_format="shared_basis", expected_shared_basis_rank=2,
    )["mlp.moe_mlp"]
    for key, value in installed.named_buffers():
        torch.testing.assert_close(dict(loaded.named_buffers())[key], value, rtol=0, atol=0)
    ranged = load_magi2_nf4_packed_state(
        artifact, target, blocksize=64, quant_format="shared_basis",
        expected_shared_basis_rank=2, range_read_backend="staged", stream_prefetch_depth=2,
    )["mlp.moe_mlp"]
    assert all(name.endswith("_basis") for name, _ in ranged.named_buffers())
    options = dict(device="cpu", dtype=torch.float32, group_ids=torch.tensor([7, 0, 7]))
    ranged.prefetch_segment("W_up", 0, 3, **options)
    torch.testing.assert_close(
        ranged.materialize_segment("W_up", 0, 3, **options),
        loaded.materialize_segment("W_up", 0, 3, **options), rtol=0, atol=0,
    )
    assert ranged._packed_range_reader.snapshot()["prefetch_consumed"] == 1
    _check_scoped_basis_reuse(ranged, "W_up")
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = transformer
    pipeline.model_config = SimpleNamespace(params=SimpleNamespace(variant="test"))
    pipeline._expert_shared_basis_rank = 2
    pipeline._expert_pruning_plan_path = ""
    pipeline._nf4_blocksize = 64
    pipeline._expert_rotation_group_size = 0
    pipeline._expert_basis_source_sha256 = fingerprint_magi2_basis_checkpoint(str(tmp_path))
    packed = pipeline.save_packed_frozen_weight_state(
        tmp_path / "bound-basis", metadata={"model_variant": "test", "denoiser_subfolder": "transformer"},
    )
    pipeline._packed_expert_state_path = str(packed)
    pipeline._restore_packed_experts(target, shared_basis_rank=2)
    from safetensors.torch import load_file

    checkpoint = tmp_path / "model.safetensors"
    weights = load_file(str(checkpoint))
    weights["mlp.moe_mlp.W_gate"] = weights["mlp.moe_mlp.W_gate"] + 1
    changed = tmp_path / "changed"
    changed.mkdir()
    save_file(weights, str(changed / "model.safetensors"))
    pipeline._expert_basis_source_sha256 = fingerprint_magi2_basis_checkpoint(str(changed))
    with pytest.raises(ValueError, match="magi2_basis_source_sha256"):
        pipeline._restore_packed_experts(target, shared_basis_rank=2)
    tokens = torch.rand(2, layer.num_heads, layer.d_head, requires_grad=True)
    backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"))
    output = backend.execute(layer, tokens, *layer._route(tokens))
    assert torch.isfinite(output).all()
    assert torch.isfinite(torch.autograd.grad(output.sum(), tokens)[0]).all()


def test_magi2_hierarchical_merge_keeps_logical_routing_and_compacts_each_head(tmp_path, monkeypatch) -> None:
    from copy import deepcopy
    from dataclasses import replace
    import json
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from mirai.core.models.magi2_preview.expert_pruning import (
        Magi2ExpertConsolidationPlan, apply_magi2_hierarchical_merge,
        build_magi2_hierarchical_merge_plan, observe_magi2_hierarchical_merge_head,
        build_magi2_hierarchical_merge_plan_from_evidence,
        stream_merge_magi2_experts,
    )
    from mirai.core.moe.calibration.prototypes import MeanExpertOutputAccumulator, PrototypeCalibrationEvidence
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewModelFamilyProvider
    from mirai.core.training.calibration import expert_prototypes

    layer = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    layer.router.expert_bias.copy_(layer.router.expert_bias_ema)
    reference = deepcopy(layer)
    transformer = _container(layer)
    evidence = []
    for positions in ((0.0, 0.1, 6.0, 6.1), (0.0, 6.0, 0.1, 6.1)):
        positions = torch.tensor(positions, dtype=torch.float64)
        evidence.append(PrototypeCalibrationEvidence(
            torch.ones(4), torch.tensor([1, 3, 2, 2]), (positions[:, None] - positions).abs(),
            distance_metric="mean_output_euclidean",
        ))
    plan = build_magi2_hierarchical_merge_plan(
        transformer, {"mlp.moe_mlp": tuple(evidence)}, reduction_ratio=0.5,
    )
    tokens = torch.randn(5, 2, layer.d_head)
    before = layer._route(tokens)
    for head in range(2):
        accumulator = MeanExpertOutputAccumulator(layer.num_experts)
        observe_magi2_hierarchical_merge_head(layer, head, tokens[:, head], accumulator)
        observation = accumulator.evidence()
        torch.testing.assert_close(observation.selected_count, before[1][head].flatten().bincount(minlength=4))
        assert observation.distance_metric == "mean_output_euclidean"
    provider = Magi2PreviewModelFamilyProvider()
    monkeypatch.setattr(expert_prototypes, "get_model_family_provider", lambda _: provider)
    monkeypatch.setattr(expert_prototypes, "resolve_step_sampling_context", lambda _: None)
    monkeypatch.setattr(expert_prototypes, "_build_training_batch_factory", lambda **_: lambda step: tokens.flatten(1))
    trainer = SimpleNamespace(
        pipeline=SimpleNamespace(transformer=transformer), begin_validation=lambda: None,
        end_validation=lambda _: None, compute_loss=lambda batch, **_: layer._forward_impl(batch),
    )
    session = SimpleNamespace(
        trainer=trainer, manifest=SimpleNamespace(dataset_snapshot_id="data", model_snapshot_id="base", config_snapshot_id="config"),
        config=SimpleNamespace(
            model=SimpleNamespace(type="magi2-preview", params=SimpleNamespace(expert_consolidation="hierarchical_output")),
            memory=SimpleNamespace(frozen_weight_packed_state_path=""),
        ),
    )
    evidence_path = tmp_path / "merge-evidence.safetensors"
    report = expert_prototypes.run_prototype_calibration_session(
        session, output_path=evidence_path, calibration_steps=1, max_block_elements=1,
        max_output_tokens_per_observation=3,
    )
    assert all(item["output_tokens_per_expert"] == 3 for item in report.modules.values())
    assert not hasattr(layer, "_mirai_prototype_callbacks")
    calibrated = build_magi2_hierarchical_merge_plan_from_evidence(transformer, evidence_path, reduction_ratio=0.5)
    assert calibrated.source_weight_fingerprint == plan.source_weight_fingerprint
    path = tmp_path / "merge.json"
    plan.save(path)
    restored = Magi2ExpertConsolidationPlan.load(path)
    assert restored == plan
    assert restored.topology_digest() == plan.topology_digest()
    save_file(transformer.state_dict(), str(tmp_path / "model.safetensors"))
    skeleton = _container(_reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, routed_weight_device="meta",
    ))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        stream_merge_magi2_experts(skeleton, replace(plan, source_weight_fingerprint="sha256:wrong"), tmp_path)
    assert skeleton.mlp.moe_mlp.W_gate.is_meta
    preloaded, stores = stream_merge_magi2_experts(skeleton, restored, tmp_path)
    assert not stores
    assert preloaded == set(skeleton.state_dict())
    apply_magi2_hierarchical_merge(transformer, restored)
    assert layer.num_experts == 4
    assert layer._mirai_expert_aliases == (0, 0, 1, 1, 2, 3, 2, 3)
    for key, value in transformer.state_dict().items():
        torch.testing.assert_close(skeleton.state_dict()[key], value, rtol=0, atol=0)
    for current, prior in zip(layer._route(tokens), before, strict=True):
        torch.testing.assert_close(current, prior, rtol=0, atol=0)
    with torch.no_grad():
        for key in ("W_gate", "W_up", "W_down"):
            source = getattr(reference, key)
            compact = getattr(layer, key)
            torch.testing.assert_close(compact[0], 0.25 * source[0] + 0.75 * source[1])
            assert compact.shape[0] == 4
            source.copy_(compact[list(layer._mirai_expert_aliases)])
    torch.testing.assert_close(
        layer._forward_impl(tokens.flatten(1)), reference._forward_impl(tokens.flatten(1)),
        rtol=0, atol=0,
    )
    backend = Magi2GroupedMoEBackend(Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"))
    x = tokens.detach().requires_grad_(True)
    probs, ids = layer._route(x)
    grouped = backend.execute(layer, x, probs, ids)
    expected = reference._forward_impl(x.flatten(1)).view_as(x)
    torch.testing.assert_close(grouped, expected, rtol=2e-5, atol=1e-5)
    actual_dx = torch.autograd.grad(grouped.square().sum(), x)[0]
    reference_probs, reference_ids = reference._route(x)
    grouped_reference = backend.execute(reference, x, reference_probs, reference_ids)
    expected_dx = torch.autograd.grad(grouped_reference.square().sum(), x)[0]
    torch.testing.assert_close(actual_dx, expected_dx, rtol=5e-5, atol=5e-5)
    branch_plan = backend.plan_branches(layer, x.detach(), probs.detach(), ids)
    assert branch_plan.groups == 4
    torch.testing.assert_close(
        branch_plan.combine_branch_features(branch_plan.compute_branch_features(None)),
        expected.detach(), rtol=2e-5, atol=1e-5,
    )
    duplicate_ids = torch.tensor([[0, 1], [0, 2]])[:, None, :].expand(2, tokens.shape[0], 2)
    coefficients = torch.rand(duplicate_ids.shape, requires_grad=True)
    visited_rows = []
    branch_features = backend.branch_features

    def record_branches(module, inputs, rows, offsets, forward_backend, dx_backend):
        visited_rows.append(rows.numel())
        return branch_features(module, inputs, rows, offsets, forward_backend, dx_backend)

    backend.branch_features = record_branches
    compact = backend.execute(layer, x, coefficients, duplicate_ids)
    expanded = backend.execute(reference, x, coefficients, duplicate_ids)
    assert visited_rows == [tokens.shape[0] * 2, tokens.shape[0] * 4]
    torch.testing.assert_close(compact, expanded, rtol=2e-5, atol=1e-5)
    for actual, wanted in zip(
        torch.autograd.grad(compact.sum(), (x, coefficients)),
        torch.autograd.grad(expanded.sum(), (x, coefficients)),
        strict=True,
    ):
        torch.testing.assert_close(actual, wanted, rtol=5e-5, atol=5e-5)
    from mirai.core.models.magi2_preview.quantized_experts import _new_expert_store

    packed = _container(_reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, routed_weight_device="meta",
    ))
    preloaded, stores = stream_merge_magi2_experts(packed, restored, tmp_path, quant_format="fp8")
    packed_layer = packed.mlp.moe_mlp
    store = stores["mlp.moe_mlp"]
    assert set(packed.state_dict()) == preloaded
    assert store.num_groups == 4
    reference_store = _new_expert_store(num_groups=4, blocksize=64, quant_format="fp8")
    for key in ("W_gate", "W_up", "W_down"):
        reference_store.quantize_dense(key, getattr(layer, key))
        args = dict(device=torch.device("cpu"), dtype=torch.float32)
        weights = store.materialize_segment(key, 0, 4, **args)
        torch.testing.assert_close(weights, reference_store.materialize_segment(key, 0, 4, **args), rtol=0, atol=0)
        getattr(reference, key).data.copy_(weights[list(layer._mirai_expert_aliases)])
    packed_backend = Magi2QuantizedGroupedMoEBackend(backend.plan)
    packed_output = packed_backend.execute(packed_layer, tokens, *packed_layer._route(tokens))
    dense_output = backend.execute(reference, tokens, *reference._route(tokens))
    torch.testing.assert_close(packed_output, dense_output, rtol=2e-5, atol=1e-5)
    artifact = save_magi2_nf4_packed_state(
        tmp_path / "merged", packed, consolidation_digest=restored.topology_digest(),
    )
    target = _container(_reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, routed_weight_device="meta",
    ))
    preloaded, unmaterialized = stream_merge_magi2_experts(
        target, restored, tmp_path, prepare_packed_restore=True,
    )
    assert not unmaterialized
    assert target.mlp.moe_mlp.W_down.is_meta
    with pytest.raises(ValueError, match="consolidation lineage"):
        load_magi2_nf4_packed_state(
            artifact, target, blocksize=64, quant_format="fp8", expected_consolidation_digest=b"0" * 32,
        )
    restored_store = load_magi2_nf4_packed_state(
        artifact, target, blocksize=64, quant_format="fp8",
        expected_consolidation_digest=restored.topology_digest(),
    )["mlp.moe_mlp"]
    assert set(target.state_dict()) == preloaded
    for key, value in store.named_buffers():
        torch.testing.assert_close(dict(restored_store.named_buffers())[key], value, rtol=0, atol=0)
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["layers"]["mlp.moe_mlp"]["logical_to_physical"][0] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible expert aliases"):
        load_magi2_nf4_packed_state(
            artifact, target, blocksize=64, quant_format="fp8",
            expected_consolidation_digest=restored.topology_digest(),
        )


def test_magi2_diet_head_replay_matches_native_expert_deletion() -> None:
    from copy import deepcopy

    from mirai.core.models.magi2_preview.expert_pruning import (
        apply_magi2_expert_pruning, build_magi2_diet_pruning_plan,
        capture_magi2_diet_head, select_magi2_diet_pruning_plan,
    )
    from mirai.core.moe.calibration.diet import (
        DietODLConfig, DietPairedCapture, derive_diet_signatures, replay_deletion_responses,
    )

    model = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
    layer = model.mlp.moe_mlp
    tokens = torch.randn(3, 2, layer.d_head)
    captures = tuple(capture_magi2_diet_head(layer, head, tokens[:, head]) for head in range(2))
    original = layer._forward_impl(tokens.flatten(1)).view_as(tokens)
    pruned = deepcopy(model)
    name = "mlp.moe_mlp"
    deletion = build_magi2_diet_pruning_plan(pruned, {name: ((0, 2, 3), (0, 1, 3))})
    apply_magi2_expert_pruning(pruned, deletion)
    observed = pruned.mlp.moe_mlp._forward_impl(tokens.flatten(1)).view_as(tokens) - original
    for head, deleted in enumerate((1, 2)):
        replay = replay_deletion_responses(captures[head])[deleted]
        torch.testing.assert_close(replay.float(), observed[:, head], rtol=1e-4, atol=1e-5)
    evidence = tuple(
        derive_diet_signatures(
            DietPairedCapture(
                capture, capture_magi2_diet_head(layer, head, -tokens[:, head]),
                pair_ids=torch.zeros(3, dtype=torch.long), token_positions=torch.arange(3),
            ),
            guidance_scale=3.0,
        )
        for head, capture in enumerate(captures)
    )
    plan = select_magi2_diet_pruning_plan(
        model, {name: evidence}, keep_fraction=0.5,
        config=DietODLConfig(random_restarts=0, anneal_steps=0),
    )
    assert plan.criterion == "diet"
    assert plan.source_weight_fingerprint == deletion.source_weight_fingerprint
    assert [len(ids) for ids in plan.kept_by_head[name]] == [2, 2]


def test_magi2_diet_observers_align_video_rows_across_cfg_branches(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.expert_pruning import (
        build_magi2_diet_pruning_plan_from_evidence, capture_magi2_diet_head,
    )
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewModelFamilyProvider
    from mirai.core.moe.calibration.diet import DietPairedCapture, derive_diet_signatures, load_diet_evidence
    from mirai.core.training.calibration import diet
    from mirai.vendors.magi2_preview.model.magi2_preview import ModalityDispatcher, MultiHeadMoELayer

    layer = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    transformer = _container(layer)
    parent = transformer.mlp
    parent.pre_norm = lambda values, **_: values
    parent.split_linear = torch.nn.Identity()
    parent.merge_linear = torch.nn.Identity()
    parent._shared_expert_forward = lambda values, _: torch.zeros_like(values)
    provider = Magi2PreviewModelFamilyProvider()
    pipeline = SimpleNamespace(transformer=transformer, get_training_model=lambda: transformer)
    targets = provider.build_diet_calibration_targets(pipeline)
    video = torch.randn(2, layer.num_heads * layer.d_head)

    def generate(**kwargs):
        assert kwargs["cfg_mode"] == "paired"
        for sign, modalities in ((1, [0, 1, 0, 2]), (-1, [2, 0, 1, 1, 0])):
            mapping = torch.tensor(modalities)
            values = torch.randn(len(modalities), video.shape[-1])
            values[mapping == 0] = sign * video
            dispatcher = ModalityDispatcher(mapping, 3)
            MultiHeadMoELayer.forward(parent, dispatcher._permute(values), dispatcher)

    monkeypatch.setattr(diet, "get_model_family_provider", lambda _: provider)
    config = SimpleNamespace(
        memory=SimpleNamespace(),
        model=SimpleNamespace(type="magi2-preview", params=SimpleNamespace(
            expert_pruning="prune", expert_pruning_criterion="diet",
        )),
    )
    output = tmp_path / "diet.safetensors"
    diet.run_diet_calibration_session(
        SimpleNamespace(cfg=config, pipeline=pipeline, generate=generate),
        requests=[diet.DietCalibrationRequest("p", "n", 0, 1, 3.0, 1, 16, 16)],
        output_path=output, samples_per_layer=2, source_packed_state=None,
        calibration_manifest_id="manifest", config_snapshot_id="config",
    )
    evidence, lineage = load_diet_evidence(output)
    assert lineage.dense_source_sha256 == provider.diet_dense_source_fingerprint(pipeline)
    for head, name in enumerate(targets):
        values = video[:, head * layer.d_head:(head + 1) * layer.d_head]
        pair = DietPairedCapture(
            capture_magi2_diet_head(layer, head, values),
            capture_magi2_diet_head(layer, head, -values),
            pair_ids=torch.zeros(2, dtype=torch.long), token_positions=torch.arange(2),
        )
        expected = derive_diet_signatures(pair, guidance_scale=3.0)
        assert evidence[name].topology == expected.topology
        torch.testing.assert_close(evidence[name].signatures, expected.signatures.float())
    assert not hasattr(parent, "_mirai_diet_callbacks")
    plan = build_magi2_diet_pruning_plan_from_evidence(transformer, output, keep_fraction=0.5)
    assert plan.source_weight_fingerprint == f"sha256:{lineage.dense_source_sha256}"
    with torch.no_grad():
        layer.W_gate[0, 0, 0].add_(1)
    with pytest.raises(ValueError, match="different MAGI-2 dense source"):
        build_magi2_diet_pruning_plan_from_evidence(transformer, output, keep_fraction=0.5)


def test_pruning_calibration_keeps_head_local_route_ids(monkeypatch) -> None:
    from mirai.core.models.magi2_preview.expert_pruning import (
        build_magi2_expert_pruning_plan, build_magi2_pruning_calibration_targets,
    )
    from mirai.core.moe.calibration.pruning import (
        ExpertPruningRoutedOutputObserver, ExpertPruningSaliencyAccumulator,
    )

    layer = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    transformer = _container(layer)
    target, = build_magi2_pruning_calibration_targets(transformer).values()
    assert target.num_experts == 8
    tokens = torch.ones(2, layer.num_heads * layer.d_head)
    ids = torch.tensor([[[0, 1], [0, 1]], [[0, 2], [0, 2]]])
    weights = torch.tensor([[[0.25, 0.75], [0.5, 0.5]], [[0.2, 0.8], [0.9, 0.1]]])
    monkeypatch.setattr(layer, "_route", lambda _: (weights, ids))
    expected = layer._forward_impl(tokens)
    accumulator = ExpertPruningSaliencyAccumulator(target.num_experts, criterion="reap")
    target.host.set_expert_output_observer(ExpertPruningRoutedOutputObserver(accumulator))
    torch.testing.assert_close(layer._forward_impl(tokens), expected)
    evidence = accumulator.evidence()
    assert evidence.selected_count.tolist() == [2, 2, 0, 0, 2, 0, 2, 0]
    ones = torch.ones(layer.d_head)
    gate = (ones @ layer.W_gate).clamp(max=7.0)
    up = (ones @ layer.W_up).clamp(min=-7.0, max=7.0)
    hidden = gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
    norms = torch.bmm(hidden[:, None, :], layer.W_down).flatten(1).double().norm(dim=1)
    expected_weights = torch.tensor([0.75, 1.25, 0, 0, 1.1, 0, 0.9, 0], dtype=torch.float64)
    torch.testing.assert_close(evidence.score_sum, norms * expected_weights, rtol=2e-6, atol=1e-6)
    scores = evidence.scores()
    flat = build_magi2_expert_pruning_plan(transformer, {target.name: scores}, criterion="reap", keep_fraction=0.5)
    assert flat.kept_by_head[target.name] == ((0, 1), (0, 2))


def test_pruned_attention_adapter_restores_only_to_verified_source(tmp_path, monkeypatch) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from safetensors.torch import save_file
    from mirai.core.training.adapters import load_adapter_payload, normalize_adapter_state, save_kohya_adapter_safetensors
    from mirai.core.training.optim.ema import init_ema_state, update_ema_state
    from mirai.core.models.magi2_preview.expert_pruning import (
        apply_magi2_expert_pruning, build_magi2_expert_pruning_plan,
        stream_prune_magi2_experts, verify_magi2_pruning_source,
    )
    from mirai.vendors.magi2_preview.common import magi2_config
    from mirai.vendors.magi2_preview.model import magi2_preview as vendored_model
    from mirai.vendors.magi2_preview.model.magi2_preview import CustomGroupedLinear
    from mirai.vendors.magi2_preview.pipeline import preview_data_proxy

    def fixture():
        root = torch.nn.Module()
        root.layer = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
        root.layer.attention = torch.nn.Module()
        root.layer.attention.linear_proj = CustomGroupedLinear(16, 16, 1, 1, 1, dtype=torch.float32)
        with torch.no_grad():
            root.layer.attention.linear_proj.weight.normal_(std=0.1)
            router = root.layer.mlp.moe_mlp.router
            router.expert_bias_ema.copy_(router.expert_bias)
        pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.transformer = root
        return pipeline

    config = SimpleNamespace(type="lora", target_preset="attn_only", rank=2, alpha=2.0)
    source, target = fixture(), fixture()
    name = "layer.mlp.moe_mlp"
    plan = build_magi2_expert_pruning_plan(
        source.transformer, {name: torch.arange(8).view(2, 4)}, criterion="reap", keep_fraction=0.5,
    )
    save_file(source.transformer.state_dict(), str(tmp_path / "model.safetensors"))
    path = tmp_path / "pruning.json"
    plan.save(path)
    apply_magi2_expert_pruning(source.transformer, plan)
    source._expert_pruning_digest = plan.topology_digest()
    source.set_adapter_config(config)
    source_adapter = source.transformer.layer.attention.linear_proj.parametrizations.weight[0]
    with torch.no_grad():
        source_adapter.lora_b.fill_(0.25)
    payload = source.state_dict()
    target.set_adapter_config(config)
    with pytest.raises(ValueError, match="pruning topology"):
        target.load_adapter_state(payload)
    routed = target.transformer.layer.mlp.moe_mlp
    with torch.no_grad():
        routed.gate[0, 0] += 1
    with pytest.raises(ValueError, match="fingerprint"):
        verify_magi2_pruning_source(target.transformer, plan)
    target = fixture()
    config_stub = SimpleNamespace(
        arch_config=None, engine_config=SimpleNamespace(),
        evaluation_config=SimpleNamespace(data_proxy_config=None),
    )
    monkeypatch.setattr(magi2_config, "load_config", lambda _: config_stub)
    monkeypatch.setattr(vendored_model, "Transformer", lambda *args, **kwargs: target.transformer)
    monkeypatch.setattr(preview_data_proxy, "Magi2DataProxy", lambda _: None)
    target.options = SimpleNamespace(config_path="")
    target.model_config = SimpleNamespace(path=str(tmp_path), params=SimpleNamespace(variant="test"))
    streamed = fixture()
    streamed.options = target.options
    streamed.model_config = target.model_config
    streamed._expert_pruning_plan_path = str(path)
    streamed._quantize_experts_on_load = False
    streamed._packed_expert_state_path = ""
    streamed._configure_attention_backend = lambda _: None

    def build_skeleton(*args, **kwargs):
        assert kwargs["routed_weight_device"] == "meta"
        layer = streamed.transformer.layer.mlp.moe_mlp
        for key in ("W_gate", "W_up", "W_down"):
            setattr(layer, key, torch.nn.Parameter(getattr(layer, key).to("meta")))
        return streamed.transformer

    monkeypatch.setattr(vendored_model, "Transformer", build_skeleton)
    skeleton = build_skeleton(routed_weight_device="meta")
    with pytest.raises(ValueError, match="fingerprint"):
        stream_prune_magi2_experts(
            skeleton, replace(plan, source_weight_fingerprint="sha256:wrong"), tmp_path,
        )
    assert skeleton.layer.mlp.moe_mlp.W_gate.is_meta
    assert skeleton.layer.mlp.moe_mlp.num_experts == 4
    _, streamed.transformer, _ = streamed._build_model()
    assert streamed._expert_pruning_digest == plan.topology_digest()
    expected_routed = source.transformer.layer.mlp.moe_mlp
    actual_routed = streamed.transformer.layer.mlp.moe_mlp
    assert actual_routed.num_experts == expected_routed.num_experts == 2
    for key, value in expected_routed.state_dict().items():
        torch.testing.assert_close(actual_routed.state_dict()[key], value, rtol=0, atol=0)

    from mirai.core.models.magi2_preview.quantized_experts import _new_expert_store

    streamed = fixture()
    streamed.options = target.options
    streamed.model_config = target.model_config
    streamed._expert_pruning_plan_path = str(path)
    streamed._quantize_experts_on_load = True
    streamed._frozen_weight_quantization = "fp8"
    streamed._expert_precision_plan_path = ""
    streamed._packed_expert_state_path = ""
    streamed._configure_attention_backend = lambda _: None
    _, streamed.transformer, _ = streamed._build_model()
    packed_layer = streamed.transformer.layer.mlp.moe_mlp
    store = streamed._expert_stores[name]
    assert packed_layer.num_experts == 2
    assert not hasattr(packed_layer, "W_gate")
    assert streamed._expert_pruning_digest == plan.topology_digest()
    torch.testing.assert_close(packed_layer.gate, expected_routed.gate, rtol=0, atol=0)
    reference = _new_expert_store(num_groups=4, blocksize=64, quant_format="fp8")
    for key in ("W_gate", "W_up", "W_down"):
        reference.quantize_dense(key, getattr(expected_routed, key))
        kwargs = dict(device=torch.device("cpu"), dtype=torch.float32)
        torch.testing.assert_close(
            store.materialize_segment(key, 0, 4, **kwargs),
            reference.materialize_segment(key, 0, 4, **kwargs),
            rtol=0, atol=0,
        )

    from mirai.core.models.magi2_preview.packed_experts import (
        Magi2PackedExpertStateError, load_magi2_nf4_packed_state,
    )

    artifact = streamed.save_packed_frozen_weight_state(
        tmp_path / "packed", metadata={"model_variant": "test", "denoiser_subfolder": "transformer"},
    )
    with pytest.raises(Magi2PackedExpertStateError, match="pruning lineage"):
        load_magi2_nf4_packed_state(artifact, target.transformer, blocksize=64, quant_format="fp8")
    streamed = fixture()
    streamed.options = target.options
    streamed.model_config = target.model_config
    streamed._expert_pruning_plan_path = str(path)
    streamed._quantize_experts_on_load = False
    streamed._frozen_weight_quantization = "fp8"
    streamed._nf4_blocksize = 64
    streamed._expert_rotation_group_size = 0
    streamed._packed_expert_state_path = str(artifact)
    streamed._configure_attention_backend = lambda _: None
    _, streamed.transformer, _ = streamed._build_model()
    restored = streamed._expert_stores[name]
    assert streamed._expert_pruning_digest == plan.topology_digest()
    assert streamed.transformer.layer.mlp.moe_mlp.num_experts == 2
    for key, value in store.named_buffers():
        torch.testing.assert_close(dict(restored.named_buffers())[key], value, rtol=0, atol=0)
    wrong_survivors = replace(plan, kept_by_head={name: ((0, 1), (0, 1))})
    with pytest.raises(Magi2PackedExpertStateError, match="pruning lineage"):
        load_magi2_nf4_packed_state(
            artifact, streamed.transformer, blocksize=64, quant_format="fp8",
            expected_pruning_digest=wrong_survivors.topology_digest(),
        )

    monkeypatch.setattr(vendored_model, "Transformer", lambda *args, **kwargs: target.transformer)
    target._expert_pruning_adapter_source_plan_path = str(path)
    target._expert_pruning_plan_path = ""
    target._quantize_experts_on_load = False
    target._packed_expert_state_path = ""
    target._configure_attention_backend = lambda _: None
    _, target.transformer, _ = target._build_model()
    target.set_adapter_config(config)
    target.load_adapter_state(payload)
    routed = target.transformer.layer.mlp.moe_mlp
    assert routed.num_experts == 4
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, payload[key], rtol=0, atol=0)
    ema = update_ema_state(init_ema_state(payload), payload, decay=0.5)
    exported = save_kohya_adapter_safetensors(
        tmp_path / "adapter.safetensors", adapter_state=ema, rank=2, alpha=2.0,
        target_modules=["attention.linear_proj"], model_path=str(tmp_path),
    )
    target.load_adapter_state(normalize_adapter_state(load_adapter_payload(exported)))
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, payload[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="unexpected"):
        target.load_state_dict({**payload, f"{name}.gate": routed.gate}, strict=False)


@pytest.mark.parametrize("rotation_group_size", [0, 4])
def test_magi2_precision_calibration_uses_native_projection_layout(tmp_path, rotation_group_size, monkeypatch) -> None:
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.mixed_experts import (
        build_magi2_precision_calibration_targets,
        quantize_magi2_mixed_experts,
        stream_quantize_magi2_mixed_experts,
    )
    from mirai.core.moe.calibration.imatrix import ExpertImportanceAccumulator
    from mirai.core.moe.calibration.precision import allocate_tensor_precision
    from mirai.core.moe.calibration.router_repair import router_tensor_fingerprint
    from mirai.core.training.calibration.expert_precision import _measurement_evidence, _source_tensors

    layer = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32, hidden_size=32,
                        expert_intermediate_size=24, num_heads=2, num_experts=4, top_k=1)
    model = _container(layer)
    targets = build_magi2_precision_calibration_targets(
        model, blocksize=64, rotation_group_size=rotation_group_size,
    )
    name, target = next(iter(targets.items()))
    observer = ExpertImportanceAccumulator(
        num_experts=8, input_dims={"w1": 16, "w2": 24, "w3": 16},
    )
    layer.set_importance_calibration_observer(observer)
    try:
        inputs = torch.ones(2, 2, 16)
        layer._torch_forward(inputs, torch.ones(2, 2, 1), torch.zeros(2, 2, 1, dtype=torch.long))
    finally:
        layer.clear_importance_calibration_observer()
    observation = observer.evidence()
    assert observation.observation_counts["w2"].tolist() == [2, 0, 0, 0, 2, 0, 0, 0]
    assert _source_tensors(targets, include_router=True)[f"{name}.W_gate"] is layer.W_gate
    assert target.weights["w2"].shape == (8, 16, 24)
    rows = _measurement_evidence(targets, {name: observation}, formats=("fp8", "bf16"))
    assert len(rows) == 24
    assert any(row.routing_frequency == 0.0 and row.format_bytes["fp8"] > 0 for row in rows)
    peaks = _measurement_evidence(targets, {name: observation}, formats=("int2_peak", "int3_peak"))
    assert len(peaks) == 24
    assert all(row.format_bytes == {"int2_peak": 154, "int3_peak": 218} for row in peaks)
    peak_plan = allocate_tensor_precision(
        peaks, budget_bytes=154 * len(peaks), allowed_formats=("int2_peak", "int3_peak"),
        dataset_snapshot_id="synthetic", model_snapshot_id="synthetic", config_snapshot_id="synthetic",
        source_weight_fingerprint=router_tensor_fingerprint(_source_tensors(targets, include_router=True)),
    )
    assert all(item.quant_format == "int2_peak" for item in peak_plan.assignments)
    plan = allocate_tensor_precision(
        rows, budget_bytes=sum(row.format_bytes["fp8"] for row in rows),
        allowed_formats=("fp8", "bf16"), dataset_snapshot_id="synthetic",
        model_snapshot_id="synthetic", config_snapshot_id="synthetic",
        source_weight_fingerprint=router_tensor_fingerprint(
            _source_tensors(targets, include_router=bool(rotation_group_size)),
        ),
    )
    path = plan.save(tmp_path / "plan.json")
    from safetensors.torch import save_file
    from mirai.core.models.magi2_preview.expert_pruning import (
        build_magi2_expert_pruning_plan, stream_prune_magi2_experts,
    )

    with torch.no_grad():
        layer.router.expert_bias.copy_(layer.router.expert_bias_ema)
    pruning_plan = build_magi2_expert_pruning_plan(
        model, {name: torch.arange(8)}, criterion="reap", keep_fraction=0.5,
    )
    checkpoint = {key: value.double() for key, value in model.state_dict().items()}
    save_file(checkpoint, str(tmp_path / "model.safetensors"))
    streamed_model = _container(_reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, hidden_size=32,
        expert_intermediate_size=24, num_heads=2, num_experts=4, top_k=1,
        routed_weight_device="meta",
    ))
    if rotation_group_size:
        with pytest.raises(ValueError, match="fingerprint"):
            quantize_magi2_mixed_experts(model, plan_path=path, base_format="fp8", blocksize=64)
    store = quantize_magi2_mixed_experts(
        model, plan_path=path, base_format="fp8", blocksize=64,
        rotation_group_size=rotation_group_size,
    )[name]
    assert store.payload_bytes() == plan.estimated_bytes
    options = dict(
        checkpoint_dir=str(tmp_path), plan_path=path, base_format="fp8", blocksize=64,
        rotation_group_size=rotation_group_size,
    )
    tampered = f"{name}.gate" if rotation_group_size else f"{name}.W_gate"
    checkpoint[tampered].view(-1)[0] += 1
    save_file(checkpoint, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="fingerprint"):
        stream_quantize_magi2_mixed_experts(streamed_model, **options)
    assert hasattr(streamed_model.mlp.moe_mlp, "W_gate")
    checkpoint[tampered].view(-1)[0] -= 1
    save_file(checkpoint, str(tmp_path / "model.safetensors"))
    pruned_model = _container(_reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, hidden_size=32,
        expert_intermediate_size=24, num_heads=2, num_experts=4, top_k=1,
        routed_weight_device="meta",
    ))
    pruned_stores, preloaded = stream_quantize_magi2_mixed_experts(
        pruned_model, **options, pruning_plan=pruning_plan,
    )
    selected = [2, 3, 6, 7]
    route = pruned_model.mlp.moe_mlp
    assert route.num_experts == 2
    assert preloaded == {f"{name}.gate", f"{name}.router.expert_bias", f"{name}.router.expert_bias_ema"}
    torch.testing.assert_close(route.gate, layer.gate[selected], rtol=0, atol=0)
    artifact = save_magi2_nf4_packed_state(
        tmp_path / "pruned-mixed", pruned_model, pruning_digest=pruning_plan.topology_digest(),
    )
    restore_model = _container(_reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, hidden_size=32,
        expert_intermediate_size=24, num_heads=2, num_experts=4, top_k=1,
        routed_weight_device="meta",
    ))
    stream_prune_magi2_experts(restore_model, pruning_plan, tmp_path, prepare_packed_restore=True)
    restored = load_magi2_nf4_packed_state(
        artifact, restore_model, blocksize=64, quant_format="fp8",
        expected_pruning_digest=pruning_plan.topology_digest(),
        range_read_backend="staged",
        stream_prefetch_depth=2,
    )[name]
    assert restored.payload_bytes() == pruned_stores[name].payload_bytes()
    assert not list(restored.buffers())
    for key in ("W_gate", "W_up", "W_down"):
        kwargs = dict(device=torch.device("cpu"), dtype=torch.float32)
        original_rows = pruned_stores[name].materialize_segment(key, 0, 4, **kwargs)
        restored.prefetch_segment(key, 0, 4, **kwargs)
        torch.testing.assert_close(
            original_rows,
            store.materialize_segment(key, 0, 8, **kwargs)[selected], rtol=0, atol=0,
        )
        torch.testing.assert_close(restored.materialize_segment(key, 0, 4, **kwargs), original_rows, rtol=0, atol=0)
    assert restored._packed_range_reader.snapshot()["prefetch_consumed"] > 0
    from mirai.vendors.magi2_preview.common import magi2_config
    from mirai.vendors.magi2_preview.model import magi2_preview as vendored_model
    from mirai.vendors.magi2_preview.pipeline import preview_data_proxy

    config = SimpleNamespace(
        engine_config=SimpleNamespace(), arch_config=None,
        evaluation_config=SimpleNamespace(data_proxy_config=None),
    )
    monkeypatch.setattr(magi2_config, "load_config", lambda _: config)
    def build_transformer(_config, *, ep_size, routed_weight_device):
        assert ep_size == 1
        assert routed_weight_device == "meta"
        assert streamed_model.mlp.moe_mlp.W_gate.device.type == routed_weight_device
        return streamed_model

    monkeypatch.setattr(vendored_model, "Transformer", build_transformer)
    monkeypatch.setattr(preview_data_proxy, "Magi2DataProxy", lambda _: None)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.model_config = SimpleNamespace(path=str(tmp_path))
    pipeline.options = SimpleNamespace(config_path="")
    pipeline._quantize_experts_on_load = True
    pipeline._packed_expert_state_path = ""
    pipeline._expert_precision_plan_path = str(path)
    pipeline._expert_pruning_plan_path = ""
    pipeline._expert_rotation_group_size = rotation_group_size
    pipeline._nf4_blocksize = 64
    pipeline._frozen_weight_quantization = "fp8"
    pipeline._configure_attention_backend = lambda _: None
    pipeline._attach_moe_execution = lambda: None
    _, pipeline.transformer, _ = pipeline._build_model()
    streamed = pipeline._expert_stores[name]
    pipeline.enable_quantized_frozen_weights("fp8", precision_plan_path=str(path))
    assert pipeline._expert_stores[name] is streamed
    torch.testing.assert_close(pipeline.transformer.mlp.moe_mlp.gate, checkpoint[f"{name}.gate"].float())
    assert streamed.lineage == store.lineage
    for key in ("W_gate", "W_down", "W_up"):
        torch.testing.assert_close(
            streamed.materialize_segment(key, 0, 8, dtype=torch.float32, device="cpu"),
            store.materialize_segment(key, 0, 8, dtype=torch.float32, device="cpu"),
            rtol=0, atol=0,
        )
    if rotation_group_size:
        artifact = save_magi2_nf4_packed_state(tmp_path / "packed", model)
        restored_model = _container(_reduced_moe(
            device=torch.device("cpu"), dtype=torch.float32, hidden_size=32,
            expert_intermediate_size=24, num_heads=2, num_experts=4, top_k=1,
        ))
        restored = load_magi2_nf4_packed_state(artifact, restored_model, blocksize=64, quant_format="fp8")[name]
        assert restored.rotation_group_size == rotation_group_size
        kwargs = dict(dtype=torch.float32, device="cpu", group_ids=torch.tensor([4, 0, 4]))
        for key in ("W_gate", "W_down", "W_up"):
            torch.testing.assert_close(
                restored.materialize_segment(key, 0, 3, **kwargs),
                store.materialize_segment(key, 0, 3, **kwargs),
                rtol=0, atol=0,
            )
            normal = restored.materialize_segment(key, 0, 3, **kwargs)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                autocast = restored.materialize_segment(key, 0, 3, **kwargs)
            torch.testing.assert_close(autocast, normal, rtol=0, atol=0)
        gate, up, down = (
            store.materialize_segment(key, 0, 1, dtype=torch.float32, device="cpu")[0]
            for key in ("W_gate", "W_up", "W_down")
        )
        x = torch.randn(3, 16, requires_grad=True)
        gate_values = (x @ gate).clamp(max=7.0)
        up_values = (x @ up).clamp(min=-7.0, max=7.0)
        expected = (gate_values * torch.sigmoid(1.702 * gate_values) * (up_values + 1.0)) @ down
        actual = grouped_moe._SegmentedQuantizedExpertMlp.apply(
            x, torch.tensor([3], dtype=torch.int32), restored, "bmm", "bmm", "torch",
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0],
        )


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not _CUDA, reason="requires CUDA"))])
def test_peak_expert_precision_budget_and_native_layout(bits, device):
    from mirai.core.models.compressed_weights.quantization.peak_quant import pack_peak, unpack_peak, validate_peak
    from mirai.core.models.magi2_preview.mixed_experts import _reconstruct_projection

    weight = torch.arange(513, dtype=torch.float32).remainder(1 << bits).reshape(19, 27)
    weight.flatten()[19] = -779.
    weight.flatten()[289] = 809.
    weight.flatten()[-1] = -97.
    fields = tuple(field.unsqueeze(0) for field in pack_peak(weight, bits))
    validate_peak(*fields, weight.shape, bits)
    codes, params, positions = fields
    assert positions.tolist() == [[19, 33, 0]]
    for lane in range(256):
        if lane != 19:
            word = int.from_bytes(bytes(codes[0, 0].tolist()), "little")
            assert (word >> (bits * lane)) % (1 << bits) == lane % (1 << bits)
    out = torch.empty(1, *weight.shape, device=device)
    decoded = unpack_peak(*fields, weight.shape, bits, dtype=out.dtype, device=device, out=out)
    assert decoded is out
    torch.testing.assert_close(decoded[0].cpu(), weight, atol=0, rtol=0)
    projection, size = _reconstruct_projection(weight.T, f"int{bits}_peak", "w1", blocksize=64)
    assert size == (32 * bits + 13) * 3
    torch.testing.assert_close(projection, weight.T, atol=0, rtol=0)
    with pytest.raises(ValueError, match="payload"):
        validate_peak(codes, params, positions + 1, weight.shape, bits)
    with pytest.raises(ValueError, match="payload"):
        validate_peak(codes, params * float("nan"), positions, weight.shape, bits)


@pytest.mark.parametrize("alternate_format", ["nvfp4", "gguf_iq1", "int2_peak", "int3_peak"])
def test_magi2_mixed_plan_preserves_group_order_and_checks_source_fingerprint(tmp_path, alternate_format) -> None:
    import json

    from mirai.core.models.magi2_preview.mixed_experts import quantize_magi2_mixed_experts
    from mirai.core.moe.calibration.precision import TensorPrecisionAssignment, TensorPrecisionPlan
    from mirai.core.moe.calibration.router_repair import router_tensor_fingerprint

    layer = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32, hidden_size=16,
                        expert_intermediate_size=16, num_heads=1, num_experts=4, top_k=1)
    model = _container(layer)
    module_name = "mlp.moe_mlp"
    weights = {key: getattr(layer, key).detach().clone() for key in ("W_gate", "W_up", "W_down")}
    assignments = tuple(
        TensorPrecisionAssignment(module_name, group, role, fmt, 1, 0.0)
        for group, fmt in enumerate(("fp8", "bf16", alternate_format, "fp8"))
        for role in ("w1", "w2", "w3")
    )
    plan = TensorPrecisionPlan(
        2, assignments, 12, 0.0, 12, "dataset", "model", "config", "wrong",
    )
    path = tmp_path / "precision.json"
    path.write_text(json.dumps(plan.to_dict()))
    with pytest.raises(ValueError, match="fingerprint"):
        quantize_magi2_mixed_experts(model, plan_path=path, base_format="fp8", blocksize=64)
    assert hasattr(layer, "W_gate")
    fingerprint = router_tensor_fingerprint({f"{module_name}.{key}": value for key, value in weights.items()})
    path.write_text(json.dumps(dataclasses.replace(plan, source_weight_fingerprint=fingerprint).to_dict()))
    store = quantize_magi2_mixed_experts(model, plan_path=path, base_format="fp8", blocksize=64)[module_name]
    kwargs = dict(dtype=torch.float32, device=torch.device("cpu"))
    whole = store.materialize_segment("W_gate", 0, 4, **kwargs)
    torch.testing.assert_close(whole[1], weights["W_gate"][1].bfloat16().float(), rtol=0, atol=0)
    from mirai.core.models.magi2_preview.quantized_experts import _new_expert_store

    reference = _new_expert_store(num_groups=2, blocksize=64, quant_format="fp8")
    reference.quantize_dense("W_gate", weights["W_gate"][[0, 3]])
    torch.testing.assert_close(
        whole[[0, 3]], reference.materialize_segment("W_gate", 0, 2, **kwargs), rtol=0, atol=0,
    )
    selection = torch.tensor([3, 0, 3])
    selected = store.materialize_segment("W_gate", 0, 3, group_ids=selection, **kwargs)
    torch.testing.assert_close(selected, whole[selection], rtol=0, atol=0)
    assert not hasattr(layer, "W_gate")
    artifact = save_magi2_nf4_packed_state(tmp_path / "packed", model)
    restored_model = _container(_reduced_moe(
        device=torch.device("cpu"), dtype=torch.float32, hidden_size=16,
        expert_intermediate_size=16, num_heads=1, num_experts=4, top_k=1,
    ))
    restored = load_magi2_nf4_packed_state(
        artifact, restored_model, blocksize=64, quant_format="fp8"
    )[module_name]
    assert restored.lineage == store.lineage
    for key in weights:
        expected = store.materialize_segment(key, 0, 3, group_ids=selection, **kwargs)
        actual = restored.materialize_segment(key, 0, 3, group_ids=selection, **kwargs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        dynamic = torch.tensor([2, 1, 2])
        torch.testing.assert_close(
            restored.materialize_segment(key, 0, 3, group_ids=dynamic, **kwargs),
            store.materialize_segment(key, 0, 3, group_ids=dynamic, **kwargs), rtol=0, atol=0,
        )
    if alternate_format.endswith("_peak"):
        streamed = load_magi2_nf4_packed_state(
            artifact, restored_model, blocksize=64, quant_format="fp8", range_read_backend="staged",
            stream_prefetch_depth=2,
        )[module_name]
        with streamed._packed_range_reader.reader:
            for device in (["cpu", "cuda"] if _CUDA else ["cpu"]):
                x = torch.randn(4, 16, device=device, requires_grad=True)
                gate, up, down = (
                    store.materialize_segment(key, 2, 3, **kwargs)[0].to(device)
                    for key in ("W_gate", "W_up", "W_down")
                )
                g = (x @ gate).clamp(max=7)
                expected = (g * torch.sigmoid(1.702 * g) * ((x @ up).clamp(-7, 7) + 1)) @ down
                active = grouped_moe._ActiveExpertGroups(streamed, torch.tensor([2]))
                actual = grouped_moe._SegmentedQuantizedExpertMlp.apply(
                    x, torch.tensor([4], device=device, dtype=torch.int32), active, "bmm", "bmm", "torch",
                )
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0],
                )
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["layers"][module_name]["formats"]["W_gate"][2] = "bf16"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="bucket inventory"):
        load_magi2_nf4_packed_state(artifact, restored_model, blocksize=64, quant_format="fp8")


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_magi2_fp4_packs_contiguous_contraction_blocks(fmt) -> None:
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling, quantize_microscaling,
    )

    weights = torch.randn(2, 32, 64)
    store = quantized_experts.Magi2PackedExpertStore(
        num_groups=2, quant_format=fmt, native_nvfp4_layout=fmt == "nvfp4",
    )
    store.quantize_dense("W_gate", weights)
    payload = quantize_microscaling(fmt, weights[1].t().contiguous())
    for actual, expected in zip((store.W_gate_codes[1], store.W_gate_scales[1],
                                store.W_gate_global_scale[1]), payload[:3], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected = dequantize_microscaling(*payload, dtype=torch.float32, device=torch.device("cpu")).t()
    torch.testing.assert_close(
        store.materialize_segment("W_gate", 1, 2, dtype=torch.float32, device="cpu")[0],
        expected, rtol=0, atol=0,
    )


@pytest.mark.parametrize("rule", ["4over6_mse", "4over6_mae"])
def test_magi2_adaptive_nvfp4_packing_and_native_rule(rule, monkeypatch) -> None:
    from mirai.core.models.compressed_weights.quantization import native_fp4
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import quantize_microscaling

    weights = torch.randn(2, 32, 64)
    store = quantized_experts.Magi2PackedExpertStore(
        num_groups=2, quant_format="nvfp4", native_nvfp4_layout=True,
        nvfp4_scale_rule=rule,
    )
    store.quantize_dense("W_gate", weights)
    expected = quantize_microscaling("nvfp4", weights[1].t(), nvfp4_scale_rule=rule)
    for actual, reference in zip(
        (store.W_gate_codes[1], store.W_gate_scales[1], store.W_gate_global_scale[1]),
        expected[:3], strict=True,
    ):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    calls = []
    monkeypatch.setattr(native_fp4, "native_fp4_linear", lambda x, *args, **kwargs: calls.append(kwargs) or x)
    store.native_fp4_projection("W_gate", 1, torch.randn(2, 32))
    assert calls == [{"nvfp4_scale_rule": rule}]


@pytest.mark.parametrize("rule", ["4over6_mse", "4over6_mae"])
def test_magi2_adaptive_nvfp4_artifact_roundtrip_and_rule_mismatch(rule, tmp_path) -> None:
    def model():
        return _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))

    source = model()
    stores = quantize_magi2_experts_in_place(
        source, quant_format="nvfp4", native_nvfp4_layout=True, nvfp4_scale_rule=rule,
    )
    artifact = save_magi2_nf4_packed_state(tmp_path / rule, source)
    restored = load_magi2_nf4_packed_state(
        artifact, model(), blocksize=64, quant_format="nvfp4", nvfp4_scale_rule=rule,
        require_native_nvfp4_layout=True,
    )
    expected, actual = stores["mlp.moe_mlp"], restored["mlp.moe_mlp"]
    assert actual.nvfp4_scale_rule == rule
    for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
        for name in expected._buffer_names(key):
            torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
    with pytest.raises(ValueError, match="scale rule"):
        load_magi2_nf4_packed_state(
            artifact, model(), blocksize=64, quant_format="nvfp4", nvfp4_scale_rule="standard",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Pinned activation transfer requires CUDA")
def test_int8_checkpoint_offload_preserves_reconstructed_rows() -> None:
    from mirai.core.training.residency.activation_compression import (
        _pack_int8_saved_rows,
        _unpack_int8_saved_rows,
        training_cuda_copy_streams,
    )

    rows = torch.randn(17, 32, dtype=torch.bfloat16, device="cuda")
    expected = _unpack_int8_saved_rows(_pack_int8_saved_rows(rows))
    packed = _pack_int8_saved_rows(rows, offload=True)
    assert packed.codes.is_pinned() and packed.scales.is_pinned()
    d2h, h2d = training_cuda_copy_streams(rows.device)
    compute = torch.cuda.Stream(device=rows.device)
    assert len({stream.cuda_stream for stream in (compute, d2h, h2d)}) == 3
    with torch.cuda.stream(compute):
        actual = _unpack_int8_saved_rows(packed)
    torch.cuda.current_stream(rows.device).wait_stream(compute)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="nvCOMP requires CUDA")
def test_int8_checkpoint_lz4_reduces_transferred_bytes() -> None:
    pytest.importorskip("nvidia.nvcomp")
    from mirai.core.training.residency.activation_compression import _pack_int8_saved_rows, _unpack_int8_saved_rows

    rows = torch.arange(16, device="cuda", dtype=torch.bfloat16).repeat(128, 64)
    reference = _pack_int8_saved_rows(rows, offload=True)
    compressed = _pack_int8_saved_rows(rows, offload=True, lz4=True)
    assert compressed.code_shape == tuple(rows.shape)
    assert compressed.codes.numel() < reference.codes.numel()
    torch.testing.assert_close(_unpack_int8_saved_rows(compressed), _unpack_int8_saved_rows(reference), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Pinned activation transfer requires CUDA")
def test_int8_checkpoint_bitmap_reduces_sparse_transfer() -> None:
    from mirai.core.training.residency.activation_compression import _pack_int8_saved_rows, _unpack_int8_saved_rows

    rows = torch.zeros((129, 1025), dtype=torch.bfloat16, device="cuda")
    rows[:, ::2] = 1
    reference = _pack_int8_saved_rows(rows, offload=True)
    compressed = _pack_int8_saved_rows(rows, offload=True, bitpack=True)
    assert compressed.mask is not None and compressed.mask.is_pinned()
    assert compressed.codes.nbytes + compressed.mask.nbytes < reference.codes.nbytes
    torch.testing.assert_close(_unpack_int8_saved_rows(compressed), _unpack_int8_saved_rows(reference), rtol=0, atol=0)


@pytest.mark.parametrize("block_checkpoint", [False, True])
def test_magi2_int8_checkpoint_saves_only_expert_activations(monkeypatch, block_checkpoint) -> None:
    from torch.utils.checkpoint import checkpoint

    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic
    from mirai.core.training.residency import activation_compression

    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    quantize_magi2_experts_in_place(_container(module), quant_format="fp8")
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    reference = Magi2QuantizedGroupedMoEBackend(plan, expert_autograd="segmented_recompute")
    compressed = Magi2QuantizedGroupedMoEBackend(
        plan, expert_autograd="segmented_recompute", int8_expert_checkpoint=True,
    )
    pack = activation_compression._pack_int8_saved_rows
    observed = []

    def inspect(tensor):
        result = pack(tensor)
        observed.append((tensor.dtype, tensor.numel() * tensor.element_size(), result))
        return result

    monkeypatch.setattr(activation_compression, "_pack_int8_saved_rows", inspect)
    rows = torch.randn(5, 2, module.d_head, requires_grad=True)
    def execute(backend, inputs):
        return backend.execute(module, inputs, *module._route(inputs))

    def run(backend):
        if block_checkpoint:
            return checkpoint(lambda inputs: execute(backend, inputs), rows, use_reentrant=False)
        return execute(backend, rows)

    expected = run(reference)
    saves = []
    with capture_packed_traffic(max_rows=32, saves=saves):
        actual = run(compressed)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(observed) == 3
    dtype, original_bytes, packed = observed[0]
    assert original_bytes == rows.numel() * rows.element_size()
    assert [(s.operation, s.role, s.logical_bytes) for s in saves] == [
        ("segmented_mlp", "activation", original_bytes),
        ("segmented_mlp", "routing", observed[1][1]),
        ("segmented_mlp", "routing", observed[2][1]),
    ]
    assert dtype == rows.dtype
    assert packed.codes.dtype == torch.int8
    assert packed.codes.numel() + 4 * packed.scales.numel() < original_bytes
    assert not observed[1][2].is_floating_point()
    assert not observed[2][2].is_floating_point()
    expected_dx = torch.autograd.grad(expected.square().sum(), rows, retain_graph=True)[0]
    actual_dx = torch.autograd.grad(actual.square().sum(), rows)[0]
    assert (actual_dx - expected_dx).norm() < 0.02 * expected_dx.norm()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _CUDA, reason="requires CUDA"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_magi2_hybrid_experts_preserve_interleaved_rows_and_gradients(monkeypatch, device, dtype) -> None:
    torch.manual_seed(219)
    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    store = quantize_magi2_experts_in_place(_container(module), quant_format="fp8")["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(expert_weight_access="active_group_dequant", expert_dequant_chunk_size=1)
    rows = torch.randn(12, module.d_head, device=device, dtype=dtype, requires_grad=True)
    offsets = torch.tensor([1, 4, 4, 6, 10, 11, 11, 12], dtype=torch.int32, device=device)
    active_store, active_offsets = grouped_moe._packed_expert_layout(store, offsets)
    expected = grouped_moe._SegmentedQuantizedExpertMlp.apply(
        rows, active_offsets, active_store, "bmm", "bmm", "torch",
    )
    materialize = store.materialize_segment
    worker_groups = set()

    def trace(*args, group_ids, **kwargs):
        import threading

        if threading.current_thread().name.startswith("mirai-magi2-cold"):
            worker_groups.update(group_ids.tolist())
        return materialize(*args, group_ids=group_ids, **kwargs)

    monkeypatch.setattr(store, "materialize_segment", trace)
    actual = grouped_moe._hybrid_expert_features(
        rows, offsets, store, cpu_max_tokens=2,
        forward_backend="bmm", dx_backend="bmm", activation_backend="torch",
    )
    tolerance = dict(rtol=1e-5, atol=1e-6) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual, expected, **tolerance)
    assert worker_groups == {0, 3, 5, 7}
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, rows, grad)[0],
        torch.autograd.grad(expected, rows, grad)[0], **tolerance,
    )


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_magi2_native_fp4_sm120_matches_decoded_operands(fmt) -> None:
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling, quantize_microscaling,
    )

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires an SM120 CUDA device")
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(13)
    weights = torch.randn(2, 128, 64, generator=generator)
    store = quantized_experts.Magi2PackedExpertStore(
        num_groups=2, quant_format=fmt, native_nvfp4_layout=fmt == "nvfp4",
    )
    store.quantize_dense("W_gate", weights)
    x = torch.randn(9, 128, generator=generator).to(device=device, dtype=torch.bfloat16)
    actual = store.native_fp4_projection("W_gate", 1, x)
    decoded_x = dequantize_microscaling(
        *quantize_microscaling(fmt, x), dtype=torch.float32, device=device,
    )
    decoded_w = store.materialize_segment("W_gate", 1, 2, dtype=torch.float32, device=device)[0]
    expected = (decoded_x @ decoded_w).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.025)


@pytest.fixture
def packed_segment_source(monkeypatch, fmt, device):
    """Build real double-quantized NF4 test data on hosts without a CUDA encoder."""
    if fmt != "nf4" or device != "cpu" or torch.cuda.is_available():
        return
    from bitsandbytes import functional as bnb
    from mirai.core.models.compressed_weights.quantization.quant import _Nf4Meta
    from mirai.core.models.magi2_preview import quantized_experts

    def encode(weight, *, blocksize):
        packed, state = bnb.quantize_4bit(
            weight.detach().bfloat16().contiguous(), blocksize=blocksize,
            quant_type="nf4", compress_statistics=True,
        )
        nested = state.state2
        fields = dict(packed=packed, absmax=state.absmax, nested_absmax=nested.absmax,
                      offset=state.offset.reshape(()))
        codes = dict(code=state.code, nested_code=nested.code)
        meta = _Nf4Meta(blocksize=state.blocksize, nested_blocksize=nested.blocksize,
                        nested_dtype=nested.dtype, weight_dtype=state.dtype)
        return fields, codes, meta

    monkeypatch.setattr(quantized_experts, "_nf4_quantize_2d", encode)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("fmt,autograd", [("nf4", "segmented_recompute"), ("fp8", "standard")])
@pytest.mark.usefixtures("packed_segment_source")
def test_backward_oracle_records_first_expert_projection_once(tmp_path, device, fmt, autograd):
    from mirai.core.moe.runtime.training_prefetch import BackwardExpertOraclePrefetcher

    source = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
    quantize_magi2_experts_in_place(source, quant_format=fmt)
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source, fuse_gate_up=fmt == "nf4")
    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    stores = load_magi2_nf4_packed_state(
        path, _container(module), blocksize=64, quant_format=fmt, range_read_backend="staged",
        stream_cache_bytes=16 << 20, stream_adaptive_backward=True, stream_prefetch_depth=2,
    )
    store = stores["mlp.moe_mlp"]
    view = store._packed_range_reader
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    backend = Magi2QuantizedGroupedMoEBackend(plan, expert_autograd=autograd)
    rows = torch.randn(5, 2, module.d_head, device=device, requires_grad=True)
    scores = torch.rand(2, 5, 2, device=device, requires_grad=True)
    routes = torch.tensor([[[1, 0]] * 5, [[2, 0]] * 5], device=device)
    with view.reader as reader:
        next_layer = torch.nn.Identity()
        oracle = BackwardExpertOraclePrefetcher(reader, depth=2, budget_bytes=1 << 20)
        oracle.record(0, {view.prefix + name: [0, 1, 4, 6] for name in view if name.startswith("W_")})

        def execute():
            output = next_layer(backend.execute(module, rows, scores, routes))
            loss = output.square().mean()
            return output, loss, *torch.autograd.grad(loss, (rows, scores))

        expected = execute()
        assert reader.snapshot()["backward_first_gemm_samples"] == 0
        oracle.register_layer(1, next_layer)
        try:
            actual = execute()
        finally:
            oracle.detach()
        feedback = reader._cache._feedback
        assert len(feedback.gemm_events) == int(device == "cuda")
        assert feedback.gemm_count == int(device == "cpu")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if device == "cuda":
            torch.cuda.current_stream().synchronize()
        stats = reader.snapshot()
        assert stats["backward_first_gemm_samples"] == 1
        assert stats["backward_first_gemm_ms"] > 0
        assert stats["backward_first_gemm_pending"] == stats["backward_first_gemm_dropped"] == 0
        reader.invalidate_cache()
        assert reader.snapshot()["backward_first_gemm_samples"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ids", [[], [3, 3, 3], [0, 0, 1, 4, 4, 4, 6]])
def test_active_group_descriptor_compacts_once_without_dynamic_cuda_shapes(ids, monkeypatch):
    indices = torch.tensor(ids, dtype=torch.int64, device="cuda")
    expected = torch.bincount(indices.cpu(), minlength=8)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "bincount", lambda *a, **k: pytest.fail("dynamic CUDA histogram"))
        patch.setattr(torch.Tensor, "nonzero", lambda *a, **k: pytest.fail("dynamic CUDA nonzero"))
        table = grouped_moe.build_device_group_offsets(indices, 8)
        active = table.active_layout()
        assert table.active_layout() is active and table.host_sync_count == 1
    physical, ends, boundaries = active
    assert physical.device.type == "cpu" and ends.is_cuda
    assert physical.tolist() == expected.nonzero().flatten().tolist()
    assert ends.tolist() == expected[expected > 0].cumsum(0).tolist()
    assert boundaries == [0, *ends.tolist()]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("autograd", ["standard", "segmented_recompute"])
@pytest.mark.parametrize("fmt,access", [("fp8", "active_group_dequant"), ("nf4", "chunked_dequant")])
@pytest.mark.usefixtures("packed_segment_source")
def test_ready_segments_restore_native_output_and_backward_order(tmp_path, monkeypatch, fmt, access, autograd, device):
    from types import SimpleNamespace

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    source = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
    quantize_magi2_experts_in_place(source, quant_format=fmt)
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source, fuse_gate_up=fmt == "nf4")
    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    stores = load_magi2_nf4_packed_state(
        path, _container(module), blocksize=64, quant_format=fmt, range_read_backend="staged",
        stream_cache_bytes=16 << 20,
    )
    store = stores["mlp.moe_mlp"]
    view = store._packed_range_reader
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    backend = Magi2QuantizedGroupedMoEBackend(plan, expert_autograd=autograd)
    rows = torch.randn(5, 2, module.d_head, device=device, requires_grad=True)
    scores = torch.rand(2, 5, 2, device=device, requires_grad=True)
    # Six nonempty groups form three windows. Rows 1 and 6 can each
    # overtake a cold neighbor despite having unequal token counts.
    routes = torch.tensor([[[1, 0]] * 4 + [[1, 2]], [[2, 0]] * 4 + [[1, 0]]], device=device)
    visited = []
    borrow = store.borrow_segment

    def observe(key, start, stop, **kwargs):
        ids = kwargs.get("group_ids")
        assert ids is None or ids.device.type == "cpu"
        visited.append(start if ids is None else int(ids[start]))
        return borrow(key, start, stop, **kwargs)

    monkeypatch.setattr(store, "borrow_segment", observe)
    with view.reader as reader:
        def prime():
            if reader._warm_future is not None:
                reader._warm_future.result(timeout=5)
            reader.invalidate_cache()
            for key in view:
                if key.startswith("W_") and not key.endswith(("_code", "_ncode")):
                    view.get_slices_to_device(key, (1, 6), device="cpu")
            visited.clear()

        def execute(window):
            pipeline = SimpleNamespace(
                _expert_stores=stores, _expert_ready_window=window,
                _moe_optimization_policy=SimpleNamespace(expert_weight_access=access, expert_dequant_chunk_size=1),
            )
            Magi2PreviewPipeline._bind_quantized_expert_runtime_policy(pipeline)
            prime()
            result = backend.execute(module, rows, scores, routes)
            assert visited[0] == (1 if window else 0)
            prime()
            loss = result.square().mean()
            gradients = torch.autograd.grad(loss, (rows, scores))
            assert visited[0] == (1 if window else 0)
            return result, loss, *gradients

        if fmt == "nf4" and autograd == "segmented_recompute":
            def separate(gate, up, grad, *, backend):
                return torch.cat(grouped_moe._swiglu7_backward(gate, up, grad, backend=backend), dim=-1)

            with monkeypatch.context() as reference_patch:
                reference_patch.setattr(grouped_moe, "_paired_swiglu7_backward", separate)
                expected = execute(0)
        else:
            expected = execute(0)
        assert "ready_segment_bypasses" not in reader.snapshot()
        if device == "cuda":
            monkeypatch.setattr(grouped_moe, "_grouped_boundaries",
                                lambda *_: pytest.fail("per-segment boundary synchronization"))
            syncs = []
            host = grouped_moe.DeviceGroupOffsetTable.host_boundaries

            def counted(table):
                before = table.host_sync_count
                result = host(table)
                syncs.append(table.host_sync_count - before)
                return result

            monkeypatch.setattr(grouped_moe.DeviceGroupOffsetTable, "host_boundaries", counted)
        if device == "cpu":
            import threading

            pending, completed = threading.Event(), threading.Event()
            warm = reader._warm_expert_cache
            linear = grouped_moe._grouped_linear

            def deferred(*args, **kwargs):
                pending.set()
                assert completed.wait(5)
                return warm(*args, **kwargs)

            def first_product(*args, **kwargs):
                output = linear(*args, **kwargs)
                if not completed.is_set():
                    assert pending.wait(5) and visited[0] == 1
                    completed.set()
                return output

            monkeypatch.setattr(reader, "_warm_expert_cache", deferred)
            monkeypatch.setattr(grouped_moe, "_grouped_linear", first_product)
        for actual, reference in zip(execute(2), expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        if device == "cpu":
            assert completed.is_set()
        else:
            assert sum(syncs) == 1
        assert reader.snapshot()["ready_segment_bypasses"] >= 4


def test_ready_surrogate_respects_mass_per_head_and_whole_groups():
    policy = grouped_moe.ready_surrogate_policy([0.25, 0.9])
    for bad in ([True, 1], [1, -0.01], [0, 0], [1.01, 0], [1, float("nan")], [1]):
        with pytest.raises(ValueError, match="inference_ready_surrogate"):
            grouped_moe.ready_surrogate_policy(bad)
    gates = torch.tensor([[[1., 0.], [1., 0.], [1., 0.], [0., 1.]]] * 2)
    available = torch.tensor([[True, False, False, False], [False] * 4])
    ids = torch.tensor([[[0, 1, 2], [1, 2, 3]]] * 2)
    probs = torch.tensor([[[0.6, 0.23, 0.17], [0.7, 0.1, 0.2]]] * 2)
    with pytest.raises(ValueError, match="inference"):
        policy.substitute(gates, available, probs, ids)
    with torch.inference_mode():
        mapped, metrics = policy.substitute(gates, available, probs, ids)
        assert mapped[0].tolist() == [[0, 1, 0], [1, 0, 3]]
        assert torch.equal(mapped[1], ids[1])
        assert metrics.tolist() == [2, 1]
        assert torch.all((probs * (mapped != ids)).sum(-1) <= 0.25)
        probs[0, 0] = torch.tensor([0.8, 0.1, 0.1])
        # The second token protects expert 1 even though both slots now fit on the first.
        assert torch.equal(policy.substitute(gates, available, probs, ids)[0], mapped)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ready_surrogate_skips_cold_packed_reads_and_restores_exact_routes(tmp_path, device, monkeypatch):
    from types import SimpleNamespace

    from mirai.vendors.magi2_preview.pipeline.sampler import Magi2PreviewSampler

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    source = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
    quantize_magi2_experts_in_place(source, quant_format="fp8")
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source)
    module = _reduced_moe(device=torch.device(device), dtype=torch.float32)
    model = _container(module).eval()
    stores = load_magi2_nf4_packed_state(
        path, model, blocksize=64, quant_format="fp8", range_read_backend="staged",
        stream_cache_bytes=16 << 20,
    )
    store = stores["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(expert_weight_access="active_group_dequant", expert_dequant_chunk_size=1)
    backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"))
    attach_grouped_moe_backend(model, backend)
    policy = grouped_moe.ready_surrogate_policy([0.2, 0.99])
    report = {}
    with pytest.raises(ValueError, match="inference scope"), grouped_moe.ready_surrogate_scope(model, policy, report):
        pytest.fail("unexpected surrogate binding")
    view = store._packed_range_reader
    with view.reader as reader, torch.inference_mode():
        gate = module.gate.view(2, 4, -1)
        gate[:, 1].copy_(gate[:, 0])
        rows = torch.randn(4, 2, module.d_head, device=device)
        probs = torch.tensor([[[0.9, 0.1]] * 4] * 2, device=device)
        ids = torch.tensor([[[0, 1]] * 4] * 2, device=device)
        assert reader.warm_expert_cache({name: (0, 4) for name in grouped_moe._stream_fields(store, view)})
        reader._warm_future.result(timeout=5)
        before = reader.snapshot()["read_bytes"]
        pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.transformer = model
        pipeline._ready_surrogate = policy
        pipeline.options = SimpleNamespace(audio_tokens=0)
        pipeline.data_proxy = SimpleNamespace()
        pipeline.runtime_config = SimpleNamespace(evaluation_config=SimpleNamespace(
            shift=1, use_cfg_trick=False, cfg_trick_start_frame=0, cfg_trick_value=0,
            use_dynamic_cfg=False, dynamic_cfg_start_t=0, dynamic_cfg_cutoff_value=0,
            audio_txt_guidance_scale=1, use_ref_for_uncond=False, use_skimmed_cfg_linear=False,
            skimmed_cfg_scale=1, cfg_rescale=0,
        ))

        def sample(self, request):
            return backend.execute(module, rows, probs, ids).unsqueeze(0), request.audio_latent

        monkeypatch.setattr(Magi2PreviewSampler, "sample", sample)
        args = dict(noise=torch.zeros(48, 1, 1, 1), context=torch.zeros(1, 1, 5120),
                    context_null=torch.zeros(1, 1, 5120), denoise_steps=2, guidance_scale=1,
                    generator=torch.Generator())
        with pytest.raises(ValueError, match="batched CFG"):
            pipeline.sample_native_preview(**args, cfg_mode="paired")
        output = pipeline.sample_native_preview(**args)
        report = pipeline.get_ready_surrogate_report()
        assert report["mlp.moe_mlp"] == dict(assignments=16, replaced=8, avoided_groups=2)
        assert reader.snapshot()["read_bytes"] == before
        expected = backend.execute(module, rows, probs, torch.zeros_like(ids))
        torch.testing.assert_close(output, expected)
        with pytest.raises(RuntimeError, match="abort"), grouped_moe.ready_surrogate_scope(model, policy, {}):
            raise RuntimeError("abort")
        pipeline._ready_surrogate = None
        exact = pipeline.sample_native_preview(**args)
        torch.testing.assert_close(exact, backend.execute(module, rows, probs, ids))
        assert reader.snapshot()["read_bytes"] > before
        assert not torch.equal(output, exact)
        with grouped_moe.ready_surrogate_scope(model, policy, report):
            torch.testing.assert_close(backend.execute(module, rows, probs, ids), exact)
        assert report["mlp.moe_mlp"]["replaced"] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("hot_scales", [False, True])
def test_shared_host_runs_preserve_expert_training_and_replay(tmp_path, device, hot_scales):
    from types import SimpleNamespace

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    source = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
    quantize_magi2_experts_in_place(source, quant_format="fp8")
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source)

    def execute(shared):
        torch.manual_seed(247)
        module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
        pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.transformer = _container(module)
        pipeline._expert_stores = load_magi2_nf4_packed_state(
            path, pipeline.transformer, blocksize=64, quant_format="fp8", range_read_backend="staged",
            stream_cache_bytes=16 << 20, stream_share_host_runs=shared,
            stream_cache_eviction="hot_scales" if shared and hot_scales else "lru",
            stream_cache_pinned_fraction=0.25 if shared and hot_scales else 0,
        )
        store = pipeline._expert_stores["mlp.moe_mlp"]
        store.set_expert_weight_access_policy(expert_weight_access="active_group_dequant", expert_dequant_chunk_size=8)
        with store._packed_range_reader.reader as reader:
            pipeline.set_adapter_config(SimpleNamespace(target_preset="attn_router_routed_experts", rank=2, alpha=2.0))
            # Routed LoRA consumes one expert at a time from the oracle's contiguous host reads.
            prefix = store._packed_range_reader.prefix
            assert reader.warm_expert_cache({
                prefix + name: (0, 1, 4, 6)
                for key in ("W_gate", "W_up", "W_down") for name in store._buffer_names(key)
            })
            reader._warm_future.result(timeout=5)
            warmed = reader.snapshot()["read_bytes"]
            assert warmed > 0
            adapters = module._mirai_expert_lora.to(device)
            with torch.no_grad():
                for adapter in adapters.values():
                    adapter.lora_b.normal_(std=0.01)
                    adapter.set_active_experts([1, 6])
            rows = torch.randn(5, 2, module.d_head, device=device, requires_grad=True)
            scores = torch.full((2, 5, 2), 0.5, device=device, requires_grad=True)
            routes = torch.tensor([[[1, 0]] * 5, [[2, 0]] * 5], device=device)
            inputs = (rows, scores, *(p for a in adapters.values() for p in (a.lora_a, a.lora_b)))
            backend = Magi2QuantizedGroupedMoEBackend(
                Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"), expert_autograd="segmented_recompute",
            )
            result = backend.execute(module, rows, scores, routes)
            loss = result.square().mean()
            gradients = torch.autograd.grad(loss, inputs)
            assert reader.snapshot()["read_bytes"] == warmed
            if shared:
                assert reader.snapshot()["cache_shared_run_bytes"] > 0
                if hot_scales:
                    assert reader.snapshot()["cache_hot_scale_rows"] > 0
                    assert all(key[1].endswith("_scales") for key in reader._cache._hot)
            else:
                assert reader._cache._slabs is None and "cache_shared_rows" not in reader.snapshot()
            return result, loss, *gradients

    expected = execute(False)
    for actual, ref in zip(execute(True), expected, strict=True):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.parametrize("autograd", ["standard", "segmented_recompute"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_streamed_expert_lora_overlap_preserves_projection_gradients(tmp_path, monkeypatch, autograd, device):
    import threading
    from types import SimpleNamespace

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    source = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
    quantize_magi2_experts_in_place(source, quant_format="fp8")
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source)
    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = _container(module)
    pipeline._expert_stores = load_magi2_nf4_packed_state(
        path, pipeline.transformer, blocksize=64, quant_format="fp8",
        range_read_backend="staged", stream_prefetch_depth=2,
    )
    with pipeline._expert_stores["mlp.moe_mlp"]._packed_range_reader.reader as reader:
        pipeline.set_adapter_config(SimpleNamespace(target_preset="attn_router_routed_experts", rank=2, alpha=2.0))
        adapters = module._mirai_expert_lora
        adapters.to(device)
        with torch.no_grad():
            for adapter in adapters.values():
                adapter.lora_b.normal_(std=0.01)
                adapter.set_active_experts([1, 6])
        plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
        rows = torch.randn(5, 2, module.d_head, device=device, requires_grad=True)
        scores = torch.full((2, 5, 2), 0.5, device=device, requires_grad=True)
        routes = torch.tensor([[[1, 0]] * 5, [[2, 0]] * 5], device=device)
        inputs = (rows, scores, *(p for a in adapters.values() for p in (a.lora_a, a.lora_b)))

        def execute(overlap):
            backend = Magi2QuantizedGroupedMoEBackend(plan, expert_autograd=autograd, expert_lora_overlap=overlap)
            output = backend.execute(module, rows, scores, routes)
            loss = output.square().mean()
            return output, loss, *torch.autograd.grad(loss, inputs)

        reference = execute(False)
        assert reader.snapshot()["prefetch_submitted"] == 0
        if device == "cpu":
            # A frozen read cannot finish until the independent adapter has run.
            started, release = threading.Event(), threading.Event()
            read = reader._get_slices_to_device_now

            def gated_read(key, indices, **kwargs):
                if key.endswith("W_gate_codes") and tuple(indices) == (1,):
                    started.set()
                    assert release.wait(5)
                return read(key, indices, **kwargs)

            def adapter_complete(*args):
                assert started.wait(5)
                release.set()

            monkeypatch.setattr(reader, "_get_slices_to_device_now", gated_read)
            adapters["W_gate"].register_forward_hook(adapter_complete)
        actual = execute(True)
        if device == "cpu":
            assert release.is_set()
        for value, expected in zip(actual, reference, strict=True):
            torch.testing.assert_close(value, expected, atol=0, rtol=0)
        stats = reader.snapshot()
        assert stats["prefetch_consumed"] == stats["prefetch_submitted"] >= 12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_magi2_mapped_offsets_lifetime_and_order(monkeypatch):
    from mirai.core.models.magi2_preview import grouped_moe as gm, router_triton

    pytest.importorskip("triton")
    monkeypatch.setenv("MIRAI_CUDA_MAPPED_OFFSETS", "1")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for dtype in (torch.int32, torch.int64):
            offsets = torch.arange(513, dtype=dtype, device="cuda") // 3
            table = gm.DeviceGroupOffsetTable.from_offsets(offsets)
            table.start_host_boundary_copy()
            assert table._mapped_release is not None
            expected = [0] + [i // 3 for i in range(513)]
            assert table.host_boundaries() == table.host_boundaries() == expected
            assert table.host_sync_count == 1 and table._mapped_release is None
            abandoned = gm.DeviceGroupOffsetTable.from_offsets(offsets)
            abandoned.start_host_boundary_copy()
            release = abandoned._mapped_release
            event = abandoned._host_event
            del abandoned
            assert not release.alive and event.query()
        tables = [gm.DeviceGroupOffsetTable.from_offsets(offsets[:k]) for k in (3, 5, 400)]
        gm._copy_chunk_boundaries(tables)
        assert tables[0]._shared_copy[0]._mapped_release is not None
        for t in reversed(tables):
            assert t.host_boundaries() == expected[:t.offsets.numel() + 1]
        for values in (offsets[::2], torch.arange(8193, device="cuda"), offsets[:0]):
            fallback = gm.DeviceGroupOffsetTable.from_offsets(values)
            fallback.start_host_boundary_copy()
            assert fallback._mapped_release is None
            assert fallback.host_boundaries() == [0, *values.tolist()]
        monkeypatch.setattr(router_triton, "_host_device_pointer", lambda: None)
        assert gm.DeviceGroupOffsetTable.from_offsets(offsets).host_boundaries() == expected


def _streamed_multihead(tmp_path, device, fmt, model):
    from types import SimpleNamespace
    from mirai.vendors.magi2_preview.model.magi2_preview import (
        MLPActivationType, MultiHeadMoELayer, MultiHeadMoELayerConfig,
    )

    source = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
    quantize_magi2_experts_in_place(source, quant_format=fmt)
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source, fuse_gate_up=fmt == "nf4")
    model.mlp = MultiHeadMoELayer(MultiHeadMoELayerConfig(
        hidden_size=256, num_modality=3, num_layers=1, activation_type=MLPActivationType.SWIGLU7,
        params_dtype=torch.float32, shared_expert_intermediate_sizes=32, modality_specific_expert_intermediate_sizes=32,
        shared_expert_params_dtype=torch.float32, split_merge_intermediate_size=None,
        moe_config=SimpleNamespace(num_heads=2, num_experts=4, top_k=2, expert_intermediate_size=128,
                                   score_func="sigmoid", route_norm=True, route_scale=4.9),
    ))
    model.mlp.moe_mlp = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    model.to(device)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(std=0.03)
    stores = load_magi2_nf4_packed_state(
        path, model, blocksize=64, quant_format=fmt, range_read_backend="staged", stream_prefetch_depth=2,
    )
    return stores


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("fmt", ["fp8", "nf4"])
@pytest.mark.usefixtures("packed_segment_source")
def test_layerwise_segment_window(tmp_path, monkeypatch, device, fmt):
    from types import SimpleNamespace
    from mirai.core.models.magi2_preview.grouped_moe import attach_grouped_moe_backend
    from mirai.core.models.magi2_preview.layerwise_adapter import Magi2LayerwiseAdapter
    from mirai.vendors.magi2_preview.model.magi2_preview import ModalityDispatcher, TransformerLayer

    layer = TransformerLayer.__new__(TransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.config_mhc = SimpleNamespace(num_stream=1)
    layer._forward_mhc_pre_attn = lambda s, d: (None, None, s[:, 0])
    layer.attention = lambda x, *args: x
    layer._forward_mhc_attn_to_mlp = lambda s, x, *args: (s, x, x, x)
    layer._forward_mhc_post_mlp = lambda s, y, *args: s + y[:, None]
    stores = _streamed_multihead(tmp_path, device, fmt, layer)
    store = stores["mlp.moe_mlp"]
    backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"))
    attach_grouped_moe_backend(layer, backend)
    pipeline = SimpleNamespace(transformer=SimpleNamespace(block=SimpleNamespace(layers=[layer]), pre_adapter=layer))
    config = SimpleNamespace(training=SimpleNamespace(noise_offset=0.0))
    adapter = Magi2LayerwiseAdapter(pipeline, SimpleNamespace(config=config))
    gate = layer.mlp.moe_mlp.gate.requires_grad_(True)
    inputs = [torch.randn(n, 256, device=device, requires_grad=True) for n in (6, 9, 6)]
    states = [SimpleNamespace(rope=None, varlen=None, cp_split_sizes=None,
                              dispatcher=ModalityDispatcher(torch.arange(len(x), device=device) % 3, 3))
              for x in inputs]

    def forward():
        return list(zip(*(adapter.forward_layer(0, x, cond, record_routing=True)
                          for x, cond in zip(inputs, states, strict=True)), strict=True))

    def replay(records):
        ys = [adapter.forward_layer(0, x, cond, replay_routing=rec)[0]
              for x, cond, rec in zip(inputs, states, records, strict=True)]
        loss = sum(y.square().mean() for y in ys)
        return loss, *torch.autograd.grad(loss, [*inputs, gate])

    with store._packed_range_reader.reader:
        with torch.no_grad(), adapter.forward_segment_window(0) as disabled:
            assert disabled is None
            expected, routes = forward()
        grads = replay(routes)
        pipeline._expert_segment_window_mib = 1
        borrows = []
        borrow = store.borrow_segment

        def count(key, start, stop, **kwargs):
            borrows.append((key, start, stop))
            return borrow(key, start, stop, **kwargs)

        monkeypatch.setattr(store, "borrow_segment", count)
        with torch.no_grad(), adapter.forward_segment_window(0) as window:
            assert window is not None
            results, records = forward()
            actual = window.finish(results)
        union = set().union(*(record.union_experts for record in records))
        assert len(borrows) == len(set(borrows)) == len(union) * (2 if fmt == "nf4" else 3)
        assert {start for key, start, stop in borrows if key == "W_down"} == union
        assert not hasattr(layer, "_mirai_segment_submit")
        metrics = adapter.window_prefetch_metrics()
        assert 0 < metrics["segment_window_peak_reserved_bytes"] <= 1 << 20
        assert metrics["segment_window_reused_groups"] > 0
        for a, b in zip(routes, records, strict=True):
            torch.testing.assert_close(a.expert_indices, b.expert_indices, atol=0, rtol=0)
        torch.testing.assert_close(actual, list(expected), atol=0, rtol=0)
        torch.testing.assert_close(replay(records), grads, atol=0, rtol=0)
        with torch.no_grad(), adapter.forward_segment_window(0) as window:
            window.budget = 1
            results, _ = forward()
            assert not window.pending
            torch.testing.assert_close(window.finish(results), list(expected), atol=0, rtol=0)
        with pytest.raises(RuntimeError, match="abort"), torch.no_grad(), adapter.forward_segment_window(0) as window:
            forward()
            raise RuntimeError("abort")
        assert not window.pending and not hasattr(layer, "_mirai_segment_submit")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("autograd", ["standard", "segmented_recompute"])
@pytest.mark.parametrize("fmt,expert_lora", [("fp8", False), ("fp8", True), ("nf4", False)])
@pytest.mark.usefixtures("packed_segment_source")
def test_streamed_shared_experts_run_during_read_and_preserve_gradients(
    tmp_path, monkeypatch, device, autograd, fmt, expert_lora,
):
    import threading
    from types import SimpleNamespace
    from mirai.core.models.magi2_preview.grouped_moe import attach_grouped_moe_backend
    from mirai.vendors.magi2_preview.model.magi2_preview import (
        ModalityDispatcher, layerwise_training_math,
    )

    model = torch.nn.Module()
    stores = _streamed_multihead(tmp_path, device, fmt, model)
    if expert_lora:
        pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.transformer = model
        pipeline._expert_stores = stores
        pipeline.set_adapter_config(SimpleNamespace(target_preset="attn_router_routed_experts", rank=2, alpha=2.0))
        adapters = model.mlp.moe_mlp._mirai_expert_lora.to(device)
        with torch.no_grad():
            for adapter in adapters.values():
                adapter.lora_b.normal_(std=0.01)
    model.mlp.moe_mlp.gate.requires_grad_(True)
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    dispatcher = ModalityDispatcher(torch.tensor([0, 0, 1, 1, 2, 2], device=device), 3)
    x = torch.randn(6, 256, device=device, requires_grad=True)
    inputs = (x, *(p for p in model.parameters() if p.requires_grad))

    def run(enabled, grad=True):
        backend = Magi2QuantizedGroupedMoEBackend(
            plan, expert_autograd=autograd, shared_expert_overlap=enabled, expert_lora_overlap=expert_lora,
        )
        attach_grouped_moe_backend(model, backend)
        with layerwise_training_math(), torch.set_grad_enabled(grad):
            output = model.mlp(x, dispatcher)
            if not grad:
                return output
            loss = output.square().mean()
            return output, loss, *torch.autograd.grad(loss, inputs)

    with stores["mlp.moe_mlp"]._packed_range_reader.reader as reader:
        expected = run(False)
        frozen = run(False, False)
        started, release = threading.Event(), threading.Event()
        read = reader._get_slices_to_device_now
        calls = []

        def delayed(*args, **kwargs):
            started.set()
            assert release.wait(5)
            return read(*args, **kwargs)

        def shared(*args):
            calls.append(torch.is_grad_enabled())
            assert started.wait(5)
            release.set()

        monkeypatch.setattr(reader, "_get_slices_to_device_now", delayed)
        handle = model.mlp.shared_expert_fc2.register_forward_hook(shared)
        actual = run(True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(run(True, False), frozen, rtol=0, atol=0)
        assert calls == [True, False]
        handle.remove()
        if not expert_lora and autograd == "standard":
            def fail(*args):
                raise RuntimeError("shared projection failed")

            handle = model.mlp.shared_expert_fc1.register_forward_pre_hook(fail)
            with pytest.raises(RuntimeError, match="shared projection failed"):
                run(True)
            handle.remove()
            assert quantized_experts._pending_shared.get() is None
            torch.testing.assert_close(run(True), expected, rtol=0, atol=0)
        attach_grouped_moe_backend(model, None)
        assert not hasattr(model.mlp.moe_mlp, "_mirai_shared_overlap")
        if not expert_lora and autograd == "standard" and device == "cpu":
            pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
            torch.nn.Module.__init__(pipeline)
            pipeline.transformer = model
            pipeline._expert_stores = stores
            policy = MoEOptimizationPolicy(kernel_backend="grouped", moe_gemm_backend="bmm")
            pipeline._shared_expert_overlap = True
            pipeline.configure_moe_optimization_policy(policy)
            assert model.mlp.moe_mlp._mirai_shared_overlap is quantized_experts.overlap_shared_experts
            with layerwise_training_math(), torch.no_grad():
                torch.testing.assert_close(model.mlp(x, dispatcher), frozen, rtol=0, atol=0)
            pipeline._shared_expert_overlap = False
            pipeline.configure_moe_optimization_policy(policy)
            assert not hasattr(model.mlp.moe_mlp, "_mirai_shared_overlap")


def test_packed_probe_workstation_limits_and_worker_cleanup():
    import threading
    import time
    from scripts.agent.probe_moe_runtime import _summarize_latency, _workstation_probe, _workstation_rejection

    entry = {}
    with _workstation_probe(torch.device("cpu"), entry):
        time.sleep(0.15)
    assert _summarize_latency(list(range(1, 21)))["p95_ms"] == 19
    stats = entry["workstation"]
    assert stats["gpu_joules"] is None
    assert stats["max_gap_ms"] > 0 and stats["wall_seconds"] > 0
    assert stats["process_cpu_seconds"] >= 0
    with pytest.raises(ValueError, match="abort"):
        with _workstation_probe(torch.device("cpu"), {}):
            raise ValueError("abort")
    assert not any(t.name == "packed-dispatch-probe" for t in threading.enumerate())
    limits = {"max_gap_ms": 50, "max_prefetch_queued": 3}
    measured = {"max_gap_ms": 50, "ticks": 21}
    assert _workstation_rejection(limits, measured, 3) is None
    assert _workstation_rejection(limits, measured, 4) == "prefetch_queue"
    assert _workstation_rejection(limits, dict(measured, max_gap_ms=51), 1) == "dispatch_gap"
    assert _workstation_rejection(limits, dict(measured, ticks=20), 1) == "insufficient_dispatch_samples"


def test_packed_probe_filters_workstation_candidates(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from scripts.agent import probe_moe_runtime as probe

    @contextmanager
    def monitor(device, entry):
        yield
        entry["workstation"] = {"ticks": 50, "max_gap_ms": 60 if entry["window"] == 2 else 20}

    monkeypatch.setattr(probe, "_workstation_probe", monitor)
    config = dict(gradient_accumulation=2, windows=[1, 2], segment_groups=[1], prefetch_depths=[0, 2],
                  host_limit_mib=65536, device_limit_mib=4096, host_bytes_per_micro=0,
                  device_bytes_per_micro=0, reuse_mib=0, workstation={"max_gap_ms": 40, "max_prefetch_queued": 0})
    result = probe.benchmark_packed_expert_stream(
        torch.device("cpu"), directory=tmp_path / "monitor", storage_label="test", backend="staged",
        groups=3, inputs=16, hidden=32, tokens=11, warmup=0, iterations=1, prefetch_depth=0, calibration=config,
    )["calibration"]
    assert [r.get("rejected") for r in result["candidates"]] == [None, "prefetch_queue", "dispatch_gap", "prefetch_queue"]
    assert result["recommendation"]["training.layerwise_microbatch_window"] == 1
    assert result["recommendation"]["memory.packed_stream_prefetch_depth"] == 0
    for bad in (None, {}, {"max_gap_ms": 15, "max_prefetch_queued": 0}, {"max_gap_ms": 50, "max_prefetch_queued": True}):
        with pytest.raises(ValueError, match="workstation"):
            probe._window_candidates(dict(config, workstation=bad), 3)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_packed_probe_calibrates_fixed_accumulation(tmp_path, device):
    from scripts.agent.probe_moe_runtime import benchmark_packed_expert_stream

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    options = dict(device=torch.device(device), storage_label="test", backend="staged", groups=3,
                   inputs=16, hidden=32, tokens=11, warmup=0, iterations=1, prefetch_depth=0)
    config = dict(gradient_accumulation=3, windows=[1, 2, 3], segment_groups=[1, 2], prefetch_depths=[0, 2],
                  host_limit_mib=65536, device_limit_mib=4096, host_bytes_per_micro=0,
                  device_bytes_per_micro=1500 << 20, reuse_mib=1)
    report = benchmark_packed_expert_stream(directory=tmp_path / "search", calibration=config, **options)["calibration"]
    entries = report["candidates"]
    assert len(entries) == 12
    assert all(r["rejected"] == "device_limit" for r in entries if r["window"] == 3)
    viable = [r for r in entries if "rejected" not in r]
    assert len(viable) == 8
    for r in viable:
        assert r["latency"]["median_ms"] > 0
        assert r["read_bytes"] > 0
        assert r["process_peak_bytes"] > 0
        assert bool(r["allocated_peak_bytes"]) == (device == "cuda")
    for span in (1, 2):
        pair = [r for r in viable if r["segment_groups"] == span and r["prefetch_depth"] == 0]
        assert pair[0]["read_bytes"] * 2 == pair[1]["read_bytes"] * 3
        assert pair[0]["reuse_hits"] < pair[1]["reuse_hits"]
    recommendation = report["recommendation"]
    chosen = [r for r in viable if (
        r["window"] == recommendation["training.layerwise_microbatch_window"]
        and r["segment_groups"] == recommendation["memory.expert_dequant_chunk_size"]
        and r["prefetch_depth"] == recommendation["memory.packed_stream_prefetch_depth"]
    )]
    assert len(chosen) == 1
    assert chosen[0]["latency"]["median_ms"] == min(r["latency"]["median_ms"] for r in viable)
    if device == "cpu":
        config["host_limit_mib"] = 1
        failed = benchmark_packed_expert_stream(directory=tmp_path / "reject", calibration=config, **options)
        assert failed["calibration"]["recommendation"] is None
        assert all(r["rejected"] == "host_limit" for r in failed["calibration"]["candidates"])
        for invalid in (dict(windows=[4]), dict(segment_groups=[0]), dict(prefetch_depths=[False]),
                        dict(reuse_mib=-1), dict(extra=0)):
            with pytest.raises(ValueError):
                benchmark_packed_expert_stream(directory=tmp_path / "bad", calibration=config | invalid, **options)
            assert not (tmp_path / "bad").exists()


def test_packed_probe_critical_path_rejects_uncertain_attribution():
    from scripts.agent.probe_moe_runtime import _packed_critical_path, _summarize_latency

    def phase(*ms):
        return dict(latency=_summarize_latency(list(ms)),
                    reader_delta=dict(read_bytes=0, storage_read_bytes=0, cache_hit_bytes=64))

    base = phase(19, 20, 21)
    limited = phase(15, 15, 15)
    ram = phase(8, 8, 8)
    local = phase(3, 3, 3)
    report = _packed_critical_path(base, limited, ram, local)
    assert report["largest_component"] == "storage_path"
    assert report["component_ms"] == {"storage_path": 12, "host_staging": 5, "resident_execution": 3}
    assert report["limited_cache_saving_ms"] == 5
    assert _packed_critical_path(phase(10, 20, 21), limited, ram, local)["largest_component"] == "inconclusive"
    assert _packed_critical_path(phase(20), limited, ram, local)["largest_component"] == "inconclusive"
    assert _packed_critical_path(local, limited, ram, local)["non_monotonic"]
    assert _packed_critical_path(base, limited, phase(19, 19, 19), local)["largest_component"] == "host_staging"
    assert _packed_critical_path(base, limited, phase(19, 19, 19), limited)["largest_component"] == "resident_execution"
    ram["reader_delta"]["storage_read_bytes"] = 1
    with pytest.raises(RuntimeError, match="entirely from host cache"):
        _packed_critical_path(base, limited, ram, local)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("depth", [0, 2])
def test_packed_probe_matched_controls(tmp_path, device, depth, monkeypatch):
    import itertools
    from types import SimpleNamespace
    import psutil
    from scripts.agent.probe_moe_runtime import benchmark_packed_expert_stream

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    options = dict(device=torch.device(device), storage_label="test", backend="staged", groups=4,
                   inputs=16, hidden=32, tokens=13, warmup=0, iterations=2, prefetch_depth=depth)
    samples = itertools.count(100, 64)
    monkeypatch.setattr(psutil, "disk_io_counters", lambda **kw: {"disk": SimpleNamespace(read_bytes=next(samples))})
    report = benchmark_packed_expert_stream(
        directory=tmp_path / "compare", compare_cache_bytes=1024, disks=("disk",), **options,
    )
    comparison = report["comparison"]
    for name in ("inference", "forward_backward"):
        stream = report["phases"][name]["reader_delta"]
        assert report["phases"][name]["system_disk_read_bytes"] == {"disk": 64}
        assert comparison["controls"]["ram"][name]["system_disk_read_bytes"] == {"disk": 64}
        limited = comparison["controls"]["limited"][name]["reader_delta"]
        ram = comparison["controls"]["ram"][name]["reader_delta"]
        assert stream["read_bytes"] > 0 and limited["read_bytes"] > 0
        assert limited["cache_evicted_bytes"] > 0
        assert ram["cache_hit_bytes"] == stream["read_bytes"]
        assert ram["read_bytes"] == ram["storage_read_bytes"] == 0
        assert ram["h2d_bytes"] == stream["h2d_bytes"]
        assert comparison["critical_path"][name]["largest_component"] == "inconclusive"
        assert comparison["controls"]["resident"][name]["reader_delta"] == {}
    if device == "cpu" and depth == 0:
        assert "comparison" not in benchmark_packed_expert_stream(directory=tmp_path / "plain", **options)
        with pytest.raises(ValueError, match="smaller"):
            benchmark_packed_expert_stream(directory=tmp_path / "invalid", compare_cache_bytes=10**6, **options)
        assert not (tmp_path / "invalid").exists()


def test_expert_lora_groups_preserve_order_and_split_on_shape_or_mask():
    selected = {"W_gate": {0, 2, 4, 5, 6}, "W_up": {0, 2, 4, 5}}
    boundaries = [0, 2, 2, 4, 4, 6, 9, 12, 12]
    assert list(grouped_moe._lora_runs(boundaries, selected, 4, 34)) == [
        ((0, 2, 4, 5), 0, 9), ((6,), 9, 12),
    ]
    assert list(grouped_moe._lora_runs(boundaries, selected, 4, 33)) == [
        ((0, 2, 4), 0, 6), ((5,), 6, 9), ((6,), 9, 12),
    ]
    assert list(grouped_moe._lora_runs(boundaries, selected, 2)) == [
        ((0, 2), 0, 4), ((4,), 4, 6), ((5,), 6, 9), ((6,), 9, 12),
    ]
    assert list(grouped_moe._lora_runs(boundaries, selected, 0)) == [
        ((0,), 0, 2), ((2,), 2, 4), ((4,), 4, 6), ((5,), 6, 9), ((6,), 9, 12),
    ]


@pytest.mark.parametrize("padding", [0, 12])
@pytest.mark.parametrize("autograd", ["standard", "segmented_recompute"])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("device, fused", [
    ("cpu", None), ("cuda", None), ("cuda", "nf4"), ("cuda", "fp8"),
])
def test_grouped_expert_lora_matches_individual_factors(tmp_path, monkeypatch, autograd, compact, device, fused, padding):
    from types import SimpleNamespace

    if device == "cuda" and not _CUDA:
        pytest.skip("CUDA required")
    if fused:
        pytest.importorskip("triton")
    dtype = torch.bfloat16 if fused else torch.float32
    fmt = fused or "fp8"
    source = _container(_reduced_moe(device=torch.device(device), dtype=dtype))
    quantize_magi2_experts_in_place(source, quant_format=fmt)
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source, fuse_gate_up=fmt == "nf4")
    module = _reduced_moe(device=torch.device(device), dtype=dtype)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = _container(module)
    pipeline._expert_stores = load_magi2_nf4_packed_state(
        path, pipeline.transformer, blocksize=64, quant_format=fmt, range_read_backend="staged", stream_prefetch_depth=2,
    )
    store = pipeline._expert_stores["mlp.moe_mlp"]
    with store._packed_range_reader.reader:
        pipeline._compact_expert_lora = compact
        pipeline.set_adapter_config(SimpleNamespace(
            target_preset="attn_router_routed_experts", rank=4, alpha=3.0, sparse_expert_export=compact,
            expert_selection="routing_topk",
        ))
        adapters = module._mirai_expert_lora
        with torch.no_grad():
            for adapter in adapters.values():
                adapter.lora_b.normal_(std=0.01)
                adapter.set_active_experts([0, 2, 6])
        if compact:
            pipeline.prepare_compact_expert_lora()
        adapters.to(device)
        plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
        rows = torch.randn(5, 2, module.d_head, device=device, dtype=dtype, requires_grad=True)
        scores = torch.rand(2, 5, 2, device=device, requires_grad=True)
        routes = torch.tensor([[[2, 0]] * 5, [[2, 0]] * 5], device=device)
        if padding:
            routes[0, -1, 0] = 3
        params = (rows, scores, *(p for a in adapters.values() for p in (a.lora_a, a.lora_b)))
        calls = []
        baddbmm = torch.baddbmm

        def observe(base, left, right, **options):
            calls.append(tuple(left.shape))
            return baddbmm(base, left, right, **options)

        monkeypatch.setattr(torch, "baddbmm", observe)

        use_kernel = autograd == "standard"
        if fused and not use_kernel:
            with pytest.raises(grouped_moe.Magi2GroupedMoEPolicyError, match="requires standard autograd"):
                Magi2QuantizedGroupedMoEBackend(
                    plan, expert_autograd=autograd, expert_lora_group_size=3,
                    fused_nf4=fused == "nf4", fused_fp8=fused == "fp8",
                )

        def run(size, overlap=False, *, fused_add=False):
            backend = Magi2QuantizedGroupedMoEBackend(
                plan, expert_autograd=autograd, expert_lora_group_size=size, expert_lora_overlap=overlap,
                expert_lora_padding_percent=padding if size else 0,
                expert_lora_fused_add=fused_add, persistent_packed=fused_add and overlap,
                fused_nf4=use_kernel and fused == "nf4", fused_fp8=use_kernel and fused == "fp8",
            )
            result = backend.execute(module, rows, scores, routes)
            loss = result.float().square().mean()
            return result, loss, *torch.autograd.grad(loss, params)

        reference = run(0)
        assert not calls
        for overlap in (False, True):
            actual = run(3, overlap)
            assert calls[:3] == [(2, 5, 4)] * 3
            calls.clear()
            for value, expected in zip(actual, reference, strict=True):
                if fused:
                    assert (value.float() - expected.float()).norm() <= 0.02 * expected.float().norm()
                else:
                    torch.testing.assert_close(value, expected, rtol=2e-5, atol=2e-6)
            for grad in actual[4:]:
                assert grad.abs().sum() > 0
                if not compact:
                    assert not grad[[1, 3, 4, 5, 7]].count_nonzero()
            if fused == "fp8" and use_kernel:
                if overlap:
                    store.set_expert_weight_access_policy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=1)
                merged = run(3, overlap, fused_add=True)
                assert not calls
                for value, expected in zip(merged, actual, strict=True):
                    assert (value.float() - expected.float()).norm() <= 0.02 * expected.float().norm()
                for grad in merged[4:]:
                    assert grad.abs().sum() > 0
                    if not compact:
                        assert not grad[[1, 3, 4, 5, 7]].count_nonzero()
        adapters["W_gate"].set_rank_dropout(0.1)
        torch.manual_seed(94)
        fallback = run(3)
        assert not calls
        torch.manual_seed(94)
        for value, expected in zip(fallback, run(0), strict=True):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)


@pytest.mark.parametrize("basis", ["independent", "shared", "frozen", "shared_frozen"])
@pytest.mark.parametrize("compact,sparse", [(True, True), (False, True), (False, False)])
def test_expert_basis_update_interval_and_resume(basis, compact, sparse):
    from copy import deepcopy
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.expert_lora import expert_lora_options

    def make():
        module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
        pipe = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
        torch.nn.Module.__init__(pipe)
        pipe.transformer = _container(module)
        pipe._expert_stores = quantize_magi2_experts_in_place(pipe.transformer, quant_format="fp8")
        pipe._compact_expert_lora = compact
        pipe._expert_lora_basis, pipe._expert_lora_update_interval = expert_lora_options(
            dict(expert_lora_basis=basis, expert_lora_update_interval=2))
        pipe.set_adapter_config(SimpleNamespace(
            target_preset="attn_router_routed_experts", rank=3, alpha=2., sparse_expert_export=sparse,
            expert_selection="routing_topk"))
        for adapter in module._mirai_expert_lora.values():
            adapter.set_active_experts([0, 2, 4, 6])
            with torch.no_grad():
                adapter.lora_b.normal_(std=0.1)
        if compact:
            pipe.prepare_compact_expert_lora()
        return pipe, module, torch.optim.AdamW(pipe.get_trainable_parameters(), lr=0.01, weight_decay=0.1)

    pipe, module, opt = make()
    adapters = module._mirai_expert_lora
    for adapter in adapters.values():
        assert adapter.lora_a.shape[0] == (1 if basis.startswith("shared") else (4 if compact else 8))
        assert adapter.lora_a.requires_grad == ("frozen" not in basis)
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    backend = Magi2QuantizedGroupedMoEBackend(plan, expert_autograd="segmented_recompute", expert_lora_group_size=4)
    oracle = Magi2QuantizedGroupedMoEBackend(plan)
    rows = torch.randn(4, 2, module.d_head, requires_grad=True)
    scores = torch.rand(2, 4, 2, requires_grad=True)
    routes = torch.tensor([[[2, 0]] * 4] * 2)

    def update(pipeline, target, optimizer, step):
        pipeline.set_expert_lora_training_step(step=step)
        optimizer.zero_grad(set_to_none=True)
        rows.grad = scores.grad = None
        result = backend.execute(target, rows, scores, routes)
        loss = result.square().mean()
        loss.backward()
        assert rows.grad is not None and scores.grad is not None
        for adapter in target._mirai_expert_lora.values():
            assert (adapter.lora_b.grad is None) == bool(step % 2)
            assert (adapter.lora_a.grad is None) == (bool(step % 2) or "frozen" in basis)
        optimizer.step()
        return result.detach(), loss.detach(), rows.grad, scores.grad

    factors = tuple(p for a in adapters.values() for p in (a.lora_a, a.lora_b) if p.requires_grad)
    ref = oracle.execute(module, rows, scores, routes)
    grads = torch.autograd.grad(ref.square().mean(), (rows, scores, *factors))
    result, loss, dx, dp = update(pipe, module, opt, 0)
    torch.testing.assert_close(result, ref)
    torch.testing.assert_close(loss, ref.square().mean())
    torch.testing.assert_close((dx, dp, *(p.grad for p in factors)), grads)
    state, saved_opt = deepcopy(pipe.state_dict()), deepcopy(opt.state_dict())
    before = [p.detach().clone() for p in factors]
    pipe.set_expert_lora_training_step(step=0)
    ref = oracle.execute(module, rows, scores, routes)
    expected = torch.autograd.grad(ref.square().mean(), (rows, scores))
    skipped = update(pipe, module, opt, 1)
    torch.testing.assert_close(skipped[2:], expected)
    for a, b in zip(before, factors, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    resumed, restored, optimizer = make()
    resumed.load_adapter_state(state)
    optimizer.load_state_dict(saved_opt)
    torch.testing.assert_close(update(resumed, restored, optimizer, 1), skipped)
    torch.testing.assert_close(update(resumed, restored, optimizer, 2), update(pipe, module, opt, 2))
    torch.testing.assert_close(resumed.state_dict(), pipe.state_dict())


def test_expert_basis_step_is_set_before_batch_after_resume(monkeypatch):
    from types import SimpleNamespace
    from mirai.core.training.lifecycle import training_step_pre

    pipe = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipe)
    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    pipe.transformer = _container(module)
    pipe._expert_lora_update_interval = 3
    pipe._expert_working_set = SimpleNamespace(fraction=1.0)
    module._mirai_expert_lora = {"W_gate": SimpleNamespace()}
    session = SimpleNamespace(config=None, trainer=SimpleNamespace(pipeline=pipe),
                              optimizer=None, scheduler=None, run_state=SimpleNamespace(global_step=5),
                              event_bus=None, callbacks=())

    class StepStarted(Exception):
        pass

    def started(*args, **kwargs):
        assert kwargs["event_type"] == "step.started"
        assert module._mirai_expert_lora["W_gate"].update_enabled is (kwargs["step"] % 3 == 0)
        raise StepStarted

    monkeypatch.setattr(training_step_pre, "emit_event", started)
    for step in (5, 5, 6):
        session.run_state.global_step = step
        with pytest.raises(StepStarted):
            training_step_pre._run_pre_postprocessed_training_step(session, sampling_context=None)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_expert_basis_validation_and_shared_gradient_reduction(device):
    from mirai.core.models.magi2_preview.expert_lora import Magi2ExpertLoRA, expert_lora_options

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    for invalid in (dict(expert_lora_basis="other"), dict(expert_lora_update_interval=True),
                    dict(expert_lora_update_interval=0)):
        with pytest.raises(ValueError, match="expert_lora_"):
            expert_lora_options(invalid)
    args = dict(adapter_name="gate", num_experts=4, in_features=6, out_features=7, rank=2, alpha=2)
    shared = Magi2ExpertLoRA(**args, basis="shared").to(device)
    independent = Magi2ExpertLoRA(**args).to(device)
    with torch.no_grad():
        shared.lora_b.normal_()
        independent.lora_a.copy_(shared.lora_a.expand_as(independent.lora_a))
        independent.lora_b.copy_(shared.lora_b)
    x = torch.randn(4, 3, 6, device=device)
    for adapter in (shared, independent):
        sum(adapter(x[i], expert_idx=i).square().sum() for i in range(4)).backward()
    torch.testing.assert_close(shared.lora_a.grad, independent.lora_a.grad.sum(0, keepdim=True))
    torch.testing.assert_close(shared.lora_b.grad, independent.lora_b.grad)
    groups = (3, 1, 0)
    x = x[:3].requires_grad_()
    ref = torch.stack([independent(x[i], expert_idx=g) for i, g in enumerate(groups)])
    shared.update_enabled = False
    low, b, scale = shared.prepare_grouped_update(x, groups, {})
    output = torch.bmm(low, b) * scale
    torch.testing.assert_close(output, ref)
    dx, da, db = torch.autograd.grad(output.sum(), (x, shared.lora_a, shared.lora_b), allow_unused=True)
    assert da is None and db is None
    torch.testing.assert_close(dx, torch.autograd.grad(ref.sum(), x)[0])


@pytest.mark.parametrize("sparse_export,compact_runtime", [(False, False), (True, False), (True, True)])
def test_magi2_packed_expert_lora_composes_with_int8_segment_recompute(sparse_export, compact_runtime) -> None:
    from copy import deepcopy
    from types import SimpleNamespace

    def pipeline_with_adapter():
        module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
        pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
        torch.nn.Module.__init__(pipeline)
        pipeline.transformer = _container(module)
        pipeline._expert_stores = quantize_magi2_experts_in_place(pipeline.transformer, quant_format="fp8")
        pipeline._compact_expert_lora = compact_runtime
        pipeline.set_adapter_config(SimpleNamespace(
            target_preset="attn_router_routed_experts", rank=2, alpha=2.0, sparse_expert_export=sparse_export,
            expert_selection="routing_topk" if compact_runtime else "all",
        ))
        return pipeline, module

    pipeline, module = pipeline_with_adapter()
    adapters = module._mirai_expert_lora
    with torch.no_grad():
        for adapter in adapters.values():
            adapter.lora_b.normal_(std=0.01)
            adapter.set_active_experts([1, 6])
    if compact_runtime:
        pipeline.prepare_compact_expert_lora()
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    reference = Magi2QuantizedGroupedMoEBackend(plan, expert_autograd="segmented_recompute")
    compressed = Magi2QuantizedGroupedMoEBackend(plan, expert_autograd="segmented_recompute", int8_expert_checkpoint=True)
    rows = torch.randn(5, 2, module.d_head, requires_grad=True)
    scores = torch.ones(2, 5, 2) / 2
    routes = torch.tensor([[[1, 0]] * 5, [[2, 0]] * 5])

    expected = reference.execute(module, rows, scores, routes)
    actual = compressed.execute(module, rows, scores, routes)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    inputs = (rows, *(adapter.lora_b for adapter in adapters.values()))
    expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
    actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
    for value, ref in zip(actual_grads, expected_grads, strict=True):
        assert (value - ref).norm() < 0.03 * ref.norm()
    for grad in actual_grads[1:]:
        if compact_runtime:
            assert grad.shape[0] == 2 and grad.abs().sum() > 0
        else:
            assert grad[[1, 6]].abs().sum() > 0
            assert torch.count_nonzero(grad[[0, 2, 3, 4, 5, 7]]) == 0

    restored, restored_module = pipeline_with_adapter()
    state = pipeline.state_dict()
    prefix = "mlp.moe_mlp._mirai_expert_lora.W_gate"
    if sparse_export:
        assert state[f"{prefix}.lora_a_selected"].shape[0] == 2
        assert f"{prefix}.lora_a" not in state
        invalid = dict(state)
        invalid[f"{prefix}.active_expert_ids"] = torch.tensor([1, 5])
        with pytest.raises(ValueError, match="Invalid selected expert IDs or mask"):
            restored.load_adapter_state(invalid)
    else:
        assert state[f"{prefix}.lora_a"].shape[0] == 8
    if compact_runtime:
        restored.prepare_compact_expert_lora(state)
        assert restored_module._mirai_expert_lora["W_gate"].lora_a.shape[0] == 2
    restored.load_adapter_state(state)
    assert restored_module._mirai_expert_lora["W_gate"].active_expert_ids() == [1, 6]
    torch.testing.assert_close(reference.execute(restored_module, rows, scores, routes), expected)
    if compact_runtime:
        params = [adapter.lora_b for adapter in adapters.values()]
        optimizer = torch.optim.AdamW(params)
        for param, grad in zip(params, actual_grads[1:], strict=True):
            param.grad = grad
        optimizer.step()
        state = pipeline.state_dict()
        restored.load_state_dict(state)
        restored_params = [adapter.lora_b for adapter in restored_module._mirai_expert_lora.values()]
        resumed = torch.optim.AdamW(restored_params)
        resumed.load_state_dict(deepcopy(optimizer.state_dict()))
        for param, restored_param in zip(params, restored_params, strict=True):
            assert resumed.state[restored_param]["exp_avg"].shape == param.shape
            restored_param.grad = param.grad.clone()
        optimizer.step()
        resumed.step()
        for param, restored_param in zip(params, restored_params, strict=True):
            torch.testing.assert_close(param, restored_param, rtol=0, atol=0)


def test_magi2_routing_topk_calibration_reaches_head_local_adapters(monkeypatch) -> None:
    from types import SimpleNamespace

    from mirai.core.moe.calibration.selection import select_hot_experts
    from mirai.core.training.calibration import expert_selection

    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = _container(module)
    pipeline._expert_stores = quantize_magi2_experts_in_place(pipeline.transformer, quant_format="fp8")
    config = SimpleNamespace(
        target_preset="attn_router_routed_experts", rank=2, alpha=2.0,
        expert_selection="routing_topk", expert_calibration_steps=1, expert_topk_fraction=0.25,
    )
    pipeline.set_adapter_config(config)
    inputs = torch.randn(11, 2, module.d_head)
    _, indices = module._route(inputs)
    flat = indices + torch.arange(2)[:, None, None] * module.num_experts
    expected = select_hot_experts(torch.bincount(flat.flatten(), minlength=8), 0.25)
    monkeypatch.setattr(expert_selection, "resolve_step_sampling_context", lambda _: None)
    monkeypatch.setattr(expert_selection, "_build_training_batch_factory", lambda **_: lambda _: inputs)
    trainer = SimpleNamespace(pipeline=pipeline, compute_loss=lambda batch, **_: module._route(batch))
    session = SimpleNamespace(config=SimpleNamespace(adapter=config), trainer=trainer, log_on_this_rank=False)

    report = expert_selection.maybe_calibrate_expert_selection(session)
    assert report.layers[0].routed_tokens == indices.numel()
    assert report.layers[0].selected_expert_ids == tuple(expected)
    assert report.expert_adapter_params_active < report.expert_adapter_params_total
    assert all(adapter.active_expert_ids() == expected for adapter in module._mirai_expert_lora.values())
    assert module._mirai_expert_selection_observer is None


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_magi2_native_fp4_dispatches_active_groups_and_preserves_input_gradient(monkeypatch, tmp_path, fmt) -> None:
    from mirai.core.models.compressed_weights.quantization import native_fp4

    def model():
        return _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))

    source = model()
    if fmt == "nvfp4":
        legacy = model()
        quantize_magi2_experts_in_place(legacy, quant_format=fmt)
        legacy_artifact = save_magi2_nf4_packed_state(tmp_path / "legacy", legacy)
        with pytest.raises(ValueError, match="native NVFP4 layout"):
            load_magi2_nf4_packed_state(
                legacy_artifact, model(), blocksize=64, quant_format=fmt, require_native_nvfp4_layout=True,
            )
        _write_expert_shard(tmp_path, source.mlp.moe_mlp)
        quantized_experts.install_magi2_nf4_expert_stores(source, quant_format=fmt, native_nvfp4_layout=True)
        quantized_experts.stream_quantize_magi2_experts(
            source, checkpoint_dir=str(tmp_path), quant_format=fmt, native_nvfp4_layout=True,
        )
    else:
        quantize_magi2_experts_in_place(source, quant_format=fmt)
    artifact = save_magi2_nf4_packed_state(tmp_path / "native", source)
    target = model()
    store = load_magi2_nf4_packed_state(
        artifact, target, blocksize=64, quant_format=fmt, range_read_backend="staged",
        require_native_nvfp4_layout=fmt == "nvfp4",
    )["mlp.moe_mlp"]
    module = target.mlp.moe_mlp
    store.set_expert_weight_access_policy(expert_weight_access="active_group_dequant", expert_dequant_chunk_size=1)
    native = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="scaled_mm_fp4", dx_backend="bmm"),
    )
    reference = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"))
    monkeypatch.setattr(native, "_resolve", lambda *_: ("scaled_mm_fp4", "bmm"))
    calls = []

    def emulate(x, codes, scales, global_scale, meta, *, nvfp4_scale_rule="standard"):
        assert nvfp4_scale_rule == "standard"
        calls.append(meta.shape)
        weight = native_fp4.dequantize_microscaling(
            codes, scales, global_scale, meta, dtype=x.dtype, device=x.device,
        )
        return x @ weight.t()

    monkeypatch.setattr(native_fp4, "native_fp4_linear", emulate)
    rows = torch.randn(3, 2, module.d_head, requires_grad=True)
    groups = torch.tensor([[[3, 1]] * 3, [[2, 0]] * 3])
    scores = torch.rand(2, 3, 2, requires_grad=True)
    expected = reference.execute(module, rows, scores, groups)
    with torch.no_grad():
        output = native.execute(module, rows, scores, groups)
    torch.testing.assert_close(output, expected)
    assert len(calls) == 12
    actual = native.execute(module, rows, scores, groups)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(
        torch.autograd.grad(actual.sum(), (rows, scores)),
        torch.autograd.grad(expected.sum(), (rows, scores)),
        strict=True,
    ):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_native_fp4_logical_volume_accounts_for_group_remapping(monkeypatch, fmt):
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        capture_packed_traffic, packed_phase, summarize_expert_decodes,
    )
    from mirai.core.models.compressed_weights.quantization import native_fp4, sm120_grouped_fp4

    store = quantized_experts.Magi2PackedExpertStore(
        num_groups=3, quant_format=fmt, native_nvfp4_layout=fmt == "nvfp4",
    )
    store.quantize_dense("W_gate", torch.randn(3, 32, 64))
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    ids = torch.tensor([1, 2, 0])
    ends = torch.tensor([1, 4], dtype=torch.int32)

    def grouped(rows, payload, boundaries, *, activation_quant):
        assert boundaries is ends and activation_quant == "fp8_e4m3"
        torch.testing.assert_close(payload.codes, store.W_gate_codes[ids[1:]])
        return rows

    monkeypatch.setattr(sm120_grouped_fp4, "sm120_grouped_forward_w4a16_backward", grouped)
    monkeypatch.setattr(native_fp4, "native_fp4_linear", lambda rows, *a, **kw: rows)
    records = []
    with capture_packed_traffic(max_rows=4, decodes=records) as reads:
        with packed_phase("forward", 7, 0):
            store.native_fp4_projection("W_gate", 2, x)
            store.native_grouped_activation_projection(
                "W_gate", 1, 3, x, ends, group_ids=ids, activation_quant="fp8_e4m3",
            )
        with packed_phase("replay", 7, 0):
            store.native_fp4_projection("W_gate", 0, x)
    assert not reads
    assert [r.groups for r in records] == [(2,), (2, 0), (0,)]
    totals = summarize_expert_decodes(records)
    matrix = 32 * 64 * x.element_size()
    assert totals["forward"].materialized_bytes == 0
    assert totals["forward"].fused_bytes == 3 * matrix
    assert totals["forward"].tiled_fused_bytes is totals["forward"].tile_amplification is None
    assert totals["forward"].amplification == 1.5
    assert totals["replay"].fused_bytes == totals["replay"].unique_bytes == matrix


@pytest.mark.parametrize("fmt", ["gguf_iq1", "gguf_iq2", "gguf_iq3", "gguf_iq4", "fp8", "nvfp4", "mxfp4", "int4"])
def test_magi2_additional_packed_formats_round_trip_and_execute(tmp_path, fmt) -> None:
    def model():
        return _container(_reduced_moe(
            device=torch.device("cpu"), dtype=torch.float32, hidden_size=16,
            expert_intermediate_size=16, num_heads=1, num_experts=2, top_k=1,
        ))

    source = model()
    store = quantize_magi2_experts_in_place(source, quant_format=fmt)["mlp.moe_mlp"]
    artifact = save_magi2_nf4_packed_state(tmp_path / fmt, source)
    restored = load_magi2_nf4_packed_state(
        artifact, model(), blocksize=64, quant_format=fmt
    )["mlp.moe_mlp"]
    assert restored.quant_format == fmt
    for key in ("W_gate", "W_up", "W_down"):
        kwargs = dict(dtype=torch.float32, device=torch.device("cpu"))
        whole = store.materialize_segment(key, 0, 2, **kwargs)
        actual = restored.materialize_segment(key, 0, 1, group_ids=torch.tensor([1]), **kwargs)
        torch.testing.assert_close(actual, whole[1:], rtol=0, atol=0)
        out = torch.empty_like(whole, memory_format=torch.contiguous_format)
        decoded = restored.materialize_segment(key, 0, 2, group_ids=torch.tensor([1, 0]), out=out, **kwargs)
        assert decoded is out
        torch.testing.assert_close(out, whole.flip(0), rtol=0, atol=0)
    x = torch.randn(3, 16, requires_grad=True)
    offsets = torch.tensor([0, 3], dtype=torch.int32)
    actual = grouped_moe._SegmentedQuantizedExpertMlp.apply(
        x, offsets, restored, "bmm", "bmm", "torch"
    )
    expected = grouped_moe._SegmentedQuantizedExpertMlp.apply(
        x, offsets, store, "bmm", "bmm", "torch"
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.autograd.grad(actual.sum(), x)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), x)[0], rtol=0, atol=0)
    with pytest.raises(ValueError, match="does not match requested format"):
        load_magi2_nf4_packed_state(artifact, model(), blocksize=64)


@pytest.mark.parametrize("heads,contextual", [(1, False), (1, True), (2, True)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_training_probe_matches_permuted_tokens_without_perturbing_routes(tmp_path, heads, contextual, device):
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.expert_lookahead import attach_magi2_training_prefetch
    from mirai.vendors.magi2_preview.model.magi2_preview import ModalityDispatcher

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")

    class Block(torch.nn.Module):
        def forward(self, hidden, rope, varlen, dispatcher):
            ordered = dispatcher._permute(hidden)
            hook = getattr(self, "_mirai_expert_lookahead", None)
            if hook is not None:
                hook(0, ordered.flatten(1))
            return self.layers[1].mlp.moe_mlp._route(ordered.mean(1).reshape(len(ordered), heads, -1))

    def model():
        root = torch.nn.Module()
        root.block = Block()
        root.block.layers = torch.nn.ModuleList([
            _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32, num_heads=heads))
            for _ in range(2)
        ])
        for layer in root.block.layers:
            layer.config_mhc = SimpleNamespace(num_stream=2)
        return root

    source = model()
    quantize_magi2_experts_in_place(source, quant_format="fp8")
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source)
    target = model()
    stores = load_magi2_nf4_packed_state(
        path, target, blocksize=64, quant_format="fp8", range_read_backend="staged", stream_cache_bytes=16 << 20,
    )
    target.to(device)
    kinds = torch.tensor([3, 0, 1, 0, 2, 0, 1, 2, 2], device=device)
    dispatcher = ModalityDispatcher(kinds.clamp_max(2), 3)
    coords = torch.ones((9, 9), device=device)
    coords[:, 1] = torch.arange(9, device=device)
    coords[:, 4] = 9
    times = torch.tensor([0.25, 0.75], device=device)
    offsets = torch.tensor([0, 4, 8, 9], device=device, dtype=torch.int32)
    hidden = torch.randn(9, 2, 256, device=device, requires_grad=True)

    def route():
        scores, ids = target.block(hidden, None, None, dispatcher)
        grad, = torch.autograd.grad(scores.square().mean(), hidden)
        return scores, ids, grad

    with stores["block.layers.1.mlp.moe_mlp"]._packed_range_reader.reader as reader:
        expected = route()
        state = torch.get_rng_state()
        runtime = attach_magi2_training_prefetch(target, online_rank=4, contextual=contextual)
        assert torch.equal(torch.get_rng_state(), state)
        for _ in range(2):
            runtime.begin_step(None, metadata=(coords, kinds, times, offsets) if contextual else None)
            for actual, ref in zip(route(), expected, strict=True):
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
            if contextual:
                selected, features = runtime._context
                original = dispatcher.permute_mapping[selected]
                assert len(selected) <= 32 and (original < 8).all() and not features.requires_grad
                torch.testing.assert_close(features[:, 0], times[original // 4])
                assert torch.equal(features[:, 1:5].argmax(1), kinds[original])
                torch.testing.assert_close(features[:, 6], original.float() / 9)
            runtime.finish_step(None)
            assert runtime._context is runtime._metadata is None
        online = runtime.snapshot()["online"][1]
        assert online["online_updates"] == 2 and online["online_last_kl"] > 0
        reader._warm_future.result(timeout=5)
        assert reader.snapshot()["speculative_warm_submitted"] == 1
        runtime.detach()
        assert not target.block._forward_pre_hooks
        assert hidden.grad is None


@pytest.mark.parametrize("storage_backend", ["staged", "io_uring"])
def test_magi2_lookahead_warms_future_hosts_without_changing_routes(
    tmp_path, monkeypatch, storage_backend,
) -> None:
    import os
    import sys
    from threading import Event
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.expert_lookahead import attach_magi2_expert_lookahead

    if storage_backend == "io_uring" and (
        sys.platform != "linux" or not os.environ.get("MIRAI_PACKED_IO_URING_LIBRARY")
    ):
        pytest.skip("requires the Linux io_uring bridge")

    def model():
        root = torch.nn.Module()
        root.block = torch.nn.Module()
        root.block.layers = torch.nn.ModuleList([
            _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
            for _ in range(3)
        ])
        for layer in root.block.layers:
            layer.config_mhc = SimpleNamespace(num_stream=2)
        return root

    source = model()
    resident = quantize_magi2_experts_in_place(source, quant_format="fp8")
    artifact = save_magi2_nf4_packed_state(
        tmp_path / "packed", source, storage_alignment_bytes=4096 if storage_backend == "io_uring" else 0,
    )
    target = model()
    ranged = load_magi2_nf4_packed_state(
        artifact, target, blocksize=64, quant_format="fp8", range_read_backend=storage_backend,
        stream_cache_bytes=16 << 20,
    )
    reader = ranged["block.layers.0.mlp.moe_mlp"]._packed_range_reader.reader
    proceed = Event()
    read = reader._read_slice_run_batch

    def hold_read(*args, **kwargs):
        if not proceed.wait(timeout=5):
            raise TimeoutError("Test did not release the speculative read.")
        return read(*args, **kwargs)

    monkeypatch.setattr(reader, "_read_slice_run_batch", hold_read)
    input_rows = torch.randn(5, 2, 2, 128)
    residual = input_rows.mean(1)
    try:
        attach_magi2_expert_lookahead(target, depth=2, max_experts=1)
        target.block._mirai_expert_lookahead(0, input_rows.flatten(1))
        target.block._mirai_expert_lookahead(0, input_rows.flatten(1))
        proceed.set()
        reader._warm_future.result(timeout=5)
        before = reader.snapshot()
        assert before["speculative_warm_submitted"] == 1
        assert before["speculative_warm_dropped"] == 1
        assert before["speculative_warm_failed"] == 0
        assert before["read_bytes"] > 0
        for i in (1, 2):
            module = target.block.layers[i].mlp.moe_mlp
            _, predicted = module._route(residual)
            ids = (predicted + torch.arange(2)[:, None, None] * module.num_experts).flatten()
            selected = torch.bincount(ids, minlength=8).argmax().item()
            store = ranged[f"block.layers.{i}.mlp.moe_mlp"]
            baseline = resident[f"block.layers.{i}.mlp.moe_mlp"]
            expected = baseline.materialize_segment("W_gate", selected, selected + 1, dtype=torch.float32, device="cpu")
            actual = store.materialize_segment("W_gate", selected, selected + 1, dtype=torch.float32, device="cpu")
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert reader.snapshot()["read_bytes"] == before["read_bytes"]

        backend = Magi2QuantizedGroupedMoEBackend(
            Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"), expert_autograd="segmented_recompute",
        )
        rows = torch.randn_like(residual, requires_grad=True)
        scores = torch.ones(2, 5, 2) / 2
        routes = torch.tensor([[[3, 1]] * 5, [[2, 0]] * 5])
        actual = backend.execute(target.block.layers[1].mlp.moe_mlp, rows, scores, routes)
        expected = backend.execute(source.block.layers[1].mlp.moe_mlp, rows, scores, routes)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), rows)[0], torch.autograd.grad(expected.sum(), rows)[0],
            atol=0, rtol=0,
        )
        assert reader.snapshot()["read_bytes"] > before["read_bytes"]
    finally:
        proceed.set()
        reader.close()


def test_contextual_layerwise_probe_keeps_microbatches_separate_and_skips_replay(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.expert_lookahead import attach_magi2_training_prefetch
    from mirai.core.models.magi2_preview.layerwise_adapter import Magi2LayerwiseAdapter

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config_mhc = SimpleNamespace(num_stream=1)
            self.mlp = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32)).mlp

        def forward(self, rows, *_):
            scores, _ = self.mlp.moe_mlp._route(rows)
            return rows * scores[:, :, 0].T.unsqueeze(2)

    def model():
        root = torch.nn.Module()
        root.pre_adapter = torch.nn.Identity()
        root.block = torch.nn.Module()
        root.block.layers = torch.nn.ModuleList([Layer(), Layer()])
        return root

    source = model()
    quantize_magi2_experts_in_place(source, quant_format="fp8")
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source)
    target = model()
    stores = load_magi2_nf4_packed_state(
        path, target, blocksize=64, quant_format="fp8", range_read_backend="staged", stream_cache_bytes=16 << 20,
    )
    with next(iter(stores.values()))._packed_range_reader.reader:
        runtime = attach_magi2_training_prefetch(target, online_rank=4, contextual=True)
        pipeline = SimpleNamespace(transformer=target, _expert_stores=stores, _expert_contextual_lookahead=True,
                                   _training_prefetch_runtime=runtime)
        trainer = SimpleNamespace(config=SimpleNamespace(training=SimpleNamespace(noise_offset=0)))
        adapter = Magi2LayerwiseAdapter(pipeline, trainer)
        inputs = [torch.randn(n, 2, 128, requires_grad=True) for n in (3, 5)]
        conditions = [
            SimpleNamespace(rope=None, varlen=None, dispatcher=None, cp_split_sizes=None, probe_samples={},
                            probe_context=(torch.arange(len(x)), torch.full((len(x), 8), float(i))))
            for i, x in enumerate(inputs)
        ]
        observed = []
        update = runtime.update_probe

        def record(index, early, logits):
            observed.append(early[0])
            return update(index, early, logits)

        monkeypatch.setattr(runtime, "update_probe", record)
        with torch.no_grad():
            for x, condition in zip(inputs, conditions, strict=True):
                adapter.forward_layer(0, x, condition, record_routing=True)
        for i in (1, 0):
            x, condition = inputs[i], conditions[i]
            with torch.no_grad():
                actual, route = adapter.forward_layer(1, x, condition, record_routing=True)
            assert condition.probe_context is None and not condition.probe_samples
            torch.testing.assert_close(observed[-1][:, :256], x.flatten(1), atol=0, rtol=0)
            assert not observed[-1].requires_grad and (observed[-1][:, 256:] == i).all()
            replay, _ = adapter.forward_layer(1, x, condition, replay_routing=route)
            expected = source.block.layers[1](x)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(torch.autograd.grad(replay.sum(), x)[0],
                                       torch.autograd.grad(expected.sum(), x)[0], atol=0, rtol=0)
        assert len(observed) == runtime.snapshot()["online"][1]["online_updates"] == 2
        runtime.detach()


@pytest.mark.parametrize("policy, head", [
    ("first_use", False), ("mass", False), ("physical", False), ("page_value", False), ("coactivation", False),
    ("first_use", True), ("page_prefix", False),
])
def test_window_prefetch_uses_native_packed_routes_without_changing_training_math(tmp_path, policy, head):
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        capture_packed_traffic, capture_unique_packed_bytes, packed_phase, summarize_packed_traffic,
    )
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.layerwise_adapter import Magi2LayerwiseAdapter

    backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"), expert_autograd="segmented_recompute",
    )

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32)).mlp

        def forward(self, rows, *_):
            mod = self.mlp.moe_mlp
            scores, groups = mod._route(rows)
            return backend.execute(mod, rows, scores, groups)

    def model():
        root = torch.nn.Module()
        root.pre_adapter = torch.nn.Identity()
        root.block = torch.nn.Module()
        root.block.layers = torch.nn.ModuleList([Layer(), Layer()])
        return root

    source = model()
    quantize_magi2_experts_in_place(source, quant_format="fp8")
    artifact = save_magi2_nf4_packed_state(tmp_path / "packed", source)
    target = model()
    pages = policy in {"page_value", "page_prefix"}
    if pages:
        from mirai.core.models.compressed_weights.packed.packed_pages import prepare_packed_pages

        for shard in artifact.glob("*.safetensors"):
            prepare_packed_pages(shard, rows_per_page=2)
    eviction = "scan_resistant" if head else "lru"
    stores = load_magi2_nf4_packed_state(
        artifact, target, blocksize=64, quant_format="fp8", range_read_backend="staged",
        stream_cache_bytes=16 << 20, stream_lossless_pages=pages, stream_cache_eviction=eviction,
    )
    pipeline = SimpleNamespace(transformer=target, _expert_stores=stores, _packed_stream_cache_eviction=eviction)
    trainer = SimpleNamespace(config=SimpleNamespace(training=SimpleNamespace(
        noise_offset=0, layerwise_window_prefetch_mib=1,
        layerwise_host_head_layers=int(head),
        layerwise_window_prefetch_policy=policy,
        layerwise_window_page_costs=[1000, 1000, 0, 0] if policy == "page_value" else [],
    )))
    adapter = Magi2LayerwiseAdapter(pipeline, trainer)
    cond = SimpleNamespace(rope=None, varlen=None, dispatcher=None, cp_split_sizes=None)
    rows = torch.randn(5, 2, 128, requires_grad=True)
    with next(iter(stores.values()))._packed_range_reader.reader as reader:
        expected = source.block.layers[0](rows)
        adapter.begin_window_forward(True)
        with torch.no_grad():
            for idx in range(2):
                adapter.forward_layer(idx, rows, cond, record_routing=True)
        adapter.finish_window_forward(True)
        reader.limit_weight_cache(0)
        reader.limit_weight_cache(None)
        adapter.prefetch_next_window()
        reader._warm_future.result(timeout=5)
        adapter.begin_window_forward(False)
        with adapter.enter_layer_residency(0), capture_packed_traffic(max_rows=8192) as events:
            reader._warm_future.result(timeout=5)
            assert reader.snapshot()["speculative_warm_submitted"] == 2
            packed_bytes = [0, 0]
            with torch.no_grad(), packed_phase("forward", 0, 0), capture_unique_packed_bytes(packed_bytes, 0):
                actual, route = adapter.forward_layer(0, rows, cond, record_routing=True)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            with packed_phase("replay", 0, 0):
                replay, _ = adapter.forward_layer(0, rows, cond, replay_routing=route)
            torch.testing.assert_close(replay, expected, atol=0, rtol=0)
            torch.testing.assert_close(
                torch.autograd.grad(replay.square().mean(), rows)[0],
                torch.autograd.grad(expected.square().mean(), rows)[0], atol=0, rtol=0,
            )
        assert len(route.trace_route_ids) == 1
        assert {event.route_id for event in events} == set(route.trace_route_ids)
        assert {event.phase for event in events} == {"forward", "replay", "backward"}
        assert packed_bytes == [summarize_packed_traffic(events)["forward"].unique_bytes, 0]
        assert packed_bytes[0] > 0
        stats = adapter.window_prefetch_metrics()
        assert 0 < stats["window_prefetch_matched_groups"] == stats["window_prefetch_first_microbatch_groups"]
        adapter.finish_window_forward(False)
        if policy == "page_prefix":
            assert reader.snapshot()["page_prefix_used_bytes"] > 0
            assert reader.snapshot()["page_prefix_reserved_bytes"] == 0
        with torch.no_grad(), capture_packed_traffic(max_rows=8192) as repeated:
            with packed_phase("forward", 0, 0):
                _, another = adapter.forward_layer(0, rows, cond, record_routing=True)
            with packed_phase("reconstruct", 0, 0):
                rebuilt, _ = adapter.forward_layer(0, rows, cond, replay_routing=route)
        assert another.trace_route_ids != route.trace_route_ids
        assert {r.route_id for r in repeated if r.phase == "forward"} == set(another.trace_route_ids)
        assert {r.route_id for r in repeated if r.phase == "reconstruct"} == set(route.trace_route_ids)
        torch.testing.assert_close(rebuilt, expected, atol=0, rtol=0)
        if head:
            from mirai.core.training.runtime.layerwise_microbatch import build_backward_oracle_plan

            adapter.set_backward_oracle_plan(build_backward_oracle_plan([[route], []], num_layers=2))
            with adapter.enter_layer_residency(0, route.union_experts):
                projected, _ = adapter.forward_layer(0, rows, cond, replay_routing=route)
                torch.testing.assert_close(projected, expected, atol=0, rtol=0)
            adapter.release_step_leases()
            adapter = Magi2LayerwiseAdapter(pipeline, trainer)
            adapter.begin_window_forward(False)
            changed = (-rows).detach().requires_grad_()
            reference = source.block.layers[0](changed)
            with adapter.enter_layer_residency(0):
                assert reader.snapshot()["cache_tail_protected_keys"] > 0
                with torch.no_grad():
                    output, fresh = adapter.forward_layer(0, changed, cond, record_routing=True)
                assert not torch.equal(fresh.expert_indices[0], route.expert_indices[0])
                torch.testing.assert_close(output, reference, atol=0, rtol=0)
            assert "cache_tail_protected_keys" not in reader.snapshot()
            replayed, _ = adapter.forward_layer(0, changed, cond, replay_routing=fresh)
            torch.testing.assert_close(
                torch.autograd.grad(replayed.square().mean(), changed)[0],
                torch.autograd.grad(reference.square().mean(), changed)[0], rtol=0, atol=0,
            )
        adapter.release_step_leases()
        assert not reader.snapshot()["speculative_warm_failed"]


@pytest.mark.parametrize("replicated", [False, True])
def test_magi2_staged_layers_share_one_packed_reader(tmp_path, monkeypatch, replicated) -> None:
    def model():
        root = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
        root.second = _container(_reduced_moe(device=torch.device("cpu"), dtype=torch.float32))
        return root

    source = model()
    with torch.no_grad():
        source.second.mlp.moe_mlp.W_gate.mul_(2)
    resident = quantize_magi2_experts_in_place(source, quant_format="fp8")
    artifact = save_magi2_nf4_packed_state(tmp_path / "packed", source)
    if replicated:
        import json
        import shutil

        mirror = artifact / "mirror"
        mirror.mkdir()
        replicas = {}
        for shard in artifact.glob("*.safetensors"):
            shutil.copyfile(shard, mirror / shard.name)
            replicas[shard.name] = ["mirror/" + shard.name]
        profile = {"bandwidth_gbps": 1, "latency_us": 10, "controller": "a", "controller_gbps": 4}
        (artifact / "manifest.json.local_layout.json").write_text(json.dumps({
            "shard_replicas": replicas,
            "replica_io": {"extent_bytes": 65536, "roots": {
                ".": profile, "mirror": {**profile, "controller": "b", "bandwidth_gbps": 2},
            }},
        }), encoding="utf-8")
    ranged = load_magi2_nf4_packed_state(
        artifact, model(), blocksize=64, quant_format="fp8", range_read_backend="staged",
        stream_cache_bytes=1024, stream_prefetch_depth=2,
    )
    assert len({id(store._packed_range_reader.reader) for store in ranged.values()}) == 1
    for name, store in ranged.items():
        options = dict(dtype=torch.float32, device="cpu")
        torch.testing.assert_close(
            store.materialize_segment("W_gate", 0, 1, **options),
            resident[name].materialize_segment("W_gate", 0, 1, **options), rtol=0, atol=0,
        )
    name = "mlp.moe_mlp"
    active = ranged[name]
    reference = resident[name]
    for store in (active, reference):
        store.set_expert_weight_access_policy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=1)
    x = torch.randn(3, active.expert_weight_shape("W_gate")[1], requires_grad=True)
    offsets = torch.tensor([1, 2, 3] + [3] * (active.num_groups - 3), dtype=torch.int32)
    actual = grouped_moe._QuantizedGroupedExpertLinear.apply(x, offsets, active, "W_gate", "bmm", "bmm")
    expected = grouped_moe._QuantizedGroupedExpertLinear.apply(x, offsets, reference, "W_gate", "bmm", "bmm")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0], rtol=0, atol=0,
    )
    snapshot = active._packed_range_reader.reader.snapshot()
    if replicated:
        assert snapshot["replica_validation_bytes"] > 0
        assert snapshot["replica_redirects"] > 0 and snapshot["replica_inflight_bytes"] == 0
    assert snapshot["prefetch_consumed"] >= 4
    assert snapshot["prefetch_peak_queued"] <= 2
    before = snapshot["prefetch_consumed"]
    actual = grouped_moe._SegmentedQuantizedExpertMlp.apply(x, offsets, active, "bmm", "bmm", "torch")
    expected = grouped_moe._SegmentedQuantizedExpertMlp.apply(x, offsets, reference, "bmm", "bmm", "torch")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0], rtol=0, atol=0,
    )
    snapshot = active._packed_range_reader.reader.snapshot()
    assert snapshot["prefetch_consumed"] - before > 8
    assert snapshot["prefetch_queued"] == 0
    before = snapshot["prefetch_consumed"]

    def routed_reference(rows, weights, boundaries, *, gather_rows=None, max_group_rows=None):
        if gather_rows is not None:
            rows = rows.index_select(0, gather_rows)
        return grouped_moe._grouped_linear(rows, weights, boundaries, "bmm")

    monkeypatch.setattr(grouped_moe, "_segment_routed_projection", routed_reference)
    sorted_rows = torch.tensor([2, 0, 2])
    actual = grouped_moe._SegmentedRoutedQuantizedExpertMlp.apply(x, offsets, sorted_rows, active, "torch")
    expected = grouped_moe._SegmentedRoutedQuantizedExpertMlp.apply(x, offsets, sorted_rows, reference, "torch")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0], rtol=0, atol=0,
    )
    snapshot = active._packed_range_reader.reader.snapshot()
    assert snapshot["prefetch_consumed"] - before > 8
    assert snapshot["prefetch_queued"] == 0
    from mirai.core.training.residency import tensor_residency

    events = []

    class DummyPool:
        def __init__(self, budget, *, slots):
            assert (budget, slots) == (768, 3)
            events.append("allocate")
            self.pinned_bytes = budget

        def copy_to_device(self, host_tensors, *, device, stream):
            events.append("copy")
            return [tensor.clone().to(device) for tensor in host_tensors]

        def close(self):
            events.append("close")

    monkeypatch.setattr(tensor_residency, "PinnedHostStagingPool", DummyPool)
    reader = active._packed_range_reader.reader
    key = "mlp.moe_mlp:W_gate_scales"
    reader.get_slices_to_device(key, [3, 4], device="cpu")
    before = reader.snapshot()
    overlapping = reader.get_slices_to_device(key, [4, 5, 4], device="cpu")
    after = reader.snapshot()
    assert after["read_bytes"] - before["read_bytes"] == reader.tensor_nbytes(key) // active.num_groups
    assert after["cache_hits"] - before["cache_hits"] == 1
    assert after["cache_peak_bytes"] <= 1024
    torch.testing.assert_close(overlapping[0], overlapping[2])
    reader._pin_cap_bytes = 1024
    assert reader.reserved_host_io_bytes() == 768
    for _ in range(2):
        output, = reader._copy_staged_to_device([torch.ones(2)], "cpu", torch.float64, None)
        torch.testing.assert_close(output, torch.ones(2, dtype=torch.float64))
    assert reader.snapshot()["pinned_peak_bytes"] == reader.reserved_host_io_bytes() == 768
    reader.close()
    assert reader.snapshot()["pinned_in_flight_bytes"] == 0
    assert events == ["allocate", "copy", "copy", "close"]


@pytest.mark.parametrize("backend", ["direct_io", "io_uring"])
def test_linux_direct_packed_reads_trim_aligned_windows(tmp_path, backend) -> None:
    import errno
    import os
    import sys

    from safetensors.torch import save_file

    from mirai.core.models.compressed_weights.packed.packed_storage_alignment import (
        read_safetensors_storage_alignment, save_safetensors_with_storage_alignment,
    )
    from mirai.core.models.compressed_weights.packed.packed_stream_io import DirectPackedShardReader, IoUringPackedShardReader

    if sys.platform != "linux":
        pytest.skip("O_DIRECT requires Linux")
    if backend == "io_uring" and not os.environ.get("MIRAI_PACKED_IO_URING_LIBRARY"):
        pytest.skip("io_uring bridge is unavailable")
    payload = torch.arange(6144).to(torch.uint8)
    path = tmp_path / "direct.safetensors"
    save_safetensors_with_storage_alignment(
        save_file, {"weights": payload}, path, metadata=None, alignment_bytes=4096,
    )
    size = read_safetensors_storage_alignment(path).file_size
    payload_offset = size - payload.numel()
    try:
        reader_type = IoUringPackedShardReader if backend == "io_uring" else DirectPackedShardReader
        reader = reader_type(path)
        try:
            target = bytearray(200)
            physical_bytes = reader.readinto(memoryview(target), payload_offset + 1990)
        finally:
            reader.close()
    except OSError as exc:
        if exc.errno in {errno.EINVAL, errno.EOPNOTSUPP}:
            pytest.skip("Temporary filesystem does not support O_DIRECT")
        raise
    assert physical_bytes == 8192
    assert target == payload[1990:2190].numpy().tobytes()


def test_packed_restore_rejects_head_layout_and_projection_mismatches(tmp_path, monkeypatch) -> None:
    import json
    from contextlib import contextmanager

    import safetensors

    def model(*, heads=2, experts=2):
        return _container(_reduced_moe(
            device=torch.device("cpu"), dtype=torch.float32, hidden_size=16 * heads,
            expert_intermediate_size=16, num_heads=heads, num_experts=experts, top_k=1,
        ))

    source = model()
    quantize_magi2_experts_in_place(source, quant_format="fp8")
    artifact = save_magi2_nf4_packed_state(tmp_path / "packed", source, storage_alignment_bytes=4096)
    shard = artifact / "layer_000.safetensors"
    assert shard.stat().st_size % 4096 == 0
    references = {}
    safe_open = safetensors.safe_open

    @contextmanager
    def record_open(*args, **kwargs):
        with safe_open(*args, **kwargs) as handle:
            class RecordingHandle:
                def keys(self):
                    return handle.keys()

                def get_tensor(self, key):
                    value = handle.get_tensor(key)
                    references[key] = value
                    return value

            yield RecordingHandle()

    monkeypatch.setattr(safetensors, "safe_open", record_open)
    mapped = load_magi2_nf4_packed_state(
        artifact, model(), blocksize=64, quant_format="fp8", retain_mapped_buffers=True,
    )["mlp.moe_mlp"]
    assert all(value.data_ptr() == references[name].data_ptr() for name, value in mapped.named_buffers())
    expected = mapped.materialize_segment("W_gate", 1, 3, dtype=torch.float32, device="cpu")
    resident = load_magi2_nf4_packed_state(artifact, model(), blocksize=64, quant_format="fp8")["mlp.moe_mlp"]
    assert all(value.data_ptr() != references[name].data_ptr() for name, value in resident.named_buffers())
    torch.testing.assert_close(
        resident.materialize_segment("W_gate", 1, 3, dtype=torch.float32, device="cpu"),
        expected, rtol=0, atol=0,
    )
    ranged = load_magi2_nf4_packed_state(
        artifact, model(), blocksize=64, quant_format="fp8", range_read_backend="staged",
    )["mlp.moe_mlp"]
    assert not list(ranged.buffers())
    assert ranged.payload_bytes() == resident.payload_bytes()
    torch.testing.assert_close(
        ranged.materialize_segment(
            "W_gate", 0, 3, dtype=torch.float32, device="cpu", group_ids=torch.tensor([2, 1, 2]),
        ),
        expected[[1, 0, 1]], rtol=0, atol=0,
    )
    from mirai.core.models.compressed_weights.packed import packed_stream_gds

    gds_shards = []

    class FakeGdsReader:
        def __init__(self, shard_paths, *, slots, slot_bytes):
            gds_shards.extend(shard_paths.values())

        def close(self):
            pass

    monkeypatch.setattr(packed_stream_gds, "KvikioGdsReader", FakeGdsReader)
    gds = load_magi2_nf4_packed_state(
        artifact, model(), blocksize=64, quant_format="fp8", range_read_backend="gds",
    )["mlp.moe_mlp"]
    assert gds_shards == [shard]
    assert not list(gds.buffers())
    with pytest.raises(ValueError, match="requires a CUDA target"):
        gds.materialize_segment("W_gate", 0, 1, dtype=torch.float32, device="cpu")
    import ctypes
    from types import SimpleNamespace

    from mirai.core.models.compressed_weights.packed import packed_stream_io

    calls = []
    shard_bytes = shard.read_bytes()

    def preadv(fd, buffers, offset):
        target, = buffers
        assert fd == 7
        assert ctypes.addressof(ctypes.c_char.from_buffer(target)) % 4096 == 0
        assert len(target) % 4096 == offset % 4096 == 0
        calls.append((offset, len(target)))
        target[:] = shard_bytes[offset:offset + len(target)]
        return len(target)

    monkeypatch.setattr(packed_stream_io, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(packed_stream_io, "os", SimpleNamespace(
        O_RDONLY=0, O_DIRECT=16384, open=lambda path, flags: 7 if flags == 16384 else None,
        preadv=preadv, close=lambda fd: None,
    ))
    direct = load_magi2_nf4_packed_state(
        artifact, model(), blocksize=64, quant_format="fp8", range_read_backend="direct_io",
    )["mlp.moe_mlp"]
    torch.testing.assert_close(
        direct.materialize_segment("W_gate", 1, 3, dtype=torch.float32, device="cpu"), expected, rtol=0, atol=0,
    )
    assert calls
    stats = direct._packed_range_reader.reader.snapshot()
    assert stats["direct_io_read_bytes"] == sum(length for _, length in calls)
    assert stats["direct_io_overread_bytes"] == stats["direct_io_read_bytes"] - stats["read_bytes"] > 0
    unaligned = save_magi2_nf4_packed_state(tmp_path / "unaligned", source)
    with pytest.raises(ValueError, match="4096-byte-aligned"):
        load_magi2_nf4_packed_state(
            unaligned, model(), blocksize=64, quant_format="fp8", range_read_backend="gds",
        )
    target = model(heads=1, experts=4)
    with pytest.raises(ValueError, match="head topology"):
        load_magi2_nf4_packed_state(artifact, target, blocksize=64, quant_format="fp8")
    assert hasattr(target.mlp.moe_mlp, "W_gate")
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["layers"]["mlp.moe_mlp"]["expert_shapes"]["W_down"][1] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    target = model()
    with pytest.raises(ValueError, match="projection shapes"):
        load_magi2_nf4_packed_state(artifact, target, blocksize=64, quant_format="fp8")
    assert hasattr(target.mlp.moe_mlp, "W_down")


def test_nf4_restore_rejects_incompatible_statistics_without_mutation() -> None:
    from mirai.core.models.magi2_preview.quantized_experts import Magi2Nf4ExpertStore

    store = Magi2Nf4ExpertStore(num_groups=2, blocksize=64)
    buffers = {
        "W_gate_nf4": torch.zeros(2, 128, dtype=torch.uint8),
        "W_gate_nf4_absmax": torch.zeros(2, 4, dtype=torch.uint8),
        "W_gate_nf4_nabsmax": torch.ones(2, 1),
        "W_gate_nf4_offset": torch.zeros(2),
        "W_gate_nf4_code": torch.zeros(16),
        "W_gate_nf4_ncode": torch.zeros(256),
    }
    descriptor = {
        "num_groups": 2, "blocksize": 64, "expert_shapes": {"W_gate": [2, 16, 16]},
        "expert_dtypes": {"W_gate": "bfloat16"}, "buffers": list(buffers),
        "nf4_meta": {"blocksize": 64, "nested_blocksize": 256,
                     "nested_dtype": "float32", "weight_dtype": "bfloat16"},
    }
    with pytest.raises(ValueError, match="nf4_absmax"):
        store.restore_packed_state(
            descriptor=descriptor, buffers={**buffers, "W_gate_nf4_absmax": torch.zeros(2, 3)},
            keys=("W_gate",),
        )
    assert not store.is_loaded("W_gate")
    store.restore_packed_state(descriptor=descriptor, buffers=buffers, keys=("W_gate",))
    assert store.is_loaded("W_gate")


@_requires_nf4
@pytest.mark.parametrize("fmt", ["nf4", "fp8"])
@pytest.mark.parametrize("depth", [0, 4])
def test_raw_cuda_expert_slots_match_owning_stream(tmp_path, monkeypatch, fmt, depth) -> None:
    pytest.importorskip("cupy")
    from mirai.core.training.residency.activation_compression import training_cuda_copy_streams

    def model(device):
        return _container(_reduced_moe(
            device=torch.device(device), dtype=torch.bfloat16, hidden_size=256,
            expert_intermediate_size=256, num_heads=1, num_experts=4, top_k=1,
        ))

    source = model("cuda")
    quantize_magi2_experts_in_place(source, quant_format=fmt)
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source, fuse_gate_up=fmt == "nf4")
    options = dict(blocksize=64, quant_format=fmt, range_read_backend="staged")
    monkeypatch.delenv("MIRAI_PACKED_CUDA_ARENA", raising=False)
    reference = load_magi2_nf4_packed_state(path, model("cpu"), **options)["mlp.moe_mlp"]
    monkeypatch.setenv("MIRAI_PACKED_CUDA_ARENA", "raw")
    candidate = load_magi2_nf4_packed_state(
        path, model("cpu"), stream_prefetch_depth=depth, **options,
    )["mlp.moe_mlp"]
    reader = candidate._packed_range_reader.reader
    offsets = torch.tensor([2, 4, 6, 8], device="cuda", dtype=torch.int32)
    values = torch.randn(8, candidate.expert_weight_shape("W_gate")[1], device="cuda", dtype=torch.bfloat16)
    assert reader._cuda_stream(values.device) == training_cuda_copy_streams(values.device)[1]

    def execute(store):
        rows = values.clone().requires_grad_()
        result = grouped_moe._SegmentedQuantizedExpertMlp.apply(rows, offsets, store, "bmm", "bmm", "torch")
        (grad,) = torch.autograd.grad(result.float().sum(), rows)
        return result, grad

    try:
        for store in (reference, candidate):
            store.set_expert_weight_access_policy(
                expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
            )
        expected = execute(reference)
        for _ in range(2):
            if depth:
                key = "W_gate_up" if candidate.has_fused_gate_up else "W_gate"
                candidate.prefetch_segment(key, 0, 2, device=values.device, dtype=values.dtype)
            for actual, wanted in zip(execute(candidate), expected, strict=True):
                torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
        stats = reader.snapshot()
        if depth:
            assert stats["cuda_prefetch_dense_arena_bytes"] > 0
            assert stats["cuda_prefetch_packed_arena_bytes"] > 0
            assert stats["prefetch_consumed"] > 0
        else:
            assert stats["cuda_staging_arena_bytes"] > 0
    finally:
        reader.close()
        reference._packed_range_reader.reader.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_projection_stream_joins_before_propagating_down_decode_failure(monkeypatch):
    rows = torch.ones(8, 16, device="cuda")
    stream = torch.cuda.Stream(device=rows.device)
    caller = torch.cuda.current_stream()
    joins = []
    wait = torch.cuda.Stream.wait_stream

    def observe(self, other):
        wait(self, other)
        joins.append((self, other))

    def fail(*args):
        assert torch.cuda.current_stream() == caller
        raise RuntimeError("down decode failed")

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", observe)
    with pytest.raises(RuntimeError, match="down decode failed"):
        grouped_moe._project_before_down(
            stream, rows, rows.T.unsqueeze(0), None, "bmm", [0, 8], fail, 0, 1,
        )
    assert joins[0] == (stream, caller) and joins[-1] == (caller, stream)


@_requires_nf4
@pytest.mark.parametrize("fmt,fused", [("nf4", True), ("fp8", False)])
def test_segment_projection_overlaps_down_decode_without_changing_gradients(tmp_path, monkeypatch, fmt, fused):
    def model(device):
        return _container(_reduced_moe(
            device=torch.device(device), dtype=torch.bfloat16, hidden_size=256,
            expert_intermediate_size=256, num_heads=1, num_experts=4, top_k=1,
        ))

    source = model("cuda")
    quantize_magi2_experts_in_place(source, quant_format=fmt)
    path = save_magi2_nf4_packed_state(tmp_path / "overlap", source, fuse_gate_up=fused)
    store = load_magi2_nf4_packed_state(
        path, model("cpu"), blocksize=64, quant_format=fmt, range_read_backend="staged",
    )["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2)
    offsets = torch.tensor([2, 4, 6, 8], device="cuda", dtype=torch.int32)
    values = torch.randn(8, store.expert_weight_shape("W_gate")[1], device="cuda", dtype=torch.bfloat16)
    project = grouped_moe._grouped_linear
    streams = []

    def observe(*args, **kwargs):
        streams.append(torch.cuda.current_stream())
        return project(*args, **kwargs)

    def execute():
        rows = values.clone().requires_grad_()
        result = grouped_moe._SegmentedQuantizedExpertMlp.apply(rows, offsets, store, "bmm", "bmm", "torch")
        return result, torch.autograd.grad(result.float().square().sum(), rows)[0]

    try:
        monkeypatch.setattr(grouped_moe, "_grouped_linear", observe)
        monkeypatch.delenv("MIRAI_MAGI_OVERLAP_DEQUANT", raising=False)
        caller = torch.cuda.current_stream()
        expected = execute()
        assert set(streams) == {caller}
        monkeypatch.setenv("MIRAI_MAGI_OVERLAP_DEQUANT", "1")
        for _ in range(2):
            streams.clear()
            for actual, wanted in zip(execute(), expected, strict=True):
                torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
            assert sum(s != caller for s in streams) == 4
        with torch.no_grad():
            monkeypatch.setattr(type(store._packed_range_reader), "cuda_weight_slot_bytes", 4096)
            assert grouped_moe._projection_stream(store, values) is None
    finally:
        store._packed_range_reader.reader.close()


@_requires_nf4
def test_magi2_nf4_packed_state_round_trip(tmp_path) -> None:
    source_module = _reduced_moe(
        device=torch.device("cuda"), dtype=torch.bfloat16
    )
    source_container = _container(source_module)
    source_store = quantize_magi2_experts_in_place(source_container)[
        "mlp.moe_mlp"
    ]
    artifact = tmp_path / "magi2_nf4.safetensors"
    save_magi2_nf4_packed_state(
        artifact, source_container, metadata={"model_variant": "reduced"}
    )

    mismatch_module = _reduced_moe(
        device=torch.device("cpu"), dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match="model_variant"):
        load_magi2_nf4_packed_state(
            artifact,
            _container(mismatch_module),
            blocksize=source_store.blocksize,
            expected_metadata={"model_variant": "another-model"},
        )

    restored_module = _reduced_moe(
        device=torch.device("cpu"), dtype=torch.bfloat16
    )
    restored_container = _container(restored_module)
    restored_store = load_magi2_nf4_packed_state(
        artifact, restored_container, blocksize=source_store.blocksize
    )["mlp.moe_mlp"]

    assert restored_store.payload_bytes() == source_store.payload_bytes()
    for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
        assert restored_store.expert_weight_shape(key) == source_store.expert_weight_shape(key)
        expected = source_store.materialize_segment(
            key, 0, source_store.num_groups, dtype=torch.bfloat16, device=torch.device("cuda")
        )
        actual = restored_store.materialize_segment(
            key, 0, restored_store.num_groups, dtype=torch.bfloat16, device=torch.device("cuda")
        )
        assert torch.equal(actual, expected)


@_requires_nf4
@pytest.mark.parametrize("access", ["full_dequant", "chunked_dequant"])
@pytest.mark.parametrize("expert_autograd", ["standard", "segmented_recompute"])
def test_nf4_grouped_execution_matches_the_reference_loop_on_its_own_weights(
    access: str,
    expert_autograd: str,
) -> None:
    """The packed path reproduces the vendored math exactly.

    The comparison runs the reference per-expert loop on the dequantized
    weights, so any difference is execution, not quantization error.
    """
    hidden_size = 256
    packed = _reduced_moe(
        device=torch.device("cuda"), dtype=torch.bfloat16, hidden_size=hidden_size
    )
    reference = _reduced_moe(
        device=torch.device("cuda"), dtype=torch.bfloat16, hidden_size=hidden_size
    )
    stores = quantize_magi2_experts_in_place(_container(packed))
    store = stores["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(expert_weight_access=access, expert_dequant_chunk_size=3)
    with torch.no_grad():
        for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
            getattr(reference, key).copy_(_dense_from_store(store, key))
    packed_adapter = _attach_router_lora(packed)
    reference_adapter = _attach_router_lora(reference)
    packed._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"),
        expert_autograd=expert_autograd,
    )

    expected = _run(reference, reference_adapter, hidden_size)
    actual = _run(packed, packed_adapter, hidden_size)
    for want, got in zip(expected, actual):
        assert torch.allclose(want, got, rtol=2e-2, atol=2e-3)
    assert expected[2].abs().max() > 0.0
    assert expected[3].abs().max() > 0.0


@_requires_nf4
@pytest.mark.parametrize("expert_autograd", ["standard", "segmented_recompute"])
def test_nf4_routed_segments_match_existing_nf4_output_and_gradients(
    expert_autograd: str,
) -> None:
    hidden_size = 256
    module = _reduced_moe(
        device=torch.device("cuda"), dtype=torch.bfloat16, hidden_size=hidden_size
    )
    store = quantize_magi2_experts_in_place(_container(module))["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=3
    )
    adapter = _attach_router_lora(module)
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"),
        expert_autograd=expert_autograd,
    )
    reference = _run(module, adapter, hidden_size)
    module.zero_grad(set_to_none=True)
    adapter.lora_a.grad = None
    adapter.lora_b.grad = None
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(
            forward_backend="bmm", dx_backend="bmm", routed_gemm="triton"
        ),
        expert_autograd=expert_autograd,
    )
    candidate = _run(module, adapter, hidden_size)
    for expected, actual in zip(reference, candidate, strict=True):
        assert torch.allclose(expected, actual, rtol=2e-2, atol=2e-3)


@_requires_nf4
def test_nf4_routed_inference_reduces_segment_outputs_in_token_order() -> None:
    hidden_size = 256
    module = _reduced_moe(
        device=torch.device("cuda"), dtype=torch.bfloat16, hidden_size=hidden_size
    )
    store = quantize_magi2_experts_in_place(_container(module))["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=3
    )
    torch.manual_seed(7)
    hidden = torch.randn(16, hidden_size, device="cuda", dtype=torch.bfloat16)
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    )
    with torch.no_grad():
        reference = module._forward_impl(hidden)
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(routed_gemm="triton")
    )
    with torch.no_grad():
        candidate = module._forward_impl(hidden)
    assert torch.allclose(reference, candidate, rtol=2e-2, atol=6.25e-2)


@_requires_nf4
def test_nf4_routed_backward_revisits_only_segment_local_weights() -> None:
    hidden_size = 256
    module = _reduced_moe(
        device=torch.device("cuda"), dtype=torch.bfloat16, hidden_size=hidden_size
    )
    store = quantize_magi2_experts_in_place(_container(module))["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=3
    )
    visits: list[tuple[str, int, int]] = []
    live: list[weakref.ReferenceType[torch.Tensor]] = []
    peak_live = 0
    materialize = store.materialize_segment

    def recording_materialize(key, start, stop, **kwargs):
        nonlocal peak_live
        visits.append((str(key), int(start), int(stop)))
        live[:] = [reference for reference in live if reference() is not None]
        result = materialize(key, start, stop, **kwargs)
        live.append(weakref.ref(result))
        peak_live = max(peak_live, len(live))
        return result

    store.materialize_segment = recording_materialize  # type: ignore[method-assign]
    adapter = _attach_router_lora(module)
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(routed_gemm="triton"),
        expert_autograd="segmented_recompute",
    )
    _run(module, adapter, hidden_size)
    ranges = [(start, stop) for _key, start, stop in visits]
    assert ranges
    assert all(0 <= start < stop <= store.num_groups for start, stop in ranges)
    assert all(stop - start <= store.segment_group_span() for start, stop in ranges)
    for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
        key_ranges = [(start, stop) for seen, start, stop in visits if seen == key]
        assert len(key_ranges) % 2 == 0
        midpoint = len(key_ranges) // 2
        assert key_ranges[:midpoint] == key_ranges[midpoint:]
    assert peak_live <= len(MAGI2_ROUTED_EXPERT_TENSOR_NAMES)
    torch.cuda.synchronize()
    gc.collect()
    assert not any(reference() is not None for reference in live)


@_requires_nf4
def test_nf4_grouped_execution_stays_within_quantization_error_of_bf16() -> None:
    """The packed experts approximate the released BF16 experts, not replace them."""
    hidden_size = 256
    bf16 = _reduced_moe(device=torch.device("cuda"), dtype=torch.bfloat16, hidden_size=hidden_size)
    packed = _reduced_moe(
        device=torch.device("cuda"), dtype=torch.bfloat16, hidden_size=hidden_size
    )
    quantize_magi2_experts_in_place(_container(packed))
    bf16_adapter = _attach_router_lora(bf16)
    packed_adapter = _attach_router_lora(packed)
    bf16._mirai_moe_kernel_backend = Magi2GroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    )
    packed._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    )
    expected = _run(bf16, bf16_adapter, hidden_size)
    actual = _run(packed, packed_adapter, hidden_size)
    # A four-expert synthetic layer with random weights runs the packed values
    # through the swiglu7 clamp ladder and two matmuls, so the bound below is a
    # coarse "approximates rather than replaces" guard on these shapes, not a
    # fidelity claim about the released checkpoint.
    scale = expected[0].abs().mean().clamp(min=1e-6)
    assert (expected[0] - actual[0]).abs().mean() < 0.25 * scale
    cosine = torch.nn.functional.cosine_similarity(
        expected[0].reshape(1, -1), actual[0].reshape(1, -1)
    )
    assert float(cosine) > 0.95
    for tensor in actual:
        assert torch.isfinite(tensor).all()
    assert actual[3].abs().max() > 0.0


@_requires_nf4
@pytest.mark.parametrize("backend", ["bmm", "torch_grouped"])
def test_token_chunked_nf4_backward_supports_sparse_production_group_count(backend: str) -> None:
    device = torch.device("cuda")
    status = probe_backend(backend, device=device)
    if not status.available:
        pytest.skip(status.reason)
    hidden_size = 96
    module = _reduced_moe(
        device=device,
        dtype=torch.bfloat16,
        hidden_size=hidden_size,
        expert_intermediate_size=16,
        num_heads=12,
        num_experts=256,
        top_k=6,
    )
    store = quantize_magi2_experts_in_place(_container(module))["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(
        expert_weight_access="chunked_dequant",
        expert_dequant_chunk_size=384,
    )
    adapter = _attach_router_lora(module)
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(
            forward_backend=backend,
            dx_backend=backend,
        ),
        expert_autograd="segmented_recompute",
    )

    result = _run(module, adapter, hidden_size)

    for tensor in result:
        assert torch.isfinite(tensor).all()


@_requires_nf4
def test_chunked_and_full_dequant_are_the_same_computation() -> None:
    hidden_size = 256
    module = _reduced_moe(
        device=torch.device("cuda"), dtype=torch.bfloat16, hidden_size=hidden_size
    )
    store = quantize_magi2_experts_in_place(_container(module))["mlp.moe_mlp"]
    adapter = _attach_router_lora(module)
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    )
    store.set_expert_weight_access_policy(expert_weight_access="full_dequant")
    full = _run(module, adapter, hidden_size)
    module.zero_grad(set_to_none=True)
    adapter.lora_a.grad = None
    adapter.lora_b.grad = None
    store.set_expert_weight_access_policy(
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2
    )
    chunked = _run(module, adapter, hidden_size)
    for want, got in zip(full, chunked):
        assert torch.equal(want, got)


@_requires_nf4
def test_packed_experts_never_enter_autograd() -> None:
    """No dense expert weight survives the forward, and none carries a gradient."""
    hidden_size = 256
    module = _reduced_moe(
        device=torch.device("cuda"), dtype=torch.bfloat16, hidden_size=hidden_size
    )
    store = quantize_magi2_experts_in_place(_container(module))["mlp.moe_mlp"]
    adapter = _attach_router_lora(module)
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    )
    _run(module, adapter, hidden_size)
    for buffer in store.buffers():
        assert not buffer.requires_grad
        assert buffer.grad_fn is None
    assert not any(name in module._parameters for name in MAGI2_ROUTED_EXPERT_TENSOR_NAMES)
    # The packed payload is a fraction of the dense stack it replaced.
    dense_bytes = sum(
        int(torch.tensor(shape).prod().item()) * 2
        for shape in (store.expert_weight_shape(key) for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES)
    )
    assert store.payload_bytes() < dense_bytes // 3


@_requires_nf4
def test_quantized_seam_attaches_through_the_pipeline_policy() -> None:
    module = _reduced_moe(device=torch.device("cuda"), dtype=torch.bfloat16)
    container = _container(module)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = container
    pipeline._nf4_blocksize = 64
    pipeline._frozen_weight_quantization = "nf4"
    pipeline._quantize_experts_on_load = False
    pipeline._expert_stores = {}
    pipeline._moe_optimization_policy = MoEOptimizationPolicy(
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=4
    )

    assert not pipeline.has_quantized_frozen_weights()
    pipeline.enable_quantized_frozen_weights("nf4")
    assert pipeline.has_quantized_frozen_weights()
    assert isinstance(module._mirai_moe_kernel_backend, Magi2QuantizedGroupedMoEBackend)
    store = magi2_expert_store(module)
    assert store is not None
    assert store.expert_weight_access == "chunked_dequant"
    assert store.segment_group_span() == 4
    report = pipeline.get_quantized_frozen_weight_report()
    assert report["quant_format"] == "nf4"
    assert report["grouped_expert_modules"] == 1
    assert report["quantized_tensors"] == 3
    assert report["packed_bytes"] > 0
    # A second call is idempotent rather than a second quantization pass.
    pipeline.enable_quantized_frozen_weights("nf4")
    assert magi2_expert_store(module) is store
    with pytest.raises(ValueError, match="frozen_weight_quantization"):
        pipeline.enable_quantized_frozen_weights("int8")


@_requires_nf4
def test_alignment_verdict_is_read_from_the_packed_layout() -> None:
    module = _reduced_moe(device=torch.device("cuda"), dtype=torch.bfloat16)
    store = quantize_magi2_experts_in_place(_container(module))["mlp.moe_mlp"]
    backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan())
    assert backend.inspect_expert_layout(module) == ()
    assert (
        magi2_grouped_mm_alignment_violations(
            w_gate=store.layout_probe("W_gate"),
            w_up=store.layout_probe("W_up"),
            w_down=store.layout_probe("W_down"),
        )
        == ()
    )
    attached = attach_grouped_moe_backend(_container(module), backend)
    assert attached == 1


# ---------------------------------------------------------------------------
# Streaming quantized load
# ---------------------------------------------------------------------------


def _write_expert_shard(path, module: torch.nn.Module) -> None:
    from safetensors.torch import save_file

    save_file(
        {
            f"mlp.moe_mlp.{name}": getattr(module, name).detach().cpu().contiguous()
            for name in MAGI2_ROUTED_EXPERT_TENSOR_NAMES
        },
        str(path / "model.safetensors"),
    )


def test_streaming_load_names_a_missing_routed_tensor(tmp_path) -> None:
    """An incomplete expert stack is a lineage mismatch, not a degraded mode."""
    from safetensors.torch import save_file

    from mirai.core.models.magi2_preview.quantized_experts import (
        stream_quantize_magi2_experts,
    )

    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    save_file(
        {"mlp.moe_mlp.W_gate": module.W_gate.detach().cpu().contiguous()},
        str(tmp_path / "model.safetensors"),
    )
    with pytest.raises(Magi2QuantizedExpertError, match="mlp.moe_mlp.W_up"):
        stream_quantize_magi2_experts(_container(module), checkpoint_dir=str(tmp_path))


@_requires_nf4
def test_streaming_load_packs_every_routed_tensor_from_its_shard(tmp_path) -> None:
    from mirai.core.models.magi2_preview.quantized_experts import (
        stream_quantize_magi2_experts,
    )

    source = _reduced_moe(device=torch.device("cpu"), dtype=torch.bfloat16)
    _write_expert_shard(tmp_path, source)
    dense = {
        name: getattr(source, name).detach().clone() for name in MAGI2_ROUTED_EXPERT_TENSOR_NAMES
    }

    target = _reduced_moe(device=torch.device("cpu"), dtype=torch.bfloat16)
    container = _container(target)
    stores = stream_quantize_magi2_experts(container, checkpoint_dir=str(tmp_path))
    store = stores["mlp.moe_mlp"]
    assert store.is_fully_loaded()
    # The dense parameters are gone and the payload replaced them in place.
    assert not any(name in target._parameters for name in MAGI2_ROUTED_EXPERT_TENSOR_NAMES)
    for name in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
        restored = store.materialize_segment(
            name, 0, store.num_groups, dtype=torch.bfloat16, device=torch.device("cuda")
        )
        expected = dense[name].to(device="cuda")
        assert restored.shape == expected.shape
        error = (restored.float() - expected.float()).abs().mean()
        assert float(error) < 0.1 * float(expected.float().abs().mean())
    # The packed payload is host-resident, exactly where the shards were read to.
    assert all(buffer.device.type == "cpu" for buffer in store.buffers())


def test_magi2_hybrid_experts_reuse_cold_worker_thread(monkeypatch) -> None:
    import threading

    torch.manual_seed(223)
    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    store = quantize_magi2_experts_in_place(_container(module), quant_format="fp8")["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(expert_weight_access="active_group_dequant", expert_dequant_chunk_size=1)
    rows = torch.randn(12, module.d_head, dtype=torch.float32)
    offsets = torch.tensor([1, 4, 4, 6, 10, 11, 11, 12], dtype=torch.int32)
    materialize = store.materialize_segment
    worker_tids: list[int] = []

    def trace(*args, **kwargs):
        if threading.current_thread().name.startswith("mirai-magi2-cold"):
            worker_tids.append(threading.get_ident())
        return materialize(*args, **kwargs)

    monkeypatch.setattr(store, "materialize_segment", trace)
    for _ in range(2):
        grouped_moe._hybrid_expert_features(
            rows, offsets, store, cpu_max_tokens=2,
            forward_backend="bmm", dx_backend="bmm", activation_backend="torch",
        )
    assert len(worker_tids) >= 2
    assert len(set(worker_tids)) == 1


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("persistent", [False, True])
def test_grouped_fp4_projection_matches_dequantized_reference(fmt: str, persistent: bool) -> None:
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import grouped_fp4_projection
    from mirai.core.models.compressed_weights.quantization.microscaling_quant import (
        dequantize_microscaling, quantize_microscaling,
    )

    torch.manual_seed(301)
    device = torch.device("cuda")
    x = torch.randn(25, 64, device=device, dtype=torch.bfloat16)
    ends = torch.tensor([7, 7, 19, 25], dtype=torch.int32, device=device)
    weights = torch.randn(4, 64, 96, device=device, dtype=torch.float32)
    codes_list, scales_list, global_list, metas = [], [], [], []
    for index in range(4):
        codes, scales, global_scale, meta = quantize_microscaling(fmt, weights[index])
        codes_list.append(codes)
        scales_list.append(scales)
        global_list.append(global_scale)
        metas.append(meta)
    actual = grouped_fp4_projection(
        x,
        torch.stack(codes_list),
        torch.stack(scales_list),
        torch.stack(global_list),
        ends,
        columns=96,
        max_group_rows=12,
        transposed_storage=False,
        format=fmt,
        persistent=persistent,
    )
    expected = torch.empty_like(actual)
    starts = [0, 7, 7, 19]
    for group, (start, stop) in enumerate(zip(starts, ends.tolist(), strict=True)):
        if start < stop:
            decoded = dequantize_microscaling(
                codes_list[group], scales_list[group], global_list[group], metas[group],
                dtype=torch.bfloat16, device=device,
            )
            expected[start:stop] = x[start:stop] @ decoded
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize("fmt", ["gguf_iq2", "gguf_iq3", "gguf_iq4"])
@pytest.mark.parametrize("persistent", [False, True])
def test_grouped_gguf_projection_matches_dequantized_reference(fmt: str, persistent: bool) -> None:
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.quantization.gguf_quant import dequantize_gguf, quantize_gguf
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import grouped_gguf_projection

    torch.manual_seed(307)
    device = torch.device("cuda")
    x = torch.randn(25, 64, device=device, dtype=torch.bfloat16)
    ends = torch.tensor([7, 7, 19, 25], dtype=torch.int32, device=device)
    weights = torch.randn(4, 64, 128, dtype=torch.float32)
    codes = torch.stack([quantize_gguf(fmt, weights[index]) for index in range(4)]).to(device)
    actual = grouped_gguf_projection(
        x, codes, ends, columns=128, max_group_rows=12, transposed=False, format=fmt, persistent=persistent,
    )
    expected = torch.empty_like(actual)
    starts = [0, 7, 7, 19]
    for group, (start, stop) in enumerate(zip(starts, ends.tolist(), strict=True)):
        if start < stop:
            decoded = dequantize_gguf(fmt, codes[group].cpu(), shape=(64, 128), dtype=torch.bfloat16, device=device)
            expected[start:stop] = x[start:stop] @ decoded
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
def test_packed_pipeline_depths_preserve_fp8_forward_and_dx(monkeypatch):
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.quantization import grouped_fp4_triton as kernels

    depths = {}
    for config in kernels._PACKED_CONFIGS:
        geometry = (*sorted(config.kwargs.items()), config.num_warps)
        depths.setdefault(geometry, set()).add(config.num_stages)
    assert depths and all(values == {1, 2, 3} for values in depths.values())
    class SelectedConfigs(dict):
        def get(self, key):
            return self.pop(key)

    tuned = SelectedConfigs()
    monkeypatch.setattr(kernels, "_PACKED_TUNED_CONFIGS", tuned)
    shape = (96, 128)
    codes = (torch.arange(3 * 96 * 128, device="cuda") % 72).to(torch.uint8).reshape(3, *shape)
    scales = torch.ones(3, 1, 1, device="cuda")
    ends = torch.tensor([13, 13, 32], device="cuda", dtype=torch.int32)
    for transposed in (False, True):
        k, n = shape[::-1] if transposed else shape
        x = torch.eye(32, k, device="cuda", dtype=torch.bfloat16)
        kwargs = dict(columns=n, max_group_rows=19, transposed=transposed, persistent=True)
        reference = kernels.grouped_fp8_projection(x, codes, scales, ends, **kwargs)
        key = (x.device, x.dtype, 3, k, n, 1, 128, transposed, False, 0, False, True, 32)
        for config in kernels._PACKED_CONFIGS:
            tuned[key, 2] = config
            actual = kernels.grouped_fp8_projection(x, codes, scales, ends, use_tuned=True, **kwargs)
            assert not tuned
            assert torch.equal(actual, reference)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_grouped_fp8_single_storage_grid_forward_and_dx(persistent, dtype):
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.quantization.blockwise_fp8 import (
        BlockwiseFP8Meta, dequantize_blockwise_fp8_weight,
    )
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import grouped_fp8_projection

    shape = (135, 259)
    codes = (torch.arange(3 * 135 * 259, device="cuda") % 256).to(torch.uint8).reshape(3, *shape)
    codes.masked_fill_(((codes & 127) == 127) | ((codes & 127) == 0), 1)
    scales = torch.arange(1, 19, device="cuda", dtype=torch.float32).reshape(3, 2, 3) / 19
    decoded = dequantize_blockwise_fp8_weight(codes, scales, BlockwiseFP8Meta(shape), dtype=dtype, device="cuda")
    for transpose in (False, True):
        k, n = shape[::-1] if transpose else shape
        x = torch.eye(k, device="cuda", dtype=dtype).repeat(2, 1)
        ends = torch.tensor([k, k, 2 * k], device="cuda", dtype=torch.int32)
        out = torch.empty((2 * k, n), dtype=dtype, device="cuda")
        actual = grouped_fp8_projection(
            x, codes, scales, ends, columns=n, max_group_rows=k, transposed=transpose, persistent=persistent, out=out,
        )
        expected = decoded[[0, 2]]
        if transpose:
            expected = expected.transpose(1, 2)
        assert actual is out
        assert torch.equal(actual.view(torch.int16), expected.reshape(2 * k, n).view(torch.int16))
        with pytest.raises(ValueError, match="scale shape"):
            grouped_fp8_projection(
                x, codes, scales.transpose(1, 2), ends, columns=n, max_group_rows=k, transposed=transpose,
            )


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize(
    "fmt,flags",
    [
        ("nvfp4", {"fused_fp4": True}),
        ("mxfp4", {"fused_fp4": True}),
        ("gguf_iq2", {"fused_gguf": True}),
        ("gguf_iq3", {"fused_gguf": True}),
        ("gguf_iq4", {"fused_gguf": True}),
        ("int4", {"fused_int4": True}),
        ("fp8", {"fused_fp8": True}),
    ],
)
def test_magi2_backend_fused_packed_modes_match_reference(fmt: str, flags: dict[str, bool]) -> None:
    pytest.importorskip("triton")
    torch.manual_seed(313)
    device = torch.device("cuda")
    store = quantized_experts.Magi2PackedExpertStore(num_groups=4, quant_format=fmt)
    for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
        shape = (4, 64, 128) if key != "W_down" else (4, 128, 64)
        store.quantize_dense(key, torch.randn(shape, device=device, dtype=torch.bfloat16))
    moe = torch.nn.Module()
    setattr(moe, quantized_experts.MAGI2_NF4_STORE_ATTR, store)
    x_heads = torch.randn(7, 2, 64, device=device, dtype=torch.bfloat16)
    sorted_rows = torch.randperm(14, device=device)
    offsets = torch.tensor([3, 3, 9, 14], dtype=torch.int32, device=device)

    reference_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"), expert_autograd="standard"
    )
    fused_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"), expert_autograd="standard", **flags
    )
    with torch.no_grad():
        expected = reference_backend.branch_features(moe, x_heads, sorted_rows, offsets, "bmm", "bmm")
        actual = fused_backend.branch_features(moe, x_heads, sorted_rows, offsets, "bmm", "bmm")
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)

    def project():
        inputs = x_heads.detach().requires_grad_()
        features = fused_backend.branch_features(moe, inputs, sorted_rows, offsets, "bmm", "bmm")
        return features, torch.autograd.grad(features.float().sum(), inputs)[0]

    single = project()
    store.set_expert_weight_access_policy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=1)
    for split, whole in zip(project(), single, strict=True):
        torch.testing.assert_close(split, whole, rtol=0, atol=0)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_grouped_nf4_paired_scale_grids_cross_tile_edge(dtype):
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.quantization.nf4_w4a16 import grouped_nf4_projection

    torch.manual_seed(38)
    store = quantized_experts.Magi2Nf4ExpertStore(num_groups=3, blocksize=64)
    for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
        shape = (3, 144, 128) if key == "W_down" else (3, 128, 144)
        store.quantize_dense(key, torch.randn(shape, device="cuda") * (3 if key == "W_up" else 0.1))
    decoded = torch.cat([
        store.materialize_segment(key, 0, 3, device="cuda", dtype=dtype) for key in ("W_gate", "W_up")
    ], dim=2)
    for name, value in store.fused_gate_up_buffers().items():
        if name.startswith(quantized_experts.MAGI2_FUSED_GATE_UP):
            store.register_buffer(name, value)
    key = quantized_experts.MAGI2_FUSED_GATE_UP
    for transpose in (False, True):
        k, n = (288, 128) if transpose else (128, 288)
        x = torch.eye(k, device="cuda", dtype=dtype).repeat(2, 1)
        ends = torch.tensor([k, k, 2 * k], device="cuda", dtype=torch.int32)
        actual = store.fused_nf4_projection(
            key, 0, 3, x, ends, group_ids=None, max_group_rows=k, transposed=transpose,
        )
        reference = decoded[[0, 2]]
        if transpose:
            reference = reference.transpose(1, 2)
        assert torch.equal(actual.view(torch.int16), reference.reshape(-1, n).view(torch.int16))
        destination = torch.full((2 * k + 2, n), 41, device=x.device, dtype=dtype)
        out = destination[1:-1]
        assert store.fused_nf4_projection(
            key, 0, 3, x, ends, group_ids=None, max_group_rows=k, transposed=transpose, out=out,
        ) is out
        assert torch.equal(actual, out) and torch.all(destination[[0, -1]] == 41)
        with pytest.raises(ValueError, match="contiguous"):
            store.fused_nf4_projection(
                key, 0, 3, x, ends, group_ids=None, max_group_rows=k, transposed=transpose, out=out[:-1],
            )
        shared = torch.empty(2 * k * max(k, n), device=x.device, dtype=dtype)
        with pytest.raises(ValueError, match="overlap"):
            store.fused_nf4_projection(
                key, 0, 3, shared[:x.numel()].view_as(x), ends, group_ids=None,
                max_group_rows=k, transposed=transpose, out=shared[:out.numel()].view_as(out),
            )
        with store._borrow_nf4_fields(key, 0, 3, x.device, None) as fields:
            with pytest.raises(ValueError, match="packed field"):
                grouped_nf4_projection(
                    x, (fields[0][:-1], *fields[1:]), ends, shape=(128, 144), lanes=2, meta=store._meta,
                    max_group_rows=k, transposed=transpose,
                )


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize("fmt,persistent,paired", [
    ("fp8", False, False), ("fp8", True, False), ("nf4", False, False), ("nf4", False, True),
])
@pytest.mark.parametrize("lora", [False, True])
def test_streamed_training_never_materializes_dense_weights(tmp_path, monkeypatch, fmt, persistent, paired, lora):
    pytest.importorskip("triton")
    from types import SimpleNamespace

    def model():
        return _container(_reduced_moe(device=torch.device("cuda"), dtype=torch.bfloat16))

    source = model()
    quantize_magi2_experts_in_place(source, quant_format=fmt)
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source, fuse_gate_up=paired)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = model()
    pipeline._expert_stores = load_magi2_nf4_packed_state(
        path, pipeline.transformer, blocksize=64, quant_format=fmt, range_read_backend="staged",
        stream_cache_bytes=16 << 20, stream_prefetch_depth=2,
    )
    store = pipeline._expert_stores["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(expert_weight_access="active_group_dequant", expert_dequant_chunk_size=1)
    with store._packed_range_reader.reader:
        module = pipeline.transformer.mlp.moe_mlp
        adapters = {}
        if lora:
            pipeline.set_adapter_config(SimpleNamespace(target_preset="attn_router_routed_experts", rank=2, alpha=2.0))
            adapters = module._mirai_expert_lora.to("cuda")
        with torch.no_grad():
            for adapter in adapters.values():
                adapter.lora_b.normal_(std=0.01)
                adapter.set_active_experts([1, 6])
        rows = torch.randn(5, 2, module.d_head, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        scores = torch.full((2, 5, 2), 0.5, device="cuda", requires_grad=True)
        routes = torch.tensor([[[1, 0]] * 5, [[2, 0]] * 5], device="cuda")
        inputs = (rows, scores, *(p for a in adapters.values() for p in (a.lora_a, a.lora_b)))

        def execute(fused):
            backend = Magi2QuantizedGroupedMoEBackend(
                Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"),
                fused_fp8=fused and fmt == "fp8", fused_nf4=fused and fmt == "nf4", persistent_packed=fused and persistent,
            )
            result = backend.execute(module, rows, scores, routes)
            loss = result.float().square().mean()
            return result, loss, *torch.autograd.grad(loss, inputs)

        expected = execute(False)
        method = "_materialize_packed_fields" if fmt == "fp8" else "_materialize_nf4_segment"
        monkeypatch.setattr(store, method, lambda *a, **k: pytest.fail("dense weight"))
        projected = set()
        descriptors = {}
        name = "fused_nf4_projection" if fmt == "nf4" else "fused_packed_projection"
        project = getattr(store, name)

        def verify_destination(*args, **kwargs):
            if persistent:
                pointers = (args[4].data_ptr(), kwargs["tile_ends"].data_ptr())
                if kwargs["transposed"]:
                    assert pointers in descriptors[args[:3]]
                else:
                    descriptors.setdefault(args[:3], set()).add(pointers)
            output = project(*args, **kwargs)
            if (out := kwargs.get("out")) is not None:
                assert output is out
                if out.storage_offset() > 0:
                    projected.add(kwargs["transposed"])
            return output

        monkeypatch.setattr(store, name, verify_destination)
        for actual, ref in zip(execute(True), expected, strict=True):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        if not lora:
            assert projected == {False, True}


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize("fmt", ["fp8", "nf4"])
def test_streamed_tile_reuse_skips_redundant_microbatch_prefetch(tmp_path, fmt):
    import math

    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.packed.packed_stream import reuse_packed_rows
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        capture_packed_demand, capture_packed_traffic, packed_phase, summarize_expert_decodes, summarize_packed_traffic,
    )

    def model():
        return _container(_reduced_moe(device=torch.device("cuda"), dtype=torch.bfloat16))

    source = model()
    quantize_magi2_experts_in_place(source, quant_format=fmt)
    path = save_magi2_nf4_packed_state(tmp_path / "packed", source, fuse_gate_up=fmt == "nf4")
    target = model()
    store = load_magi2_nf4_packed_state(
        path, target, blocksize=64, quant_format=fmt, range_read_backend="staged",
        stream_cache_bytes=16 << 20, stream_prefetch_depth=4,
    )["mlp.moe_mlp"]
    store.set_expert_weight_access_policy(expert_weight_access="active_group_dequant", expert_dequant_chunk_size=1)
    backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"), fused_fp8=fmt == "fp8", fused_nf4=fmt == "nf4",
    )
    module = target.mlp.moe_mlp
    with store._packed_range_reader.reader as reader:
        rows = torch.randn(5, 2, module.d_head, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        scores = torch.full((2, 5, 2), 0.5, device="cuda", requires_grad=True)
        routes = torch.tensor([[[1, 0]] * 5, [[2, 0]] * 5], device="cuda")

        def execute():
            y = backend.execute(module, rows, scores, routes)
            return y, *torch.autograd.grad(y.float().square().sum(), (rows, scores))

        start = reader.snapshot()
        decodes, saves = [], []
        with (
            capture_packed_traffic(max_rows=4096, include_prefetch=True, decodes=decodes, saves=saves,
                                   decode_tiles=True) as events,
            capture_packed_demand(max_rows=4096) as demands,
        ):
            with packed_phase("replay", 7, 2):
                loss = backend.execute(module, rows, scores, routes).float().square().sum()
            torch.autograd.grad(loss, (rows, scores), retain_graph=True)
        assert {event.phase for event in events} == {"replay", "backward"}
        assert len({event.route_id for event in events}) == 1 and events[0].route_id is not None
        end = reader.snapshot()
        summary = summarize_packed_traffic(events)
        volumes = summarize_expert_decodes(decodes)
        assert {s.operation for s in saves} == {"quantized_linear", "swiglu7"}
        assert {s.role for s in saves} == {"routing", "activation"}
        assert all((s.phase, s.layer, s.microbatch, s.route_id) == ("replay", 7, 2, events[0].route_id) for s in saves)
        assert volumes.keys() == summary.keys()
        assert all((d.layer, d.microbatch, d.route_id, d.codec) == (7, 2, events[0].route_id, fmt) for d in decodes)
        assert all(d.row_bytes == 2 * math.prod(store.expert_weight_shape(d.key)[1:]) for d in decodes)
        assert all(v.fused_bytes > 0 and not v.materialized_bytes for v in volumes.values())
        assert all(v.tiled_fused_bytes > 0 and not v.graph_bytes for v in volumes.values())
        assert all(len(d.row_tiles) == d.count for d in decodes)
        assert all(v.amplification >= 1 for v in volumes.values())
        assert all(len(d.groups) == d.count for d in decodes)
        assert [event.demand for event in events if not event.prefetch] == demands
        assert sum(p.requests for p in summary.values()) == len(demands)
        assert sum(p.prefetched_h2d_bytes for p in summary.values()) > 0
        assert sum(p.h2d_bytes for p in summary.values()) == end["h2d_bytes"] - start["h2d_bytes"]
        assert sum(p.storage_bytes for p in summary.values()) == end["storage_read_bytes"] - start["storage_read_bytes"]
        assert all((event.layer, event.microbatch) == (7, 2) for event in events)
        assert all(event.ready is not None for event in events if not event.prefetch or event.h2d_bytes)
        count = len(events), len(demands), len(decodes), len(saves)
        torch.autograd.grad(loss, (rows, scores))
        assert (len(events), len(demands), len(decodes), len(saves)) == count

        with reuse_packed_rows(16 << 20) as cache:
            expected = execute()
            before = reader.snapshot()
            for value, reference in zip(execute(), expected, strict=True):
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
            after = reader.snapshot()
            assert cache.hits and cache.saved_bytes
            if fmt == "nf4":
                assert len(cache.shared) == 4  # Paired gate/up and down, each with two codebooks.
            assert after["prefetch_submitted"] == before["prefetch_submitted"] > 0
            assert after["prefetch_queued"] == 0
            assert after["h2d_bytes"] == before["h2d_bytes"]
        assert not reader.active_cuda_arena_leases()


def test_packed_mlp_graph_cache_validates_capacity() -> None:
    from mirai.core.models.magi2_preview.packed_mlp_graph import PackedMlpGraphCache

    with pytest.raises(ValueError, match="capacity"):
        PackedMlpGraphCache(0)
    with pytest.raises(ValueError, match="capacity"):
        PackedMlpGraphCache(9)


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
def test_packed_mlp_graph_cache_captures_replays_and_evicts() -> None:
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import grouped_int4_projection
    from mirai.core.models.compressed_weights.quantization.int4_quant import quantize_int4
    from mirai.core.models.magi2_preview.packed_mlp_graph import PackedMlpGraphCache

    torch.manual_seed(331)
    device = torch.device("cuda")
    parts = [quantize_int4(w) for w in torch.randn(4, 64, 96, device=device)]
    codes, scales = (torch.stack(part).contiguous() for part in zip(*parts, strict=True))
    cache = PackedMlpGraphCache(capacity=2)
    capture_calls = 0
    orig_capture = cache._capture

    def counting_capture(*args, **kwargs):
        nonlocal capture_calls
        capture_calls += 1
        return orig_capture(*args, **kwargs)

    cache._capture = counting_capture  # type: ignore[method-assign]

    def execute(rows, ends):
        return grouped_int4_projection(
            rows, codes, scales, ends, columns=96, max_group_rows=rows.shape[0], transposed=False, persistent=True,
        )

    for count, ends_vals, expected_captures, expected_len in [
        (5, [1, 2, 2, 5], 1, 1),     # captures bucket 8
        (6, [0, 3, 4, 6], 1, 1),     # reuses bucket 8
        (9, [2, 5, 7, 9], 2, 2),     # captures bucket 16
        (17, [4, 9, 13, 17], 3, 2),  # captures bucket 32, evicts bucket 8
    ]:
        rows = torch.randn(count, 64, device=device, dtype=torch.bfloat16)
        ends = torch.tensor(ends_vals, dtype=torch.int32, device=device)
        actual = cache.run(rows, ends, (codes, scales), execute)
        expected = execute(rows, ends)
        assert capture_calls == expected_captures
        assert len(cache._entries) == expected_len
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _CUDA, reason="requires CUDA"))])
def test_expert_decode_volume_distinguishes_repeats_and_device_only_routes(device):
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        PackedTraceOverflow, capture_packed_traffic, packed_phase, summarize_expert_decodes,
    )

    store = quantized_experts.Magi2PackedExpertStore(num_groups=4, quant_format="int4")
    store.quantize_dense("W_gate", torch.randn(4, 32, 48, device=device, dtype=torch.bfloat16))
    ids = torch.tensor([2, 0, 1], device=device)

    def decode(start):
        return store.materialize_segment(
            "W_gate", start, start + 2, dtype=torch.float32, device=torch.device(device), group_ids=ids,
        )

    records = []
    with capture_packed_traffic(max_rows=4, decodes=records) as reads, packed_phase("forward", 1, 2):
        first, second = decode(0), decode(1)
        with pytest.raises(PackedTraceOverflow, match="max_rows"):
            decode(0)
    torch.testing.assert_close(first[1], second[0], rtol=0, atol=0)
    assert not reads and len(records) == 2
    volume = summarize_expert_decodes(records)["forward"]
    assert volume.materialized_bytes == 4 * 32 * 48 * 4 and volume.fused_bytes == 0
    if device == "cpu":
        assert volume.unique_bytes == 3 * 32 * 48 * 4
        assert volume.amplification == 4 / 3
    else:
        assert volume.unique_bytes is volume.amplification is None

    with pytest.raises(ValueError, match="decode trace"), capture_packed_traffic(max_rows=1, decode_tiles=True):
        pass
    resolved = []
    with capture_packed_traffic(max_rows=4, decodes=resolved, decode_tiles=True):
        decode(0)
        decode(1)
        ids.zero_()
    assert [r.groups for r in resolved] == [(2, 0), (0, 1)]
    assert summarize_expert_decodes(resolved)["other"].amplification == 4 / 3


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
def test_magi2_backend_packed_graph_cache_matches_eager() -> None:
    from mirai.core.models.compressed_weights.packed.packed_trace import (
        capture_packed_traffic, packed_phase, summarize_expert_decodes,
    )

    pytest.importorskip("triton")
    torch.manual_seed(337)
    device = torch.device("cuda")
    store = quantized_experts.Magi2PackedExpertStore(num_groups=4, quant_format="int4")
    for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
        shape = (4, 32, 48) if key != "W_down" else (4, 48, 32)
        store.quantize_dense(key, torch.randn(shape, device=device, dtype=torch.bfloat16))
    moe = torch.nn.Module()
    setattr(moe, quantized_experts.MAGI2_NF4_STORE_ATTR, store)

    eager_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"),
        expert_autograd="standard",
        fused_int4=True,
        persistent_packed=True,
    )
    cached_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"),
        expert_autograd="standard",
        fused_int4=True,
        persistent_packed=True,
        packed_graph_cache_size=2,
    )
    for route in ([0, 1, 3, 5], [3, 4, 10, 14], [0, 1, 9, 21], [0, 1, 9, 21]):
        count = route[-1]
        x_heads = torch.randn(count, 1, 32, device=device, dtype=torch.bfloat16)
        sorted_rows = torch.randperm(count, device=device)
        offsets = torch.tensor(route, dtype=torch.int32, device=device)
        with torch.no_grad():
            expected = eager_backend.branch_features(moe, x_heads, sorted_rows, offsets, "bmm", "bmm")
            records = []
            with capture_packed_traffic(max_rows=12, decodes=records, decode_tiles=True), packed_phase("forward", 8, 1):
                actual = cached_backend.branch_features(moe, x_heads, sorted_rows, offsets, "bmm", "bmm")
                offsets.zero_()
        assert len(records) == 3 and all(r.graph_replay and r.layer == 8 for r in records)
        volume = summarize_expert_decodes(records)["forward"]
        assert volume.graph_bytes == volume.fused_bytes == 4 * 3 * 32 * 48 * 2
        if count == 21:
            assert all(r.row_tiles == (0, 1, 1, 2) for r in records)
            assert volume.tiled_fused_bytes == 4 * 3 * 32 * 48 * 2
            assert volume.unique_tiled_bytes == 3 * 3 * 32 * 48 * 2
            assert volume.tile_amplification == 4 / 3
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert cached_backend._packed_graph_cache is not None
    assert len(cached_backend._packed_graph_cache._entries) == 2


def test_packed_output_buffer_checks_byte_overlap_and_layout() -> None:
    from mirai.core.models.compressed_weights.quantization.output_buffer import validate_output_buffer

    storage = torch.empty(80, dtype=torch.float16)
    source = storage[:24].view(4, 6)
    target = storage[24:48].view(4, 6)
    options = dict(shape=(4, 6), dtype=torch.float16, device=storage.device, inputs=(source,))
    validate_output_buffer(target, **options)
    with pytest.raises(ValueError, match="overlap"):
        validate_output_buffer(storage[12:36].view(4, 6), **options)
    with pytest.raises(ValueError, match="layout"):
        validate_output_buffer(target.t(), **options)
    with pytest.raises(ValueError, match="dtype"):
        validate_output_buffer(target.float(), **options)
    with pytest.raises(ValueError, match="overlap"):
        validate_output_buffer(storage[20:44].view(4, 6), **{**options, "inputs": (storage[::2],)})
    with pytest.raises(ValueError, match="no-grad"):
        validate_output_buffer(target, **{**options, "inputs": (source.requires_grad_(),)})


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_swiglu7_caller_owned_output_preserves_values(dtype) -> None:
    values = torch.linspace(-10, 10, 48, dtype=dtype).view(4, 12)
    gate, up = values[:, :6].contiguous(), values[:, 6:].contiguous()
    expected = _memory_bounded_swiglu7(gate, up, output_dtype=dtype)
    out = torch.empty_like(gate)
    actual = _memory_bounded_swiglu7(gate, up, output_dtype=dtype, out=out)
    assert actual is out
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="overlap"):
        _memory_bounded_swiglu7(gate, up, output_dtype=dtype, out=gate)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_swiglu7_pooled_scratch_preserves_reference_and_inputs(dtype) -> None:
    from mirai.core.models.magi2_preview.grouped_moe import _SWIGLU7_ROW_CHUNK

    values = torch.linspace(-8, 8, (_SWIGLU7_ROW_CHUNK + 1) * 2, dtype=dtype).view(-1, 2)
    gate, up = values.clone(), values.flip((0,))
    original_gate, original_up = gate.clone(), up.clone()
    expected = _memory_bounded_swiglu7(gate, up, output_dtype=dtype)
    out = torch.empty_like(gate)
    scratch = tuple(torch.empty((_SWIGLU7_ROW_CHUNK, 2), dtype=torch.float32) for _ in range(2))
    actual = _memory_bounded_swiglu7(gate, up, output_dtype=dtype, out=out, scratch=scratch)
    assert actual is out
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(gate, original_gate) and torch.equal(up, original_up)
    with pytest.raises(ValueError, match="overlap"):
        _memory_bounded_swiglu7(gate, up, output_dtype=dtype, out=out, scratch=(scratch[0], scratch[0]))


@pytest.mark.skipif(not _CUDA, reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("span", [1, 3, 5, 16, 4096])
def test_persistent_segment_tasks_skip_empty_groups(dtype, span):
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import persistent_segment_tasks

    counts = torch.tensor([0, 0, 0, 17, 0, 32, 1, 16, 0, 33, 2] * 400, dtype=dtype)
    ends = counts.cumsum(0, dtype=dtype).cuda().repeat_interleave(2)[::2]
    local, tiles = persistent_segment_tasks(ends, span)
    expected = torch.cat([group.cumsum(0, dtype=dtype) for group in counts.split(span)])
    tasks = torch.cat([((group + 15) // 16).cumsum(0, dtype=torch.int32) for group in counts.split(span)])
    torch.testing.assert_close(local.cpu(), expected)
    torch.testing.assert_close(tiles.cpu(), tasks)
    assert persistent_segment_tasks(ends, 4097) is None


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_persistent_tile_ends_reuse_caller_scratch(dtype) -> None:
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import prepare_persistent_tile_ends

    ends = torch.tensor([0, 16, 16, 33], dtype=dtype)
    rows = torch.empty_like(ends)
    output = torch.empty(4, dtype=torch.int32)
    assert prepare_persistent_tile_ends(ends, rows, output) is output
    assert rows.tolist() == [0, 1, 0, 2]
    assert output.tolist() == [0, 1, 1, 3]
    with pytest.raises(ValueError, match="overlap"):
        prepare_persistent_tile_ends(ends, ends, output)


@pytest.mark.parametrize("expert_autograd", ["standard", "relay_per_expert"])
def test_pruning_calibration_supports_packed_nvfp4_experts_and_matches_dense(
    expert_autograd: str,
) -> None:
    from mirai.core.models.magi2_preview.expert_pruning import (
        build_magi2_pruning_calibration_targets,
    )
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEPlan,
        Magi2QuantizedGroupedMoEBackend,
    )
    from mirai.core.models.magi2_preview.quantized_experts import (
        MAGI2_NF4_STORE_ATTR,
        MAGI2_ROUTED_EXPERT_TENSOR_NAMES,
        Magi2PackedExpertStore,
    )
    from mirai.core.moe.calibration.pruning import (
        ExpertPruningRoutedOutputObserver,
        ExpertPruningSaliencyAccumulator,
    )

    torch.manual_seed(17)
    dense_layer = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    packed_layer = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    packed_layer.load_state_dict(dense_layer.state_dict())

    store = Magi2PackedExpertStore(
        num_groups=packed_layer.num_heads * packed_layer.num_experts,
        quant_format="nvfp4",
    )
    for key in MAGI2_ROUTED_EXPERT_TENSOR_NAMES:
        store.quantize_dense(key, packed_layer._parameters[key].detach())
        del packed_layer._parameters[key]
        # Compare with the dense observer on the same quantized weights.
        weight = dense_layer._parameters[key]
        with torch.no_grad():
            weight.copy_(store.materialize_segment(
                key, 0, store.num_groups, dtype=weight.dtype, device=weight.device,
            ).reshape_as(weight))
    setattr(packed_layer, MAGI2_NF4_STORE_ATTR, store)

    targets = build_magi2_pruning_calibration_targets(packed_layer)
    assert len(targets) == 1
    target = next(iter(targets.values()))
    x = torch.randn(7, dense_layer.num_heads * dense_layer.d_head, dtype=torch.float32)
    reference = ExpertPruningSaliencyAccumulator(target.num_experts, criterion="reap")
    dense_layer.set_expert_output_observer(ExpertPruningRoutedOutputObserver(reference))
    with torch.no_grad():
        expected = dense_layer(x)

    scores_by_chunk: dict[int, torch.Tensor] = {}
    outputs_by_chunk: dict[int, torch.Tensor] = {}
    for chunk_size in (0, 3):
        packed_layer._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
            Magi2GroupedMoEPlan(
                forward_backend="bmm",
                dx_backend="bmm",
            ),
            token_chunk_size=chunk_size,
            expert_autograd=expert_autograd,
        )
        acc = ExpertPruningSaliencyAccumulator(target.num_experts, criterion="reap")
        target.host.set_expert_output_observer(ExpertPruningRoutedOutputObserver(acc))
        with torch.no_grad():
            outputs_by_chunk[chunk_size] = packed_layer(x)
        scores_by_chunk[chunk_size] = acc.evidence().scores()

    torch.testing.assert_close(outputs_by_chunk[3], outputs_by_chunk[0], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(outputs_by_chunk[0], expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(scores_by_chunk[0], reference.evidence().scores(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(scores_by_chunk[3], scores_by_chunk[0], rtol=1e-5, atol=1e-5)
    assert torch.isfinite(scores_by_chunk[0]).all()
    assert (scores_by_chunk[0] > 0).any()


def test_grouped_fp4_triton_keeps_m_and_groups_non_constexpr():
    import ast
    from pathlib import Path

    source_path = (
        Path(__file__).resolve().parents[1]
        / "mirai"
        / "core"
        / "models"
        / "compressed_weights"
        / "quantization"
        / "grouped_fp4_triton.py"
    )
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name, non_constexpr in (
        ("_packed_tile", ("M",)),
        ("_grouped_fp4", ("M",)),
        ("_persistent_grouped_packed", ("GROUPS", "M")),
    ):
        fn = funcs[name]
        ann_by_arg = {arg.arg: arg.annotation for arg in fn.args.args}
        for param in non_constexpr:
            assert param in ann_by_arg
            assert ann_by_arg[param] is None, f"{name}.{param} must not be tl.constexpr"

    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.quantization import grouped_fp4_triton

    assert grouped_fp4_triton.triton is not None
    assert "M" in grouped_fp4_triton._grouped_fp4.do_not_specialize
    assert "GROUPS" in grouped_fp4_triton._persistent_grouped_packed.do_not_specialize
    assert "M" in grouped_fp4_triton._persistent_grouped_packed.do_not_specialize


def test_expert_lora_standard_batches_frozen_gemms_and_avoids_singleton_sync(monkeypatch):
    pytest.importorskip("triton")
    from types import SimpleNamespace

    torch.manual_seed(29)
    module = _reduced_moe(device=torch.device("cpu"), dtype=torch.float32)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = _container(module)
    pipeline._expert_stores = quantize_magi2_experts_in_place(pipeline.transformer, quant_format="fp8")
    pipeline._compact_expert_lora = False
    pipeline.set_adapter_config(SimpleNamespace(
        target_preset="attn_router_routed_experts", rank=4, alpha=3.0, sparse_expert_export=False,
        expert_selection="routing_topk",
    ))
    adapters = module._mirai_expert_lora
    with torch.no_grad():
        for adapter in adapters.values():
            adapter.lora_b.normal_(std=0.05)
            adapter.set_active_experts([0, 2, 5])

    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    rows = torch.randn(6, 2, module.d_head, dtype=torch.float32, requires_grad=True)
    scores = torch.rand(2, 6, 2, dtype=torch.float32, requires_grad=True)
    # 4 distinct active experts per head (0..3 -> 8 global groups) with uneven token counts.
    routes = torch.tensor(
        [[[0, 1], [0, 2], [2, 3], [1, 3], [0, 2], [2, 3]],
         [[0, 2], [1, 2], [0, 3], [2, 3], [1, 3], [0, 1]]],
    )
    params = (rows, scores, *(p for a in adapters.values() for p in (a.lora_a, a.lora_b)))

    ref_backend = Magi2QuantizedGroupedMoEBackend(plan, expert_autograd="segmented_recompute", expert_lora_group_size=0)
    ref_out = ref_backend.execute(module, rows, scores, routes)
    ref_grads = torch.autograd.grad(ref_out.square().mean(), params)

    linear_calls = []
    orig_apply = grouped_moe._QuantizedGroupedExpertLinear.apply

    def spy_apply(*args, **kwargs):
        # args[7] is local_rows; verify it is always populated (never triggering ends.tolist()).
        linear_calls.append((args[3], args[7] if len(args) > 7 else kwargs.get("local_rows")))
        return orig_apply(*args, **kwargs)

    monkeypatch.setattr(grouped_moe._QuantizedGroupedExpertLinear, "apply", spy_apply)
    std_backend = Magi2QuantizedGroupedMoEBackend(plan, expert_autograd="standard", expert_lora_group_size=0)
    std_out = std_backend.execute(module, rows, scores, routes)

    # Walk autograd graph: batched LoRA projections must split once via SplitWithSizesBackward
    # rather than spawning per-run SliceBackward nodes.
    def _count_grad_fn(root, prefix):
        seen = set()
        stack = [root]
        hits = 0
        while stack:
            fn = stack.pop()
            if fn is None or fn in seen:
                continue
            seen.add(fn)
            if type(fn).__name__.startswith(prefix):
                hits += 1
            for nxt, _ in getattr(fn, "next_functions", ()):
                if nxt is not None:
                    stack.append(nxt)
        return hits

    assert _count_grad_fn(std_out.grad_fn, "SliceBackward") <= _count_grad_fn(ref_out.grad_fn, "SliceBackward")
    assert _count_grad_fn(std_out.grad_fn, "SplitWithSizesBackward") > 0

    std_grads = torch.autograd.grad(std_out.square().mean(), params)

    # Frozen base projections run once per weight matrix (3 calls), not 3 * 8 singletons.
    assert [key for key, _ in linear_calls] == ["W_gate", "W_up", "W_down"]
    assert all(spans is not None for _, spans in linear_calls)
    torch.testing.assert_close(std_out, ref_out, rtol=1e-5, atol=1e-5)
    for actual, expected in zip(std_grads, ref_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    # Singleton fallback (segmented_recompute) also supplies non-None local_rows on every call.
    linear_calls.clear()
    _ = ref_backend.execute(module, rows, scores, routes)
    assert len(linear_calls) == 24
    assert all(spans is not None for _, spans in linear_calls)

    # Frozen input activations keep per-run execution so non-trainable runs do not trigger
    # unnecessary W_down backward streaming.
    linear_calls.clear()
    frozen_out = std_backend.execute(module, rows.detach(), scores.detach(), routes)
    torch.testing.assert_close(frozen_out, ref_out, rtol=1e-5, atol=1e-5)
    assert len(linear_calls) == 24
