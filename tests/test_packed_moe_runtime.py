import pytest
import torch

from mirai.config.schema import ConfigError, MemoryConfig
from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import packed_grouped_swiglu
from mirai.core.models.compressed_weights.quantization.sm120_grouped_fp4 import (
    probe_sm120_native_fp4_support,
    sm120_grouped_forward_w4a16_backward,
)
from mirai.core.models.magi2_preview.grouped_moe import Magi2GroupedMoEPlan, Magi2QuantizedGroupedMoEBackend
from mirai.core.models.magi2_preview.packed_mlp_graph import PackedComputeIslandGraph
from mirai.core.models.magi2_preview.quantized_experts import MAGI2_NF4_STORE_ATTR, Magi2PackedExpertStore
from mirai.core.moe.runtime.autotune_warmup import (
    PACKED_GROUPED_GEMM_FORMATS,
    PackedGroupedGemmWarmupProblem,
    warmup_persistent_packed_grouped_gemm,
)
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy


def _store():
    rng = torch.Generator().manual_seed(7)
    store = Magi2PackedExpertStore(num_groups=3, quant_format="int4")
    for key in ("W_gate", "W_up", "W_down"):
        shape = (3, 5, 4) if key == "W_down" else (3, 4, 5)
        store.quantize_dense(key, torch.randn(shape, generator=rng) * 0.3)
    return store


def test_packed_config_defaults_and_types():
    memory = MemoryConfig()
    assert MoEOptimizationPolicy.from_memory_config(memory) == MoEOptimizationPolicy()
    memory = MemoryConfig(moe_packed_backward=" TRITON_W4A16_FUSED ", moe_activation_quant=" FP8_E4M3 ")
    assert memory.moe_packed_backward == "triton_w4a16_fused"
    assert memory.moe_activation_quant == "fp8_e4m3"
    for key in ("moe_packed_autotune_warmup", "moe_capture_packed_compute_island"):
        with pytest.raises(ConfigError, match=key):
            MemoryConfig(**{key: 1})


@pytest.mark.parametrize("with_lora", [False, True])
def test_magi2_fused_packed_backward_matches_reference(with_lora):
    from mirai.core.models.magi2_preview.expert_lora import Magi2ExpertLoRA

    torch.manual_seed(19)
    module = torch.nn.Module()
    setattr(module, MAGI2_NF4_STORE_ATTR, _store())
    if with_lora:
        adapters = torch.nn.ModuleDict({
            key: Magi2ExpertLoRA(
                in_features=5 if key == "W_down" else 4,
                out_features=4 if key == "W_down" else 5,
                num_experts=3, rank=2, alpha=2, adapter_name=key,
            ) for key in ("W_gate", "W_up", "W_down")
        })
        module._mirai_expert_lora = adapters
        with torch.no_grad():
            for adapter in adapters.values():
                adapter.lora_b.normal_()
    rows = torch.randn(4, 1, 4, requires_grad=True)
    router = torch.randn(4, 1, requires_grad=True)
    ends = torch.tensor([1, 1, 4], dtype=torch.int32)
    order = torch.tensor([1, 0, 3, 2])
    reference = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan())
    fused = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(moe_packed_backward="triton_w4a16_fused"),
        fused_int4=True, expert_autograd="segmented_recompute",
    )

    def evaluate(backend):
        out = backend.branch_features(module, rows, order, ends, "bmm", "bmm")
        gradients = torch.autograd.grad((out * router.sigmoid()).sum(), (rows, router, *module.parameters()))
        return out, gradients

    expected, expected_grads = evaluate(reference)
    actual, actual_grads = evaluate(fused)
    torch.testing.assert_close(actual, expected)
    for grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, expected_grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fmt", ["fp8", "int4", "nvfp4", "mxfp4", "gguf_iq2", "gguf_iq3", "gguf_iq4"])
@pytest.mark.parametrize("persistent,rank", [(False, 4), (True, 19)])
def test_packed_lora_epilogue_matches_rounded_base_and_ragged_update(fmt, persistent, rank):
    torch.manual_seed(19)
    store = Magi2PackedExpertStore(num_groups=3, quant_format=fmt)
    for key in ("W_gate", "W_up", "W_down"):
        store.quantize_dense(key, (torch.randn(3, 64, 64, device="cuda") * 0.03).bfloat16())
    store.cuda()
    x = torch.randn(21, 64, device="cuda", dtype=torch.bfloat16)
    ends = torch.tensor([2, 2, 21], device="cuda", dtype=torch.int32)
    low = torch.randn(3, 19, rank, device="cuda", dtype=x.dtype)
    right = torch.randn(3, 64, rank, device="cuda", dtype=x.dtype).transpose(1, 2)

    def run(lora):
        return store.fused_packed_projection("W_gate", 0, 3, x, ends, max_group_rows=19, transposed=False,
                                            persistent=persistent, lora=lora)

    base = run(None)
    update = torch.bmm(low.float(), right.float())
    expected = (base.float() + 0.75 * torch.cat([update[0, :2], update[2]])).to(x.dtype)
    torch.testing.assert_close(run((low, right, 0.75)), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="LoRA factors"):
        run((low, right[:, :-1], 0.75))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("needs_dx", [False, True])
@pytest.mark.parametrize("persistent", [False, True])
def test_packed_lora_epilogue_backward_matches_baddbmm(needs_dx, persistent):
    from mirai.core.models.magi2_preview.grouped_moe import _QuantizedGroupedExpertLinear

    torch.manual_seed(7)
    store = Magi2PackedExpertStore(num_groups=2, quant_format="int4")
    for key in ("W_gate", "W_up", "W_down"):
        store.quantize_dense(key, torch.randn(2, 64, 64).bfloat16())
    store.set_expert_weight_access_policy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=1)
    store.cuda()
    x = torch.randn(7, 64, dtype=torch.bfloat16, device="cuda", requires_grad=needs_dx)
    low = torch.randn(2, 4, 17, device="cuda", dtype=x.dtype, requires_grad=True)
    right = torch.randn(2, 17, 64, device="cuda", dtype=x.dtype, requires_grad=True)
    ends = torch.tensor([3, 7], device="cuda", dtype=torch.int32)
    positions = torch.tensor([0, 1, 2, 4, 5, 6, 7], device="cuda")
    backend = "triton_persistent_packed" if persistent else "triton_grouped_packed"
    args = (x, ends, store, "W_gate", backend, "bmm", None, (3, 7))
    base = _QuantizedGroupedExpertLinear.apply(*args)
    padded = base.new_zeros((8, 64)).index_copy_(0, positions, base)
    expected = torch.baddbmm(padded.view(2, 4, 64), low, right, alpha=0.75).flatten(0, 1)[positions]
    actual = _QuantizedGroupedExpertLinear.apply(*args, False, None, low, right, 0.75, positions)
    inputs = (low, right, x) if needs_dx else (low, right)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                               torch.autograd.grad(expected, inputs, grad), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_persistent_mlp_keeps_group_boundaries_on_device(monkeypatch):
    from mirai.core.models.magi2_preview.grouped_moe import DeviceGroupOffsetTable

    torch.manual_seed(19)
    module = torch.nn.Module()
    store = Magi2PackedExpertStore(num_groups=3, quant_format="int4")
    for key in ("W_gate", "W_up", "W_down"):
        store.quantize_dense(key, (torch.randn(3, 64, 64) * 0.03).bfloat16())
    store.set_expert_weight_access_policy(expert_weight_access="full_dequant")
    setattr(module, MAGI2_NF4_STORE_ATTR, store.cuda())
    rows = torch.randn(21, 1, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ends = torch.tensor([2, 2, 21], device="cuda", dtype=torch.int32)
    order = torch.arange(21, device="cuda")

    def evaluate(persistent):
        backend = Magi2QuantizedGroupedMoEBackend(
            Magi2GroupedMoEPlan(moe_packed_backward="triton_w4a16_fused"),
            fused_int4=True, persistent_packed=persistent, expert_autograd="segmented_recompute",
        )
        out = backend.branch_features(
            module, rows, order, ends, "bmm", "bmm", offset_table=DeviceGroupOffsetTable.from_offsets(ends),
        )
        return out, torch.autograd.grad(out.float().square().sum(), rows)[0]

    expected = evaluate(False)
    for method in ("host_boundaries", "start_host_boundary_copy"):
        monkeypatch.setattr(DeviceGroupOffsetTable, method, lambda self: pytest.fail("host boundary copy"))
    torch.testing.assert_close(evaluate(True), expected, rtol=0, atol=0)


def test_packed_swiglu_uses_only_input_and_ends_for_recompute():
    rng = torch.Generator().manual_seed(5)
    w_gate_up = torch.randn(3, 12, generator=rng, dtype=torch.float64)
    w_down = torch.randn(6, 3, generator=rng, dtype=torch.float64)
    x = torch.randn(5, 3, generator=rng, dtype=torch.float64, requires_grad=True)
    ends = torch.tensor([5], dtype=torch.int32)

    def project(value, key, *, transposed):
        weight = w_gate_up if key == "W_gate_up" else w_down
        return value @ (weight.T if transposed else weight)

    out = packed_grouped_swiglu(x, ends, project, gate_up_key="W_gate_up")
    assert out.grad_fn.saved_tensors == (x, ends)
    gate, up = (x @ w_gate_up).chunk(2, dim=-1)
    expected = (torch.nn.functional.silu(gate) * up) @ w_down
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(torch.autograd.grad(out.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0])


@pytest.mark.parametrize("with_lora", [False, True])
def test_segmented_swiglu_recomputes_native_forward_point(with_lora):
    x = torch.tensor([[0.7, -1.2]], dtype=torch.float64, requires_grad=True)
    ends = torch.tensor([1], dtype=torch.int32)
    lora_scale = x.new_tensor(0.3, requires_grad=True)
    exact_scales = {"W_gate": 1.5, "W_up": 0.6, "W_down": 0.8}
    native_scales = {"W_gate": -0.5, "W_up": 2.0, "W_down": -1.1}
    native_calls = []
    transposes = []

    def project(value, key, *, transposed):
        assert transposed
        transposes.append(key)
        return value * exact_scales[key]

    def native(value, key):
        native_calls.append(key)
        return value * native_scales[key]

    def lora(value, key):
        return value * lora_scale if key == "W_down" else None

    def reference(value, key):
        exact = value * exact_scales[key]
        return value.detach() * native_scales[key] + (exact - exact.detach())

    out = packed_grouped_swiglu(x, ends, project, forward_fn=native, lora_fn=lora if with_lora else None)
    assert native_calls == ["W_gate", "W_up", "W_down"]
    hidden = torch.nn.functional.silu(reference(x, "W_gate")) * reference(x, "W_up")
    expected = reference(hidden, "W_down")
    if with_lora:
        expected = expected + lora(hidden, "W_down")
    inputs = (x, lora_scale) if with_lora else (x,)
    torch.testing.assert_close(out, expected)
    actual_grads = torch.autograd.grad(out.sum(), inputs)
    torch.testing.assert_close(actual_grads, torch.autograd.grad(expected.sum(), inputs))
    assert native_calls[3:5] == ["W_gate", "W_up"]
    assert sorted(transposes) == sorted(exact_scales)


@pytest.mark.parametrize("activation_quant", ["fp8_e4m3", "nvfp4"])
def test_paged_graph_backend_rejects_native_activation_quantization(activation_quant):
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding

    binding = object.__new__(Magi2PackedPageBinding)
    binding.activation_backend = "torch"
    with pytest.raises(ValueError, match="Paged MAGI graphs require moe_activation_quant='none'"):
        Magi2QuantizedGroupedMoEBackend(
            Magi2GroupedMoEPlan(moe_activation_quant=activation_quant),
            fused_fp4=True, persistent_packed=True, paged_graph_provider=binding,
        )


def test_sm120_forward_seam_has_exact_backward():
    probe = probe_sm120_native_fp4_support("cpu")
    assert not probe.supported
    assert "sm_120a" in probe.reason and "PTX" in probe.reason
    x = torch.tensor([[2.0, 3.0]], requires_grad=True)
    with pytest.raises(ValueError, match="opt-in"):
        sm120_grouped_forward_w4a16_backward(x, activation_quant="nvfp4", forward_fn=lambda x: x * 2)
    y = sm120_grouped_forward_w4a16_backward(
        x, activation_quant="nvfp4", allow_training_forward=True,
        forward_fn=lambda x: x * 2, backward_w4a16_fn=lambda grad: grad * 3,
    )
    torch.testing.assert_close(y, x * 2)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], torch.full_like(x, 3))


@pytest.mark.parametrize("failed_format", ["mxfp4", "nvfp4"])
def test_flashinfer_smoke_probe_and_dispatch_are_pair_specific(monkeypatch, failed_format):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from mirai.core.models.compressed_weights.quantization import sm120_grouped_fp4 as sm120

    def import_provider(name):
        if name == "flashinfer.gemm":
            return SimpleNamespace(
                group_gemm_mxfp8_mxfp4_nt_groupwise=lambda: None,
                group_gemm_nvfp4_nt_groupwise=lambda: None,
            )
        if name.endswith("_gluon"):
            return SimpleNamespace(run_nvfp4_mixed_q16=lambda: None)
        raise ImportError(name)

    pending = []
    synchronized = []

    def launch(*args):
        meta = args[-2]
        pending.append(meta.format)

    def synchronize(device):
        fmt = pending.pop()
        synchronized.append((device.index, fmt))
        if fmt == failed_format:
            raise RuntimeError("mock kernel launch failed")

    def cpu_factory(factory):
        def allocate(*args, **kwargs):
            if isinstance(kwargs.get("device"), torch.device) and kwargs["device"].type == "cuda":
                kwargs["device"] = "cpu"
            return factory(*args, **kwargs)

        return allocate

    monkeypatch.setattr(torch, "ones", cpu_factory(torch.ones))
    monkeypatch.setattr(torch, "zeros", cpu_factory(torch.zeros))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(sm120, "import_module", import_provider)
    monkeypatch.setattr(sm120, "_flashinfer_forward", launch)
    monkeypatch.setattr(sm120, "_flashinfer_nvfp4_forward", launch)
    monkeypatch.setattr(sm120, "_native_nvfp4_forward", lambda *args: pending.append("gluon"))

    x = torch.empty((1, 128))
    ends = torch.tensor([1])
    payload = SimpleNamespace(meta=SimpleNamespace(format=failed_format))
    activation_quant = "fp8_e4m3" if failed_format == "mxfp4" else "nvfp4"
    with monkeypatch.context() as dispatch:
        dispatch.setattr(sm120, "grouped_mxfp8_mxfp4_flashinfer_sm120", lambda *_: pytest.fail("unverified MX"))
        dispatch.setattr(sm120, "grouped_nvfp4_flashinfer_sm120", lambda *_: pytest.fail("unverified NV"))
        try:
            probe = probe_sm120_native_fp4_support("cuda:0")
            assert probe.flashinfer_mxfp8_mxfp4_available == (failed_format != "mxfp4")
            assert probe.flashinfer_nvfp4_available == (failed_format != "nvfp4")
            assert probe.flashinfer_available
            sm120._probe_sm120_native_fp4.cache_clear()
            assert probe_sm120_native_fp4_support("cuda:0") == probe
            probe_sm120_native_fp4_support("cuda:1")
            assert [item for item in synchronized if item[1] != "gluon"] == [
                (0, "mxfp4"), (0, "nvfp4"), (1, "mxfp4"), (1, "nvfp4"),
            ]
            dispatch.setattr(sm120, "probe_sm120_native_fp4_support", lambda _: probe)
            with pytest.raises(RuntimeError, match="provider"):
                sm120_grouped_forward_w4a16_backward(x, payload, ends, activation_quant=activation_quant)
        finally:
            sm120._probe_sm120_native_fp4.cache_clear()
            sm120._smoke_flashinfer.cache_clear()


def test_packed_warmup_covers_formats_and_routing_patterns():
    seen = set()

    def runner(problem, x, fields, ends, *, transposed, distribution):
        assert ends[-1] == x.shape[0]
        counts = ends.diff(prepend=ends.new_zeros(1))
        if distribution == "skewed":
            assert counts[0] == 24
        else:
            assert counts.count_nonzero() <= 4
        assert all(field.shape[0] == 16 for field in fields)
        if problem.quant_format == "fp8":
            codes, scales = fields
            assert codes.shape == (16, 16, 32) and scales.shape == (16, 1, 1)
            assert codes.dtype == torch.uint8 and scales.dtype == torch.float32
        assert x.shape[1] == (problem.out_features if transposed else problem.in_features)
        seen.add((problem.quant_format, transposed, distribution))

    problems = [PackedGroupedGemmWarmupProblem(fmt, 16, 16, 32, (32,)) for fmt in PACKED_GROUPED_GEMM_FORMATS]
    assert warmup_persistent_packed_grouped_gemm(problems, runner=runner) == {
        "problems": 7, "launches": 28, "distributions": 2,
    }
    assert len(seen) == 28


def test_compute_island_ring_configuration():
    from mirai.core.models.magi2_preview.grouped_moe import resolve_magi2_moe_execution

    for depth in (0, True, 5, 1.5):
        with pytest.raises(ConfigError, match="ring_depth"):
            MemoryConfig(moe_capture_packed_compute_island=True, moe_packed_graph_ring_depth=depth)
    with pytest.raises(ConfigError, match="ring_depth"):
        MemoryConfig(moe_packed_graph_ring_depth=2)
    with pytest.raises(ValueError, match="ring_depth"):
        PackedComputeIslandGraph(1, ring_depth=2)
    memory = MemoryConfig(moe_capture_packed_compute_island=True, moe_packed_graph_ring_depth=3)
    policy = MoEOptimizationPolicy.from_memory_config(memory)
    plan = resolve_magi2_moe_execution(policy, quantized_experts=True)
    backend = Magi2QuantizedGroupedMoEBackend(plan)
    assert backend._packed_island.ring_depth == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compute_island_ring_replays_changing_segments_on_cuda(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic
    from safetensors.torch import save_file

    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

    torch.manual_seed(19)
    store = Magi2PackedExpertStore(num_groups=6, quant_format="int4")
    for key in ("W_gate", "W_up", "W_down"):
        store.quantize_dense(key, (torch.randn(6, 64, 64) * 0.03).bfloat16())
    store.set_expert_weight_access_policy(expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2)
    module = torch.nn.Module()
    setattr(module, MAGI2_NF4_STORE_ATTR, store.cuda())
    rows = torch.randn(12, 1, 64, device="cuda", dtype=torch.bfloat16)
    ends = torch.tensor([1, 4, 4, 8, 11, 12], device="cuda", dtype=torch.int32)
    order = torch.arange(12, device="cuda")
    inputs = [(rows * i, ends if i % 2 else ends.new_tensor([0, 4, 6, 8, 9, 12])) for i in range(1, 5)]

    def evaluate(depth):
        backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan(
            moe_capture_packed_compute_island=True, moe_packed_graph_ring_depth=depth,
        ))
        graph = backend._packed_island
        results, pointers = [], []
        try:
            records = []
            # Each logical INT4 matrix has two streamed fields (codes and scales).
            with torch.no_grad(), capture_packed_traffic(max_rows=144, decodes=records, decode_tiles=True):
                for values, boundaries in inputs:
                    results.append(backend.branch_features(module, values, order, boundaries, "bmm", "bmm"))
                    pointers.append({(e.rows.data_ptr(), e.ends.data_ptr(), e.slots[0].data_ptr())
                                     for e in graph._entries.values()})
            assert len(records) == 36 and all(r.graph_replay for r in records)
            assert [r.groups for r in records[::3]] == [(0, 1), (2, 3), (4, 5)] * 4
            assert [r.row_tiles for r in records[::3]] == [(1, 1), (0, 1), (1, 1), (0, 1), (1, 1), (1, 1)] * 2
            assert graph.stats["captures"] == depth
            assert graph.stats["replays"] == 12
            assert all(p == pointers[0] for p in pointers)
            if depth > 1:
                for entry in graph._entries.values():
                    assert len({slot.untyped_storage().data_ptr() for slot in entry.slots}) == 1
                    assert all(slot.data_ptr() % 256 == 0 for slot in entry.slots)
            for column in zip(*pointers[0], strict=True):
                assert len(set(column)) == depth
            assert len(graph._producers) == int(depth > 1)
            return results
        finally:
            graph.close()

    expected = evaluate(1)
    assert not torch.equal(expected[0], expected[-1])
    torch.testing.assert_close(evaluate(2), expected, rtol=0, atol=0)
    path = tmp_path / "experts.safetensors"
    fields = {name: getattr(store, name).cpu() for key in ("W_gate", "W_up", "W_down")
              for name in store._buffer_names(key)}
    save_file(fields, path)
    with StreamingPackedTensorMapping(path, cache_expert_slices=True, cache_capacity_bytes=65536) as reader:
        store._packed_range_reader = reader
        torch.testing.assert_close(evaluate(2), expected, rtol=0, atol=0)
        assert reader.snapshot()["read_bytes"] > 0


@pytest.mark.parametrize("depth", [1, 2])
def test_compute_island_stages_disk_fields_before_capture_and_replay(depth):
    from contextlib import contextmanager

    store = _store()
    inside = False
    reads = []

    class Reader:
        @contextmanager
        def borrow_packed_fields(self, names, ids, *, device):
            assert not inside
            reads.append(tuple(names))
            yield tuple(getattr(store, name)[list(ids)].to(device) for name in names)

        def __contains__(self, name):
            return name in store._buffers

    def capture(execute):
        def replay():
            nonlocal inside
            inside = True
            try:
                execute()
            finally:
                inside = False
        replay()
        return replay

    graph = PackedComputeIslandGraph(2, capture_runner=capture, ring_depth=depth)
    store._packed_range_reader = Reader()
    for count in (3, 4, 5, 9, 3):
        x = torch.randn((count, 4))
        ends = torch.tensor([1, 1, count], dtype=torch.int32)
        with torch.no_grad():
            module = torch.nn.Module()
            setattr(module, MAGI2_NF4_STORE_ATTR, store)
            backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan(moe_packed_backward="triton_w4a16_fused"))
            expected = backend.branch_features(module, x[:, None, :], torch.arange(count), ends, "bmm", "bmm")
        torch.testing.assert_close(graph.run(store, x, ends), expected)
    assert graph.stats == {"captures": 3 + depth, "replays": 5, "io_stages": 5, "active_buckets": 2}
    assert len(reads) == 30
    with pytest.raises(ValueError, match="SM120"):
        PackedComputeIslandGraph(activation_quant="nvfp4", capture_runner=capture)


def test_compute_island_retains_workspace_until_eviction_or_close(monkeypatch):
    import weakref

    from mirai.core.models.magi2_preview import packed_mlp_graph

    workspaces = []

    def execute(_store, _layout, _slots, _rows, _ends, _backend, workspace, **_kwargs):
        workspaces.append(weakref.ref(workspace))
        return workspace.output.zero_()

    def capture(operation):
        operation()
        return lambda: None

    class Completion:
        def __init__(self, workspace_ref):
            self.workspace_ref = workspace_ref
            self.synchronized = False

        def synchronize(self):
            assert self.workspace_ref() is not None
            self.synchronized = True

    monkeypatch.setattr(packed_mlp_graph, "_execute_packed_mlp", execute)
    graph = PackedComputeIslandGraph(1, capture_runner=capture)
    store = _store()

    def run(count):
        graph.run(store, torch.ones(count, 4), torch.tensor([1, 1, count], dtype=torch.int32))
        entry = next(iter(graph._entries.values()))
        assert entry.workspace is workspaces[-1]()
        entry.done = Completion(workspaces[-1])
        return entry.done

    first = run(2)
    assert workspaces[0]() is not None
    second = run(4)
    assert first.synchronized and workspaces[0]() is None
    assert workspaces[1]() is not None
    graph.close()
    assert second.synchronized and workspaces[1]() is None
    assert graph.stats["active_buckets"] == 0


@pytest.mark.parametrize("ends", [[-1, 2], [3, 2], [1, 6], [0, 4]])
def test_grouped_packed_row_bounds(ends):
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import _validate_group_ends

    with pytest.raises(ValueError, match="group ends"):
        _validate_group_ends(torch.tensor(ends), 5, 3)
    _validate_group_ends(torch.tensor([0, 3, 3, 5]), 5, 3)


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("backend", ["bmm", "torch_grouped"])
def test_chunked_frozen_dx_matches_dense_rows(monkeypatch, pair, backend):
    from types import SimpleNamespace
    from mirai.core.models.compressed_weights.execution import persistent as pe

    calls = []
    weights = (torch.arange(5 * 4 * 3).reshape(5, 4, 3) % 7).float()
    grad = torch.arange(24).reshape(6, 4).float()
    ends = torch.tensor([2, 2, 2, 2, 6], dtype=torch.int32)

    def load(key, experts, **kwargs):
        calls.append(experts)
        return weights[list(experts)]

    def load_pair(a, b, experts, **kwargs):
        first = load(a, experts, **kwargs)
        return first, first + 1

    owner = SimpleNamespace(num_experts=5, _dequant_expert_stack=load, _dequant_expert_pair=load_pair)
    ctx = SimpleNamespace(saved_tensors=(ends,), owner=owner, chunk_size=2, weight_dtype=grad.dtype,
                          key="x", key_a="a", key_b="b")
    monkeypatch.setattr(pe, "resolve_moe_gemm_backend", lambda *args, **kwargs: backend)
    reference = pe.run_grouped_dx

    def grouped(dy, w, offsets, *, backend):
        assert len(w) <= 2 and int(offsets[-1]) == len(dy)
        return reference(dy, w, offsets, backend="bmm")

    monkeypatch.setattr(pe, "run_grouped_dx", grouped)
    expected = reference(grad, weights, ends, backend="bmm")
    if pair:
        expected += reference(grad + 1, weights + 1, ends, backend="bmm")
        actual = pe.FrozenPersistentStreamedLinearPair.backward(ctx, grad, grad + 1)[0]
    else:
        actual = pe.FrozenPersistentStreamedLinear.backward(ctx, grad)[0]
    assert calls == [(0, 1), (2, 3), (4,)]
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("expert_autograd", ["standard", "segmented_recompute"])
@pytest.mark.parametrize("basis", ["independent", "shared"])
@pytest.mark.parametrize("partial_selection", [False, True])
def test_packed_mlp_grouped_lora_multi_group_parity(expert_autograd, basis, partial_selection):
    from mirai.core.models.magi2_preview.expert_lora import Magi2ExpertLoRA

    torch.manual_seed(41)
    rng = torch.Generator().manual_seed(42)
    num_experts = 6
    store = Magi2PackedExpertStore(num_groups=num_experts, quant_format="int4")
    for key in ("W_gate", "W_up", "W_down"):
        shape = (num_experts, 6, 4) if key == "W_down" else (num_experts, 4, 6)
        store.quantize_dense(key, torch.randn(shape, generator=rng) * 0.25)

    def _make_adapters():
        adapters = torch.nn.ModuleDict({
            key: Magi2ExpertLoRA(
                in_features=6 if key == "W_down" else 4,
                out_features=4 if key == "W_down" else 6,
                num_experts=num_experts,
                rank=2,
                alpha=3.0,
                adapter_name=key,
                basis=basis,
            )
            for key in ("W_gate", "W_up", "W_down")
        })
        if partial_selection:
            adapters["W_gate"].set_active_experts([0, 2, 4])
            adapters["W_up"].set_active_experts([0, 2, 3, 4])
            adapters["W_down"].set_active_experts([2, 4, 5])
        return adapters

    ref_adapters = _make_adapters()
    with torch.no_grad():
        for adapter in ref_adapters.values():
            adapter.lora_b.normal_(std=0.2)
    fused_adapters = _make_adapters()
    fused_adapters.load_state_dict(ref_adapters.state_dict())

    ref_module = torch.nn.Module()
    setattr(ref_module, MAGI2_NF4_STORE_ATTR, store)
    ref_module._mirai_expert_lora = ref_adapters

    fused_module = torch.nn.Module()
    setattr(fused_module, MAGI2_NF4_STORE_ATTR, store)
    fused_module._mirai_expert_lora = fused_adapters

    # Ragged expert counts with an empty expert (expert 1 has 0 tokens).
    ends = torch.tensor([2, 2, 5, 6, 9, 11], dtype=torch.int32)
    order = torch.randperm(11, generator=rng)
    base_rows = torch.randn(11, 1, 4, generator=rng)
    weights = torch.randn(11, 4, generator=rng)

    ref_x = base_rows.clone().requires_grad_(True)
    fused_x = base_rows.clone().requires_grad_(True)

    observed_spans: list[int] = []
    orig_proj = store.fused_packed_projection

    def spy_proj(key, start, stop, *args, **kwargs):
        observed_spans.append(stop - start)
        return orig_proj(key, start, stop, *args, **kwargs)

    store.fused_packed_projection = spy_proj
    try:
        ref_backend = Magi2QuantizedGroupedMoEBackend(
            Magi2GroupedMoEPlan(), expert_autograd=expert_autograd
        )
        fused_backend = Magi2QuantizedGroupedMoEBackend(
            Magi2GroupedMoEPlan(moe_packed_backward="triton_w4a16_fused"),
            expert_autograd=expert_autograd,
        )
        ref_out = ref_backend.branch_features(ref_module, ref_x, order, ends, "bmm", "bmm")
        fused_out = fused_backend.branch_features(fused_module, fused_x, order, ends, "bmm", "bmm")
        ref_loss = (ref_out * weights).sum()
        fused_loss = (fused_out * weights).sum()
        ref_loss.backward()
        fused_loss.backward()
    finally:
        store.fused_packed_projection = orig_proj

    assert max(observed_spans) > 1, f"expected multi-group segments (>1), observed spans={observed_spans}"
    torch.testing.assert_close(fused_out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fused_loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fused_x.grad, ref_x.grad, rtol=1e-5, atol=1e-5)
    for key in ("W_gate", "W_up", "W_down"):
        torch.testing.assert_close(
            fused_adapters[key].lora_a.grad, ref_adapters[key].lora_a.grad, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            fused_adapters[key].lora_b.grad, ref_adapters[key].lora_b.grad, rtol=1e-5, atol=1e-5
        )


def test_packed_mlp_grouped_lora_hook_fallback_parity():
    from mirai.core.models.magi2_preview.expert_lora import Magi2ExpertLoRA

    torch.manual_seed(53)
    store = _store()
    ref_adapters = torch.nn.ModuleDict({
        key: Magi2ExpertLoRA(
            in_features=5 if key == "W_down" else 4,
            out_features=4 if key == "W_down" else 5,
            num_experts=3, rank=2, alpha=2.0, adapter_name=key,
        )
        for key in ("W_gate", "W_up", "W_down")
    })
    with torch.no_grad():
        for adapter in ref_adapters.values():
            adapter.lora_b.normal_(std=0.2)
    fused_adapters = torch.nn.ModuleDict({
        key: Magi2ExpertLoRA(
            in_features=5 if key == "W_down" else 4,
            out_features=4 if key == "W_down" else 5,
            num_experts=3, rank=2, alpha=2.0, adapter_name=key,
        )
        for key in ("W_gate", "W_up", "W_down")
    })
    fused_adapters.load_state_dict(ref_adapters.state_dict())
    hook_calls: list[int] = []
    handle = fused_adapters["W_gate"].register_forward_hook(lambda _m, _inp, out: hook_calls.append(out.shape[0]))
    try:
        ref_module = torch.nn.Module()
        setattr(ref_module, MAGI2_NF4_STORE_ATTR, store)
        ref_module._mirai_expert_lora = ref_adapters
        fused_module = torch.nn.Module()
        setattr(fused_module, MAGI2_NF4_STORE_ATTR, store)
        fused_module._mirai_expert_lora = fused_adapters

        ends = torch.tensor([2, 2, 5], dtype=torch.int32)
        order = torch.tensor([0, 1, 2, 3, 4])
        base_x = torch.randn(5, 1, 4)
        ref_x = base_x.clone().requires_grad_(True)
        fused_x = base_x.clone().requires_grad_(True)

        ref_out = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan()).branch_features(
            ref_module, ref_x, order, ends, "bmm", "bmm"
        )
        fused_out = Magi2QuantizedGroupedMoEBackend(
            Magi2GroupedMoEPlan(moe_packed_backward="triton_w4a16_fused")
        ).branch_features(fused_module, fused_x, order, ends, "bmm", "bmm")
        ref_out.square().sum().backward()
        fused_out.square().sum().backward()
    finally:
        handle.remove()

    assert len(hook_calls) >= 2
    torch.testing.assert_close(fused_out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fused_x.grad, ref_x.grad, rtol=1e-5, atol=1e-5)
    for key in ("W_gate", "W_up", "W_down"):
        torch.testing.assert_close(
            fused_adapters[key].lora_a.grad, ref_adapters[key].lora_a.grad, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            fused_adapters[key].lora_b.grad, ref_adapters[key].lora_b.grad, rtol=1e-5, atol=1e-5
        )


def test_packed_mlp_grouped_lora_noncontiguous_autocast_and_checkpoint_parity():
    from torch.utils.checkpoint import checkpoint
    from mirai.core.models.magi2_preview.expert_lora import Magi2ExpertLoRA

    rng = torch.Generator().manual_seed(79)
    store = Magi2PackedExpertStore(num_groups=6, quant_format="int4")
    for key in ("W_gate", "W_up", "W_down"):
        shape = (6, 5, 4) if key == "W_down" else (6, 4, 5)
        store.quantize_dense(key, torch.randn(shape, generator=rng) * 0.3)
    ref_adapters = torch.nn.ModuleDict({
        key: Magi2ExpertLoRA(
            in_features=5 if key == "W_down" else 4,
            out_features=4 if key == "W_down" else 5,
            num_experts=6, rank=2, alpha=4.0, adapter_name=key,
        )
        for key in ("W_gate", "W_up", "W_down")
    })
    with torch.no_grad():
        for adapter in ref_adapters.values():
            adapter.lora_b.normal_(std=0.2, generator=rng)
    fused_adapters = torch.nn.ModuleDict({
        key: Magi2ExpertLoRA(
            in_features=5 if key == "W_down" else 4,
            out_features=4 if key == "W_down" else 5,
            num_experts=6, rank=2, alpha=4.0, adapter_name=key,
        )
        for key in ("W_gate", "W_up", "W_down")
    })
    fused_adapters.load_state_dict(ref_adapters.state_dict())

    ref_module = torch.nn.Module()
    setattr(ref_module, MAGI2_NF4_STORE_ATTR, store)
    ref_module._mirai_expert_lora = ref_adapters
    fused_module = torch.nn.Module()
    setattr(fused_module, MAGI2_NF4_STORE_ATTR, store)
    fused_module._mirai_expert_lora = fused_adapters

    ends = torch.tensor([2, 2, 5, 6, 9, 11], dtype=torch.int32)
    order = torch.randperm(11, generator=rng)
    # Non-contiguous [11, 1, 4] view via transpose.
    raw = torch.randn(4, 1, 11, generator=rng)
    ref_x = raw.transpose(0, 2).detach().clone().requires_grad_(True)
    fused_x = raw.transpose(0, 2).detach().clone().requires_grad_(True)
    assert not fused_x.is_contiguous()
    weights = torch.randn(11, 4, generator=rng)

    ref_backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan())
    fused_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(moe_packed_backward="triton_w4a16_fused")
    )

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        ref_out = ref_backend.branch_features(ref_module, ref_x, order, ends, "bmm", "bmm")
        fused_out = checkpoint(
            lambda inp: fused_backend.branch_features(fused_module, inp, order, ends, "bmm", "bmm"),
            fused_x,
            use_reentrant=False,
        )
    (ref_out.float() * weights).sum().backward()
    (fused_out.float() * weights).sum().backward()

    torch.testing.assert_close(fused_out.float(), ref_out.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(fused_x.grad, ref_x.grad, rtol=2e-2, atol=2e-2)
    for key in ("W_gate", "W_up", "W_down"):
        torch.testing.assert_close(
            fused_adapters[key].lora_a.grad, ref_adapters[key].lora_a.grad, rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(
            fused_adapters[key].lora_b.grad, ref_adapters[key].lora_b.grad, rtol=2e-2, atol=2e-2
        )


@pytest.mark.parametrize("width", [8, 7])
def test_frozen_grouped_operand_storage(width, monkeypatch):
    from types import SimpleNamespace
    from mirai.core.models.compressed_weights.execution import torch_grouped as tg

    weight = torch.arange(8 * width, dtype=torch.bfloat16).reshape(1, 8, width)
    owner = SimpleNamespace(num_experts=1, _dequant_expert_stack=lambda *a, **kw: weight)
    seen = []

    def mm(x, operand, offsets):
        seen.append(operand)
        return x @ operand[0]

    monkeypatch.setattr(tg, "_grouped_mm", mm)
    x = torch.ones(2, width, dtype=weight.dtype)
    y = tg._FrozenGroupedMMLinear.apply(x, owner, "w1", torch.tensor([2]))
    torch.testing.assert_close(y, x @ weight[0].T)
    assert (seen[0].data_ptr() == weight.data_ptr()) == (width == 8)
    if width == 7:
        assert seen[0].is_contiguous()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_nf4_backward_operand_dtype(dtype, monkeypatch):
    from mirai.core.models.compressed_weights.quantization import nf4_w4a16 as nf

    weight = torch.arange(12, dtype=dtype).reshape(3, 4) / 7
    x = torch.ones(2, 4, dtype=dtype, requires_grad=True)
    dy = torch.arange(6, dtype=dtype).reshape(2, 3) / 3
    monkeypatch.setattr(nf, "_launch", lambda x, *args: x @ weight.T)
    monkeypatch.setattr(nf, "_nf4_dequantize", lambda *a, **k: weight)
    y = nf._FusedNF4Linear.apply(x, *([torch.empty(0)] * 6), None, weight.shape)
    original = torch.Tensor.__matmul__
    seen = []

    def mm(a, b):
        seen.append((a.dtype, b.dtype))
        return original(a, b)

    monkeypatch.setattr(torch.Tensor, "__matmul__", mm)
    dx = torch.autograd.grad(y, x, dy)[0]
    assert seen == [(dtype, dtype)]
    torch.testing.assert_close(dx, original(dy.float(), weight.float()).to(dtype))
