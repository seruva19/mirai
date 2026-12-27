from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping, snapshot_delta
from mirai.core.models.compressed_weights.quantization import sm120_grouped_fp4 as sm
from mirai.core.models.magi2_preview import grouped_moe as moe, packed_experts as packed, quantized_experts as experts
from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
from mirai.core.training.residency import tensor_residency as residency


@pytest.mark.parametrize("count", [16, 512])
def test_staged_expert_runs(tmp_path, monkeypatch, count):
    values = torch.arange(count * 16).byte().reshape(count, 16)
    path = tmp_path / "experts.safetensors"
    save_file({"experts": values}, path)
    indices = tuple(range(count))
    stream = SimpleNamespace(device=torch.device("cpu"), cuda_stream=1)
    monkeypatch.setattr(StreamingPackedTensorMapping, "_cuda_stream", lambda *_: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.delenv("MIRAI_PACKED_CUDA_ARENA", raising=False)
    allocate = Mock(side_effect=lambda size, *_: torch.empty(size, dtype=torch.uint8))
    monkeypatch.setattr(residency, "_write_combined_slot", allocate)

    waves = []

    def batch(pairs, copy_stream):
        assert copy_stream is stream
        waves.append(len(pairs))
        for host, dst in pairs:
            dst.copy_(host)
        return True

    monkeypatch.setattr(residency, "_cuda_batch_copy", lambda: batch)
    empty, to = torch.empty, torch.Tensor.to

    def redirect(fn):
        def cpu(*args, **kwargs):
            if kwargs.get("device") == torch.device("cuda"):
                kwargs["device"] = "cpu"
            return fn(*args, **kwargs)
        return cpu

    monkeypatch.setattr(torch, "empty", redirect(empty))
    monkeypatch.setattr(torch.Tensor, "to", redirect(to))
    source_counts = []
    copy = residency.PinnedHostStagingPool.copy_coalesced_into

    def observe_copy(pool, sources, *args, **kwargs):
        source_counts.append(len(sources))
        return copy(pool, sources, *args, **kwargs)

    monkeypatch.setattr(residency.PinnedHostStagingPool, "copy_coalesced_into", observe_copy)
    segments = []
    stage = residency.PinnedHostStagingPool._stage_coalesced_chunk

    def observe(pool, index, sources, size):
        segments.append((index, len(sources)))
        return stage(pool, index, sources, size)

    monkeypatch.setattr(residency.PinnedHostStagingPool, "_stage_coalesced_chunk", observe)

    def run(shared, budget):
        allocate.reset_mock()
        with StreamingPackedTensorMapping(
            path, cache_capacity_bytes=values.nbytes * 2, cache_expert_slices=True, staging_capacity_bytes=budget,
            cache_eviction="static_pin" if shared else "s3_fifo", share_host_runs=shared,
            write_combined_staging=True, cuda_batch_copy=True,
        ) as reader:
            rows = reader._host_expert_slice_tensors("experts", indices)
            assert len({row.untyped_storage().data_ptr() for row in rows}) == (1 if shared else count)
            before = reader.snapshot()
            for _ in range(2):
                source_counts.clear()
                segments.clear()
                waves.clear()
                result = reader._get_slices_to_device_now("experts", indices, device="cuda")
                assert torch.equal(result.tensor, values)
                after = reader.snapshot()
                delta = snapshot_delta(before, after)
                # Two disjoint slot pairs allow packing the next wave during H2D.
                assert source_counts == ([1 if shared else count] if budget else [])
                assert waves == ([2, 2] if budget else [])
                assert allocate.call_count == (4 if budget else 0)
                assert all(call.args[0] == budget // 4 for call in allocate.call_args_list)
                per_slot = 1 if shared else count // 4
                assert segments == ([(i, per_slot) for i in range(4)] if budget else [])
                assert delta["h2d_write_combined"] is bool(budget)
                assert delta["h2d_batch_submissions"] == len(waves)
                assert delta["h2d_batched_chunks"] == sum(waves)
                assert delta["h2d_ops"] == (4 if budget else count)
                before = after
            reader.reset_telemetry()
            assert reader.snapshot()["h2d_batch_submissions"] == reader.snapshot()["h2d_ops"] == 0

    run(True, values.nbytes)
    run(False, values.nbytes)
    run(False, 0)


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("chunk,persistent", [(n, p) for n in (0, 2, 512, 1024, 2048) for p in (False, True)]
                         + [(None, False)])
@torch.inference_mode()
def test_inference_packed_projections(tmp_path, monkeypatch, streamed, chunk, persistent):
    torch.manual_seed(7)
    module = nn.Module().eval()
    module.local_num_heads, module.num_experts, module.local_flatten_num_experts = 1, 3, 3
    width = 128 if chunk is None else 32
    module.d_head, module.d_expert = width, 2 * width
    source = experts.Magi2PackedExpertStore(num_groups=3, quant_format="nvfp4", native_nvfp4_layout=True)
    for key in ("W_gate", "W_up", "W_down"):
        shape = (3, 2 * width, width) if key == "W_down" else (3, width, 2 * width)
        source.quantize_dense(key, torch.randn(shape, dtype=torch.bfloat16))
    setattr(module, experts.MAGI2_NF4_STORE_ATTR, source)
    monkeypatch.setattr(packed, "iter_magi2_moe_layers", lambda _: [("layer", module)])
    path = packed.save_magi2_nf4_packed_state(tmp_path / "packed", module)
    store = packed.load_magi2_nf4_packed_state(
        path, module, blocksize=64, quant_format="nvfp4", require_native_nvfp4_layout=True,
        range_read_backend="staged", resident_layer_count=int(not streamed),
    )["layer"]
    setattr(module, experts.MAGI2_NF4_STORE_ATTR, store)
    rows = torch.randn(5, 1, width, dtype=torch.bfloat16)
    order = torch.tensor([1, 0, 3, 4, 2])
    ends = torch.tensor([2, 2, 5], dtype=torch.int32)
    calls = []

    def gemm(x, codes, scales, globals_, meta, boundaries):
        assert x.is_inference() and not x.requires_grad
        calls.append(tuple(boundaries))
        if chunk is None:
            if not streamed:
                assert scales.is_inference()
            prepared = sm._flashinfer_nvfp4_inputs_with_unpad(x, codes, scales, globals_, meta, boundaries)
            assert prepared[4].tolist() == [0, 4, 8]
            assert prepared[-1].tolist() == [0, 1, 4, 5, 6]
            return sm.grouped_nvfp4_reference(
                x, sm.GroupedFP4Payload(codes, scales, globals_, meta), torch.tensor(boundaries, dtype=torch.int32),
            )
        weights = [sm.dequantize_microscaling(*fields, meta, dtype=x.dtype, device=x.device)
                   for fields in zip(codes, scales, globals_, strict=True)]
        return torch.cat([x[a:b] @ weight.T for a, b, weight in zip((0, *boundaries), boundaries, weights)])

    def triton(x, codes, scales, globals_, offsets, **kwargs):
        assert kwargs["persistent"] is persistent and kwargs["transposed_storage"]
        result = gemm(x, codes, scales, globals_, source._fp4_meta((x.shape[1], kwargs["columns"])), offsets.tolist())
        return result if kwargs["out"] is None else kwargs["out"].copy_(result)

    monkeypatch.setattr(experts, "_grouped_fp4_projection", triton)
    monkeypatch.setattr(sm, "probe_sm120_native_fp4_support", lambda _: SimpleNamespace(
        supported_activation_quants=("nvfp4",), flashinfer_nvfp4_available=True))
    monkeypatch.setattr(sm, "_flashinfer_nvfp4_forward", gemm)
    attach = Mock()
    monkeypatch.setattr(moe, "attach_grouped_moe_backend", attach)
    try:
        if chunk is None:
            def reference(x, key):
                weights = source.materialize_segment(key, 0, 3, device=x.device, dtype=torch.float32)
                parts = []
                for group, part in zip((0, 2), x.split((2, 3)), strict=True):
                    payload = sm.quantize_microscaling("nvfp4", part)
                    decoded = sm.dequantize_microscaling(*payload, dtype=torch.float32, device=x.device)
                    parts.append(decoded @ weights[group])
                return torch.cat(parts).to(x.dtype)

            sorted_rows = rows[order, 0]
            hidden = moe._swiglu7_forward(reference(sorted_rows, "W_gate"), reference(sorted_rows, "W_up"),
                                          output_dtype=rows.dtype, backend="torch")
            expected = reference(hidden, "W_down")
        else:
            baseline = moe.Magi2QuantizedGroupedMoEBackend(moe.Magi2GroupedMoEPlan(), expert_autograd="standard")
            expected = baseline.branch_features(module, rows, order, ends, "bmm", "bmm")
        pipeline = _pipeline()
        pipeline._expert_stores = {"layer": store}
        pipeline._persistent_packed_experts = persistent
        pipeline._fused_fp4_experts = True
        pipeline._moe_optimization_policy = SimpleNamespace(
            expert_weight_access="chunked_dequant" if chunk else "full_dequant",
            expert_dequant_chunk_size=chunk or 0,
            moe_activation_quant="nvfp4" if chunk is None else "none",
        )
        pipeline._attach_moe_execution()
        backend = attach.call_args.args[1]
        assert store.expert_dequant_chunk_size == (chunk or 0)
        actual = backend.branch_features(module, rows, order, ends, "bmm", "auto")
        assert calls == ([(2, 2), (3,)] if chunk == 2 else [(2, 2, 5)]) * 3
        assert actual.shape == (5, width)
        torch.testing.assert_close(actual, expected)
    finally:
        if streamed:
            store._packed_range_reader.reader.close()


@torch.inference_mode()
def test_inference_scale_atoms_follow_reused_storage():
    scales = torch.zeros(2, 128 * 8, dtype=torch.uint8)
    first = sm._weight_scale_atoms(scales, 128, 8, (1,))
    scales[1].fill_(7)
    second = sm._weight_scale_atoms(scales, 128, 8, (1,))
    assert not first.any() and (second == 7).all()


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Identity()
        self.mlp = nn.Identity()

    def forward(self, x):
        return self.mlp(self.attention(x))


def _pipeline():
    pipe = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    nn.Module.__init__(pipe)
    pipe.transformer = nn.Module()
    pipe.transformer.block = nn.Module()
    pipe.transformer.block.layers = nn.Sequential(_Layer(), _Layer())
    return pipe.eval()


@torch.inference_mode()
def test_inference_stage_lifecycle(monkeypatch):
    pipe = _pipeline()
    layers = pipe.transformer.block.layers
    pipe._block_swap_manager = manager = Mock(uses_intra_block_split=False, uses_routed_experts=False,
                                               block_swap_backward=False)
    pipe._weight_residency_execution_mode = None
    pipe._block_hook_handles = []
    pipe.place_offloaded_modules(device="cpu", strategy="block_swap")
    monkeypatch.setattr(torch.cuda, "Event", Mock(side_effect=AssertionError))
    x = torch.ones(3)

    def hooks():
        return sum(len(m._forward_pre_hooks) + len(m._forward_hooks) for m in layers.modules())

    assert hooks() == 4 and layers(x) is x
    assert not pipe.inference_stage_profile_snapshot()["enabled"]
    for _ in range(2):
        pipe.set_inference_stage_profiler(True)
    assert hooks() == 12 and layers(x) is x
    snap = pipe.inference_stage_profile_snapshot()
    assert snap["enabled"] and snap["backend"] == "cpu_perf_counter" and snap["layer_count"] == 2
    pipe.reset_inference_stage_profile()
    reset = pipe.inference_stage_profile_snapshot()
    for stage in ("attention", "moe", "block_swap"):
        assert snap[stage + "_seconds"] >= 0 and snap[stage + "_calls"] == 2
        assert reset[stage + "_seconds"] == reset[stage + "_calls"] == 0
    assert layers(x) is x and pipe.inference_stage_profile_snapshot()["moe_calls"] == 2
    pipe.set_inference_stage_profiler(False)
    pipe.set_inference_stage_profiler(False)
    assert hooks() == 4 and layers(x) is x
    assert manager.before_block.call_count == manager.after_block.call_count == 8
    pipe.set_inference_stage_profiler(True)
    pipe.release_base_transformer()
    assert hooks() == 0 and not pipe.inference_stage_profile_snapshot()["enabled"]


@torch.inference_mode()
def test_lazy_stage_events(monkeypatch):
    pipe = _pipeline()
    monkeypatch.setattr(pipe, "_transformer_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: object())
    monkeypatch.setattr(torch.cuda, "synchronize", Mock(side_effect=AssertionError))
    events = []

    def event(**kwargs):
        result = Mock()
        result.query.return_value = False
        result.elapsed_time.return_value = 5.0
        events.append(result)
        return result

    monkeypatch.setattr(torch.cuda, "Event", event)
    layers = pipe.transformer.block.layers
    x = torch.ones(3)
    layers(x)
    assert not events
    pipe.set_inference_stage_profiler(True)
    layers(x)
    assert len(events) == 8 and all(not item.query.called for item in events)
    assert pipe.inference_stage_profile_snapshot()["moe_seconds"] == 0
    for item in events:
        item.query.return_value = True
    snap = pipe.inference_stage_profile_snapshot()
    assert snap["backend"] == "cuda_events"
    assert snap["attention_seconds"] == snap["moe_seconds"] == 0.01
    assert pipe.inference_stage_profile_snapshot() == snap
    layers(x)
    pipe.reset_inference_stage_profile()
    for item in events:
        item.query.return_value = True
    assert pipe.inference_stage_profile_snapshot()["attention_seconds"] == 0
    pipe.set_inference_stage_profiler(False)
