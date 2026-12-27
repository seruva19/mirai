from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import safetensors
import torch

from mirai.core.inference.session import InferenceSession
from mirai.core.models.compressed_weights.packed.packed_stream import (
    PackedStreamOverlapTelemetry,
    snapshot_delta,
)
from mirai.core.models.compressed_weights.packed.packed_stream_cache import PackedStreamHostCache
from mirai.core.models.compressed_weights.packed.packed_stream_prefetch import PackedStreamPrefetchRing
from mirai.core.models.magi2_preview import packed_experts as packed
from mirai.core.models.magi2_preview import quantized_experts as experts
from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline


@pytest.mark.parametrize("policy", ["static_pin", "lru"])
def test_cached_expert_spans(tmp_path, policy):
    from safetensors.torch import save_file
    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

    values = torch.arange(640 * 8, dtype=torch.int32).reshape(640, 8)
    path = tmp_path / "experts.safetensors"
    save_file({"experts": values}, path)
    with StreamingPackedTensorMapping(
        path, cache_capacity_bytes=values.nbytes, cache_expert_slices=True,
        cache_eviction=policy, share_host_runs=True,
    ) as reader:
        key = "experts"
        for start, end in ((0, 384), (384, 640)):
            reader._host_expert_slice_tensors(key, tuple(range(start, end)))
        cache = reader._cache
        before = cache.snapshot()["cache_hits"]
        slabs = cache._slabs
        cache._slabs = Mock(wraps=slabs)
        ids = tuple(range(64, 576))
        spans = reader._cached_expert_runs(key, ids, sorted_unique=True)
        assert cache._slabs.get.call_count == len(spans) == 2
        cache._slabs = slabs
        assert 10 * len(spans) <= len(ids)
        assert cache.snapshot()["cache_hits"] - before == len(ids)
        assert torch.equal(torch.cat(spans), values[64:576])
        for indices in (ids, ids[:120] + ids[170:], (12, 4, 12)):
            actual = reader.get_slices_to_device(key, indices, device="cpu")
            assert torch.equal(actual, values[list(indices)])
    assert not cache._run_views


def test_cache_reset_keeps_rows_after_eviction():
    cache = PackedStreamHostCache(8, share_runs=True)
    keys = [("shard", "field", (n,)) for n in range(3)]
    rows = torch.arange(2, dtype=torch.float32).reshape(2, 1)
    cache.admit_run(tuple(keys[:2]), rows, speculative=False, generation=cache.generation)
    before = cache.snapshot()
    assert before["cache_shared_rows"] == 2 and before["cache_shared_run_bytes"] == 8
    cache.reset_telemetry()
    assert cache.snapshot()["cache_shared_rows"] == 2
    assert cache.get(keys[2]) is None
    cache.put(keys[2], [torch.ones(1)])
    assert cache.snapshot()["cache_evictions"] == 1
    cache.reset_telemetry()
    assert cache.snapshot()["cache_evictions"] == 0
    assert cache.get(keys[2]) is not None
    assert cache.snapshot()["cache_hits"] == 1


def test_prefetch_reset_keeps_queued_result():
    ring = PackedStreamPrefetchRing(3, inline=True)
    try:
        assert ring.submit("item", lambda: 7, lookahead_distance=2)
        before = ring.snapshot()
        ring.reset_telemetry()
        after = ring.snapshot()
        assert before["prefetch_submitted"] == 1
        assert after["prefetch_submitted"] == after["prefetch_far_submitted"] == 0
        assert after["prefetch_queued"] == after["prefetch_far_outstanding"] == 1
        assert ring.take("item") == (True, 7)
        assert ring.snapshot()["prefetch_consumed"] == 1
    finally:
        ring.close()


def test_copy_event_harvest(monkeypatch):
    telemetry = PackedStreamOverlapTelemetry()
    stream = object()
    events = [Mock() for _ in range(6)]
    for event in events:
        event.query.return_value = False
        event.elapsed_time.return_value = 2.5
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", Mock(side_effect=events))
    monkeypatch.setattr(torch.cuda, "synchronize", Mock(side_effect=AssertionError))
    for i in range(3):
        if i == 2:
            events[1].query.return_value = True
        with telemetry.h2d_scope(stream):
            events[2*i].record.assert_called_once_with(stream)
            events[2*i+1].record.assert_not_called()
    events[0].elapsed_time.assert_called_once_with(events[1])
    assert not any(e.synchronize.called for e in events)
    assert telemetry.snapshot()["h2d_cuda_seconds"] == pytest.approx(0.0075)
    assert [e.synchronize.call_count for e in events] == [0, 0, 0, 1, 0, 1]
    telemetry.reset_telemetry()
    assert telemetry.snapshot()["h2d_cuda_seconds"] == 0


def test_same_stream_copy_scopes_serialize(monkeypatch):
    telemetry = PackedStreamOverlapTelemetry()
    stream = object()
    records = []
    attempting = threading.Event()
    entered = threading.Event()

    def event(**kwargs):
        return Mock(record=lambda _: records.append(threading.get_ident()), query=lambda: False)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", event)

    def copy():
        telemetry.record_io_wait("layer", elapsed_ms=1)
        attempting.set()
        with telemetry.h2d_scope(stream):
            entered.set()

    with ThreadPoolExecutor(1) as pool:
        with telemetry.h2d_scope(stream):
            future = pool.submit(copy)
            assert attempting.wait(5)
            assert not entered.wait(0.1)
        future.result(timeout=5)
    a, b, c, d = records
    assert a == b != c == d


def test_teardown_closes_shared_readers_once():
    readers = [SimpleNamespace(close=Mock()) for _ in range(2)]
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = torch.nn.Identity()
    pipeline.release_inference_paged_experts = Mock()
    pipeline._release_block_swap_binding = Mock()
    stores = [torch.nn.Module() for _ in range(3)]
    pipeline._expert_stores = dict(enumerate(stores))
    for store, reader in zip(stores, [*readers, readers[0]], strict=True):
        store._packed_range_reader = experts.PackedExpertRangeView(reader, "layer:")
    stores[0].down = torch.nn.Module()
    stores[0].down._packed_range_reader = experts.PackedExpertRangeView(stores[0]._packed_range_reader, "down.")
    pipeline.release_base_transformer()
    for reader in readers:
        reader.close.assert_not_called()
    assert all(s._packed_range_reader is not None for s in [*stores, stores[0].down])
    pipeline.close_packed_streams()
    pipeline.close_packed_streams()
    assert all(s._packed_range_reader is None for s in [*stores, stores[0].down])
    assert all(r.close.call_count == 1 for r in readers)


def _artifact(tmp_path, monkeypatch, fmt, fused, native):
    model = torch.nn.Module()
    model.local_num_heads, model.num_experts, model.local_flatten_num_experts = 1, 3, 3
    model.d_head, model.d_expert = 8, 16
    options = dict(num_groups=3, rotation_mode="learned", rotation_group_size=8,
                   learned_rotations={"in": torch.eye(8), "down": torch.eye(8)},
                   learned_rotation_fingerprint="sha256:" + "a" * 64)
    if fmt == "nf4":
        store = experts.Magi2Nf4ExpertStore(**options)
        store._meta = experts._Nf4Meta(blocksize=64, nested_blocksize=256,
                                       nested_dtype=torch.float32, weight_dtype=torch.float32)

        def decode(fields, codes, meta, *, shape, dtype, device):
            return (fields["packed"].float().repeat_interleave(2) + fields["offset"]).reshape(shape)

        monkeypatch.setattr(experts, "_nf4_dequantize", decode)
    else:
        store = experts.Magi2PackedExpertStore(quant_format=fmt, native_nvfp4_layout=native, **options)
    for i, key in enumerate(("W_gate", "W_up", "W_down")):
        shape = (3, 16, 8) if key == "W_down" else (3, 8, 16)
        if fmt != "nf4":
            store.quantize_dense(key, torch.randn(shape))
            continue
        store._shapes[key] = shape
        store._dtypes[key] = torch.float32
        store._set_buffer(key + "_nf4", torch.arange(192, dtype=torch.uint8).reshape(3, 64) + i)
        store._set_buffer(key + "_nf4_absmax", torch.zeros(3, 2, dtype=torch.uint8))
        store._set_buffer(key + "_nf4_nabsmax", torch.ones(3, 1))
        store._set_buffer(key + "_nf4_offset", torch.arange(3, dtype=torch.float32))
        store._set_buffer(key + "_nf4_code", torch.arange(16, dtype=torch.float32))
        store._set_buffer(key + "_nf4_ncode", torch.arange(256, dtype=torch.float32))
    monkeypatch.setattr(packed, "iter_magi2_moe_layers", lambda _: [("layer", model)])
    monkeypatch.setattr(packed, "magi2_expert_store", lambda _: store)
    path = packed.save_magi2_nf4_packed_state(tmp_path / "packed", model, fuse_gate_up=fused)
    return path, model


@pytest.mark.parametrize("fmt,fused,native", [
    ("nf4", False, False), ("nf4", True, False), ("nvfp4", False, False),
    ("nvfp4", False, True), ("nvfp4", True, True), ("mxfp4", False, False),
])
def test_streamed_layout_and_step_counters(tmp_path, monkeypatch, fmt, fused, native):
    path, model = _artifact(tmp_path, monkeypatch, fmt, fused, native)
    options = dict(blocksize=64, quant_format=fmt, rotation_selection="learned", range_read_backend="staged")
    full = packed.load_magi2_nf4_packed_state(path, model, resident_layer_count=1, **options)["layer"]
    original = safetensors.safe_open
    reads = {}

    class Spy:
        def __init__(self, *args, **kwargs):
            self.handle = original(*args, **kwargs)

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def get_tensor(self, name):
            assert name.startswith("learned_rotation_") or name.endswith(("_nf4_code", "_nf4_ncode"))
            reads[name] = self.handle.get_tensor(name)
            return reads[name]

    monkeypatch.setattr(safetensors, "safe_open", Spy)
    store = packed.load_magi2_nf4_packed_state(
        path, model, stream_cache_bytes=65536, stream_share_host_runs=True, **options,
    )["layer"]
    reader = store._packed_range_reader.reader
    try:
        assert store.has_fused_gate_up == fused
        assert store.learned_rotation_fingerprint == full.learned_rotation_fingerprint
        assert set(reads) == set(store._buffers)
        assert all(t.data_ptr() != reads[k].data_ptr() for k, t in store.named_buffers())
        assert set(store._packed_range_reader) == set(full._buffers)
        args = dict(device=torch.device("cpu"), dtype=torch.float32, group_ids=torch.tensor([2, 0, 1]))
        reference = {key: full.materialize_segment(key, 0, 3, **args) for key in ("W_gate", "W_up", "W_down")}
        full.bind_packed_range_reader(store._packed_range_reader)
        before = reader.snapshot()
        for key, expected in reference.items():
            actual = store.materialize_segment(key, 0, 3, **args)
            assert torch.equal(actual, expected)
            assert torch.equal(actual, full.materialize_segment(key, 0, 3, **args))
        first = reader.snapshot()
        assert snapshot_delta(before, first)["read_bytes"] == first["read_bytes"] > 0
        store.materialize_segment(key, 0, 3, **args)
        second = reader.snapshot()
        delta = snapshot_delta(first, second)
        assert delta["read_bytes"] == delta["cache_misses"] == 0
        assert delta["cache_hits"] == (12 if fmt == "nf4" else 9)
        reader.reset_telemetry()
        reset = reader.snapshot()
        for field in ("cache_entries", "cache_capacity_bytes", "cache_resident_bytes", "cache_shared_rows"):
            assert reset[field] == delta[field] == second[field]
        for field in ("cache_hits", "cache_misses", "cache_shared_run_bytes", "read_bytes", "storage_read_bytes", "read_seconds",
                      "h2d_cuda_seconds", "h2d_ops", "h2d_bytes", "h2d_batch_submissions"):
            assert reset[field] == 0
    finally:
        reader.close()


def test_resident_prefix_excludes_first_shard_from_stream(tmp_path, monkeypatch):
    _, first = _artifact(tmp_path, monkeypatch, "nvfp4", False, False)
    second = torch.nn.Module()
    second.local_num_heads, second.num_experts, second.local_flatten_num_experts = 1, 3, 3
    second.d_head, second.d_expert = 8, 16
    monkeypatch.setattr(packed, "iter_magi2_moe_layers", lambda _: [("first", first), ("second", second)])
    path = packed.save_magi2_nf4_packed_state(tmp_path / "pair", first)
    stores = packed.load_magi2_nf4_packed_state(
        path, first, blocksize=64, quant_format="nvfp4", rotation_selection="learned",
        range_read_backend="staged", resident_layer_count=1,
    )
    reader = stores["second"]._packed_range_reader.reader
    try:
        assert getattr(stores["first"], "_packed_range_reader", None) is None
        assert all(name.startswith("second:") for name in reader)
        assert torch.equal(stores["first"].W_gate_codes[1], reader.get_slice("second:W_gate_codes", 1))
    finally:
        reader.close()


@pytest.mark.parametrize("fmt,field", [("nf4", "W_gate_up_nf4"), ("nvfp4", "W_gate_codes")])
@pytest.mark.parametrize("damage", ["shape", "dtype"])
def test_streamed_layout_rejects_bad_headers(tmp_path, monkeypatch, fmt, field, damage):
    from safetensors.torch import load_file, save_file

    path, model = _artifact(tmp_path, monkeypatch, fmt, fmt == "nf4", False)
    shard = next(path.glob("*.safetensors"))
    tensors = {k: v.clone() for k, v in load_file(shard).items()}
    value = tensors[field]
    tensors[field] = value.float() if damage == "dtype" else value.reshape(3, -1)
    save_file(tensors, shard)
    with pytest.raises(packed.Magi2PackedExpertStateError, match="Invalid packed"):
        packed.load_magi2_nf4_packed_state(
            path, model, blocksize=64, quant_format=fmt, rotation_selection="learned", range_read_backend="staged",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA event timing")
def test_staged_cuda_copy_timer(tmp_path, monkeypatch):
    path, model = _artifact(tmp_path, monkeypatch, "nvfp4", False, False)
    store = packed.load_magi2_nf4_packed_state(
        path, model, blocksize=64, quant_format="nvfp4", rotation_selection="learned",
        range_read_backend="staged", stream_overlap_telemetry=True, stream_staging_bytes=65536,
    )["layer"]
    reader = store._packed_range_reader.reader
    try:
        monkeypatch.setattr(torch.cuda, "synchronize", Mock(side_effect=AssertionError))
        store._packed_range_reader.get_slices_to_device("W_gate_codes", [0, 1, 2], device=torch.device("cuda"))
        reader.flush_overlap_telemetry()
        assert reader.snapshot()["h2d_cuda_seconds"] > 0
        reader.reset_telemetry()
        assert reader.snapshot()["h2d_cuda_seconds"] == 0
    finally:
        reader.close()


@pytest.mark.parametrize("path", ["demand", "prefetch", "merged"])
def test_static_pin_cyclic_scan(monkeypatch, path):
    cache = PackedStreamHostCache(12, eviction_policy="static_pin", share_runs=True)
    offsets = (0, 1, 2) if path == "demand" else (0, 2)
    monkeypatch.setattr(torch.Tensor, "clone", Mock(side_effect=AssertionError("unexpected row copy")))
    for epoch in range(5):
        before = cache.snapshot()
        for start in range(0, 12, 3):
            rows = torch.arange(start, start + 3, dtype=torch.float32).reshape(3, 1)
            keys = tuple(("slice", "field", (start + i,)) for i in range(3))
            if path == "prefetch":
                if cache.get(keys[0]) is None:
                    assert cache.admit_speculative_run(keys, rows, requested_offsets=offsets) == (start == 0)
                continue
            result = cache.load_rows(
                {start + i: keys[i] for i in offsets}, 4, lambda _, batch=(start, rows): iter([batch])
            )
            for i in offsets:
                assert result[start + i].item() == start + i
                if start or not epoch:
                    assert result[start + i].data_ptr() == rows[i].data_ptr()
        delta = snapshot_delta(before, cache.snapshot())
        assert delta["cache_hits"] / (delta["cache_hits"] + delta["cache_misses"]) == (0.25 if epoch else 0)
        assert delta["cache_static_skips"] > 0
    cache.mark_vram_resident([("slice", "field", (0,))])
    cache.set_exclusive_vram(True)
    assert cache.mark_vram_resident([("slice", "field", (1,))]) == 0
    assert not cache.put(("slice", "field", (12,)), (torch.zeros(1),))
    snap = cache.snapshot()
    assert snap["cache_evictions"] == snap["cache_compacted_bytes"] == 0
    assert snap["cache_shared_run_bytes"] == snap["cache_resident_bytes"] == 12
    assert snap["cache_entries"] == snap["cache_shared_rows"] == 3
    cache.reset_telemetry()
    assert cache.snapshot()["cache_static_skips"] == 0
    assert cache.snapshot()["cache_entries"] == 3


@pytest.mark.parametrize("share", [True, False])
def test_static_pin_streamed_order(tmp_path, monkeypatch, share):
    _, first = _artifact(tmp_path, monkeypatch, "nvfp4", False, False)
    layers = []
    for name in ("layer.0", "layer.2", "layer.10"):
        layer = torch.nn.Module()
        layer.local_num_heads, layer.num_experts, layer.local_flatten_num_experts = 1, 3, 3
        layer.d_head, layer.d_expert = 8, 16
        layers.append((name, layer))
    monkeypatch.setattr(packed, "iter_magi2_moe_layers", lambda _: layers)
    path = packed.save_magi2_nf4_packed_state(tmp_path / "layers", first)
    stores = packed.load_magi2_nf4_packed_state(
        path, first, blocksize=64, quant_format="nvfp4", rotation_selection="learned",
        range_read_backend="staged", resident_layer_count=1, stream_cache_bytes=65536,
        stream_cache_eviction="static_pin", stream_cache_pin_layers=1, stream_share_host_runs=share,
    )
    reader = stores["layer.2"]._packed_range_reader.reader
    try:
        with monkeypatch.context() as guard:
            guard.setattr(torch.Tensor, "clone", Mock(side_effect=AssertionError("unexpected copy")))
            reader._host_expert_slice_tensors("layer.10:W_gate_codes", (0, 1))
        assert reader.snapshot()["cache_entries"] == 0
        assert reader.snapshot()["cache_static_skips"] > 0
        reader._host_expert_slice_tensors("layer.2:W_gate_codes", (0, 1))
        assert reader.snapshot()["cache_entries"] == 2
        reader.reset_telemetry()
        assert reader.snapshot()["cache_static_skips"] == 0
    finally:
        reader.close()


def test_static_pin_rejects_whole_run_with_one_slot_left(monkeypatch):
    cache = PackedStreamHostCache(8, eviction_policy="static_pin", share_runs=True)
    keys = tuple(("slice", "field", (i,)) for i in range(3))
    assert cache.put(keys[0], (torch.zeros(1),))
    rows = torch.ones(2, 1)
    monkeypatch.setattr(torch.Tensor, "clone", Mock(side_effect=AssertionError("unexpected copy")))
    views = cache.admit_run(keys[1:], rows, speculative=False, generation=cache.generation)
    assert views[0].data_ptr() == rows.data_ptr()
    assert cache.snapshot()["cache_entries"] == cache.snapshot()["cache_static_skips"] == 1
    assert cache.put(keys[1], (torch.ones(1),))
    assert not cache.put(keys[0], (torch.ones(1),))
    assert cache.get(keys[0])[0].item() == 0
    assert cache.snapshot()["cache_evictions"] == 0


def test_static_pin_config(tmp_path):
    from pathlib import Path
    from mirai.config.loader import load_config
    from mirai.config.schema import ConfigError, MemoryConfig

    source = Path(__file__).resolve().parents[1] / "configs/magi2_preview/inference_nf4_disk_stream_24gb_64gb_ram.toml"
    options = dict(packed_stream_cache_eviction="static_pin", packed_stream_cache_pin_layers=2,
                   packed_stream_cache_pinned_fraction=0.0, packed_stream_share_host_runs=True)
    lines = [line for line in source.read_text(encoding="utf8").splitlines()
             if line.partition("=")[0].strip() not in options]
    target = tmp_path / "static.toml"
    settings = "\n".join(f"{key} = {repr(value) if type(value) is str else str(value).lower()}"
                         for key, value in options.items())
    target.write_text("\n".join(lines).replace("[memory]", "[memory]\n" + settings), encoding="utf8")
    memory = load_config(target).memory
    for key, value in options.items():
        assert getattr(memory, key) == value
    with pytest.raises(ConfigError, match="pin_layers"):
        MemoryConfig(**{**options, "packed_stream_cache_pin_layers": -1})
    with pytest.raises(ConfigError, match="pinned_fraction"):
        MemoryConfig(packed_stream_cache_eviction="pinned_fraction", packed_stream_cache_gib=1)


@pytest.mark.parametrize("swaps,keep,expected,prefix,budget", [
    (0, True, 0, 0, 0.0), (2, True, 2, 1, 0.0), (0, False, 3, 0, 0.0), (0, True, 0, 0, 1.0),
])
def test_trainer_stream_disk_block_policy(tmp_path, monkeypatch, swaps, keep, expected, prefix, budget):
    from pathlib import Path
    from mirai.config.loader import load_config
    from mirai.core.builtins import register_builtin_components
    from mirai.core.training import trainer
    from mirai.core.training.residency.device_placement import configure_inference_weight_residency

    register_builtin_components()
    source = Path(__file__).resolve().parents[1] / "configs/magi2_preview/train_nf4_disk_stream_24gb_64gb_ram.toml"
    target = tmp_path / "policy.toml"
    target.write_text(source.read_text(encoding="utf8").replace(
        "[memory]", f"[memory]\nstream_disk_keep_blocks_resident = {str(keep).lower()}\n"
        f"packed_vram_resident_layers = {prefix}\npacked_vram_budget_gib = {budget}"
    ), encoding="utf8")
    cfg = load_config(target)
    cfg.training.blocks_to_swap = swaps
    cfg.inference.blocks_to_swap = 0
    cfg.logging.output_dir = str(tmp_path)
    model = torch.nn.Module()
    model.block = torch.nn.Module()
    model.block.layers = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(3))
    model.requires_grad_(False)
    arch = SimpleNamespace(moe_config=SimpleNamespace(num_experts=3, top_k=1))
    monkeypatch.setattr(trainer, "validate_native_backend_availability", lambda *a, **k: None)
    _, template = _artifact(tmp_path, monkeypatch, "nf4", False, False)
    for layer in model.block.layers:
        for field in ("local_num_heads", "num_experts", "local_flatten_num_experts", "d_head", "d_expert"):
            setattr(layer, field, getattr(template, field))
    monkeypatch.setattr(packed, "iter_magi2_moe_layers", lambda _: list(model.block.layers.named_children()))

    def build(pipe):
        pipe._expert_quantization_rotation = "learned"
        pipe._packed_expert_state_path = packed.save_magi2_nf4_packed_state(
            tmp_path / "experts", model, metadata={
                "model_variant": str(pipe.model_config.params.variant),
                "denoiser_subfolder": str(getattr(pipe.model_config.params, "denoiser_subfolder", "") or "transformer"),
            },
        )
        pipe._restore_packed_experts(model)
        return SimpleNamespace(arch_config=arch), model, None

    monkeypatch.setattr(Magi2PreviewPipeline, "_build_model", build)
    monkeypatch.setattr(Magi2PreviewPipeline, "set_adapter_config", lambda self, cfg: setattr(self, "_adapter_configured", True))
    monkeypatch.setattr("mirai.core.models.magi2_preview.grouped_moe.attach_grouped_moe_backend", lambda *_: 3)
    pipe = trainer.Trainer(cfg).pipeline
    assert pipe._stream_expert_artifact is True
    assert pipe._resolved_packed_vram_resident_layers == (3 if budget else prefix)
    if expected:
        assert pipe.get_block_swap_state()["blocks_to_swap"] == expected
        pipe.place_offloaded_modules(device="cpu", strategy="stream_disk")
    else:
        assert pipe._block_swap_manager is None
    strategy = configure_inference_weight_residency(pipe, config=cfg)
    if not keep:
        assert strategy is None
        assert pipe.get_block_swap_state()["blocks_to_swap"] == 3
        pipe._release_block_swap_binding()
        pipe.close_packed_streams()
        return
    assert strategy == "stream_disk"
    assert pipe._block_swap_manager is None and not pipe._block_hook_handles
    if not budget:
        assert pipe._expert_stores["2"]._packed_range_reader is not None
    assert pipe._stream_expert_artifact is True
    pipe.place_offloaded_modules(device="meta", strategy=strategy)
    assert all(layer.weight.device.type == "meta" for layer in model.block.layers)
    pipe.close_packed_streams()


@pytest.mark.parametrize("options", [
    {"packed_vram_resident_layers": -1}, {"packed_vram_resident_layers": True},
    {"packed_vram_budget_gib": -1}, {"packed_vram_budget_gib": float("nan")},
    {"packed_vram_resident_layers": 1, "packed_vram_budget_gib": 1.0},
    {"stream_disk_keep_blocks_resident": True}, {"stream_disk_keep_blocks_resident": 1},
])
def test_invalid_packed_residency_options(options):
    from mirai.config.schema import MemoryConfig

    with pytest.raises(ValueError, match="packed_vram|keep_blocks_resident"):
        MemoryConfig(**options)


@pytest.fixture
def packed_pipeline(tmp_path, monkeypatch):
    from copy import deepcopy

    _, template = _artifact(tmp_path, monkeypatch, "nvfp4", False, False)
    model = torch.nn.Module()
    model.block = torch.nn.Module()
    model.block.layers = torch.nn.ModuleList(deepcopy(template) for _ in range(7))
    monkeypatch.setattr(packed, "iter_magi2_moe_layers", lambda _: list(model.block.layers.named_children()))
    pipe = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = model
    pipe.model_config = SimpleNamespace(params=SimpleNamespace(variant="tiny"))
    pipe._packed_expert_state_path = packed.save_magi2_nf4_packed_state(
        tmp_path / "layers", model, metadata={"model_variant": "tiny", "denoiser_subfolder": "transformer"},
        storage_alignment_bytes=4096,
    )
    pipe._nf4_blocksize = 64
    pipe._frozen_weight_quantization = "nvfp4"
    pipe._expert_quantization_rotation = "learned"
    pipe._packed_stream_backend = "staged"
    pipe._stream_expert_artifact = True
    pipe._adapter_configured = True
    pipe._expert_stores = {}
    yield pipe
    pipe._release_block_swap_binding()
    pipe.close_packed_streams()


def test_nonpaged_construction_failure_closes_streams(monkeypatch):
    from mirai.config.schema import TrainingConfig
    from mirai.core.inference import session

    pipe = Mock()
    monkeypatch.setattr(session, "load_runtime_config", lambda *a, **kw: (TrainingConfig(), []))
    monkeypatch.setattr(session, "Trainer", lambda cfg: SimpleNamespace(pipeline=pipe))
    monkeypatch.setattr(session, "load_checkpoint", Mock(side_effect=RuntimeError("load failed")))
    with pytest.raises(RuntimeError, match="load failed"):
        InferenceSession.from_config("unused", checkpoint="unused")
    pipe.close_packed_streams.assert_called_once()
    pipe.release_inference_paged_experts.assert_not_called()


def test_trainer_closes_streams_without_paged_pool():
    from mirai.core.training.trainer import Trainer

    pipe = Mock()
    Trainer.close(SimpleNamespace(pipeline=pipe, _training_paged_pool=None))
    pipe.close_packed_streams.assert_called_once()


def test_staging_preserves_streamed_forward(packed_pipeline, monkeypatch):
    pipe = packed_pipeline
    pipe._restore_packed_experts(pipe.transformer)
    store = pipe._expert_stores["0"]
    view = store._packed_range_reader
    reader = view.reader
    close = Mock(wraps=reader.close)
    monkeypatch.setattr(reader, "close", close)
    session = InferenceSession(
        trainer=SimpleNamespace(pipeline=pipe), cfg=None, runtime_policy_notes=[],
        inference_mode="native", checkpoint="", adapter="", lora_scale=1, effective_scale=1,
        lora_format="auto", merge=False, residency_strategy="disabled",
    )

    def forward():
        x = torch.linspace(-1, 1, 24).reshape(3, 1, 8)
        gate, up, down = (
            store.materialize_segment(key, 0, 3, device=x.device, dtype=x.dtype)
            for key in ("W_gate", "W_up", "W_down")
        )
        return (torch.nn.functional.silu(x @ gate) * (x @ up)) @ down

    expected = forward()
    for _ in range(2):
        with session._stage_media_conditioning(None):
            assert store._packed_range_reader is view
        assert torch.equal(forward(), expected)
        pipe.release_base_transformer()
        session._base_placement_dirty = True
        session._ensure_base_placement()
        assert torch.equal(forward(), expected)
    close.assert_not_called()
    session.close()
    session.close()
    close.assert_called_once()
    assert store._packed_range_reader is None


def test_overlap_reset_and_interval_ratio(packed_pipeline, monkeypatch):
    pipe = packed_pipeline
    pipe._restore_packed_experts(pipe.transformer)
    reader = pipe._expert_stores["0"]._packed_range_reader.reader
    telemetry = PackedStreamOverlapTelemetry()
    monkeypatch.setattr(reader, "_overlap_telemetry", telemetry)
    flush = Mock(wraps=telemetry.flush)
    monkeypatch.setattr(telemetry, "flush", flush)
    telemetry._copy_seconds = 3.0
    reader.reset_telemetry()
    flush.assert_not_called()
    assert not any(k.startswith("overlap_") or k == "h2d_cuda_seconds" for k in reader._telemetry_start)
    telemetry.record_io_wait("a", elapsed_ms=4)
    before = reader.snapshot()
    assert before["h2d_cuda_seconds"] == 0
    assert before["overlap_stall_ratio"] == 1
    assert snapshot_delta(before, reader.snapshot())["overlap_stall_ratio"] == 0
    telemetry.record_io_wait("b", elapsed_ms=2)
    telemetry.record_block_compute("c", elapsed_ms=6)
    telemetry._copy_seconds = 0.25
    delta = snapshot_delta(before, reader.snapshot())
    assert delta["overlap_stall_ratio"] == 0.25
    assert delta["h2d_cuda_seconds"] == 0.25


def test_packed_prefix_forward_and_byte_budget(packed_pipeline, monkeypatch):
    from mirai.core.models.compressed_weights.packed import packed_stream

    pipe = packed_pipeline
    original = safetensors.safe_open
    mapping = Mock(wraps=packed_stream.StreamingPackedTensorMapping)
    monkeypatch.setattr(packed_stream, "StreamingPackedTensorMapping", mapping)
    payloads = set()

    class Spy:
        def __init__(self, path, **kwargs):
            self.path = path
            self.handle = original(path, **kwargs)

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def __getattr__(self, key):
            return getattr(self.handle, key)

        def get_tensor(self, key):
            if not key.startswith("learned_rotation_"):
                payloads.add(self.path)
            return self.handle.get_tensor(key)

    monkeypatch.setattr(safetensors, "safe_open", Spy)
    reference = None
    size = 0
    for explicit, budget_layers, byte_delta, expected in [
        (7, 0, 0, 7), (0, 0, 0, 0), (2, 0, 0, 2),
        (0, 2, 0, 2), (0, 2, -1, 1), (0, 7, 0, 7), (0, 1, -1, 0),
    ]:
        mapping.reset_mock()
        payloads.clear()
        pipe._packed_vram_resident_layers = explicit
        pipe._packed_vram_budget_gib = (budget_layers * size + byte_delta) / 2**30
        pipe._restore_packed_experts(pipe.transformer)
        assert pipe._resolved_packed_vram_resident_layers == expected
        assert len(payloads) == expected
        assert mapping.call_count == int(expected < 7)
        stores = pipe._expert_stores
        if not size:
            size = sum(t.numel() * t.element_size() for t in stores["0"].buffers())
        x = torch.linspace(-1, 1, 24).reshape(3, 1, 8)
        for index, store in enumerate(stores.values()):
            view = getattr(store, "_packed_range_reader", None)
            assert (view is None) == (index < expected)
            assert ("W_gate_codes" in store._buffers) == (index < expected)
            if view is not None:
                assert {int(k.split(":")[0]) for k in view.reader} == set(range(expected, 7))
            gate, up, down = (
                store.materialize_segment(key, 0, 3, device=x.device, dtype=x.dtype)
                for key in ("W_gate", "W_up", "W_down")
            )
            hidden = torch.nn.functional.silu(x @ gate) * (x @ up)
            x = torch.nn.functional.layer_norm(x + hidden @ down, (8,))
        if reference is None:
            reference = x
        assert torch.equal(reference, x)
        pipe.close_packed_streams()
    pipe._packed_vram_budget_gib = 0
    pipe._packed_vram_resident_layers = 8
    with pytest.raises(ValueError, match="resident expert layer count"):
        pipe._restore_packed_experts(pipe.transformer)


@pytest.mark.parametrize("options", [
    {"block_residency_priority": "routing_hot"}, {"block_swap_adaptive_budget": True}, {"blocks_to_swap": 6},
])
@pytest.mark.parametrize("load_first", [False, True])
def test_hybrid_prefix_swap_safety(packed_pipeline, tmp_path, options, load_first):
    pipe = packed_pipeline
    pipe._packed_vram_resident_layers = 2
    request = dict(strategy="stream_disk", blocks_to_swap=5, mode="sync", offload_dir=str(tmp_path))
    if load_first:
        pipe._restore_packed_experts(pipe.transformer)
        pipe.set_weight_residency_strategy(**request)
    else:
        pipe.set_weight_residency_strategy(**{**request, **options})
    with pytest.raises(ValueError, match="move pinned experts to CPU"):
        if load_first:
            pipe.set_weight_residency_strategy(**{**request, **options})
        else:
            pipe._restore_packed_experts(pipe.transformer)


@pytest.mark.parametrize("streaming", [False, True])
def test_resident_store_transfer_order(packed_pipeline, monkeypatch, streaming):
    import weakref

    pipe = packed_pipeline
    pipe._stream_expert_artifact = streaming
    pipe._packed_vram_resident_layers = 2 if streaming else 0
    pipe._restore_packed_experts(pipe.transformer)
    moves = []
    previous = []

    def move(module, *, device):
        assert device == "cuda"
        assert all(ref() is None for ref in previous)
        moves.append(module)
        previous[:] = [weakref.ref(t) for t in module.buffers()]
        module.to_empty(device="meta")

    for store in pipe._expert_stores.values():
        monkeypatch.setattr(store, "to", lambda *, device, module=store: move(module, device=device))
    monkeypatch.setattr(pipe.transformer, "to", lambda *, device: move(pipe.transformer, device=device))
    if streaming:
        pipe.set_weight_residency_strategy(
            strategy="stream_disk", blocks_to_swap=0, keep_blocks_resident=True, mode="sync",
        )
        pipe.place_offloaded_modules(device="cuda", strategy="stream_disk")
    else:
        pipe.place_resident_modules(device="cuda")
    assert moves == [*list(pipe._expert_stores.values())[:2 if streaming else 7], pipe.transformer]


@pytest.mark.parametrize("fmt,fused", [("nf4", False), ("nf4", True), ("nvfp4", True)])
def test_pingpong_learned_rotation(tmp_path, monkeypatch, fmt, fused):
    path, layer = _artifact(tmp_path, monkeypatch, fmt, fused, fmt == "nvfp4")
    model = torch.nn.Module()
    model.block = torch.nn.Module()
    model.block.layers = torch.nn.ModuleList([layer])
    options = dict(blocksize=64, quant_format=fmt, rotation_selection="learned")
    full = packed.load_magi2_nf4_packed_state(path, model, resident_layer_count=1, **options)["layer"]
    store = packed.load_magi2_nf4_packed_state(
        path, model, **options, resident_layer_count=0, pinned_host_layers=0,
        weight_residency_strategy="layer_pingpong", residency_device="cpu",
    )["layer"]
    c = model._mirai_layer_residency
    try:
        assert store.has_fused_gate_up == fused
        assert store.learned_rotation_fingerprint == full.learned_rotation_fingerprint
        assert store.rotation_mode == "learned"
        for name, value in full.named_buffers():
            if name.startswith("learned_rotation_"):
                assert torch.equal(getattr(store, name), value)
        with c.forward_layer(0):
            args = dict(device=torch.device("cpu"), dtype=torch.float32, group_ids=torch.tensor([2, 0, 1]))
            for key in ("W_gate", "W_up", "W_down"):
                assert torch.equal(store.materialize_segment(key, 0, 3, **args),
                                   full.materialize_segment(key, 0, 3, **args))
    finally:
        c.close()


@pytest.mark.parametrize("marker", [1, 2])
def test_unprofiled_replica(tmp_path, marker, monkeypatch):
    from contextlib import nullcontext
    from io import BytesIO
    import json
    from safetensors.torch import save_file
    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

    primary = tmp_path / "weights.safetensors"
    mirror = tmp_path / "mirror" / primary.name
    mirror.parent.mkdir()
    for path, value in ((primary, 1), (mirror, marker)):
        save_file({"w": torch.tensor([value])}, path)
    assert primary.stat().st_size == mirror.stat().st_size
    index = tmp_path / "model.index.json"
    index.write_text(json.dumps({
        "weight_map": {"w": primary.name},
        "shard_replicas": {primary.name: ["mirror/" + primary.name]},
    }))
    sources = {path: BytesIO(path.read_bytes()) for path in (primary, mirror)}
    monkeypatch.setattr(
        "mirai.core.models.compressed_weights.packed.packed_stream.PackedShardReader",
        sources.__getitem__,
    )
    warning = pytest.warns(RuntimeWarning, match="SHA256 mismatch") if marker != 1 else nullcontext()
    with warning, StreamingPackedTensorMapping(index) as reader:
        assert reader._replica_validation_bytes == 2 * primary.stat().st_size
        if marker != 1:
            assert not reader._replica_readers
            assert reader._replica_dispatcher is None
        else:
            assert reader._replica_dispatcher.plan is None
            # Simulate distinct SSDs on a single test volume.
            reader._shard_candidates[primary.name] = tuple(
                (dev, path, source) for dev, (_, path, source)
                in enumerate(reader._shard_candidates[primary.name])
            )
        with reader._select_shard_reader(primary.name, 4096) as busy:
            assert busy is sources[primary]
            with reader._select_shard_reader(primary.name, 8) as selected:
                assert selected is sources[mirror if marker == 1 else primary]
                assert selected.getvalue() == sources[primary].getvalue()


@pytest.mark.parametrize("run,protect", [(True, True), (False, True), (False, False)])
def test_lru_skips_active_rows_and_batches_slab_eviction(run, protect):
    cache = PackedStreamHostCache(20 if protect else 16, share_runs=True)
    active = ("s", "active", (0,))
    keys = tuple(("s", "inactive", (n,)) for n in range(4))
    incoming = tuple(("s", "new", (n,)) for n in range(3))
    if protect:
        assert cache.put(active, [torch.ones(1)])
    cache.admit_run(keys, torch.ones(4, 1), speculative=False, generation=cache.generation)
    cache._compact_slabs = Mock(wraps=cache._compact_slabs)
    with cache.protect_active_fields(["active"] if protect else []):
        if run:
            assert cache.admit_run(incoming, torch.ones(3, 1), speculative=True,
                                   generation=cache.generation, fallback=False) is not None
        else:
            assert cache.put(incoming[0], [torch.ones(3)], speculative=protect)
        assert cache.contains(active) == protect and cache.contains(keys[-1])
        cache._compact_slabs.assert_called_once()
        assert tuple(cache._compact_slabs.call_args.args[0]) == keys[:3]
        assert cache._compacted_bytes == 4


def test_lru_preserves_mixed_slab_with_active_survivor():
    cache = PackedStreamHostCache(12, share_runs=True)
    slab = (("s", "cold", (0,)), ("s", "active", (0,)))
    spare = ("s", "spare", (0,))
    cache.admit_run(slab, torch.ones(2, 1), speculative=False, generation=cache.generation)
    assert cache.put(spare, [torch.ones(1)])
    with cache.protect_active_fields(["active"]):
        assert not cache.put(("s", "too_big", (0,)), [torch.ones(2)], speculative=True)
        assert cache.contains(spare)
        assert cache.put(("s", "new", (0,)), [torch.ones(1)], speculative=True)
        assert not cache.contains(spare)
        assert all(cache._slabs[key] is slab for key in slab)
        assert cache._compacted_bytes == 0
