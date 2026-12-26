import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from mirai.core.models.vidu_s3 import checkpoints
from mirai.core.models.vidu_s3.backbone import ViduS3BackboneConfig, ViduS3MoEBackbone
from mirai.core.models.vidu_s3.pipeline import ViduS3Pipeline
from mirai.core.training.residency.block_swap import BlockSwapManager
from mirai.core.training.residency.device_placement import (
    configure_inference_weight_residency,
    resolve_inference_weight_residency,
)
from mirai.core.training.residency.tensor_residency import ImmutableModuleResidency


@pytest.fixture
def published_tp4(tmp_path):
    torch.manual_seed(303)
    config = ViduS3BackboneConfig(
        hidden_size=128,
        num_heads=4,
        head_dim=32,
        num_layers=2,
        dense_ffn_dim=256,
        num_experts=4,
        top_k=2,
        expert_hidden_dim=128,
        caption_dim=64,
        latent_channels=4,
        patch_size=(1, 2, 2),
        tp_size=4,
        gemm_backend="w4a8",
        sink_frames=1,
        cache_frames=3,
        router_hidden=32,
    )
    model = ViduS3MoEBackbone(config, dtype=torch.float32)
    root = tmp_path / "checkpoint"
    checkpoints.save_vidu_s3_checkpoint(model, root, sharded=False)
    (root / "model.safetensors").unlink()
    published = {}
    ranked = defaultdict(dict)
    for key, tensor in model.state_dict().items():
        source_key, rank = checkpoints.resolve_published_source_key(key)
        if rank is None:
            published[source_key] = tensor.contiguous()
        else:
            ranked[source_key][rank] = tensor
    for key, ranks in ranked.items():
        if key.endswith(".inv_smooth") and all(torch.equal(value, ranks[0]) for value in ranks.values()):
            published[key] = ranks[0].contiguous()
        else:
            published[key] = torch.stack([ranks[rank] for rank in range(4)])

    weight_map = {}
    items = list(published.items())
    for index in range(3):
        shard_name = f"model-{index}.safetensors"
        shard = dict(items[index::3])
        save_file(shard, str(root / shard_name))
        weight_map.update(dict.fromkeys(shard, shard_name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    return root


def _pipeline(root):
    return ViduS3Pipeline(
        dtype=torch.float32, family_params={"backbone_path": str(root), "gemm_backend": "w4a8"}
    )


@pytest.mark.parametrize("supply_offload_dir", [False, True])
def test_published_direct_shards_preserve_mmap_and_output(
    published_tp4, tmp_path, monkeypatch, supply_offload_dir
):
    original_open = checkpoints.safe_open
    opened = Counter()
    closed = Counter()
    source_tensors = {}

    def observe_open(path, **kwargs):
        name = Path(path).name

        class ObservedHandle:
            def __enter__(self):
                opened[name] += 1
                self.context = original_open(path, **kwargs)
                self.handle = self.context.__enter__()
                return self

            def __exit__(self, *exc):
                closed[name] += 1
                return self.context.__exit__(*exc)

            def get_tensor(self, key):
                tensor = self.handle.get_tensor(key)
                source_tensors[key] = tensor
                return tensor

        return ObservedHandle()

    direct_dir = tmp_path / "unused"
    pipeline = _pipeline(published_tp4)
    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "safe_open", observe_open)
        pipeline.set_weight_residency_strategy(
            strategy="stream_disk", blocks_to_swap=2, mode="sync",
            stream_disk_direct_shards=True,
        )
        if supply_offload_dir:
            pipeline.transformer = checkpoints.load_vidu_s3_backbone(
                published_tp4, gemm_backend="w4a8", dtype=torch.float32,
                stream_disk_dir=direct_dir, stream_disk_direct_shards=True,
            )
        else:
            pipeline.load_model()

    assert opened == closed == Counter({f"model-{i}.safetensors": 1 for i in range(3)})
    assert list(tmp_path.rglob("block_*.safetensors")) == []
    model = pipeline.transformer
    ranked_views = shared_views = 0
    with torch.no_grad():
        for key, bound in model.state_dict().items():
            published_key, rank = checkpoints.resolve_published_source_key(key)
            if rank is None:
                continue
            source = source_tensors[published_key]
            if source.ndim == bound.ndim + 1:
                assert bound.data_ptr() == source[rank].data_ptr()
                ranked_views += 1
            else:
                assert published_key.endswith(".inv_smooth")
                assert bound.data_ptr() == source.data_ptr()
                shared_views += 1
            assert bound.is_contiguous()
    assert ranked_views > 0 and shared_views >= 4
    source_tensors.clear()

    pipeline.place_offloaded_modules(device="cpu", strategy="stream_disk")
    assert pipeline.get_block_swap_state()["stream_disk_direct_shards"] is True
    assert all(
        unit.pinned_bytes == unit.backing_store_bytes == 0
        for unit in pipeline._block_swap_manager._units.values()
    )
    assert list(tmp_path.rglob("block_*.safetensors")) == []

    baseline = checkpoints.load_vidu_s3_backbone(published_tp4, gemm_backend="w4a8", dtype=torch.float32)
    legacy = _pipeline(published_tp4)
    with pytest.raises(ValueError, match="requires an explicit offload_dir"):
        legacy.set_weight_residency_strategy(strategy="stream_disk", blocks_to_swap=2)
    legacy_dir = tmp_path / "legacy"
    legacy.set_weight_residency_strategy(
        strategy="stream_disk", blocks_to_swap=2, mode="sync", offload_dir=str(legacy_dir),
        stream_disk_direct_shards=False,
    )
    legacy.load_model()
    legacy.place_offloaded_modules(device="cpu", strategy="stream_disk")
    assert sorted(p.name for p in tmp_path.rglob("block_*.safetensors")) == [
        "block_0000.safetensors", "block_0001.safetensors"
    ]

    source = torch.randn(1, 4, 2, 4, 4)
    refs = (torch.randn(1, 4, 1, 4, 4),)
    caption = torch.randn(1, 2, 64)

    def run(backbone):
        return backbone.generate_editing_chunks(
            source, refs, caption, generator=torch.Generator().manual_seed(11)
        )

    expected = run(baseline)
    assert (run(model) - expected).abs().max().item() == 0.0
    assert (run(legacy.transformer) - expected).abs().max().item() == 0.0
    pipeline.flush_runtime_offloads()
    assert (run(model) - expected).abs().max().item() == 0.0


@pytest.mark.parametrize("transport", ["sync", "stream"])
def test_direct_residency_transfers_each_mmap_view_once(tmp_path, monkeypatch, transport):
    path = tmp_path / "weights.safetensors"
    save_file({"weight": torch.arange(16).reshape(4, 4)}, str(path))
    with checkpoints.safe_open(str(path), framework="pt", device="cpu") as handle:
        source = handle.get_tensor("weight")
    module = torch.nn.Module()
    module.register_buffer("left", source[1])
    module.register_buffer("alias", source[1])
    module.register_buffer("right", source[2])
    original_to = torch.Tensor.to
    transfers = []

    def copy_tensor(tensor):
        transfers.append(tensor.data_ptr())
        return original_to(tensor, device="cpu", copy=True)

    unit = ImmutableModuleResidency(
        module,
        disk_path=tmp_path / "block_0000.safetensors",
        direct_mmap=True,
    )
    pointers = [source[1].data_ptr(), source[1].data_ptr(), source[2].data_ptr()]
    assert [slot.cpu_tensor.data_ptr() for slot in unit._slots] == pointers
    assert unit.pinned_bytes == unit.backing_store_bytes == 0
    assert not list(tmp_path.glob("block_*.safetensors"))

    def copying_to(tensor, *args, **kwargs):
        assert kwargs["non_blocking"] == (transport != "sync")
        return copy_tensor(tensor)

    monkeypatch.setattr(torch.Tensor, "to", copying_to)
    if transport == "sync":
        unit.load("cpu")
    else:
        stream = object()
        recorded = []
        event = SimpleNamespace(record=recorded.append)
        monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
        monkeypatch.setattr(torch.cuda, "Event", lambda: event)
        assert unit.load("cuda", stream=stream) is event
        assert recorded == [stream]
    assert transfers == [pointers[0], pointers[2]]
    assert module.left.data_ptr() == module.alias.data_ptr() != pointers[0]
    unit.offload()
    assert [value.data_ptr() for value in module.buffers()] == pointers


@pytest.mark.parametrize("disk", [False, True])
def test_staged_tp4_aliases_survive_swap_and_checkpoint(tmp_path, monkeypatch, disk):
    from safetensors.torch import load_file

    from mirai.core.models.vidu_s3 import ops
    from mirai.core.persistence.checkpoints import load_checkpoint, save_checkpoint

    module = ops.TP4EmulatedW4A8Linear(128, 16)
    base = torch.arange(256, dtype=torch.float32)
    module.frozen = torch.nn.Parameter(base[128:], requires_grad=False)
    module.tied = module.frozen
    for shard in module.shards:
        shard.inv_smooth = base[:128]
    for name, view in (
        ("offset", base[1:129]), ("matrix", base[:128].view(8, 16)),
        ("stride", base[::2]), ("bits", base[:128].view(torch.int32)),
    ):
        module.register_buffer(name, view)
    expected = {key: value.clone() for key, value in module.state_dict().items()}
    path = tmp_path / "weights.safetensors" if disk else None
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor.clone())
    monkeypatch.setattr(ops, "_triton_enabled", lambda *_: True)

    def check():
        assert module.frozen.data_ptr() == module.tied.data_ptr()
        smooth = [shard.inv_smooth for shard in module.shards]
        assert len({value.data_ptr() for value in smooth}) == 1
        with monkeypatch.context() as guard:
            guard.setattr(torch, "equal", lambda *_: pytest.fail("lost exact alias"))
            assert ops._tensors_share_values(smooth, module, "_shared_inv_smooth_cache")
            assert module._can_merge_tp4_triton(torch.ones(1, 128), True)
        torch.testing.assert_close(module.state_dict(), expected, rtol=0, atol=0)

    unit = ImmutableModuleResidency(module, disk_path=path, direct_mmap=False)
    check()
    if disk:
        saved = load_file(str(path))
        assert len(saved) == len(expected)
        for index, value in enumerate(expected.values()):
            torch.testing.assert_close(saved[f"tensor_{index:06d}"], value, rtol=0, atol=0)
        unit._bind_disk_backing()
        check()
    stream = object()
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda: SimpleNamespace(record=lambda _: None))
    for _ in range(2):
        with monkeypatch.context() as guard:
            guard.setattr(torch.Tensor, "to", lambda tensor, **kw: tensor.clone())
            unit.load("cuda", stream=stream)
        assert len(unit._device_tensors) == len(expected) - 4
        check()
        unit.offload()
        check()
    for threshold in (1, 10**9):
        file = tmp_path / f"model-{threshold}.pt"
        save_checkpoint(file, {"model": dict(module.state_dict())}, shard_threshold_bytes=threshold)
        torch.testing.assert_close(load_checkpoint(file)["model"], expected, rtol=0, atol=0)


def _config(strategy, direct_shards):
    return SimpleNamespace(
        inference=SimpleNamespace(blocks_to_swap=2),
        memory=SimpleNamespace(
            weight_residency_strategy=strategy, stream_disk_direct_shards=direct_shards,
        ),
        logging=SimpleNamespace(output_dir="output"),
    )


@pytest.mark.parametrize("strategy", ["disabled", "block_swap"])
def test_direct_shards_requires_stream_disk(strategy):
    with pytest.raises(ValueError, match="requires strategy='stream_disk'"):
        _pipeline(".").set_weight_residency_strategy(
            strategy=strategy, blocks_to_swap=2, stream_disk_direct_shards=True,
        )
    with pytest.raises(ValueError, match="requires memory.weight_residency_strategy='stream_disk'"):
        resolve_inference_weight_residency(_config(strategy, True))


def test_inference_direct_shards_only_passes_keyword_when_enabled():
    class LegacyPipeline:
        def supports_weight_residency_strategy(self):
            return True

        def set_weight_residency_strategy(
            self, *, strategy, blocks_to_swap, mode, block_swap_backward, offload_dir,
            block_residency_planner, block_swap_prefetch_depth, block_residency_priority,
            block_swap_transfer_strategy, execution_mode,
        ):
            self.offload_dir = offload_dir

    pipeline = LegacyPipeline()
    assert configure_inference_weight_residency(pipeline, config=_config("stream_disk", False)) == "stream_disk"
    assert pipeline.offload_dir == "output/weight_stream"
    config = _config("stream_disk", True)
    assert resolve_inference_weight_residency(config).offload_dir == ""
    with pytest.raises(ValueError, match="pipeline does not support memory.stream_disk_direct_shards"):
        configure_inference_weight_residency(pipeline, config=config)
    direct_pipeline = _pipeline(".")
    assert "stream_disk_direct_shards" not in direct_pipeline.get_block_swap_state()
    assert configure_inference_weight_residency(direct_pipeline, config=config) == "stream_disk"
    assert direct_pipeline.get_block_swap_state()["stream_disk_direct_shards"] is True

    class KwargsStubPipeline:
        def supports_weight_residency_strategy(self):
            return True

        def set_weight_residency_strategy(self, **kwargs):
            self.kwargs = kwargs

    with pytest.raises(ValueError, match="pipeline does not support memory.stream_disk_direct_shards"):
        configure_inference_weight_residency(KwargsStubPipeline(), config=config)

    with pytest.raises(ValueError, match="requires asynchronous RAM-backed block swap"):
        BlockSwapManager(
            total_blocks=2,
            blocks_to_swap=1,
            mode="async",
            block_swap_transfer_strategy="routed_experts",
            stream_disk_direct_shards=True,
        )

    for strategy in ("pinned_staging", "flat_ring"):
        mgr = BlockSwapManager(
            total_blocks=2,
            blocks_to_swap=1,
            mode="async",
            block_swap_transfer_strategy=strategy,
            stream_disk_direct_shards=True,
        )
        assert mgr.blocks_to_swap == 1
        assert mgr._stream_disk_direct_shards is True

    linear = torch.nn.Linear(4, 2, bias=False)
    sharded = torch.zeros(2, 2, 2, dtype=linear.weight.dtype)
    with pytest.raises(checkpoints.ViduS3CheckpointError, match="without copying"):
        checkpoints._validate_and_assign_state(
            linear,
            {"weight": sharded},
            allow_tp_deshard=True,
            preserve_mmap=True,
        )


def test_direct_mmap_coalesced_pinned_staging_and_flat_ring_preserve_views(tmp_path, monkeypatch):
    from mirai.core.training.residency.h2d_ring_residency import FlatRingResidencyPool
    from mirai.core.training.residency.tensor_residency import PinnedHostStagingPool

    path = tmp_path / "weights.safetensors"
    save_file(
        {
            "w0": torch.arange(16, dtype=torch.float32).reshape(4, 4),
            "w1": torch.arange(16, 32, dtype=torch.float32).reshape(4, 4),
        },
        str(path),
    )
    with checkpoints.safe_open(str(path), framework="pt", device="cpu") as handle:
        w0 = handle.get_tensor("w0")
        w1 = handle.get_tensor("w1")

    module = torch.nn.Module()
    module.register_buffer("a", w0[0])
    module.register_buffer("a_alias", w0[0])
    module.register_buffer("b", w1[1])
    orig_ptrs = [w0[0].data_ptr(), w0[0].data_ptr(), w1[1].data_ptr()]

    # Mock CUDA primitives so coalesced pinned staging runs deterministically on CPU.
    real_empty = torch.empty

    def cpu_empty(*size, **kwargs):
        kwargs.pop("pin_memory", None)
        kwargs["device"] = "cpu"
        return real_empty(*size, **kwargs)

    recorded_events = []

    class _FakeEvent:
        def record(self, stream):
            recorded_events.append(stream)

        def synchronize(self):
            return None

    class _FakeStream:
        def wait_event(self, _ev):
            return None

        def synchronize(self):
            return None

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: _FakeStream())

    pool = PinnedHostStagingPool(4096, slots=2)
    try:
        unit = ImmutableModuleResidency(
            module,
            direct_mmap=True,
            staging_pool=pool,
        )
        assert unit.pinned_bytes == 0
        assert unit.backing_store_bytes == 0
        assert [slot.cpu_tensor.data_ptr() for slot in unit._slots] == orig_ptrs

        fake_stream = _FakeStream()
        ev = unit.load("cuda", stream=fake_stream)
        assert isinstance(ev, _FakeEvent)
        # All buffers live in one coalesced flat buffer and share alias storage.
        assert module.a.data_ptr() == module.a_alias.data_ptr() != orig_ptrs[0]
        torch.testing.assert_close(module.a, w0[0])
        torch.testing.assert_close(module.b, w1[1])
        # Coalesced transfer packs all tensors into 1 chunk transfer + 1 load completion event.
        assert len(recorded_events) == 2

        unit.offload()
        assert [buf.data_ptr() for buf in module.buffers()] == orig_ptrs

        # Verify FlatRingResidencyPool with direct_mmap + staging_pool.
        recorded_events.clear()
        ring = FlatRingResidencyPool(
            [module],
            ring_size=2,
            pin_budget_bytes=0,
            direct_mmap=True,
            staging_pool=pool,
        )
        assert ring.pinned_bytes == 0
        ring_unit = ring.units[0]
        ring_ev = ring_unit.load("cuda", stream=fake_stream)
        assert isinstance(ring_ev, _FakeEvent)
        assert module.a.data_ptr() == module.a_alias.data_ptr() != orig_ptrs[0]
        torch.testing.assert_close(module.a, w0[0])
        torch.testing.assert_close(module.b, w1[1])
        ring_unit.offload()
        assert [buf.data_ptr() for buf in module.buffers()] == orig_ptrs
    finally:
        pool.close()


def test_stream_disk_rejects_same_shape_checkpoint_revision(published_tp4, tmp_path):
    cache = tmp_path / "blocks"

    def load():
        return checkpoints.load_vidu_s3_backbone(
            published_tp4, gemm_backend="w4a8", dtype=torch.float32, stream_disk_dir=cache
        )

    model = load()
    key = next(k for k, v in model.state_dict().items()
               if k.startswith("vidu_blocks.0.") and v.is_floating_point()
               and checkpoints.resolve_published_source_key(k) == (k, None))
    del model
    spec = checkpoints.inspect_vidu_s3_checkpoint(published_tp4)
    path = published_tp4 / spec.weight_map[key]
    tensors = {k: v.clone() for k, v in checkpoints.load_file(str(path)).items()}
    tensors[key].add_(1)
    save_file(tensors, str(path))
    torch.testing.assert_close(load().state_dict()[key], tensors[key])


def test_bound_direct_shard_preview_runtime_preserves_backing_and_rejects_zero_swap(
    published_tp4, tmp_path
) -> None:
    from mirai.core.training.preview.preview_runtime import (
        begin_preview_runtime,
        restore_preview_runtime,
    )

    pipeline = _pipeline(published_tp4)
    pipeline.set_weight_residency_strategy(
        strategy="stream_disk",
        blocks_to_swap=0,
        mode="sync",
        block_swap_backward=True,
        stream_disk_direct_shards=True,
    )
    pipeline.load_model()
    pipeline.place_offloaded_modules(device="cpu", strategy="stream_disk")
    manager_before = pipeline._block_swap_manager
    assert manager_before is not None

    initial_state = pipeline.get_block_swap_state()
    assert initial_state["enabled"] is True
    assert initial_state["active"] is True
    assert initial_state["blocks_to_swap"] == 2
    assert initial_state["stream_disk_direct_shards"] is True

    block_ptrs_before = {
        name: tensor.data_ptr()
        for name, tensor in pipeline.transformer.state_dict().items()
        if name.startswith("vidu_blocks.")
    }
    assert block_ptrs_before

    # Disabling swap completely would move weights off direct-shard mmap masters.
    with pytest.raises(ValueError, match="stream_disk_direct_shards"):
        begin_preview_runtime(
            pipeline=pipeline,
            sample_blocks_to_swap=0,
            training_blocks_to_swap=0,
            block_swap_mode="sync",
            block_swap_backward=True,
        )
    assert pipeline._block_swap_manager is manager_before
    assert pipeline.get_block_swap_state()["blocks_to_swap"] == 2
    assert {
        name: tensor.data_ptr()
        for name, tensor in pipeline.transformer.state_dict().items()
        if name.startswith("vidu_blocks.")
    } == block_ptrs_before

    # Reducing swap count from resolved all-blocks (2) to 1 preserves mmap backing.
    ctx = begin_preview_runtime(
        pipeline=pipeline,
        sample_blocks_to_swap=1,
        training_blocks_to_swap=0,
        block_swap_mode="sync",
        block_swap_backward=True,
    )
    assert ctx.block_swap_overridden is True
    preview_state = pipeline.get_block_swap_state()
    assert preview_state["active"] is True
    assert preview_state["blocks_to_swap"] == 1
    assert preview_state["stream_disk_direct_shards"] is True

    restore_preview_runtime(ctx)
    restored_state = pipeline.get_block_swap_state()
    assert restored_state["active"] is True
    assert restored_state["blocks_to_swap"] == 2
    assert restored_state["stream_disk_direct_shards"] is True
    assert {
        name: tensor.data_ptr()
        for name, tensor in pipeline.transformer.state_dict().items()
        if name.startswith("vidu_blocks.")
    } == block_ptrs_before
    assert all(
        unit.pinned_bytes == unit.backing_store_bytes == 0
        for unit in pipeline._block_swap_manager._units.values()
    )
    assert list(tmp_path.rglob("block_*.safetensors")) == []
