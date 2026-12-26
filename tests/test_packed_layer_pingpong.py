"""CPU coverage of packed whole-layer streaming and autograd lifetimes."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mirai.config.loader import load_config
from mirai.core.models.compressed_weights.packed.layer_residency import LayerLayout, PackedLayerPingPongResidency
from mirai.core.models.magi2_preview import packed_experts as packed
from mirai.core.models.magi2_preview import quantized_experts as experts
from mirai.core.models.magi2_preview.grouped_moe import _QuantizedGroupedExpertLinear
from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline


def test_slab_layout():
    fields = {str(dtype): torch.arange(24, dtype=torch.uint8).view(dtype)
              for dtype in (torch.uint8, torch.float8_e4m3fn, torch.float32, torch.bfloat16)}
    layout = LayerLayout.from_tensors(fields)
    assert layout.total_bytes == 1024
    controller = PackedLayerPingPongResidency(layout, "cpu")
    controller.register_layer(0, fields)
    with controller.forward_layer(0):
        for name, value in fields.items():
            assert layout.fields[name].offset % 256 == 0
            actual = controller.active_field(0, name)
            assert actual.dtype == value.dtype
            assert torch.equal(actual.view(torch.uint8), value.view(torch.uint8))
    with pytest.raises(ValueError, match="non-uniform"):
        controller.register_layer(1, {"x": torch.zeros(1)})


def test_lease_generation_and_abort():
    fields = {"w": torch.ones(3)}
    c = PackedLayerPingPongResidency(LayerLayout.from_tensors(fields), "cpu")
    c.register_layer(1, fields)
    first = c.begin_forward(1)
    with pytest.raises(RuntimeError):
        c.active_field(0, "w")
    c.end_forward(first)
    with pytest.raises(RuntimeError):
        c.end_forward(first)
    second = c.begin_forward(1)
    with pytest.raises(RuntimeError):
        c.end_forward(first)
    c.slots[second.slot_id].generation += 1
    with pytest.raises(RuntimeError):
        c.active_field(1, "w")
    c.abort()
    with pytest.raises(RuntimeError, match="poisoned"):
        c.begin_backward(1)
    c.reset()
    with pytest.raises(ValueError, match="failure"), c.forward_layer(1):
        raise ValueError("failure")
    assert c.snapshot()["poisoned"]
    c.reset()
    c.begin_backward(1)
    c.end_backward(1)
    with pytest.raises(RuntimeError):
        c.end_backward(1)
    c.close()
    assert not c.slots and not c.host_slabs
    with pytest.raises(RuntimeError):
        c.begin_forward(1)


class _Layer(nn.Module):
    def __init__(self, native=False):
        super().__init__()
        self.moe = nn.Module()
        self.moe.local_num_heads = 1
        self.moe.num_experts = self.moe.local_flatten_num_experts = 2
        self.moe.d_head = self.moe.d_expert = 16
        store = experts.Magi2PackedExpertStore(num_groups=2, quant_format="nvfp4", native_nvfp4_layout=native)
        for key in ("W_gate", "W_up", "W_down"):
            store.quantize_dense(key, torch.randn(2, 16, 16) / 5)
        setattr(self.moe, packed.MAGI2_NF4_STORE_ATTR, store)
        self.a = nn.Parameter(torch.randn(16, 2) / 5)
        self.b = nn.Parameter(torch.randn(2, 16) / 5)
        self.started = self.finished = 0

    def forward(self, x, *args):
        self.started += 1
        store = experts.magi2_expert_store(self.moe)
        x = x.float()
        offsets = torch.tensor([x.shape[1], 2 * x.shape[1]], dtype=torch.int32)
        projected = _QuantizedGroupedExpertLinear.apply(
            x.flatten(0, 1), offsets, store, "W_gate", "bmm", "bmm",
        )
        if hasattr(self, "attention"):
            x = x + self.attention.linear_qkv(x.flatten(0, 1).bfloat16())[:, :16].view_as(x)
        result = (projected.view_as(x) + x @ self.a @ self.b).tanh()
        self.finished += 1
        return result


def _model(tmp_path, monkeypatch, count=5, native=False):
    torch.manual_seed(7)
    model = nn.Module()
    block = model.block = nn.Module()
    block.layers = nn.ModuleList(_Layer(native) for _ in range(count))
    block.gradient_checkpointing = True
    block.checkpoint_route_replay = False
    monkeypatch.setattr(packed, "iter_magi2_moe_layers",
                        lambda m: [(str(i), layer.moe) for i, layer in enumerate(m.block.layers)])
    path = packed.save_magi2_nf4_packed_state(tmp_path / "nvfp4", model)
    return model, path


_DISPATCH = SimpleNamespace(_permute=lambda x: x, _inv_permute=lambda x: x)


def _load(model, path):
    stores = packed.load_magi2_nf4_packed_state(
        path, model, blocksize=64, quant_format="nvfp4", resident_layer_count=1,
        weight_residency_strategy="layer_pingpong", residency_device="cpu",
    )
    assert stores["0"].payload_bytes() > 0
    assert stores["1"].payload_bytes() == 0 and not list(stores["1"].buffers())
    assert not stores["1"].resident_graph_weights("cpu")
    with pytest.raises(RuntimeError):
        stores["1"].materialize_segment("W_gate", 0, 2, device="cpu", dtype=torch.float32)
    return model._mirai_layer_residency


@pytest.mark.parametrize("requires_grad", [True, False])
def test_checkpoint_parity(tmp_path, monkeypatch, requires_grad):
    model, path = _model(tmp_path, monkeypatch)
    # Keep the resident prefix frozen so the first dynamic input really has no edge.
    model.block.layers[0].requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    x = torch.randn(2, 3, 16, requires_grad=requires_grad)
    expected = x.bfloat16()
    for layer in model.block.layers:
        expected = layer(expected)
    loss = expected.square().sum()
    loss.backward()
    grads = [p.grad.clone() for p in params]
    dx = x.grad
    model.zero_grad(set_to_none=True)
    x.grad = None
    controller = _load(model, path)
    actual = model.block(x, None, None, _DISPATCH, None)
    actual_loss = actual.square().sum()
    assert torch.equal(expected, actual) and torch.equal(actual_loss, loss)
    assert controller.snapshot()["h2d_submissions"] == 4
    calls = []
    submit = controller.submit

    def track(slot, layer_id):
        calls.append(layer_id)
        submit(slot, layer_id)

    monkeypatch.setattr(controller, "submit", track)
    actual_loss.backward()
    # Both tail layers are still in the two slots at the turnaround.
    assert calls == [2, 1]
    assert torch.equal(dx, x.grad) if requires_grad else x.grad is None
    for p, grad in zip(params, grads, strict=True):
        assert torch.equal(p.grad, grad)
    for layer in model.block.layers[1:]:
        # Non-reentrant early stop interrupts the second checkpoint call.
        assert (layer.started, layer.finished) == (3, 2)
    pipe = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    pipe._mirai_layer_residency = controller
    stats = pipe.packed_stream_telemetry()
    assert stats["h2d_submissions"] <= 7 and stats["layer_hits"] >= 1
    assert stats["active_layer_id"] is None and not stats["poisoned"]
    pipe.reset_packed_stream_telemetry()
    with torch.no_grad():
        assert torch.equal(model.block(x, None, None, _DISPATCH, None), expected)
    assert controller.snapshot()["h2d_submissions"] <= 4
    pipe.close_packed_streams()
    assert controller.snapshot()["vram_slot_bytes"] == 0 and not controller.host_slabs


def test_uncheckpointed_backward(tmp_path, monkeypatch):
    model, path = _model(tmp_path, monkeypatch)
    model.block.gradient_checkpointing = False
    controller = _load(model, path)
    model.block(torch.ones(2, 1, 16), None, None, _DISPATCH, None).sum().backward()
    assert controller.active is None
    assert controller.snapshot()["h2d_submissions"] == 6


def test_retain_graph(tmp_path, monkeypatch):
    model, path = _model(tmp_path, monkeypatch)
    _load(model, path)
    y = model.block(torch.ones(2, 1, 16), None, None, _DISPATCH, None)
    with pytest.raises(RuntimeError, match="retain_graph"):
        y.sum().backward(retain_graph=True)


def test_config(tmp_path):
    path = Path(__file__).parents[1] / "configs/magi2_preview/train_nvfp4_pingpong_32gb_96gb_ram.toml"
    config = load_config(path)
    assert config.memory.weight_residency_strategy == "layer_pingpong"
    assert config.memory.packed_vram_resident_layers == 7
    assert config.memory.non_expert_quantization == "none"
    window = tmp_path / "window.toml"
    window.write_text(path.read_text().replace(
        "[training]", '[training]\ngrad_accum_schedule = "layerwise"\ngradient_accumulation = 2\nlayerwise_microbatch_window = 2',
    ))
    assert load_config(window).training.layerwise_microbatch_window == 2
    assert config.optimizer.type == "adamw_8bit_sr"
    invalid = tmp_path / "invalid.toml"
    invalid.write_text(path.read_text().replace("blocks_to_swap = 0", "blocks_to_swap = 2"))
    with pytest.raises(ValueError, match="layer_pingpong"):
        load_config(invalid)
    for name, value in (("packed_pinned_host_layers", -1), ("packed_host_ring_slots", 0)):
        invalid.write_text(path.read_text().replace("[memory]", f"[memory]\n{name} = {value}"))
        with pytest.raises(ValueError, match=name):
            load_config(invalid)


@pytest.mark.parametrize("host,slots", [(None, 2), (3, 2), (1, 2), (0, 1)])
def test_disk_checkpoint_parity(tmp_path, monkeypatch, host, slots):
    model, path = _model(tmp_path, monkeypatch, count=4)
    options = dict(blocksize=64, quant_format="nvfp4")
    packed.load_magi2_nf4_packed_state(path, model, resident_layer_count=4, **options)
    x = torch.randn(2, 3, 16, requires_grad=True)
    inputs = (x, *model.parameters())
    expected = x.bfloat16()
    for layer in model.block.layers:
        expected = layer(expected)
    grads = torch.autograd.grad(expected.square().sum(), inputs)
    packed.load_magi2_nf4_packed_state(
        path, model, **options, resident_layer_count=1, pinned_host_layers=host,
        host_ring_slots=slots, weight_residency_strategy="layer_pingpong", residency_device="cpu",
    )
    c = model._mirai_layer_residency
    tail = 0 if host is None else 3 - host
    buffers = [s.flat.data_ptr() for s in c.disk.slots] if c.disk else []
    try:
        for step in range(2):
            c.reset_telemetry()
            actual = model.block(x, None, None, _DISPATCH, None)
            assert torch.equal(actual, expected)
            result = torch.autograd.grad(actual.square().sum(), inputs)
            assert all(torch.equal(a, b) for a, b in zip(grads, result, strict=True))
            stats = c.telemetry_snapshot()
            assert stats["disk_tail_layers"] == tail
            assert stats["host_ring_slots"] == (slots if tail else 0)
            assert len(c.host_slabs) == 3 - tail
            assert sum(s.numel() for s in c.host_slabs.values()) + stats["host_ring_bytes"] <= (
                3 - tail + slots) * c.layout.total_bytes
            assert stats["nvme_wait_seconds"] >= 0
            assert stats["nvme_bytes"] == stats["nvme_submissions"] * sum(
                field.nbytes for field in c.layout.fields.values())
            if tail:
                assert buffers == [s.flat.data_ptr() for s in c.disk.slots]
                assert stats["nvme_submissions"] == {2: (2, 0), 3: (4, 2)}[tail][step]
            else:
                assert stats["nvme_submissions"] == 0
        workers = list(c.disk.pool._threads) if tail else []
    finally:
        c.close()
    assert not c.host_slabs and not c.slots and not c.snapshot()["host_ring_bytes"]
    assert all(not thread.is_alive() for thread in workers)


@pytest.mark.parametrize("native", [False, True])
def test_nvfp4_fused_swiglu(tmp_path, monkeypatch, native):
    from mirai.core.models.compressed_weights.quantization.packed_autograd import packed_grouped_swiglu

    model, _ = _model(tmp_path, monkeypatch, count=1, native=native)
    x = torch.randn(5, 16, requires_grad=True)
    ends = torch.tensor([2, 5], dtype=torch.int32)

    def evaluate(store):
        def project(values, key, *, transposed):
            return store.fused_packed_projection(
                key, 0, 2, values, ends, max_group_rows=3, transposed=transposed, allow_cpu_reference=True,
            )

        y = packed_grouped_swiglu(x, ends, project, gate_up_key="W_gate_up" if store.has_fused_gate_up else None)
        return y, torch.autograd.grad(y.square().sum(), x)[0]

    def graph_reference(store):
        from mirai.core.models.magi2_preview.packed_mlp_graph import _PackedField, _execute_packed_mlp

        keys = ("W_gate_up", "W_down") if store.has_fused_gate_up else ("W_gate", "W_up", "W_down")
        fields, payload = [], []
        for key in keys:
            for name in store._buffer_names(key):
                value = getattr(store, name)
                fields.append(_PackedField(key, name, tuple(value.shape), value.dtype, value.nbytes))
                payload.append(value)
        return _execute_packed_mlp(store, SimpleNamespace(fields=fields), tuple(payload), x, ends, "torch",
                                   allow_cpu_reference=True)

    source = experts.magi2_expert_store(model.block.layers[0].moe)
    expected = evaluate(source)
    graph = graph_reference(source)
    path = packed.save_magi2_nf4_packed_state(tmp_path / "fused", model, fuse_gate_up=True)
    opts = dict(quant_format="nvfp4", blocksize=64, require_native_nvfp4_layout=native)
    full = packed.load_magi2_nf4_packed_state(path, model, resident_layer_count=1, **opts)["0"]
    assert full.has_fused_gate_up
    torch.testing.assert_close(evaluate(full), expected)
    torch.testing.assert_close(graph_reference(full), graph)
    dynamic = packed.load_magi2_nf4_packed_state(
        path, model, resident_layer_count=0, pinned_host_layers=0, **opts,
        weight_residency_strategy="layer_pingpong", residency_device="cpu",
    )["0"]
    c = model._mirai_layer_residency
    try:
        with c.forward_layer(0):
            torch.testing.assert_close(evaluate(dynamic), expected)
    finally:
        c.close()


def test_host_ring_waits_for_copy(tmp_path):
    from threading import Event

    from safetensors.torch import save_file

    waiting, complete = Event(), Event()

    class PendingCopy:
        def synchronize(self):
            waiting.set()
            assert complete.wait(5)

    fields = {"w": torch.zeros(8)}
    c = PackedLayerPingPongResidency(LayerLayout.from_tensors(fields), "cpu", pinned_host_layers=0, host_ring_slots=1)
    for i in range(2):
        path = tmp_path / f"{i}.safetensors"
        save_file({"w": fields["w"] + i}, path)
        c.register_layer(i, fields, shard_path=path)
    try:
        c.prefetch(0)
        host = c.disk.slots[0]
        host.copied = PendingCopy()
        c.disk.request(1)
        assert waiting.wait(5)
        assert not host.read.done()
        assert torch.equal(c.layout.views(host.flat)["w"], fields["w"])
        complete.set()
        with c.forward_layer(1):
            assert torch.equal(c.active_field(1, "w"), fields["w"] + 1)
    finally:
        complete.set()
        c.close()


def test_mixed_variable_layers(tmp_path, monkeypatch):
    from mirai.core.models.magi2_preview.mixed_experts import Magi2MixedExpertStore

    model, _ = _model(tmp_path, monkeypatch, count=3)
    keys = ("W_gate", "W_up", "W_down")
    args = dict(dtype=torch.float32, device=torch.device("cpu"))
    expected = []
    for layer, fmt in zip(model.block.layers, ("bf16", "gguf_iq2", "gguf_iq3"), strict=True):
        store = Magi2MixedExpertStore(
            num_groups=2, blocksize=64, base_format="nvfp4", formats={key: ("nvfp4", fmt) for key in keys},
            rotation_group_size=4, rotation_mode="hadamard",
            lineage=dict.fromkeys(("plan_sha256", "source_weight_fingerprint", "model_snapshot_id",
                                   "dataset_snapshot_id", "config_snapshot_id"), "test"),
        )
        for key in keys:
            store.quantize_dense(key, torch.randn(2, 16, 16))
        setattr(layer.moe, packed.MAGI2_NF4_STORE_ATTR, store)
        expected.append({key: store.materialize_segment(key, 0, 2, **args) for key in keys})
    path = packed.save_magi2_nf4_packed_state(tmp_path / "mixed", model)
    stores = packed.load_magi2_nf4_packed_state(
        path, model, blocksize=64, quant_format="nvfp4", rotation_selection="hadamard",
        resident_layer_count=0, pinned_host_layers=1, weight_residency_strategy="layer_pingpong", residency_device="cpu",
    )
    c = model._mirai_layer_residency
    try:
        for i in (0, 1, 2, 1, 0):
            with c.forward_layer(i):
                restored = stores[str(i)]
                assert restored.rotation_mode == "hadamard" and restored.rotation_group_size == 4
                for key in keys:
                    assert torch.equal(restored.materialize_segment(key, 0, 2, **args), expected[i][key])
    finally:
        c.close()


@pytest.mark.parametrize("backend", ["direct_io", "io_uring"])
def test_disk_reader_reuse(tmp_path, monkeypatch, backend):
    from safetensors.torch import save_file

    from mirai.core.models.compressed_weights.packed import packed_stream_io as io

    readers = []

    class Reader(io.PackedShardReader):
        def __init__(self, path, *, persistent_wave_arena, zero_copy_reads, shared=None):
            assert persistent_wave_arena and zero_copy_reads
            if backend == "io_uring" and readers:
                assert shared is readers[0]
            super().__init__(path)
            readers.append(self)

    monkeypatch.setattr(io, "IoUringPackedShardReader" if backend == "io_uring" else "DirectPackedShardReader", Reader)
    fields = {"w": torch.arange(16)}
    c = PackedLayerPingPongResidency(
        LayerLayout.from_tensors(fields), "cpu", pinned_host_layers=0, host_ring_slots=1, disk_backend=backend,
    )
    for i in range(3):
        path = tmp_path / f"{i}.safetensors"
        save_file({"w": fields["w"] + i}, path)
        c.register_layer(i, fields, shard_path=path)
    assert not readers
    try:
        for i in (0, 1, 2, 0, 1, 2):
            with c.forward_layer(i):
                assert torch.equal(c.active_field(i, "w"), fields["w"] + i)
        assert len(readers) == 3
    finally:
        c.close()
    assert all(reader.file.closed for reader in readers)


def _cpu_nf4(monkeypatch):
    """Replace CUDA codec calls with blockwise NF4 and uncompressed FP32 scales."""
    from mirai.core.models.compressed_weights.execution import linear

    def encode(weight, *, blocksize):
        code = torch.tensor([-1., -.6962, -.5251, -.3949, -.2844, -.1848, -.0911, 0.,
                             .0796, .1609, .2461, .3379, .4407, .5626, .723, 1.])
        blocks = weight.float().reshape(-1, blocksize)
        scales = blocks.abs().amax(1, keepdim=True).clamp_min(1e-8)
        indices = ((blocks / scales).unsqueeze(-1) - code).abs().argmin(-1).byte()
        packed = (indices[:, ::2] << 4) | indices[:, 1::2]
        fields = dict(packed=packed, absmax=scales, nested_absmax=torch.empty(0), offset=torch.zeros(()))
        return fields, dict(code=code, nested_code=torch.empty(0)), SimpleNamespace(blocksize=blocksize)

    def decode(fields, codes, meta, *, shape, dtype, device):
        packed = fields["packed"]
        indices = torch.stack((packed >> 4, packed & 15), -1).flatten(1)
        return (codes["code"][indices.long()] * fields["absmax"]).reshape(shape).to(device, dtype)

    monkeypatch.setattr(linear, "_nf4_quantize_2d", encode)
    monkeypatch.setattr(linear, "_nf4_dequantize", decode)


@pytest.mark.parametrize("fmt,ratio", [("fp8", 1.8), ("nf4", 3.0)])
def test_non_expert_lora(tmp_path, monkeypatch, fmt, ratio):
    from safetensors.torch import save_file

    from mirai.vendors.magi2_preview.model.magi2_preview import CustomGroupedLinear

    if fmt == "nf4":
        _cpu_nf4(monkeypatch)
    profile = Path("configs/magi2_preview/train_nvfp4_pingpong_32gb_96gb_ram.toml")
    config = tmp_path / "train.toml"
    config.write_text(profile.read_text().replace('non_expert_quantization = "none"', f'non_expert_quantization = "{fmt}"'))
    cfg = load_config(config)
    model, path = _model(tmp_path, monkeypatch, count=2)
    for layer in model.block.layers:
        layer.attention = nn.Module()
        layer.mlp = nn.Module()
        layer.attention.linear_g = CustomGroupedLinear(16, 2, 1, 1, 1, bias=False, dtype=torch.bfloat16)
        layer.attention.linear_qkv = CustomGroupedLinear(16, 256, 1, 1, 1, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(layer.attention.linear_qkv.weight, std=0.05)
    model.requires_grad_(False)
    x = torch.randn(2, 16, 16)
    expected = x.bfloat16()
    for layer in model.block.layers:
        expected = layer(expected)
    before = sum(layer.attention.linear_qkv.weight.nbytes for layer in model.block.layers)
    save_file({k: v for k, v in model.state_dict().items() if "attention" in k}, tmp_path / "model.safetensors")

    def build(pipe):
        pipe._pack_companions(model, tmp_path)
        assert all(layer.attention.linear_g.weight.numel() == 32 for layer in model.block.layers)
        return None, model, None

    monkeypatch.setattr(Magi2PreviewPipeline, "_build_model", build)
    pipe = Magi2PreviewPipeline(cfg.model, cfg.memory)
    assert pipe._companion_weight_quantization == fmt
    after = sum(t.nbytes for module in pipe._packed_companion_linears for t in module.state_dict().values())
    assert before / after >= ratio
    _load(model, path)
    pipe.set_adapter_config(SimpleNamespace(type="lora", target_preset="attn_only", rank=2, alpha=2.))
    actual = model.block(x, None, None, _DISPATCH, None)
    assert torch.cosine_similarity(actual.flatten(), expected.flatten(), dim=0) >= .99
    actual.square().mean().backward()
    for layer in model.block.layers:
        grad = layer.attention.linear_qkv.parametrizations.weight[0].lora_b.grad
        assert torch.isfinite(grad).all() and grad.count_nonzero()


def _disk_model(model, path):
    packed.load_magi2_nf4_packed_state(
        path, model, blocksize=64, quant_format="nvfp4", pinned_host_layers=0,
        weight_residency_strategy="layer_pingpong", residency_device="cpu",
    )
    return model._mirai_layer_residency


def test_ladder_forward_only(tmp_path, monkeypatch):
    from mirai.core.moe.adaptation.ladder_side import LadderSideConfig, LadderSideNetwork
    from mirai.vendors.magi2_preview.model.magi2_preview import TransformerBlock

    model, path = _model(tmp_path, monkeypatch)
    model.requires_grad_(False)
    side = model.block._mirai_ladder_side = LadderSideNetwork(LadderSideConfig(5, 16, side_dim=8, stride=2))
    args = (torch.randn(2, 3, 16, requires_grad=True), None, None, _DISPATCH, None)
    expected = TransformerBlock.forward(model.block, *args)
    expected.square().sum().backward()
    grads = [p.grad.clone() for p in side.parameters()]
    side.zero_grad()
    controller = _disk_model(model, path)
    try:
        actual = model.block(*args)
        torch.testing.assert_close(actual, expected)
        before = controller.telemetry_snapshot()
        actual.square().sum().backward()
        stats = controller.telemetry_snapshot()
        assert stats["backward_layers"] == 0 and args[0].grad is None
        for key in ("nvme_submissions", "h2d_submissions", "forward_layers"):
            assert before[key] == stats[key] == 5
        for p, grad in zip(side.parameters(), grads, strict=True):
            torch.testing.assert_close(p.grad, grad)
            assert torch.isfinite(p.grad).all()
        assert any(p.grad.count_nonzero() for p in side.parameters())
    finally:
        controller.close()


def test_disk_replicas(tmp_path, monkeypatch):
    import json
    from shutil import copyfile

    from mirai.core.models.compressed_weights.packed.packed_stream_layout import local_shard_layout_path

    model, path = _model(tmp_path, monkeypatch, count=6)
    replicas = {}
    for root in (tmp_path / "first", tmp_path / "second"):
        root.mkdir()
        for shard in path.rglob("*.safetensors"):
            copyfile(shard, root / shard.name)
            replicas.setdefault(shard.name, []).append(str(root / shard.name))
    local_shard_layout_path(path / "manifest.json").write_text(json.dumps({"shard_replicas": replicas}))
    expected = [dict(experts.magi2_expert_store(layer.moe).named_buffers()) for layer in model.block.layers]
    controller = _disk_model(model, path)
    try:
        for i, buffers in enumerate(expected):
            with controller.forward_layer(i):
                for name in controller.layout.fields:
                    assert torch.equal(controller.active_field(i, name).view(torch.uint8), buffers[name].view(torch.uint8))
        stats = controller.telemetry_snapshot()
        assert stats["replica_hits"] == sum(stats["replica_paths"].values()) == 4
        assert {Path(key).parent.name for key in stats["replica_paths"]} == {"first", "second"}
        assert set(controller.disk.readers) >= {Path(key) for key in stats["replica_paths"]}
    finally:
        controller.close()


def test_layerwise_window(tmp_path, monkeypatch):
    from mirai.core.models.magi2_preview.layerwise_adapter import Magi2LayerwiseAdapter
    from mirai.core.training.runtime.layerwise_microbatch import (
        LayerwiseMicrobatchConfig, execute_layerwise_microbatches,
    )

    class Adapter(Magi2LayerwiseAdapter):
        def prologue(self, batch, *, requires_grad):
            return batch["x"], SimpleNamespace(rope=None, varlen=None, dispatcher=_DISPATCH, cp_split_sizes=None)

        def grad_cond_tensors(self, condition):
            return []

        def epilogue_and_loss(self, hidden_last, cond_state, batch, *, grad_accum):
            loss = hidden_last.float().square().mean()
            return SimpleNamespace(loss=loss / grad_accum, loss_pre_accum=loss, diagnostics={})

    model, path = _model(tmp_path, monkeypatch)
    model.pre_adapter = nn.Identity()
    batches = [{"x": torch.randn(2, 4, 16).bfloat16()} for _ in range(2)]
    params = list(model.parameters())
    controller = _disk_model(model, path)
    try:
        trainer = SimpleNamespace(config=SimpleNamespace(training=SimpleNamespace(noise_offset=0)))
        adapter = Adapter(SimpleNamespace(transformer=model), trainer)
        original = _Layer.forward
        monkeypatch.setattr(_Layer, "forward", lambda self, x, *args: original(self, x, *args).bfloat16())
        for batch in batches:
            output = model.block(batch["x"], None, None, _DISPATCH, None)
            (output.float().square().mean() / 2).backward()
        expected = [p.grad.clone() for p in params]
        baseline = controller.telemetry_snapshot()
        model.zero_grad()
        controller.reset()
        controller.reset_telemetry()
        execute_layerwise_microbatches(
            adapter=adapter, grad_accum=2, build_batch=batches.__getitem__, params=params,
            config=LayerwiseMicrobatchConfig(window=2, boundary_codec="bf16"),
        )
        for p, grad in zip(params, expected, strict=True):
            torch.testing.assert_close(p.grad, grad)
        stats = controller.telemetry_snapshot()
        assert stats["forward_layers"] == stats["backward_layers"] == 5
        for key in ("h2d_submissions", "nvme_submissions"):
            # Two slots survive each direction change, including between microbatches.
            assert (baseline[key], stats[key]) == (14, 8)
    finally:
        controller.close()
