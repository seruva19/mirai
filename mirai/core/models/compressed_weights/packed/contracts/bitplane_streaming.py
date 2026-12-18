"""Contracts for authenticated prefix fields and scalar HyperQuant cold storage."""

from __future__ import annotations

import copy
import importlib
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import TrainingConfig
from mirai.core.models.compressed_weights.execution import bitplane_cuda_triton
from mirai.core.models.compressed_weights.execution.bitplane_gemm_triton import (
    _device_payload_contract,
    prefix_linear,
    require_bitplane_cuda_provider,
    routed_prefix_linear,
    routed_prefix_mlp,
)
from mirai.core.models.compressed_weights.packed.bitplane_streaming import (
    PagedBitplanePhysicalWeightProvider,
    PrefixGeometry,
    PrefixSlice,
    active_bitplane_step,
    bitplane_denoising_step,
    decode_prefix,
    pack_prefix_weights,
    precision_for_route,
    read_prefix,
    read_prefix_device,
    validate_prefix_spec,
)
from mirai.core.models.compressed_weights.packed.hyperquant_cold import (
    decode_hyperquant,
    encode_hyperquant,
    encode_hyperquant_field,
    randomized_hadamard,
    read_hyperquant_field,
    rice_decode,
    rice_encode,
)
from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy
from mirai.core.moe.storage.physical_weights import PhysicalWeightProviderContext


def _fixture():
    weights = torch.linspace(-2, 3, 2 * 4 * 1024).reshape(2, 4, 1024)
    return pack_prefix_weights(weights, group_size=1024, prefix="experts", iterations=2)


def test_nested_prefixes_are_independent_authenticated_and_deterministic():
    weights = torch.tensor([[[0.0, 0.0, 0.0, 1.0, 2.0, 3.0, -4.0, 1.0]]])
    spec, tensors = pack_prefix_weights(weights, group_size=8, prefix="w", iterations=3)
    repeat_spec, repeat_tensors = pack_prefix_weights(weights, group_size=8, prefix="w", iterations=3)
    assert spec == repeat_spec
    assert all(torch.equal(tensors[key], repeat_tensors[key]) for key in tensors)
    for depth in range(1, 9):
        value = decode_prefix(read_prefix(tensors, spec, 0, depth))
        assert value.shape == (1, 8)
        assert torch.isfinite(value).all()
    payload = read_prefix(tensors, spec, 0, 2)
    with pytest.raises(ValueError, match="precisely"):
        decode_prefix(PrefixSlice(payload.geometry, 2, payload.planes[:1], payload.codebook))
    tail = copy.deepcopy(tensors)
    tail[spec["names"]["planes"][7]][0, 0] ^= 1
    torch.testing.assert_close(decode_prefix(read_prefix(tail, spec, 0, 2)), decode_prefix(payload))
    with pytest.raises(ValueError, match="corrupt"):
        read_prefix(tail, spec, 0, 8)
    missing = dict(tensors)
    del missing[spec["names"]["planes"][1]]
    with pytest.raises(ValueError, match="present"):
        read_prefix(missing, spec, 0, 2)
    zeros, zero_tensors = pack_prefix_weights(torch.zeros(1, 1, 8), group_size=8, prefix="zero")
    assert all(torch.count_nonzero(zero_tensors[name]) == 0 for name in zeros["names"]["planes"])
    assert torch.count_nonzero(decode_prefix(read_prefix(zero_tensors, zeros, 0, 8))) == 0


def test_geometry_and_finite_extreme_values():
    with pytest.raises(ValueError, match="divide"):
        pack_prefix_weights(torch.ones(1, 1, 7), group_size=4, prefix="w")
    extreme = torch.tensor([[[3.0e38, -3.0e38, 3.0e38, -3.0e38]]])
    spec, tensors = pack_prefix_weights(extreme, group_size=4, prefix="extreme")
    assert all(torch.isfinite(decode_prefix(read_prefix(tensors, spec, 0, d))).all() for d in range(1, 9))
    bad = copy.deepcopy(spec)
    bad["version"] = 2
    with pytest.raises(ValueError, match="version"):
        validate_prefix_spec(bad, tensors)


def test_gds_prefix_requires_device_read_and_verifier_before_payload_io():
    class GdsSource(dict):
        stream_backend = "gds"

        def get_slice(self, *_args):
            raise AssertionError("host range read must not be used")

        def get_slices_to_device(self, *_args, **_kwargs):
            raise AssertionError("device range read must not start")

    source = GdsSource()
    with pytest.raises(RuntimeError, match="authenticated CUDA"):
        read_prefix(source, {}, 0, 1)
    with pytest.raises(RuntimeError, match="SHA-256 verifier"):
        read_prefix_device(source, {}, 0, 1, device="cuda:0", sha256_device=None)
    with pytest.raises(ValueError, match="CUDA target"):
        read_prefix_device(source, {}, 0, 1, device="cpu", sha256_device=lambda value: value)


def test_cuda_provider_device_payload_capability_is_explicit_and_fail_closed():
    geometry = object()
    request = dict(device=torch.device("cuda:0"), geometry=geometry, depth=2)
    old_provider = SimpleNamespace()
    assert _device_payload_contract(old_provider, **request, required=False) == (False, None)
    with pytest.raises(RuntimeError, match="device-resident"):
        _device_payload_contract(old_provider, **request, required=True)
    rejects = SimpleNamespace(supports_device_payload=lambda **_kwargs: False)
    with pytest.raises(RuntimeError, match="does not accept"):
        _device_payload_contract(rejects, **request, required=True)
    malformed = SimpleNamespace(supports_device_payload=lambda **_kwargs: 1)
    with pytest.raises(RuntimeError, match="boolean"):
        _device_payload_contract(malformed, **request, required=True)
    accepts = SimpleNamespace(supports_device_payload=lambda **_kwargs: True)
    assert _device_payload_contract(accepts, **request, required=False) == (True, None)
    with pytest.raises(RuntimeError, match="SHA-256 verifier"):
        _device_payload_contract(accepts, **request, required=True)
    accepts.sha256_device = lambda value: value
    assert _device_payload_contract(accepts, **request, required=True) == (True, accepts.sha256_device)


def test_prefix_bit_order_and_group_lookup_match_hand_computed_oracle():
    geometry = PrefixGeometry(experts=2, rows=3, columns=5, group_size=5)
    planes = tuple(torch.tensor(values, dtype=torch.uint8) for values in (
        (0xA6, 0x15), (0x5B, 0x36), (0xE2, 0x49),
    ))
    book = torch.arange(8, dtype=torch.float32)[None, :] + 100 * torch.arange(3, dtype=torch.float32)[:, None]
    payload = PrefixSlice(geometry, 3, planes, book)
    expected = torch.tensor([[2, 7, 4, 2, 2], [105, 103, 105, 105, 102],
                             [206, 201, 206, 202, 201]], dtype=torch.float32)
    torch.testing.assert_close(decode_prefix(payload), expected, rtol=0, atol=0)
    torch.testing.assert_close(prefix_linear(torch.ones(1, 5), payload),
                               torch.tensor([[17.0, 520.0, 1016.0]]), rtol=0, atol=0)
    bitplane_cuda_triton._validate_payload_layout(payload, torch.device("cpu"))
    bitplane_cuda_triton._validate_payload_values(payload)
    with pytest.raises(ValueError, match="precisely"):
        bitplane_cuda_triton._validate_payload_layout(PrefixSlice(geometry, 3, planes[:2], book), torch.device("cpu"))
    with pytest.raises(ValueError, match="codebook"):
        bitplane_cuda_triton._validate_payload_layout(PrefixSlice(geometry, 3, planes, book[:, ::2]), torch.device("cpu"))
    bad_plane = planes[-1].clone()
    bad_plane[-1] |= 0x80
    with pytest.raises(ValueError, match="padding"):
        bitplane_cuda_triton._validate_payload_values(PrefixSlice(geometry, 3, (*planes[:2], bad_plane), book))
    bad_book = book.clone()
    bad_book[-1, -1] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        bitplane_cuda_triton._validate_payload_values(PrefixSlice(geometry, 3, planes, bad_book))


def test_cuda_provider_fallback_preserves_external_abi_and_errors(monkeypatch):
    device = torch.device("cuda:0")
    geometry = PrefixGeometry(experts=1, rows=1, columns=1, group_size=1)
    request = dict(device=device, geometry=geometry, depth=3)
    external = SimpleNamespace(supports=lambda **_kwargs: True, linear=lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(importlib, "import_module", lambda _name: external)
    assert require_bitplane_cuda_provider(**request) is external
    external.supports = lambda **_kwargs: False
    with pytest.raises(RuntimeError, match="exact device and layout"):
        require_bitplane_cuda_provider(**request)

    def missing_module(_name):
        raise ModuleNotFoundError("missing external provider", name="mirai_bitplane_cuda")

    monkeypatch.setattr(importlib, "import_module", missing_module)
    monkeypatch.setattr(bitplane_cuda_triton, "supports", lambda **_kwargs: True)
    assert require_bitplane_cuda_provider(**request) is bitplane_cuda_triton
    accepted, verifier = _device_payload_contract(bitplane_cuda_triton, **request, required=True)
    assert accepted and verifier is bitplane_cuda_triton.sha256_device

    def missing_dependency(_name):
        raise ModuleNotFoundError("missing provider dependency", name="provider_dependency")

    monkeypatch.setattr(importlib, "import_module", missing_dependency)
    with pytest.raises(ModuleNotFoundError, match="provider dependency"):
        require_bitplane_cuda_provider(**request)


def test_bundled_device_payload_size_is_checked_before_gds_read(monkeypatch):
    monkeypatch.setattr(bitplane_cuda_triton, "supports", lambda **_kwargs: True)
    device = torch.device("cuda:0")
    plane = PrefixGeometry(experts=1, rows=1, columns=8192, group_size=8192)
    book = PrefixGeometry(experts=1, rows=1, columns=8, group_size=1)
    monkeypatch.setattr(bitplane_cuda_triton, "MAX_SHA256_BYTES", 100)
    assert not bitplane_cuda_triton.supports_device_payload(device=device, geometry=plane, depth=1)
    monkeypatch.setattr(bitplane_cuda_triton, "MAX_SHA256_BYTES", 32)
    assert not bitplane_cuda_triton.supports_device_payload(device=device, geometry=book, depth=1)
    with pytest.raises(RuntimeError, match="does not accept"):
        _device_payload_contract(bitplane_cuda_triton, device=device, geometry=book, depth=1, required=True)


def test_bundled_sha256_rejects_host_and_invalid_byte_layouts():
    for value in (torch.zeros(4, dtype=torch.uint8), torch.zeros(4), torch.zeros(2, 2, dtype=torch.uint8)):
        with pytest.raises(ValueError, match="contiguous one-dimensional CUDA byte tensor"):
            bitplane_cuda_triton.sha256_device(value)


@pytest.mark.parametrize("backend", ("staged", "direct_io", "io_uring", "gds"))
def test_bitplane_config_accepts_each_explicit_disk_backend(backend):
    config = TrainingConfig.from_dict({
        "model": {"params": {"expert_weight_compression": "paged_bitplane"}},
        "memory": {
            "packed_bitplane_streaming": True,
            "packed_state_preload": "off",
            "packed_stream_backend": backend,
            "frozen_weight_packed_state_path": "experts.safetensors",
            "frozen_weight_quantization": "int8",
            "frozen_weight_quantization_strategy": "compressed_weights",
            "expert_weight_access": "active_dequant",
        },
    })
    assert config.memory.packed_stream_backend == backend


def test_cold_store_reads_include_headers_books_and_cached_repeats(tmp_path):
    from safetensors.torch import save_file

    spec, tensors = _fixture()
    path = tmp_path / "prefix.safetensors"
    save_file(tensors, path, metadata={"prefix_spec": json.dumps(spec, sort_keys=True)})
    totals = []
    for depths in ((2, 3), (8, 8)):
        with StreamingPackedTensorMapping(path, cache_capacity_bytes=1024 * 1024) as store:
            initial = store.snapshot()
            assert initial["metadata_read_bytes"] > 8
            for expert, depth in enumerate(depths):
                read_prefix(store, spec, expert, depth)
            after = store.snapshot()
            expected_payload = sum(
                depth * (4 * 1024 // 8) + 4 * (1 << depth) * 4 for depth in depths
            )
            assert after["read_bytes"] == expected_payload
            assert after["storage_read_bytes"] == initial["metadata_read_bytes"] + expected_payload
            for expert, depth in enumerate(depths):
                read_prefix(store, spec, expert, depth)
            assert store.snapshot()["storage_read_bytes"] == after["storage_read_bytes"]
            totals.append(after["storage_read_bytes"])
    assert totals[0] < totals[1]

    baseline = tmp_path / "int8.safetensors"
    save_file({"codes": torch.zeros(2, 4, 1024, dtype=torch.int8),
               "scales": torch.ones(2, 4, dtype=torch.float32)}, baseline)
    with StreamingPackedTensorMapping(baseline) as store:
        for expert in range(2):
            store.get_slice("codes", expert)
            store.get_slice("scales", expert)
        assert totals[0] < store.snapshot()["storage_read_bytes"]


def test_short_read_does_not_publish_a_cached_prefix(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    spec, tensors = _fixture()
    path = tmp_path / "short.safetensors"
    save_file(tensors, path)
    with StreamingPackedTensorMapping(path, cache_capacity_bytes=1024 * 1024) as store:
        shard = next(iter(store._shards.values()))
        read = shard.readinto
        initial = store.snapshot()["storage_read_bytes"]

        def partial(buffer, offset):
            read(buffer[:3], offset)
            raise EOFError("injected short read")

        monkeypatch.setattr(shard, "readinto", partial)
        with pytest.raises(EOFError, match="injected"):
            read_prefix(store, spec, 0, 2)
        assert store.snapshot()["storage_read_bytes"] == initial + 3
        monkeypatch.setattr(shard, "readinto", read)
        assert torch.isfinite(decode_prefix(read_prefix(store, spec, 0, 2))).all()


@pytest.mark.skipif(
    sys.platform != "linux" or os.environ.get("MIRAI_ENABLE_DIRECT_IO_PROBE") != "1",
    reason="requires an explicitly enabled Linux O_DIRECT filesystem probe",
)
def test_direct_io_cold_prefix_counts_aligned_overread(tmp_path):
    from safetensors.torch import save_file

    from mirai.core.models.compressed_weights.packed.packed_storage_alignment import save_safetensors_with_storage_alignment

    spec, tensors = _fixture()
    path = tmp_path / "aligned.safetensors"
    save_safetensors_with_storage_alignment(
        save_file, tensors, path, metadata={"prefix_spec": json.dumps(spec, sort_keys=True)}, alignment_bytes=4096,
    )
    totals = []
    for depths in ((2, 3), (8, 8)):
        with StreamingPackedTensorMapping(path, backend="direct_io") as source:
            for expert, depth in enumerate(depths):
                read_prefix(source, spec, expert, depth)
            stats = source.snapshot()
            assert stats["storage_read_bytes"] == stats["metadata_read_bytes"] + stats["direct_io_read_bytes"]
            assert stats["direct_io_overread_bytes"] > 0
            totals.append(stats["storage_read_bytes"])
    assert totals[0] < totals[1]


def test_hyperquant_inverse_and_bounded_rice_roundtrip():
    x = torch.linspace(-3, 4, 128)
    rotated = randomized_hadamard(x, tile=32, seed=29)
    torch.testing.assert_close(randomized_hadamard(rotated, tile=32, seed=29, inverse=True), x, rtol=2e-6, atol=2e-6)
    indices = torch.tensor([-32767, -42, -1, 0, 1, 17, 32767], dtype=torch.int32)
    for k in (0, 3, 15):
        assert torch.equal(rice_decode(rice_encode(indices, k=k), count=indices.numel(), k=k).to(torch.int32), indices)
    with pytest.raises(ValueError, match="quotient|Truncated|length"):
        rice_decode(bytes([255]) * 10000, count=1, k=15)
    with pytest.raises(ValueError):
        rice_decode(rice_encode(indices, k=3)[:-1], count=indices.numel(), k=3)
    spec, payload = encode_hyperquant(x, tile=32, seed=29, scale=0.1, rice_k=3)
    expected = randomized_hadamard(torch.round(rotated / 0.1) * 0.1, tile=32, seed=29, inverse=True)
    torch.testing.assert_close(decode_hyperquant(spec, payload), expected)
    payload[0] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        decode_hyperquant(spec, payload)


def test_hyperquant_cold_field_uses_packed_store(tmp_path):
    from safetensors.torch import save_file

    values = torch.linspace(-1, 1, 32)
    spec, fields = encode_hyperquant_field(values, field="cold", tile=8, seed=3, scale=0.1, rice_k=2)
    path = tmp_path / "cold.safetensors"
    save_file(fields, path, metadata={"hyperquant": json.dumps(spec, sort_keys=True)})
    with StreamingPackedTensorMapping(path) as source:
        before = source.snapshot()
        restored = read_hyperquant_field(source, spec)
        after = source.snapshot()
        assert after["storage_read_bytes"] - before["storage_read_bytes"] == spec["bytes"]
        torch.testing.assert_close(restored, decode_hyperquant(spec, fields["cold"]))


def test_frozen_projection_and_adapter_gradients_match_dense_decode():
    spec, tensors = pack_prefix_weights(torch.randn(1, 5, 8), group_size=8, prefix="w", iterations=2)
    payload = read_prefix(tensors, spec, 0, 5)
    weight = decode_prefix(payload)
    x = torch.randn(4, 8, requires_grad=True)
    a = torch.randn(3, 8, requires_grad=True)
    b = torch.randn(5, 3, requires_grad=True)
    xr, ar, br = (v.detach().clone().requires_grad_() for v in (x, a, b))
    saved_shapes = []

    def observe(value):
        saved_shapes.append(tuple(value.shape))
        return value

    with torch.autograd.graph.saved_tensors_hooks(observe, lambda value: value):
        base = prefix_linear(x, payload)
    assert tuple(weight.shape) not in saved_shapes
    result = base + F.linear(F.linear(x, a), b)
    reference = F.linear(xr, weight) + F.linear(F.linear(xr, ar), br)
    torch.testing.assert_close(result, reference)
    for actual, expected in zip(torch.autograd.grad(result.square().sum(), (x, a, b)),
                                torch.autograd.grad(reference.square().sum(), (xr, ar, br))):
        torch.testing.assert_close(actual, expected)


def test_routing_order_score_gradients_empty_and_scope_cleanup():
    spec, tensors = pack_prefix_weights(torch.randn(2, 4, 4), group_size=4, prefix="w", iterations=2)
    x = torch.randn(2, 4, requires_grad=True)
    scores = torch.tensor([[0.2, 0.7], [0.8, 0.3]], requires_grad=True)
    experts = torch.tensor([[1, 0], [1, 0]])
    original = scores.detach().clone()
    actual = routed_prefix_linear(x, scores, experts, tensors, spec, step=1, steps=3)
    expected = torch.zeros_like(actual)
    for token in range(2):
        for slot in range(2):
            depth = precision_for_route(float(original[token, slot]), 1, 3)
            weight = decode_prefix(read_prefix(tensors, spec, int(experts[token, slot]), depth))
            expected[token] += F.linear(x[token], weight) * scores[token, slot]
    torch.testing.assert_close(actual, expected)
    assert torch.equal(scores.detach(), original)
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(actual.sum(), (x, scores)))
    xe, se = x[:0].detach().requires_grad_(), scores[:0].detach().requires_grad_()
    empty = routed_prefix_linear(xe, se, experts[:0], tensors, spec, step=0, steps=1)
    assert all(g is not None for g in torch.autograd.grad(empty.sum(), (xe, se)))
    with pytest.raises(RuntimeError, match="explicit denoising"):
        active_bitplane_step()
    with pytest.raises(RuntimeError, match="boom"):
        with bitplane_denoising_step(0, 1):
            assert active_bitplane_step() == (0, 1)
            raise RuntimeError("boom")
    with pytest.raises(RuntimeError, match="explicit denoising"):
        active_bitplane_step()
    assert precision_for_route(1.0, 0, 1) == 4
    assert precision_for_route(1.0, 2, 3) == 8
    assert not TrainingConfig.from_dict({}).memory.packed_bitplane_streaming
    assert not MoEOptimizationPolicy().packed_bitplane_streaming


def test_routed_prefix_reuses_only_authenticated_planes_per_expert_and_invocation():
    spec, tensors = pack_prefix_weights(torch.randn(2, 4, 4), group_size=4, prefix="w", iterations=2)

    class CountingSource(dict):
        def __init__(self, values):
            super().__init__(values)
            self.reads = []
            self.invalidations = 0

        def get_slice(self, name, expert):
            self.reads.append((name, expert))
            return self[name][expert]

        def invalidate_cache(self):
            self.invalidations += 1

    source = CountingSource({name: value.clone() for name, value in tensors.items()})
    x = torch.randn(4, 4)
    scores = torch.tensor([[0.0], [0.5], [0.0], [0.5]])
    experts = torch.tensor([[0], [0], [1], [1]])
    depths = [precision_for_route(float(score), 1, 2) for score in scores.flatten()]
    assert depths == [1, 4, 1, 4]
    expected_reads = [
        (name, expert)
        for expert in range(2)
        for name in (spec["names"]["planes"][0], spec["names"]["books"][0],
                     *spec["names"]["planes"][1:4], spec["names"]["books"][3])
    ]
    actual = routed_prefix_linear(x, scores, experts, source, spec, step=1, steps=2)
    assert source.reads == expected_reads
    repeat = routed_prefix_linear(x, scores, experts, source, spec, step=1, steps=2)
    assert source.reads == expected_reads * 2
    torch.testing.assert_close(actual, repeat, rtol=0, atol=0)

    source.reads.clear()
    damaged = spec["names"]["planes"][2]
    source[damaged][0, 0] ^= 1
    with pytest.raises(ValueError, match="corrupt"):
        routed_prefix_linear(x, scores, experts, source, spec, step=1, steps=2)
    assert source.invalidations == 1
    assert source.reads == expected_reads[:4]
    source[damaged][0, 0] ^= 1
    source.reads.clear()
    recovered = routed_prefix_linear(x, scores, experts, source, spec, step=1, steps=2)
    assert source.reads == expected_reads
    torch.testing.assert_close(recovered, actual, rtol=0, atol=0)

    projections, fields = {}, {}
    for key in ("w1", "w2", "w3"):
        projection = copy.deepcopy(spec)
        for kind in ("planes", "books"):
            names = []
            for name in spec["names"][kind]:
                new_name = f"{key}.{name}"
                fields[new_name] = tensors[name].clone()
                names.append(new_name)
            projection["names"][kind] = names
        projections[key] = projection
    source = CountingSource(fields)
    provider = PagedBitplanePhysicalWeightProvider(PhysicalWeightProviderContext(
        module_name="experts", num_experts=2, shapes={key: (2, 4, 4) for key in projections},
        spec={"name": "paged_bitplane", "schema_version": 1, "source_fingerprint": "sha256:" + "a" * 64,
              "projections": projections}, tensors=source,
    ))

    class Owner:
        _physical_weight_provider = provider
        num_experts = 2
        expert_lora = torch.nn.ModuleDict()
        expert_mlp_spec = SimpleNamespace(uses_gated_product=True)

        def has_logical_expert_aliases(self):
            return False

        def projection_for_role(self, role):
            return {"gate": "w1", "up": "w3", "down": "w2"}[role]

        def _combine_expert_inputs(self, gate, up):
            return F.silu(gate) * up

    with bitplane_denoising_step(1, 2):
        first = routed_prefix_mlp(Owner(), x, scores, experts)
        first_reads = list(source.reads)
        second = routed_prefix_mlp(Owner(), x, scores, experts)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert source.reads == first_reads * 2
    for key, projection in projections.items():
        for expert in range(2):
            for name in projection["names"]["planes"][:4]:
                assert first_reads.count((name, expert)) == 1
            for name in (projection["names"]["books"][0], projection["names"]["books"][3]):
                assert first_reads.count((name, expert)) == 1
        assert all(name.startswith(f"{key}.") for kind in projection["names"].values() for name in kind)


def test_native_packed_artifact_checkpoint_reload_and_direct_route(tmp_path):
    from torch import nn

    from mirai.core.models.compressed_weights import CompressedGroupedExperts
    from mirai.core.models.compressed_weights.packed.bitplane_streaming import transform_packed_state_paged_bitplane
    from mirai.core.models.compressed_weights.packed.packed_state import (
        export_compressed_weights_packed_state,
        load_compressed_weights_packed_state_file,
        save_compressed_weights_packed_state,
        save_compressed_weights_packed_tensors,
    )
    from mirai.core.moe.runtime.specs import active_moe_optimization_policy

    def new_host():
        return CompressedGroupedExperts.from_empty(
            num_experts=2, group_sizes=4, quant_format="int8", expert_weight_access="active_dequant",
        )

    original = nn.Module()
    original.experts = new_host()
    for key in ("w1", "w2", "w3"):
        original.experts.load_dense_weight(key, torch.randn(2, 4, 4))
    x_off = torch.randn(2, 4)
    scores_off = torch.tensor([[0.8, 0.2], [0.4, 0.6]])
    indices_off = torch.tensor([[1, 0], [1, 0]])
    with active_moe_optimization_policy(MoEOptimizationPolicy()):
        default_output = original.experts.run_direct_routed(x_off, scores_off, indices_off)
    with active_moe_optimization_policy(MoEOptimizationPolicy(packed_bitplane_streaming=False)):
        disabled_output = original.experts.run_direct_routed(x_off, scores_off, indices_off)
    assert torch.equal(default_output, disabled_output)
    tensors, manifest = export_compressed_weights_packed_state(original)
    converted, manifest = transform_packed_state_paged_bitplane(
        tensors, manifest, group_size=4, source_fingerprint="sha256:" + "a" * 64, iterations=2,
    )
    path = save_compressed_weights_packed_tensors(tmp_path / "paged.safetensors", converted, manifest)
    restored = nn.Module()
    restored.experts = new_host()
    load_compressed_weights_packed_state_file(path, restored, packed_state_preload="off")
    checkpoint = save_compressed_weights_packed_state(tmp_path / "checkpoint.safetensors", restored)
    again = nn.Module()
    again.experts = new_host()
    load_compressed_weights_packed_state_file(checkpoint, again, packed_state_preload="off")
    before = restored.experts._physical_weight_provider.read("w1", 1, 3)
    after = again.experts._physical_weight_provider.read("w1", 1, 3)
    torch.testing.assert_close(decode_prefix(before), decode_prefix(after))
    adapter = restored.experts.attach_expert_lora(tensor_name="w1", adapter_name="default", rank=2, alpha=2)
    with torch.no_grad():
        adapter.lora_a.normal_()
        adapter.lora_b.normal_()
    x = torch.randn(2, 4, requires_grad=True)
    scores = torch.tensor([[0.8, 0.2], [0.4, 0.6]], requires_grad=True)
    indices = torch.tensor([[1, 0], [1, 0]])
    xr, sr = x.detach().clone().requires_grad_(), scores.detach().clone().requires_grad_()
    ar, br = adapter.lora_a.detach().clone().requires_grad_(), adapter.lora_b.detach().clone().requires_grad_()
    policy = MoEOptimizationPolicy(packed_bitplane_streaming=True)
    with active_moe_optimization_policy(policy):
        with pytest.raises(RuntimeError, match="step scope"):
            restored.experts.run_direct_routed(x, scores, indices)
        with bitplane_denoising_step(1, 3):
            output = restored.experts.run_direct_routed(x, scores, indices)
        with pytest.raises(RuntimeError, match="route-specific"):
            restored.experts.run_for_loop(x, torch.tensor([1, 1]))
    provider = restored.experts._physical_weight_provider
    rows = []
    for token in range(2):
        values = []
        for slot in range(2):
            expert = int(indices[token, slot])
            depth = precision_for_route(float(sr[token, slot].detach()), 1, 3)
            w1, w2, w3 = (decode_prefix(provider.read(key, expert, depth)) for key in ("w1", "w2", "w3"))
            gate = F.linear(xr[token], w1) + F.linear(F.linear(xr[token], ar[expert]), br[expert])
            hidden = F.silu(gate) * F.linear(xr[token], w3)
            values.append(F.linear(hidden, w2) * sr[token, slot])
        rows.append(sum(values))
    reference = torch.stack(rows)
    torch.testing.assert_close(output, reference)
    torch.testing.assert_close(output.square().sum(), reference.square().sum())
    gradients = torch.autograd.grad(output.square().sum(), (x, scores, adapter.lora_a, adapter.lora_b))
    expected_gradients = torch.autograd.grad(reference.square().sum(), (xr, sr, ar, br))
    for actual, expected in zip(gradients, expected_gradients):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("size", [16, 64])
def test_bitplane_storage_and_cold_read_include_fp32_codebooks(size):
    weights = torch.randn(2, 1, size)
    spec, fields = pack_prefix_weights(weights, group_size=size, prefix="projection")
    assert spec["physical_bytes_per_weight"] == 1 + 2040 / size
    assert sum(v.numel() * v.element_size() for v in fields.values()) == (
        weights.numel() * spec["physical_bytes_per_weight"]
    )
    for depth in range(1, 9):
        cold = spec["cold_read_bytes_per_weight"][str(depth)]
        assert cold == depth / 8 + 4 * (1 << depth) / size
        payload = read_prefix(fields, spec, 0, depth)
        assert payload.validated is True
        assert cold * size == sum(p.numel() for p in payload.planes) + 4 * payload.codebook.numel()


def test_load_time_validation_marks_slice_and_skips_redundant_triton_sync(monkeypatch):
    import hashlib

    def _sha256_tensor(t: torch.Tensor) -> str:
        return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    # 3 rows * 5 columns = 15 bits -> 2 packed bytes with 1 unused MSB padding bit (0x80).
    spec, tensors = pack_prefix_weights(torch.randn(1, 3, 5), group_size=5, prefix="w", iterations=2)
    geometry = PrefixGeometry(experts=1, rows=3, columns=5, group_size=5)

    # Corrupt unused padding bit AND re-sign SHA-256 to prove load-time padding check rejects it.
    bad_tensors = copy.deepcopy(tensors)
    plane_name = spec["names"]["planes"][2]
    bad_tensors[plane_name][0, -1] |= 0x80
    bad_spec = copy.deepcopy(spec)
    bad_spec["sha256"]["planes"][2][0] = _sha256_tensor(bad_tensors[plane_name][0])
    with pytest.raises(ValueError, match="padding"):
        read_prefix(bad_tensors, bad_spec, 0, 3)

    # Corrupt codebook with NaN AND re-sign SHA-256 to prove load-time finite check rejects it.
    nan_tensors = copy.deepcopy(tensors)
    book_name = spec["names"]["books"][2]
    nan_tensors[book_name][0, 0, 0] = float("nan")
    nan_spec = copy.deepcopy(spec)
    nan_spec["sha256"]["books"][2][0] = _sha256_tensor(nan_tensors[book_name][0])
    with pytest.raises(ValueError, match="finite"):
        read_prefix(nan_tensors, nan_spec, 0, 3)

    # Valid read marks PrefixSlice.validated = True.
    validated_slice = read_prefix(tensors, spec, 0, 3)
    assert validated_slice.validated is True

    # Verify bitplane_cuda_triton.linear skips _validate_payload_values for validated=True slices,
    # and enforces it for validated=False slices.
    calls = {"validate": 0}
    orig_validate = bitplane_cuda_triton._validate_payload_values

    def spy_validate(payload):
        calls["validate"] += 1
        return orig_validate(payload)

    monkeypatch.setattr(bitplane_cuda_triton, "_validate_payload_values", spy_validate)
    monkeypatch.setattr(bitplane_cuda_triton, "_validate_payload_layout", lambda payload, device: None)
    monkeypatch.setattr(bitplane_cuda_triton, "supports", lambda **kwargs: True)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:0")

    fake_cuda_input = torch.ones(1, 5, dtype=torch.float32).as_subclass(_FakeCudaTensor)
    bad_plane = bad_tensors[plane_name][0]
    unvalidated_corrupt = PrefixSlice(
        geometry, 3, (*validated_slice.planes[:2], bad_plane), validated_slice.codebook
    )
    assert unvalidated_corrupt.validated is False
    with torch.no_grad():
        with pytest.raises(ValueError, match="padding"):
            bitplane_cuda_triton.linear(fake_cuda_input, unvalidated_corrupt)
        assert calls["validate"] == 1
        try:
            bitplane_cuda_triton.linear(fake_cuda_input, validated_slice)
        except Exception:
            pass
    assert calls["validate"] == 1
    # In-place mutation of a validated slice's tensor must invalidate the fast path.
    mutated_slice = read_prefix(tensors, spec, 0, 3)
    assert mutated_slice.validated is True
    mutated_slice.codebook.fill_(float("nan"))
    assert mutated_slice.validated is False
    with torch.no_grad(), pytest.raises(ValueError, match="finite"):
        bitplane_cuda_triton.linear(fake_cuda_input, mutated_slice)
    assert calls["validate"] == 2


def test_grouped_fp4_validate_group_ends_rejects_invalid_descriptors():
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import _validate_group_ends

    _validate_group_ends(torch.tensor([2, 5, 5], dtype=torch.int32), rows=5, max_group_rows=3)
    with pytest.raises(ValueError, match="max_group_rows"):
        _validate_group_ends(torch.tensor([4, 5], dtype=torch.int32), rows=5, max_group_rows=3)
    with pytest.raises(ValueError, match="ordered"):
        _validate_group_ends(torch.tensor([4, 2, 5], dtype=torch.int32), rows=5, max_group_rows=5)
    with pytest.raises(ValueError, match="cover all rows"):
        _validate_group_ends(torch.tensor([2, 4], dtype=torch.int32), rows=5, max_group_rows=5)


@pytest.mark.parametrize("depth", [1, 2])
def test_paged_bitplane_schema_rejects_nonzero_prefetch_depth(depth):
    from mirai.config.schema import ConfigError

    with pytest.raises(ConfigError):
        TrainingConfig.from_dict({
            "model": {"params": {"expert_weight_compression": "paged_bitplane"}},
            "memory": {
                "packed_bitplane_streaming": True,
                "packed_state_preload": "off",
                "packed_stream_backend": "staged",
                "packed_stream_prefetch_depth": depth,
                "frozen_weight_packed_state_path": "experts.safetensors",
                "frozen_weight_quantization": "int8",
                "frozen_weight_quantization_strategy": "compressed_weights",
                "expert_weight_access": "active_dequant",
            },
        })
