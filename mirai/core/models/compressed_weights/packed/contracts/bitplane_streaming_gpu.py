"""Explicit accelerator acceptance for a prefix-aware CUDA provider."""

from __future__ import annotations

import copy
import hashlib
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.compressed_weights.execution import bitplane_cuda_triton
from mirai.core.models.compressed_weights.execution.bitplane_gemm_triton import (
    _device_payload_contract,
    require_bitplane_cuda_provider,
    routed_prefix_mlp,
)
from mirai.core.models.compressed_weights.packed.bitplane_streaming import (
    PagedBitplanePhysicalWeightProvider,
    PrefixGeometry,
    PrefixSlice,
    bitplane_denoising_step,
    decode_prefix,
    pack_prefix_weights,
    precision_for_route,
    read_prefix,
    read_prefix_device,
)


@pytest.mark.skipif(os.environ.get("MIRAI_ENABLE_CUDA_PROBE") != "1", reason="requires an exclusive CUDA lease")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and a prefix-aware provider")
def test_cuda_provider_depths_match_reference():
    torch.manual_seed(321)
    spec, tensors = pack_prefix_weights(torch.randn(1, 128, 128), group_size=128, prefix="gpu", iterations=2)
    x = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
    for depth in range(1, 9):
        payload = read_prefix(tensors, spec, 0, depth)
        native = require_bitplane_cuda_provider(device=x.device, geometry=payload.geometry, depth=depth)
        device_payload, _ = _device_payload_contract(
            native, device=x.device, geometry=payload.geometry, depth=depth, required=False,
        )
        if device_payload:
            payload = PrefixSlice(payload.geometry, depth, tuple(p.to(x.device) for p in payload.planes),
                                  payload.codebook.to(x.device))
        with torch.no_grad():
            actual = native.linear(x, payload)
            expected = F.linear(x, decode_prefix(payload, device=x.device, dtype=x.dtype))
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.05)


def _synthetic_prefix(geometry, expert, depth):
    generator = torch.Generator().manual_seed(8131 + expert * 97 + depth)
    planes = []
    for _ in range(depth):
        plane = torch.randint(0, 256, (geometry.plane_bytes,), generator=generator, dtype=torch.uint8)
        if geometry.elements % 8:
            plane[-1] &= (1 << (geometry.elements % 8)) - 1
        planes.append(plane)
    book = torch.randn(geometry.groups, 1 << depth, generator=generator)
    return PrefixSlice(geometry, depth, tuple(planes), book)


@pytest.mark.skipif(os.environ.get("MIRAI_ENABLE_CUDA_PROBE") != "1", reason="requires an exclusive CUDA lease")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("token_count,rows,columns,group_size", (
    (1, 1, 1, 1), (3, 17, 15, 3), (17, 33, 35, 7), (33, 65, 65, 13),
))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
def test_bundled_cuda_prefix_tiles_match_cpu_oracle(token_count, rows, columns, group_size, dtype, monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    geometry = PrefixGeometry(experts=2, rows=rows, columns=columns, group_size=group_size)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    x = torch.randn(token_count, 2 * columns, device=device, dtype=dtype)[:, ::2]
    for depth in range(1, 9):
        assert bitplane_cuda_triton.supports(device=device, geometry=geometry, depth=depth)
        for expert in range(geometry.experts):
            host = _synthetic_prefix(geometry, expert, depth)
            payload = PrefixSlice(geometry, depth, tuple(p.to(device) for p in host.planes), host.codebook.to(device))
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                actual = bitplane_cuda_triton.linear(x, payload)
                reference = F.linear(x, decode_prefix(host, dtype=dtype).to(device))
            tolerance = {torch.float16: (0.01, 0.02), torch.bfloat16: (0.03, 0.05),
                         torch.float32: (1e-4, 1e-4)}[dtype]
            assert actual.dtype == dtype and actual.shape == (token_count, rows)
            torch.testing.assert_close(actual, reference, rtol=tolerance[0], atol=tolerance[1])


@pytest.mark.skipif(os.environ.get("MIRAI_ENABLE_CUDA_PROBE") != "1", reason="requires an exclusive CUDA lease")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_bundled_cuda_device_payload_contract_and_input_layouts(monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    geometry = PrefixGeometry(experts=2, rows=7, columns=15, group_size=3)
    host = _synthetic_prefix(geometry, expert=1, depth=5)
    payload = PrefixSlice(geometry, host.depth, tuple(p.to(device) for p in host.planes), host.codebook.to(device))
    x = torch.randn(2, 3, 15, device=device, dtype=torch.float16)
    with torch.no_grad():
        reference = F.linear(x, decode_prefix(host, dtype=x.dtype).to(device))

    def reject_cpu(*_args, **_kwargs):
        raise AssertionError("the provider must not copy payload tensors to the host")

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with monkeypatch.context() as patch, torch.cuda.stream(stream), torch.no_grad():
        patch.setattr(torch.Tensor, "cpu", reject_cpu)
        actual = bitplane_cuda_triton.linear(x, payload)
        empty = bitplane_cuda_triton.linear(x[:0], payload)
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.testing.assert_close(actual, reference, rtol=0.01, atol=0.02)
    assert empty.shape == (0, 3, geometry.rows)
    with torch.no_grad(), pytest.raises(ValueError, match="supports float16"):
        bitplane_cuda_triton.linear(x.double(), payload)
    with torch.no_grad(), pytest.raises(ValueError, match="width"):
        bitplane_cuda_triton.linear(x[..., :-1], payload)
    with torch.enable_grad(), pytest.raises(RuntimeError, match="backward contract"):
        bitplane_cuda_triton.linear(x, payload)


@pytest.mark.skipif(os.environ.get("MIRAI_ENABLE_GDS_PROBE") != "1", reason="requires an explicitly enabled GDS mount")
def test_gds_prefix_ranges_authenticate_and_match_reference(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from mirai.core.models.compressed_weights.packed.packed_storage_alignment import save_safetensors_with_storage_alignment
    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping

    assert torch.cuda.is_available(), "the GDS probe requires CUDA"
    spec, tensors = pack_prefix_weights(
        torch.linspace(-2, 3, 2 * 4 * 1024).reshape(2, 4, 1024),
        group_size=1024, prefix="experts", iterations=2,
    )
    geometry = read_prefix(tensors, spec, 1, 2).geometry
    device = torch.device("cuda", torch.cuda.current_device())
    native = require_bitplane_cuda_provider(device=device, geometry=geometry, depth=2)
    accepted, verifier = _device_payload_contract(native, device=device, geometry=geometry, depth=2, required=True)
    assert accepted
    for length in (1, 55, 56, 63, 64, 65, 4097):
        raw = bytes(index % 251 for index in range(length))
        value = torch.tensor(list(raw), dtype=torch.uint8, device=device)
        digest = verifier(value)
        assert digest.device == device and digest.dtype == torch.uint8 and tuple(digest.shape) == (32,)
        assert bytes(digest.cpu().tolist()) == hashlib.sha256(raw).digest()

    path = tmp_path / "prefix.safetensors"
    save_safetensors_with_storage_alignment(save_file, tensors, path, metadata={}, alignment_bytes=4096)
    totals = []
    for depth in (2, 8):
        native = require_bitplane_cuda_provider(device=device, geometry=geometry, depth=depth)
        accepted, verifier = _device_payload_contract(native, device=device, geometry=geometry, depth=depth, required=True)
        assert accepted
        with StreamingPackedTensorMapping(path, backend="gds") as source:
            initial = source.snapshot()
            calls = []
            get_device = source.get_slices_to_device

            def track(key, indices, *, _calls=calls, _get_device=get_device, **kwargs):
                _calls.append((key, tuple(indices)))
                return _get_device(key, indices, **kwargs)

            def reject_host(*_args, **_kwargs):
                raise AssertionError("GDS must not read payloads through a host range")

            monkeypatch.setattr(source, "get_slices_to_device", track)
            monkeypatch.setattr(source, "_read_region", reject_host)
            with pytest.raises(RuntimeError, match="SHA-256 verifier"):
                read_prefix_device(source, spec, 1, depth, device=device, sha256_device=None)
            assert source.snapshot()["gds_read_ops"] == 0
            payload = read_prefix_device(source, spec, 1, depth, device=device, sha256_device=verifier)
            assert calls == [(name, (1,)) for name in spec["names"]["planes"][:depth]] + [
                (spec["names"]["books"][depth - 1], (1,))
            ]
            assert all(value.device == device and value.is_contiguous() for value in (*payload.planes, payload.codebook))
            stats = source.snapshot()
            requested = depth * geometry.plane_bytes + geometry.groups * (1 << depth) * 4
            assert stats["gds_requested_bytes"] == requested
            assert stats["gds_read_ops"] == depth + 1 and stats["h2d_bytes"] == 0
            assert stats["gds_read_bytes"] == requested + stats["gds_overread_bytes"]
            assert stats["gds_overread_bytes"] > 0
            assert stats["storage_read_bytes"] == initial["storage_read_bytes"] + stats["gds_read_bytes"]
            totals.append(stats["storage_read_bytes"])
            x = torch.randn(4, geometry.columns, device=device, dtype=torch.bfloat16)
            with torch.no_grad():
                actual = native.linear(x, payload)
                reference = F.linear(x, decode_prefix(read_prefix(tensors, spec, 1, depth), device=device, dtype=x.dtype))
            torch.testing.assert_close(actual, reference, rtol=0.03, atol=0.05)
            bad = copy.deepcopy(spec)
            bad["sha256"]["planes"][0][1] = "0" * 64
            with pytest.raises(ValueError, match="corrupt or mismatched"):
                read_prefix_device(source, bad, 1, depth, device=device, sha256_device=verifier)
    assert totals[0] < totals[1]


@pytest.mark.skipif(os.environ.get("MIRAI_ENABLE_GDS_PROBE") != "1", reason="requires an explicitly enabled GDS mount")
def test_gds_routed_prefix_mlp_matches_reference(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from mirai.core.models.compressed_weights.packed.packed_storage_alignment import save_safetensors_with_storage_alignment
    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
    from mirai.core.moe.storage.physical_weights import PhysicalWeightProviderContext

    assert torch.cuda.is_available(), "the GDS probe requires CUDA"
    torch.manual_seed(641)
    spec, tensors = pack_prefix_weights(torch.randn(2, 32, 32), group_size=32, prefix="experts", iterations=2)
    path = tmp_path / "routed.safetensors"
    save_safetensors_with_storage_alignment(save_file, tensors, path, metadata={}, alignment_bytes=4096)
    device = torch.device("cuda", torch.cuda.current_device())
    tokens = torch.randn(1, 32, device=device, dtype=torch.bfloat16)
    scores = torch.tensor([[0.75]], device=device)
    experts = torch.tensor([[1]], device=device)
    depth = precision_for_route(0.75, 0, 1)

    with StreamingPackedTensorMapping(path, backend="gds") as source:
        def reject_host(*_args, **_kwargs):
            raise AssertionError("GDS must not read payloads through a host range")

        monkeypatch.setattr(source, "_read_region", reject_host)
        provider = PagedBitplanePhysicalWeightProvider(PhysicalWeightProviderContext(
            module_name="experts", num_experts=2, shapes={key: (2, 32, 32) for key in ("w1", "w2", "w3")},
            spec={"name": "paged_bitplane", "schema_version": 1, "source_fingerprint": "sha256:" + "a" * 64,
                  "projections": {key: spec for key in ("w1", "w2", "w3")}}, tensors=source,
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

        with torch.no_grad(), bitplane_denoising_step(0, 1):
            output = routed_prefix_mlp(Owner(), tokens, scores, experts)
            weight = decode_prefix(read_prefix(tensors, spec, 1, depth), device=device, dtype=tokens.dtype)
            expected = (F.linear(F.silu(F.linear(tokens, weight)) * F.linear(tokens, weight), weight) * scores).to(tokens.dtype)
        torch.testing.assert_close(output, expected, rtol=0.08, atol=0.1)
        stats = source.snapshot()
        geometry = provider.projection_geometry("w1")
        assert stats["gds_read_ops"] == 3 * (depth + 1)
        assert stats["gds_requested_bytes"] == 3 * (depth * geometry.plane_bytes + geometry.groups * (1 << depth) * 4)
        assert stats["h2d_bytes"] == 0
