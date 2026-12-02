"""CPU contracts for heterogeneous-rank physical SVD experts."""

import copy
import json

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.compressed_weights import CompressedGroupedExperts
from mirai.core.models.compressed_weights.factorization.expert_svd import ExpertSVDPhysicalWeightProvider
from mirai.core.models.compressed_weights.factorization.expert_svd_artifact import factorize_packed_state_expert_svd
from mirai.core.models.compressed_weights.packed.packed_state import (
    export_compressed_weights_packed_state, load_compressed_weights_packed_state,
    load_compressed_weights_packed_tensors, read_compressed_weights_packed_state_manifest,
    save_compressed_weights_packed_tensors,
)
from mirai.core.moe.runtime.expert_tier_cache import ExpertTierCostProfile, ExpertTierTensorLayout
from mirai.core.moe.storage.physical_weights import PhysicalWeightProviderContext


def make_provider(ranks=(1, 3), *, pin=False):
    torch.manual_seed(343)
    shapes = {"w1": (2, 6, 4), "w3": (2, 6, 4), "w2": (2, 4, 6)}
    tensors, projections = {}, {}
    for key, (_, out_features, in_features) in shapes.items():
        u = torch.cat([torch.randn(out_features * rank) * 0.1 for rank in ranks])
        vt = torch.cat([torch.randn(rank * in_features) * 0.1 for rank in ranks])
        tensors[key + "u"] = u.pin_memory() if pin else u
        tensors[key + "vt"] = vt.pin_memory() if pin else vt
        projections[key] = {"u": key + "u", "vt": key + "vt", "ranks": list(ranks)}
    spec = {"name": "expert_svd", "schema_version": 1, "projections": projections}
    provider = ExpertSVDPhysicalWeightProvider(PhysicalWeightProviderContext(
        module_name="layer", num_experts=2, shapes=shapes, spec=spec, tensors=tensors,
    ))
    return provider, shapes, tensors, spec


def make_owner(provider):
    owner = CompressedGroupedExperts.from_empty(
        num_experts=2, group_sizes=4, quant_format="int8",
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
    )
    owner.bind_physical_weight_provider(provider)
    return owner


def reconstructed_route(owner, x, scores, routes):
    output = torch.zeros_like(x)
    for token in range(len(x)):
        for slot in range(routes.shape[1]):
            expert = int(routes[token, slot])
            row = x[token:token + 1]

            def project(key, value, expert=expert):
                weight = owner._physical_weight_provider.materialize_expert(key, expert, dtype=x.dtype, device=x.device)
                result = F.linear(value, weight)
                adapter = owner.expert_lora[key] if key in owner.expert_lora else None
                return result if adapter is None else result + adapter(value, expert_idx=expert)

            value = project("w2", F.silu(project("w1", row)) * project("w3", row))
            index = torch.tensor([token], device=x.device)
            output = output.index_add(0, index, value * scores[token, slot])
    return output


@pytest.mark.parametrize("ranks", [(1, 3), (4, 4)])
def test_svd_routed_output_input_and_adapter_gradients_match_reconstructed_weights(ranks):
    provider, _, tensors, _ = make_provider(ranks)
    owner = make_owner(provider)
    adapter = owner.attach_expert_lora(tensor_name="w1", adapter_name="test", rank=2, alpha=2.0)
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.uniform_(-0.2, 0.2)
    x = torch.randn(4, 4, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    scores = torch.tensor([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5], [0.6, 0.4]])
    routes = torch.tensor([[0, 1], [1, 0], [1, 0], [0, 1]])
    actual = owner.run_direct_routed(x, scores, routes)
    expected = reconstructed_route(owner, reference_x, scores, routes)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    params = tuple(adapter.parameters())
    actual_grad = torch.autograd.grad(actual.square().sum(), (x, *params))
    expected_grad = torch.autograd.grad(expected.square().sum(), (reference_x, *params))
    for left, right in zip(actual_grad, expected_grad):
        torch.testing.assert_close(left, right, rtol=3e-5, atol=3e-6)
    assert all(not value.requires_grad and value.grad is None for value in tensors.values())


def test_factor_payload_validation_autocast_and_backward_mutation_guard():
    provider, shapes, tensors, spec = make_provider()
    malformed = copy.deepcopy(spec)
    malformed["projections"]["w1"]["ranks"] = [1, 5]
    with pytest.raises(ValueError, match="ranks"):
        ExpertSVDPhysicalWeightProvider(PhysicalWeightProviderContext("x", 2, shapes, malformed, tensors))
    owner = make_owner(provider)
    x = torch.randn(2, 4, requires_grad=True)
    routes, scores = torch.tensor([[0], [1]]), torch.ones(2, 1)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = owner.run_direct_routed(x, scores, routes)
    expected = reconstructed_route(owner, x, scores, routes)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    tensors["w1u"].add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        actual.sum().backward()


def test_svd_offline_full_rank_round_trip_and_byte_bound(tmp_path):
    source = CompressedGroupedExperts.from_empty(num_experts=2, group_sizes=4, quant_format="int8")
    for key, shape in (("w1", (2, 6, 4)), ("w3", (2, 6, 4)), ("w2", (2, 4, 6))):
        source.load_dense_weight(key, torch.randn(shape))
    root = torch.nn.Module()
    root.experts = source
    tensors, manifest = export_compressed_weights_packed_state(root)
    ranks = {"experts": {key: [4, 4] for key in ("w1", "w2", "w3")}}
    kwargs = dict(ranks=ranks, source_fingerprint="sha256:" + "a" * 64, factor_dtype="float32")
    with pytest.raises(MemoryError, match="byte bound"):
        factorize_packed_state_expert_svd(tensors, manifest, max_factor_bytes=1, **kwargs)
    with pytest.raises(ValueError, match="not smaller"):
        factorize_packed_state_expert_svd(tensors, manifest, max_factor_bytes=100000, **kwargs)
    factors, converted, report = factorize_packed_state_expert_svd(
        tensors, manifest, max_factor_bytes=100000, allow_noncompressing=True, **kwargs,
    )
    spec = converted["modules"]["experts"]
    provider = ExpertSVDPhysicalWeightProvider(PhysicalWeightProviderContext(
        "experts", 2, spec["shapes"], spec["physical_weight_provider"], factors,
    ))
    for key in ranks["experts"]:
        for expert in range(2):
            dense = source._dequantize_expert(key, expert, dtype=torch.float32, device=torch.device("cpu"))
            torch.testing.assert_close(provider.materialize_expert(key, expert, dtype=dense.dtype, device=dense.device),
                                       dense, rtol=1e-5, atol=1e-5)
    assert report["factor_bytes"] == sum(value.numel() * value.element_size() for value in factors.values())
    path = save_compressed_weights_packed_tensors(tmp_path / "factors.safetensors", factors, converted)
    restored = torch.nn.Module()
    restored.experts = CompressedGroupedExperts.from_empty(num_experts=2, group_sizes=4, quant_format="int8")
    load_compressed_weights_packed_state(restored, load_compressed_weights_packed_tensors(path),
                                         read_compressed_weights_packed_state_manifest(path))
    torch.testing.assert_close(
        restored.experts._physical_weight_provider.materialize_expert("w1", 0, dtype=torch.float32, device="cpu"),
        provider.materialize_expert("w1", 0, dtype=torch.float32, device="cpu"),
    )


def test_svd_profile_binds_orientation_and_variable_physical_bytes(tmp_path):
    provider, _, _, _ = make_provider()
    layout, identities, entries = {}, {}, []
    for expert in range(2):
        key = ("layer:w1", expert, "cuda:0")
        layout[key] = tuple(ExpertTierTensorLayout.from_tensor(t) for t in provider.physical_pair("w1", expert))
        identities[key] = provider.representation
        entries.append({"namespace": key[0], "expert": expert, "representation": provider.representation,
                        "tensors": [item.mapping() for item in layout[key]],
                        "resident_seconds": 0.1, "transfer_seconds": 0.2})
    payload = {"schema": "mirai.expert_tier_cost.v2", "device_name": "GPU", "capability": [8, 0],
               "entries": entries, "measurement": {"activation_dtype": "torch.bfloat16", "rows": 2,
                                                    "warmup": 1, "repeats": 2}}
    path = tmp_path / "cost.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    kwargs = dict(device="cuda:0", device_name="GPU", capability=(8, 0), layout=layout, representations=identities)
    profile = ExpertTierCostProfile.load(path, **kwargs)
    assert profile.costs[("layer:w1", 1, "cuda:0")].bytes == 3 * profile.costs[("layer:w1", 0, "cuda:0")].bytes
    assert profile.savings({("layer:w1", 0, "cuda:0"): 1})[("layer:w1", 0, "cuda:0")] > 0
    entries[0]["representation"] = "svd_v_u.v1"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="representation"):
        ExpertTierCostProfile.load(path, **kwargs)
