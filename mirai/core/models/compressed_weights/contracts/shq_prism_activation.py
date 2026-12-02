"""Contracts for calibrated Prism activation quantization in packed experts."""

from __future__ import annotations

import copy
import weakref

import pytest
import torch
import torch.nn.functional as F

from mirai.core.models.compressed_weights.contracts.shq_prism_int8mx import (
    _shq_expert_artifact, _shq_expert_owner,
)
from mirai.core.models.compressed_weights.quantization.shq_prism_int8mx import (
    PrismRotation, SHQArtifact, prism_affine_int4, prism_rotate, shq_dequantize,
)


def _reference_project(packed, manifest, owner, rows, key, expert):
    spec = manifest["modules"]["experts"]
    provider = spec["physical_weight_provider"]
    raw = provider["projections"][key]
    rotation = raw["rotation"]
    state = PrismRotation(packed[rotation["w"]].to(rows.device),
                          packed[rotation["y"]].to(rows.device), rotation["group_size"])
    payload = SHQArtifact(
        packed[raw["indices"]][expert].to(rows.device),
        packed[raw["scales"]][expert].to(rows.device),
        packed[raw["lut"]].to(rows.device),
        packed[raw["multipliers"]][expert].to(rows.device),
        tuple(spec["shapes"][key][1:]), provider["bits"],
    )
    weight = shq_dequantize(payload, dtype=torch.float64).to(rows.dtype).detach()
    quantized = prism_affine_int4(prism_rotate(rows, state), state.group_size)
    work_dtype = torch.float32 if rows.dtype in (torch.float16, torch.bfloat16) else rows.dtype
    result = (quantized.to(work_dtype) @ weight.to(work_dtype).T).to(rows.dtype)
    if key in owner.expert_lora:
        adapter = owner.expert_lora[key]
        a = adapter.lora_a[expert].to(dtype=rows.dtype, device=rows.device)
        b = adapter.lora_b[expert].to(dtype=rows.dtype, device=rows.device)
        result = result + F.linear(F.linear(rows, a), b)
    return result


def _reference_route(packed, manifest, owner, tokens, scores, routes):
    output = torch.zeros_like(tokens, dtype=torch.float32)
    for expert in range(owner.num_experts):
        positions = torch.nonzero(routes == expert, as_tuple=False)
        if positions.numel() == 0:
            continue
        token_ids, slots = positions[:, 0], positions[:, 1]
        rows = tokens.index_select(0, token_ids)
        gate = _reference_project(packed, manifest, owner, rows, "w1", expert)
        up = _reference_project(packed, manifest, owner, rows, "w3", expert)
        hidden = F.silu(gate) * up
        values = _reference_project(packed, manifest, owner, hidden, "w2", expert)
        output = output.index_add(0, token_ids, values.float() * scores[token_ids, slots].float().unsqueeze(1))
    return output.to(tokens.dtype)


def _assert_routed_contract(device, dtype):
    _, _, _, packed, manifest, _, _ = _shq_expert_artifact(rotated=True, activation_int4=True)
    owner = _shq_expert_owner(packed, manifest).to(device)
    torch.manual_seed(874)
    for key in ("w1", "w2", "w3"):
        adapter = owner.attach_expert_lora(tensor_name=key, adapter_name=key, rank=2, alpha=2).to(device)
        with torch.no_grad():
            adapter.lora_a.uniform_(-0.2, 0.2)
            adapter.lora_b.uniform_(-0.2, 0.2)
    inputs = torch.randn(5, 4, device=device, dtype=dtype, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_()
    scores = torch.tensor([[.7, .3], [.2, .8], [.5, .5], [.6, .4], [.1, .9]],
                          device=device, requires_grad=True)
    reference_scores = scores.detach().clone().requires_grad_()
    routes = torch.tensor([[0, 1], [1, 0], [1, 0], [0, 1], [0, 1]], device=device)
    provider = owner._physical_weight_provider
    decoded = []
    materialize = provider.materialize_rotated_expert

    def tracked(*args, **kwargs):
        weight = materialize(*args, **kwargs)
        decoded.append(weakref.ref(weight))
        return weight

    def no_original_basis(*args, **kwargs):
        raise AssertionError("activation execution must decode directly in the transformed basis")

    provider.materialize_rotated_expert = tracked
    provider.materialize_expert = no_original_basis
    actual = owner.run_direct_routed(inputs, scores, routes)
    assert len(decoded) == 6 and all(item() is None for item in decoded)
    expected = _reference_route(packed, manifest, owner, reference_inputs, reference_scores, routes)
    tol = 5e-2 if dtype == torch.bfloat16 else 5e-5
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    actual_loss, reference_loss = actual.float().square().mean(), expected.float().square().mean()
    torch.testing.assert_close(actual_loss, reference_loss, rtol=tol, atol=tol)
    parameters = tuple(parameter for adapter in owner.expert_lora.values() for parameter in adapter.parameters())
    actual_grad = torch.autograd.grad(actual_loss, (inputs, scores, *parameters))
    expected_grad = torch.autograd.grad(reference_loss, (reference_inputs, reference_scores, *parameters))
    for left, right in zip(actual_grad, expected_grad):
        torch.testing.assert_close(left, right, rtol=tol, atol=tol)
    assert len(decoded) == 12 and all(item() is None for item in decoded)
    assert all(not value.requires_grad and value.grad is None for value in packed.values())


def test_activation_int4_routed_output_loss_and_gradients():
    _assert_routed_contract("cpu", torch.float32)


def test_activation_int4_decodes_rotated_weights_and_changes_nontrivial_groups():
    _, _, _, packed, manifest, _, _ = _shq_expert_artifact(rotated=True, activation_int4=True)
    owner = _shq_expert_owner(packed, manifest)
    provider = owner._physical_weight_provider
    raw = manifest["modules"]["experts"]["physical_weight_provider"]["projections"]["w1"]
    state = PrismRotation(packed[raw["rotation"]["w"]], packed[raw["rotation"]["y"]], 4)
    rows = torch.tensor([[0.13, -1.7, 0.35, 2.4]])
    rotated = prism_rotate(rows, state)
    assert not torch.equal(prism_affine_int4(rotated, 4), rotated)
    decoded = provider.materialize_rotated_expert("w1", 0, dtype=torch.float64, device="cpu")
    original = provider.materialize_expert("w1", 0, dtype=torch.float64, device="cpu")
    torch.testing.assert_close(prism_rotate(decoded, state, inverse=True), original, rtol=0, atol=0)
    assert not torch.equal(decoded, original)


def test_activation_int4_sorted_and_empty_routes():
    _, _, _, packed, manifest, _, _ = _shq_expert_artifact(rotated=True, activation_int4=True)
    owner = _shq_expert_owner(packed, manifest)
    tokens = torch.randn(5, 4, requires_grad=True)
    counts = torch.tensor([3, 2])
    routes = torch.tensor([[0], [0], [0], [1], [1]])
    sorted_output = owner.run_for_loop(tokens, counts)
    routed_output = owner.run_direct_routed(tokens, torch.ones(5, 1), routes)
    torch.testing.assert_close(sorted_output, routed_output, rtol=1e-5, atol=1e-6)
    left = torch.autograd.grad(sorted_output.square().sum(), tokens, retain_graph=True)[0]
    right = torch.autograd.grad(routed_output.square().sum(), tokens)[0]
    torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
    empty = torch.empty(0, 4, requires_grad=True)
    owner.run_for_loop(empty, torch.tensor([0, 0])).sum().backward()
    assert empty.grad.shape == empty.shape
    with pytest.raises(ValueError, match="finite"):
        owner.run_direct_routed(torch.full((1, 4), float("nan")), torch.ones(1, 1), routes[:1])


def test_activation_int4_requires_calibration_and_valid_versioned_lineage(tmp_path):
    from mirai.core.models.compressed_weights.packed.packed_state import (
        export_compressed_weights_packed_state, load_compressed_weights_packed_tensors,
        read_compressed_weights_packed_state_manifest, save_compressed_weights_packed_tensors,
    )
    from mirai.core.models.compressed_weights.quantization.shq_prism_artifact import (
        SHQPrismPhysicalWeightProvider, transform_packed_state_shq_prism,
    )
    from mirai.core.moe.storage.physical_weights import (
        PhysicalWeightProviderContext, validate_physical_weight_provider_selection,
    )

    _, tensors, source, packed, manifest, _, _ = _shq_expert_artifact(rotated=True, activation_int4=True)
    with pytest.raises(ValueError, match="calibrated rotations"):
        transform_packed_state_shq_prism(tensors, source, source_fingerprint="sha256:" + "a" * 64,
                                        activation_int4=True, max_artifact_bytes=100000,
                                        max_projection_elements=1000, allow_noncompressing=True)
    spec = manifest["modules"]["experts"]
    descriptor = spec["physical_weight_provider"]
    assert descriptor["schema_version"] == 2 and descriptor["activation_quantization"] == "affine_int4"
    assert manifest["shq_prism_transform"]["schema_version"] == 2
    assert validate_physical_weight_provider_selection(manifest, "shq_prism") == {"shq_prism"}
    for invalid in ("off", "int8", None):
        bad = copy.deepcopy(descriptor)
        bad["activation_quantization"] = invalid
        with pytest.raises(ValueError, match="descriptor"):
            SHQPrismPhysicalWeightProvider(PhysicalWeightProviderContext("experts", 2, spec["shapes"], bad, packed))
    bad = copy.deepcopy(descriptor)
    bad["projections"]["w2"]["rotation"] = None
    with pytest.raises(ValueError, match="rotation|calibration"):
        SHQPrismPhysicalWeightProvider(PhysicalWeightProviderContext("experts", 2, spec["shapes"], bad, packed))
    path = save_compressed_weights_packed_tensors(tmp_path / "activation.safetensors", packed, manifest)
    restored_manifest = read_compressed_weights_packed_state_manifest(path)
    restored_tensors = load_compressed_weights_packed_tensors(path)
    restored = _shq_expert_owner(restored_tensors, restored_manifest)
    root = torch.nn.Module()
    root.experts = restored
    exported_tensors, exported_manifest = export_compressed_weights_packed_state(root)
    reloaded = _shq_expert_owner(exported_tensors, exported_manifest)
    assert reloaded._physical_weight_provider.manifest_spec() == descriptor
    assert reloaded._physical_weight_provider.activation_int4
    for name in packed:
        assert torch.equal(packed[name], exported_tensors[name])
    bad_manifest = copy.deepcopy(manifest)
    bad_manifest["shq_prism_transform"]["activation_quantization"] = "off"
    with pytest.raises(ValueError, match="lineage"):
        _shq_expert_owner(packed, bad_manifest)
    legacy = _shq_expert_artifact(rotated=True)[4]["modules"]["experts"]
    mixed = copy.deepcopy(manifest)
    mixed["modules"]["other"] = legacy
    with pytest.raises(ValueError, match="lineage"):
        validate_physical_weight_provider_selection(mixed, "shq_prism")
    with pytest.raises(ValueError, match="lineage"):
        _shq_expert_owner(packed, mixed)
    root.other = _shq_expert_owner(*_shq_expert_artifact(rotated=True)[3:5])
    with pytest.raises(ValueError, match="lineage"):
        export_compressed_weights_packed_state(root)


@pytest.mark.parametrize("field", ["indices", "rotation"])
def test_activation_int4_rejects_mutation_and_provider_rebinding(field):
    _, _, _, packed, manifest, _, _ = _shq_expert_artifact(rotated=True, activation_int4=True)
    owner = _shq_expert_owner(packed, manifest)
    rows = torch.randn(2, 4, requires_grad=True)
    result = owner.run_direct_routed(rows, torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.long))
    raw = manifest["modules"]["experts"]["physical_weight_provider"]["projections"]["w1"]
    name = raw["indices"] if field == "indices" else raw["rotation"]["w"]
    packed[name].add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        result.sum().backward()

    _, _, _, packed, manifest, _, _ = _shq_expert_artifact(rotated=True, activation_int4=True)
    owner = _shq_expert_owner(packed, manifest)
    result = owner.run_direct_routed(rows, torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.long))
    owner._physical_weight_provider = _shq_expert_owner(packed, manifest)._physical_weight_provider
    with pytest.raises(RuntimeError, match="provider changed"):
        result.sum().backward()
