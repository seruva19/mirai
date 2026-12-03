"""CPU contracts for trainable video sparse quantized attention."""

import copy
import math

import pytest
import torch

from mirai.config.schema import AdapterConfig, MemoryConfig, ModelConfig, ModelParams, TrainingConfig
from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
from mirai.core.models.nvfp4_sparse_attention import (
    VSQACoarseGate, VSQATrainingContext, VSQATrainingPolicy, _nvfp4,
    vsqa_training_attention,
)
from mirai.core.persistence.checkpoints import save_checkpoint
from mirai.core.training.adapters import (
    adapter_state_to_diffusers, adapter_state_to_kohya, load_adapter_payload,
    normalize_adapter_state, save_kohya_adapter_safetensors,
)


def _policy(**updates):
    values = dict(cube=(1, 1, 2), sparsity=.5, quant_start_step=2,
                  sparse_start_step=4, max_score_elements=10000)
    values.update(updates)
    return VSQATrainingPolicy(**values)


def _pipeline(tmp_path, *, enabled=True, base_seed=741):
    torch.manual_seed(base_seed)
    options = {} if enabled is None else dict(
        vsqa_training=enabled, vsqa_cube=[1, 1, 2], vsqa_sparsity=.5,
        vsqa_quant_start_step=2, vsqa_sparse_start_step=4,
    )
    model = ModelConfig(type="lingbot-video", path=str(tmp_path), dtype="fp32", params=ModelParams(
        variant="tiny-video", latent_channels=2, num_experts=4, experts_per_token=2,
        shared_experts=1, hidden_size=16, num_layers=2, attention_heads=2, patch_size=2,
        **options,
    ))
    pipeline = LingBotVideoPipeline(model)
    pipeline.set_adapter_config(AdapterConfig(rank=2, alpha=2.))
    with torch.no_grad():
        for block in pipeline.transformer.blocks:
            block.scale_shift_table.fill_(.35)
    return pipeline


def _ste(value):
    return value + (_nvfp4(value.detach()) - value).detach()


def _explicit_reference(query, key, value, gate):
    # Two cubes of two video tokens followed by one globally visible text token.
    q, k, v = (t.float().transpose(1, 2) for t in (query, key, value))
    qp = torch.stack((q[..., :2, :].mean(-2), q[..., 2:4, :].mean(-2)), -2)
    kp = torch.stack((k[..., :2, :].mean(-2), k[..., 2:4, :].mean(-2)), -2)
    vp = torch.stack((v[..., :2, :].mean(-2), v[..., 2:4, :].mean(-2)), -2)
    coarse_scores = qp @ kp.transpose(-1, -2) / math.sqrt(query.shape[-1])
    selected = coarse_scores.detach().argmax(-1)
    allowed = torch.ones((1, 1, 5, 5), dtype=torch.bool)
    for row in range(4):
        chosen = int(selected[0, 0, row // 2])
        for col in range(4):
            allowed[0, 0, row, col] = col // 2 == chosen
    scores = _ste(q) @ _ste(k).transpose(-1, -2) / math.sqrt(query.shape[-1])
    probs = torch.softmax(scores.masked_fill(~allowed, -torch.inf), -1)
    fine = _ste(probs) @ _ste(v)
    pooled = torch.softmax(coarse_scores, -1) @ vp
    coarse = torch.cat((pooled[..., :1, :].expand(-1, -1, 2, -1),
                        pooled[..., 1:, :].expand(-1, -1, 2, -1)), -2)
    gated = (query[:, :4].float() * gate.scale + gate.bias).transpose(1, 2) * coarse
    return torch.cat((fine[..., :4, :] + gated, fine[..., 4:, :]), -2).transpose(1, 2)


def test_stages_and_default_config_are_explicit():
    policy = _policy()
    assert [policy.stage(x) for x in (0, 1, 2, 3, 4, 5)] == [
        "dense", "dense", "quantized", "quantized", "sparse_quantized", "sparse_quantized"]
    assert not TrainingConfig.from_dict({}).model.params.vsqa_training
    with pytest.raises(ValueError):
        _policy(quant_start_step=4, sparse_start_step=3)
    with pytest.raises(ValueError):
        TrainingConfig.from_dict({"model": {"params": {"vsqa_cube": [1, 0, 2]}}})


def test_sparse_output_loss_and_input_and_gate_gradients_match_explicit_equations():
    torch.manual_seed(202)
    q, k, v = (torch.randn(1, 5, 1, 3, requires_grad=True) for _ in range(3))
    gate = VSQACoarseGate(1, 3)
    with torch.no_grad():
        gate.scale.fill_(.2)
        gate.bias.fill_(-.1)
    context = VSQATrainingContext(_policy(), (1, 1, 4), "sparse_quantized")
    actual = vsqa_training_attention(q, k, v, context=context, gate=gate)
    expected = _explicit_reference(q, k, v, gate)
    torch.testing.assert_close(actual, expected)
    weights = torch.linspace(-1., 1., actual.numel()).reshape_as(actual)
    loss = (actual * weights).sum()
    reference_loss = (expected * weights).sum()
    torch.testing.assert_close(loss, reference_loss)
    arguments = (q, k, v, gate.scale, gate.bias)
    grads = torch.autograd.grad(loss, arguments, retain_graph=True)
    refs = torch.autograd.grad(reference_loss, arguments)
    for observed, reference in zip(grads, refs):
        torch.testing.assert_close(observed, reference, rtol=1e-5, atol=1e-6)
    assert all(torch.isfinite(grad).all() for grad in grads)
    assert grads[-1].abs().sum() > 0


def test_one_cube_zero_gate_is_quantized_dense_and_autocast_is_controlled():
    torch.manual_seed(22)
    q, k, v = (torch.randn(1, 5, 2, 4, requires_grad=True) for _ in range(3))
    gate = VSQACoarseGate(2, 4)
    policy = _policy(cube=(1, 1, 4))
    dense = VSQATrainingContext(policy, (1, 1, 4), "quantized")
    sparse = VSQATrainingContext(policy, (1, 1, 4), "sparse_quantized")
    expected = vsqa_training_attention(q, k, v, context=dense, gate=gate)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = vsqa_training_attention(q, k, v, context=sparse, gate=gate)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual_grads = torch.autograd.grad(actual.square().sum(), (q, k, v), retain_graph=True)
    dense_grads = torch.autograd.grad(expected.square().sum(), (q, k, v))
    for actual_grad, dense_grad in zip(actual_grads, dense_grads):
        torch.testing.assert_close(actual_grad, dense_grad)


def test_score_budget_rejects_before_quantization(monkeypatch):
    from mirai.core.models import nvfp4_sparse_attention as owner
    monkeypatch.setattr(owner, "vsqa_fake_nvfp4", lambda value: pytest.fail("quantized before budget check"))
    q = torch.ones(1, 5, 1, 2)
    context = VSQATrainingContext(_policy(max_score_elements=24), (1, 1, 4), "quantized")
    with pytest.raises(ValueError, match="score element limit"):
        vsqa_training_attention(q, q, q, context=context, gate=VSQACoarseGate(1, 2))


def test_disabled_native_path_preserves_output_loss_and_gradients(tmp_path):
    baseline = _pipeline(tmp_path, enabled=None).train()
    disabled = _pipeline(tmp_path, enabled=False).train()
    sample = torch.randn(1, 2, 2, 4, 4)
    text = torch.randn(1, 3, 16)
    runs = []
    for pipeline in (baseline, disabled):
        assert not pipeline.supports_vsqa_training_progress()
        assert not any("_mirai_vsqa_gate" in name for name, _ in pipeline.transformer.named_parameters())
        latent = sample.clone().requires_grad_()
        output = pipeline(latent, torch.tensor([.8]), {"t5": text})
        loss = output.square().mean()
        loss.backward()
        gradients = {name: parameter.grad.clone() for name, parameter in pipeline.get_named_trainable_parameters()
                     if parameter.grad is not None}
        runs.append((output, loss, latent.grad, gradients))
    for actual, expected in zip(runs[0][:3], runs[1][:3]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert runs[0][3].keys() == runs[1][3].keys()
    for name in runs[0][3]:
        torch.testing.assert_close(runs[0][3][name], runs[1][3][name], rtol=0, atol=0)


def test_lora_gate_checkpoint_and_safetensors_round_trip(tmp_path):
    pipeline = _pipeline(tmp_path)
    pipeline.set_vsqa_training_progress(step=7)
    for gate in pipeline._vsqa_gates().values():
        with torch.no_grad():
            gate.scale.fill_(.125)
            gate.bias.fill_(.25)
        assert all(parameter.requires_grad for parameter in gate.parameters())
    state = pipeline.state_dict()
    assert state["vsqa_training"]["version"] == 2
    assert state["vsqa_training"]["base_fingerprint"].startswith("sha256:")
    for convert in (adapter_state_to_kohya, adapter_state_to_diffusers):
        with pytest.raises(ValueError, match="safetensors extension"):
            convert(state)
    gate_ids = {id(parameter) for gate in pipeline._vsqa_gates().values() for parameter in gate.parameters()}
    assert gate_ids <= {id(parameter) for _, parameter in pipeline.get_named_trainable_parameters()}
    pt_path = tmp_path / "adapter.pt"
    safe_path = tmp_path / "adapter.safetensors"
    save_checkpoint(pt_path, {"adapter_state": state})
    save_kohya_adapter_safetensors(safe_path, adapter_state=state, rank=2, alpha=2.,
                                  target_modules=["to_q"], model_path=str(tmp_path))
    for path in (pt_path, safe_path):
        restored = _pipeline(tmp_path)
        restored.load_adapter_state(normalize_adapter_state(load_adapter_payload(path)))
        assert restored.state_dict()["vsqa_training"]["base_fingerprint"] == state["vsqa_training"]["base_fingerprint"]
        restored.validate_vsqa_resume_step(restored.state_dict(), 7)
        for name, gate in restored._vsqa_gates().items():
            torch.testing.assert_close(gate.scale, pipeline._vsqa_gates()[name].scale)
            torch.testing.assert_close(gate.bias, pipeline._vsqa_gates()[name].bias)
        with pytest.raises(ValueError, match="committed training step"):
            restored.validate_vsqa_resume_step(restored.state_dict(), 8)
    broken = copy.deepcopy(state)
    broken["vsqa_training"]["policy"]["sparsity"] = .7
    with pytest.raises(ValueError, match="lineage"):
        _pipeline(tmp_path).load_adapter_state(broken)
    broken = copy.deepcopy(state)
    broken["vsqa_training"]["gates"].pop(next(iter(broken["vsqa_training"]["gates"])))
    with pytest.raises(ValueError, match="gate set"):
        _pipeline(tmp_path).load_adapter_state(broken)
    with pytest.raises(ValueError, match="requires model.params.vsqa_training"):
        _pipeline(tmp_path, enabled=False).load_adapter_state(state)


def test_base_fingerprint_rejects_different_weights_and_ignores_mutable_state(tmp_path):
    source = _pipeline(tmp_path)
    source.set_vsqa_training_progress(step=7)
    original = source.state_dict()["vsqa_training"]["base_fingerprint"]
    with torch.no_grad():
        next(parameter for name, parameter in source.transformer.named_parameters()
             if "lora_" in name).add_(1)
        next(iter(source._vsqa_gates().values())).scale.add_(1)
        source.transformer.blocks[0].ffn.router.e_score_correction_bias.add_(1)
    state = source.state_dict()
    assert state["vsqa_training"]["base_fingerprint"] == original
    restored = _pipeline(tmp_path)
    restored.load_adapter_state(state)
    assert restored.state_dict()["vsqa_training"]["base_fingerprint"] == original
    with pytest.raises(ValueError, match="base weight lineage"):
        _pipeline(tmp_path, base_seed=742).load_adapter_state(state)


def test_v1_resume_remains_v1_without_claiming_verified_base(tmp_path):
    state = _pipeline(tmp_path).state_dict()
    state["vsqa_training"]["version"] = 1
    del state["vsqa_training"]["base_fingerprint"]
    restored = _pipeline(tmp_path, base_seed=742)
    restored.load_adapter_state(state)
    resumed = restored.state_dict()["vsqa_training"]
    assert resumed["version"] == 1
    assert "base_fingerprint" not in resumed
    path = tmp_path / "legacy.safetensors"
    save_kohya_adapter_safetensors(path, adapter_state=restored.state_dict(), rank=2,
                                  alpha=2., target_modules=["to_q"], model_path=str(tmp_path))
    saved = normalize_adapter_state(load_adapter_payload(path))["vsqa_training"]
    assert saved["version"] == 1 and "base_fingerprint" not in saved


def test_packed_identity_hashes_once_and_detects_changes_during_load(tmp_path, monkeypatch):
    from mirai.core.models.lingbot_video import vsqa_lineage

    path = tmp_path / "base.safetensors"
    path.write_bytes(b"packed base")
    fingerprint = vsqa_lineage.packed_artifact_fingerprint
    calls = []

    def counted(candidate):
        calls.append(candidate)
        return fingerprint(candidate)

    monkeypatch.setattr(vsqa_lineage, "packed_artifact_fingerprint", counted)
    identity = vsqa_lineage.PackedBaseIdentity(str(path), {"format": "int8"})
    identity.validate_loaded()
    identity.validate_loaded()
    assert len(calls) == 1
    path.write_bytes(b"changed packed base")
    with pytest.raises(ValueError, match="changed while loading"):
        identity.validate_loaded()


def test_resident_packed_base_lineage_includes_residual_weights(tmp_path):
    from mirai.core.models.compressed_weights import (
        load_compressed_weights_packed_tensors, read_compressed_weights_packed_state_manifest,
        save_compressed_weights_packed_state, save_compressed_weights_packed_tensors,
    )

    model = copy.deepcopy(_pipeline(tmp_path, enabled=False).model_config)
    base = LingBotVideoPipeline(model)
    base.enable_quantized_frozen_weights("int8", strategy="compressed_weights")
    path = save_compressed_weights_packed_state(tmp_path / "base.safetensors", base.transformer)
    tensors = load_compressed_weights_packed_tensors(path)
    manifest = read_compressed_weights_packed_state_manifest(path)
    residual = next(name for name in manifest["residual_tensors"] if name.endswith("scale_shift_table"))
    key = manifest["residual_tensors"][residual]
    tensors[key] = tensors[key].clone().add_(1)
    other = save_compressed_weights_packed_tensors(tmp_path / "other.safetensors", tensors, manifest)
    model.params.vsqa_training = True

    def packed(candidate, preload="ram"):
        memory = MemoryConfig(frozen_weight_quantization="int8",
                              frozen_weight_packed_state_path=str(candidate),
                              packed_state_preload=preload)
        pipeline = LingBotVideoPipeline(model, memory_config=memory)
        pipeline.set_adapter_config(AdapterConfig(rank=2, alpha=2.))
        return pipeline

    source = packed(path)
    source.set_vsqa_training_progress(step=5)
    state = source.state_dict()
    restored = packed(path, preload="pinned")
    restored.load_adapter_state(state)
    assert restored.state_dict()["vsqa_training"]["base_fingerprint"] == state["vsqa_training"]["base_fingerprint"]
    with pytest.raises(ValueError, match="base weight lineage"):
        packed(other).load_adapter_state(state)
    with pytest.raises(ValueError, match="disk streaming"):
        packed(path, preload="off")


def test_native_packed_isolation_checkpointed_gate_and_lora_gradients(tmp_path):
    pipeline = _pipeline(tmp_path).train()
    pipeline.set_gradient_checkpointing("standard")
    pipeline.set_vsqa_training_progress(step=4)
    sample = torch.randn(2, 2, 2, 4, 4, requires_grad=True)
    text = torch.randn(2, 3, 16)
    timestep = torch.tensor([.8, .8])
    first = pipeline(sample, timestep, {"t5": text})
    first_grad = torch.autograd.grad(first[0].square().sum(), sample, retain_graph=True)[0]
    changed = sample.detach().clone()
    changed[1].add_(10.)
    changed.requires_grad_()
    changed_text = text.clone()
    changed_text[1].add_(10.)
    second = pipeline(changed, timestep, {"t5": changed_text})
    second_grad = torch.autograd.grad(second[0].square().sum(), changed, retain_graph=True)[0]
    torch.testing.assert_close(first[0], second[0])
    torch.testing.assert_close(first_grad[0], second_grad[0])
    assert torch.count_nonzero(first_grad[1]) == 0
    second.square().mean().backward()
    named = dict(pipeline.get_named_trainable_parameters())
    assert any("_mirai_vsqa_gate" in name and p.grad is not None and p.grad.abs().sum() > 0
               for name, p in named.items())
    assert any("lora_" in name and p.grad is not None and p.grad.abs().sum() > 0
               for name, p in named.items())
