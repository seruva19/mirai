"""CPU contracts for checkpoint-bound LingBot VSQA inference."""

import copy
from types import SimpleNamespace

import pytest
import torch

from mirai.config.schema import AdapterConfig, TrainingConfig
from mirai.core.models.adapters.contracts.vsqa_training import _pipeline
from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline
from mirai.core.models.magi2_preview.flex_attention import resolve_magi2_flex_attention
from mirai.core.models.nvfp4_sparse_attention import VSQARequest
from mirai.core.training.adapters import (
    load_adapter_payload, normalize_adapter_state, save_kohya_adapter_safetensors,
)
from mirai.core.training.runtime.contract import validate_training_runtime_config


def _trained_state(tmp_path):
    source = _pipeline(tmp_path)
    source.set_vsqa_training_progress(step=5)
    for index, gate in enumerate(source._vsqa_gates().values()):
        with torch.no_grad():
            gate.scale.fill_(.125 * (index + 1))
            gate.bias.fill_(.25 * (index + 1))
    return source, source.state_dict()


def _inference_pipeline(source, backend="nvfp4_vsqa", *, base_seed=741):
    model = copy.deepcopy(source.model_config)
    model.params.vsqa_training = False
    model.attention_backend = backend
    torch.manual_seed(base_seed)
    pipeline = LingBotVideoPipeline(model)
    pipeline.set_adapter_config(AdapterConfig(rank=2, alpha=2.))
    with torch.no_grad():
        for block in pipeline.transformer.blocks:
            block.scale_shift_table.fill_(.35)
    return pipeline.eval()


def _inputs(batch=1):
    return torch.randn(batch, 2, 2, 4, 4), torch.tensor([.8] * batch), {"t5": torch.randn(batch, 3, 16)}


@pytest.mark.parametrize("backend", ["nvfp4_vsqa", "nvfp4_vsqa_native_qk", "nvfp4_vsqa_compiled_efq", "nvfp4_vsqa_cuda"])
def test_native_lingbot_dispatches_loaded_per_layer_gate_and_joint_layout(tmp_path, monkeypatch, backend):
    from mirai.vendors.lingbot_video import transformer_lingbot_video as native

    source, state = _trained_state(tmp_path)
    pipeline = _inference_pipeline(source, backend)
    with pytest.raises(ValueError, match="complete trained gate"):
        pipeline.prepare_inference_runtime()
    pipeline.load_adapter_state(state)
    pipeline.prepare_inference_runtime()
    seen = []

    def capture(q, k, v, *, backend, self_attention, training, vsqa):
        assert isinstance(vsqa, VSQARequest)
        assert self_attention and not training and backend == pipeline.model_config.attention_backend
        assert vsqa.global_tokens == 3
        assert vsqa.layout.grid == (2, 2, 2)
        name = vsqa.gate_lineage.rsplit(":", 1)[-1]
        gate = pipeline._vsqa_gates()[name]
        torch.testing.assert_close(vsqa.gate, gate(q[:, :8]))
        seen.append(name)
        return torch.zeros_like(q)

    monkeypatch.setattr(native, "dispatch_attention", capture)
    with torch.no_grad():
        result = pipeline(*_inputs())
    assert result.shape == (1, 2, 2, 4, 4)
    assert set(seen) == set(pipeline._vsqa_gates())


def test_lingbot_safetensors_restores_inference_gates_and_eager_backend(tmp_path):
    source, state = _trained_state(tmp_path)
    path = tmp_path / "trained.safetensors"
    save_kohya_adapter_safetensors(path, adapter_state=state, rank=2, alpha=2.,
                                  target_modules=["to_q"], model_path=str(tmp_path))
    pipeline = _inference_pipeline(source)
    pipeline.load_adapter_state(normalize_adapter_state(load_adapter_payload(path)))
    pipeline.prepare_inference_runtime()
    with torch.no_grad():
        output = pipeline(*_inputs())
    assert torch.isfinite(output).all()


def test_inference_rejects_different_base_and_legacy_lineage(tmp_path):
    source, state = _trained_state(tmp_path)
    wrong = _inference_pipeline(source, base_seed=742)
    with pytest.raises(ValueError, match="base weight lineage"):
        wrong.load_adapter_state(state)
    with pytest.raises(ValueError, match="complete trained gate"):
        wrong.prepare_inference_runtime()

    legacy = copy.deepcopy(state)
    legacy["vsqa_training"]["version"] = 1
    del legacy["vsqa_training"]["base_fingerprint"]
    pipeline = _inference_pipeline(source)
    with pytest.raises(ValueError, match="v2 checkpoint"):
        pipeline.load_adapter_state(legacy)
    with pytest.raises(ValueError, match="complete trained gate"):
        pipeline.prepare_inference_runtime()


@pytest.mark.parametrize("damage", ["missing", "gate", "field", "shape", "nan", "policy", "step", "family", "base"])
def test_lingbot_rejects_bad_checkpoint_and_disarms_prior_gate(tmp_path, damage):
    source, good = _trained_state(tmp_path)
    pipeline = _inference_pipeline(source)
    pipeline.load_adapter_state(good)
    broken = copy.deepcopy(good)
    if damage == "missing":
        del broken["vsqa_training"]
    elif damage == "family":
        broken["model_type"] = "another-family"
    else:
        state = broken["vsqa_training"]
        name = next(iter(state["gates"]))
        if damage == "gate":
            del state["gates"][name]
        elif damage == "field":
            del state["gates"][name]["scale"]
        elif damage == "shape":
            state["gates"][name]["scale"] = torch.zeros(1)
        elif damage == "nan":
            state["gates"][name]["scale"].fill_(float("nan"))
        elif damage == "policy":
            state["policy"]["sparsity"] = .7
        elif damage == "step":
            state["step"] = state["policy"]["sparse_start_step"]
        elif damage == "base":
            state.pop("base_fingerprint")
    with pytest.raises(ValueError, match="VSQA"):
        pipeline.load_adapter_state(broken)
    with pytest.raises(ValueError, match="complete trained gate"):
        pipeline.prepare_inference_runtime()
    with torch.no_grad(), pytest.raises(ValueError, match="complete trained gate"):
        pipeline(*_inputs())


def test_lingbot_rejects_packed_training_and_unsupported_families(tmp_path):
    from mirai.core.models.agnes_video.pipeline import AgnesVideoPipeline

    source, state = _trained_state(tmp_path)
    pipeline = _inference_pipeline(source)
    pipeline.load_adapter_state(state)
    with pytest.raises(ValueError, match="compiled"):
        pipeline.validate_inference_compile(enabled=True)
    pipeline.validate_inference_compile(enabled=False)
    pipeline.set_adapter_config(AdapterConfig(rank=2, alpha=2.))
    with pytest.raises(ValueError, match="complete trained gate"):
        pipeline.prepare_inference_runtime()
    pipeline.load_adapter_state(state)
    sample, step, conditioning = _inputs()
    with torch.no_grad(), pytest.raises(ValueError, match="fixed, unmasked, unsharded"):
        pipeline.transformer(sample, step, conditioning["t5"],
                             encoder_attention_mask=torch.tensor([[True, True, False]]))
    with torch.no_grad(), pytest.raises(ValueError, match="fixed, unmasked, unsharded"):
        pipeline(*_inputs(batch=2))
    pipeline.train()
    with torch.no_grad(), pytest.raises(ValueError, match="fixed, unmasked, unsharded"):
        pipeline(*_inputs())
    for backend in ("nvfp4_vsqa", "nvfp4_vsqa_native_qk", "nvfp4_vsqa_compiled_efq", "nvfp4_vsqa_cuda"):
        with pytest.raises(ValueError, match="inference-only"):
            validate_training_runtime_config(TrainingConfig.from_dict({"model": {"attention_backend": backend}}))
        with pytest.raises(ValueError, match="VSQA"):
            resolve_magi2_flex_attention(SimpleNamespace(attention_backend=backend))
        with pytest.raises(ValueError, match="VSQA"):
            AgnesVideoPipeline._configure_attention_backend(
                SimpleNamespace(model_config=SimpleNamespace(attention_backend=backend)))
