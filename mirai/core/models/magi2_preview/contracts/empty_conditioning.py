"""Contracts for the offline MAGI-2 empty-prompt artifact."""

from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mirai.core.models.magi2_preview import empty_conditioning as artifact


class _Inputs(dict):
    def to(self, device):
        return _Inputs({key: value.to(device) for key, value in self.items()})


class _Tokenizer:
    padding_side = "right"
    backend_tokenizer = SimpleNamespace(to_str=lambda: '{"tokenizer":"fixture"}')

    def __init__(self, length):
        self.length = length

    def __call__(self, prompts, **kwargs):
        assert prompts == [""]
        assert kwargs == {"return_tensors": "pt", "padding": "longest", "max_length": 7000,
                          "truncation": True}
        return _Inputs(input_ids=torch.arange(self.length, dtype=torch.int64).unsqueeze(0),
                       attention_mask=torch.ones(1, self.length, dtype=torch.int64))


class _Encoder:
    length = 2
    fail = False
    constructed = []

    def __init__(self, path, **kwargs):
        self.constructed.append((path, kwargs))
        self.tokenizer = _Tokenizer(self.length)

    def encode(self, prompt):
        inputs = self.tokenizer([prompt], return_tensors="pt", padding="longest",
                                max_length=7000, truncation=True).to("cpu")
        if self.fail:
            raise RuntimeError("empty sequence unsupported")
        length = inputs["input_ids"].shape[1]
        return torch.arange(length * 5120, dtype=torch.bfloat16).reshape(1, length, 5120)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    model = tmp_path / "model"
    assets = model / "text_encoder"
    assets.mkdir(parents=True)
    (assets / "model.safetensors").write_bytes(b"model weights")
    (assets / "tokenizer.json").write_text('{"fixture":true}', encoding="utf-8")
    module = ModuleType("mirai.vendors.magi2_preview.model.qwen35")
    module.Qwen35TextEncoder = _Encoder
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(artifact.importlib.metadata, "version", lambda _: "fixture-version")
    monkeypatch.setattr(_Encoder, "length", 2)
    monkeypatch.setattr(_Encoder, "fail", False)
    monkeypatch.setattr(_Encoder, "constructed", [])
    return model, tmp_path / "empty.safetensors"


def _rewrite(path, *, edit_metadata=None, edit_tensors=None):
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        provenance = json.loads(handle.metadata()["provenance"])
    tensors = {key: value.clone() for key, value in load_file(str(path), device="cpu").items()}
    if edit_metadata is not None:
        edit_metadata(provenance)
    if edit_tensors is not None:
        edit_tensors(tensors)
    save_file(
        {key: value.contiguous() for key, value in tensors.items()},
        str(path),
        metadata={"provenance": json.dumps(provenance)},
    )


def test_real_encoder_protocol_lineage_and_batched_mask(prepared, monkeypatch):
    model, path = prepared
    provenance = artifact.produce_magi2_empty_conditioning(model, path, device="cpu")
    assert _Encoder.constructed[0][1] == {
        "device": "cpu", "precision": torch.bfloat16, "max_length": 7000,
        "skip_layer": 0, "weight_quantization": "none",
    }
    assert provenance["protocol"]["prompt"] == ""
    assert len(provenance["tokenizer_backend_sha256"]) == 64
    assert provenance["text_assets"] == artifact.magi2_text_encoder_identity(model)
    empty = artifact.load_magi2_empty_conditioning(path, model_path=model)
    assert len(_Encoder.constructed) == 1
    monkeypatch.setattr(artifact, "magi2_text_encoder_identity", lambda _: pytest.fail("rehashed per batch"))
    batch = empty.batch(3)
    assert batch["magi2"].shape == (3, 2, 5120)
    assert batch["text_mask"].dtype == torch.bool
    assert torch.equal(batch["text_mask"], torch.ones(3, 2, dtype=torch.bool))
    assert torch.equal(batch["magi2"][0], batch["magi2"][2])
    batch["magi2"][0, 0, 0] = -1
    assert empty.batch(1)["magi2"][0, 0, 0] == 0


def test_real_encoder_can_return_zero_tokens_without_a_synthetic_mask(prepared, monkeypatch):
    model, path = prepared
    monkeypatch.setattr(_Encoder, "length", 0)
    artifact.produce_magi2_empty_conditioning(model, path)
    batch = artifact.load_magi2_empty_conditioning(path, model_path=model).batch(2)
    assert batch["magi2"].shape == (2, 0, 5120)
    assert batch["text_mask"].shape == (2, 0)


def test_encoder_failure_never_fabricates_an_artifact(prepared, monkeypatch):
    model, path = prepared
    monkeypatch.setattr(_Encoder, "fail", True)
    with pytest.raises(RuntimeError, match="literal empty prompt"):
        artifact.produce_magi2_empty_conditioning(model, path)
    assert not path.exists()


@pytest.mark.parametrize("changed", ("model.safetensors", "tokenizer.json"))
def test_changed_model_or_tokenizer_fails_at_load(prepared, changed):
    model, path = prepared
    artifact.produce_magi2_empty_conditioning(model, path)
    (model / "text_encoder" / changed).write_bytes(b"changed")
    with pytest.raises(ValueError, match="asset identity"):
        artifact.load_magi2_empty_conditioning(path, model_path=model)


@pytest.mark.parametrize("corruption", ("protocol", "shape", "tensor", "mask", "source"))
def test_incompatible_or_corrupt_artifact_fails_closed(prepared, corruption):
    model, path = prepared
    artifact.produce_magi2_empty_conditioning(model, path)
    if corruption == "protocol":
        _rewrite(path, edit_metadata=lambda data: data["protocol"].update(skip_layer=2))
    elif corruption == "shape":
        _rewrite(path, edit_tensors=lambda data: data.update(hidden_states=data["hidden_states"][:, :16]))
    elif corruption == "tensor":
        _rewrite(path, edit_tensors=lambda data: data["hidden_states"].fill_(3))
    elif corruption == "mask":
        _rewrite(path, edit_tensors=lambda data: data["attention_mask"].zero_())
    else:
        _rewrite(path, edit_metadata=lambda data: data.update(encoder_source_sha256="unknown"))
    with pytest.raises(ValueError):
        artifact.load_magi2_empty_conditioning(path, model_path=model)


def test_producer_refuses_existing_or_source_directory_output(prepared):
    model, path = prepared
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        artifact.produce_magi2_empty_conditioning(model, path)
    assert path.read_bytes() == b"existing"
    with pytest.raises(ValueError, match="outside"):
        artifact.produce_magi2_empty_conditioning(model, model / "text_encoder" / "empty.safetensors")
