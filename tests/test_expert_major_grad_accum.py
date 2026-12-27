import importlib
import importlib.util
import json
from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mirai.config.schema import TrainingConfig
from mirai.core.training.lifecycle import resume_validation as resume
from mirai.core.training.runtime.contract import validate_training_runtime_config

KEY = "expert_major_grad_accum"


def _accumulate():
    name = "mirai.core.training.runtime.expert_major_accum"
    assert importlib.util.find_spec(name) is not None, "Missing expert-major scheduler"
    module = importlib.import_module(name)
    assert hasattr(module, "accumulate_expert_gradients")
    return module.accumulate_expert_gradients


def test_default():
    training = TrainingConfig.from_dict({}).training
    assert hasattr(training, KEY)
    assert training.expert_major_grad_accum is False


def test_opt_in():
    cfg = TrainingConfig.from_dict({"training": {KEY: True, "gradient_accumulation": 4}})
    validate_training_runtime_config(cfg)
    assert cfg.training.expert_major_grad_accum is True


@pytest.mark.parametrize(
    "value,schedule,reason", [("yes", "sequential", "bool"), (True, "layerwise", "layerwise")]
)
def test_invalid_schedule(value, schedule, reason):
    with pytest.raises(ValueError, match=rf"(?i){KEY}.*{reason}") as error:
        cfg = TrainingConfig.from_dict(
            {"training": {KEY: value, "grad_accum_schedule": schedule, "gradient_accumulation": 4}}
        )
        validate_training_runtime_config(cfg)
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


def test_resume_warns_only():
    assert KEY in resume._RESIDENCY_TRANSPORT_TRAINING_FIELDS
    cfg = TrainingConfig.from_dict({"training": {KEY: True, "gradient_accumulation": 4}})
    saved = resume._config_dict(cfg)
    saved["training"].pop(KEY)
    result = resume.validate_resume_checkpoint_compatibility(
        payload={"config": saved},
        config=cfg,
        resume_path="checkpoint",
        dataset_snapshot_id="",
        cache_snapshot_id="",
        model_snapshot_id="",
    )
    assert any(f"training.{KEY}" in warning for warning in result.warnings)


class _PackedStore:
    def __init__(self, device):
        self.device = device
        self.packed = torch.arange(5 * 8 * 8).reshape(5, 8, 8).to(torch.uint8)
        self.loads = []
        self.bytes = 0

    def load(self, expert):
        data = self.packed[expert]
        self.loads.append(int(expert))
        self.bytes += data.nbytes
        return data.to(self.device, copy=True).float() / 256


def _check_window(device, count, accumulation, limit):
    accumulate = _accumulate()
    rng = torch.Generator(device=device).manual_seed(7)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, device=device)

    x, dy = sample(count, 7, 8), sample(count, 7, 8)
    ids = torch.stack(
        [torch.tensor([2, 0, 3, 1, 2, 0, 1], device=device).roll(i) for i in range(count)]
    )
    a, b = sample(5, 2, 8), sample(5, 8, 2)
    reference, actual = _PackedStore(device), _PackedStore(device)
    inputs = [v.detach().requires_grad_() for v in (x, a, b)]
    outputs = []
    for i, (routes, upstream) in enumerate(zip(ids, dy, strict=True)):
        tokens = inputs[0][i]
        out = torch.zeros_like(tokens)
        for expert in range(4):
            rows = routes == expert
            z = tokens[rows]

            def frozen(t, index=expert):
                return t @ reference.load(index).T

            out[rows] = (
                checkpoint(frozen, z, use_reentrant=False)
                + z @ inputs[1][expert].T @ inputs[2][expert].T
            )
        out.backward(upstream / accumulation)
        outputs.append(out.detach())
    expected = torch.stack(outputs)
    grads = tuple(v.grad for v in inputs)
    assert len(reference.loads) == 2 * count * 4
    result = accumulate(
        x,
        ids,
        dy,
        a,
        b,
        load_expert=actual.load,
        gradient_accumulation=accumulation,
        window_limit=limit,
    )
    output, dx, da, db = result
    torch.testing.assert_close(output, expected)
    for got, want in zip((dx, da, db), grads, strict=True):
        assert got.shape == want.shape and got.dtype == torch.float32
        assert F.cosine_similarity(got.flatten(), want.flatten(), dim=0) >= 0.9999
        assert (got - want).abs().max() < 1e-4
    width = min(limit, accumulation)
    windows = (count + width - 1) // width
    assert sorted(actual.loads) == sorted(list(range(4)) * (2 * windows))
    assert len(reference.loads) * windows == len(actual.loads) * count
    assert reference.bytes * windows == actual.bytes * count


@pytest.mark.parametrize("count,accumulation,limit", [(4, 4, 8), (8, 8, 8), (3, 8, 4), (7, 8, 3)])
def test_window_gradients_and_traffic(count, accumulation, limit):
    _check_window("cpu", count, accumulation, limit)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("count", [4, 8, 7])
def test_cuda_window(count):
    _check_window("cuda", count, 8 if count == 7 else count, 4 if count == 7 else count)


def test_feature_registration():
    root = Path(__file__).resolve().parents[1]
    features = json.loads((root / "agent/features.json").read_text(encoding="utf-8"))["features"]
    keys = {"training.expert_major_grad_accum"}
    assert any(keys.issubset(item.get("config_keys", ())) for item in features), keys


def test_readme_feature():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Features\n")[2].partition("\n## ")[0]
    lines = [
        line for line in section.splitlines() if re.search(r"expert[-_ ]major.*accum", line, re.I)
    ]
    assert any(not re.search(r"lingbot|magi2|vidu|agnes", line, re.I) for line in lines), lines
