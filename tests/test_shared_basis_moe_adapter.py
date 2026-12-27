import inspect
import json
from pathlib import Path
import re
from statistics import median

import pytest
import torch
from torch.nn.utils import parametrize
from torch.utils._python_dispatch import TorchDispatchMode
from safetensors.torch import load_file, save_file

from mirai.core.models.adapters import lora, sparse_expert_export
from mirai.core.models.adapters.expert_tensor_lora import ExpertTensorLoRAExecutor
from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.training.lifecycle import resume_validation as resume
from mirai.core.training.runtime.contract import validate_training_runtime_config

KEY = "moe_adapter_basis_mode"


def test_default():
    adapter = TrainingConfig.from_dict({}).adapter
    assert hasattr(adapter, KEY)
    assert adapter.moe_adapter_basis_mode == "per_expert"


@pytest.mark.parametrize("mode", ["shared_a", "per_expert"])
def test_mode(mode):
    cfg = TrainingConfig.from_dict({"adapter": {KEY: mode}})
    validate_training_runtime_config(cfg)
    assert cfg.adapter.moe_adapter_basis_mode == mode


def test_invalid_mode():
    with pytest.raises(ConfigError, match=rf"{KEY}.*per_expert.*shared_a"):
        TrainingConfig.from_dict({"adapter": {KEY: "shared_b"}})


@pytest.mark.parametrize("selected", [True, False])
def test_incompatible_optimizer(selected):
    adapter = {"type": "selected_expert"} if selected else {}
    optimizer = (
        {"type": "selected_expert_adamw", "selected_expert_ids": [0]}
        if selected
        else {"type": "lora_pro_adamw", "weight_decay": 0.0}
    )
    reason = "selected_expert" if selected else "paired|lora_pro_adamw"
    with pytest.raises(ValueError, match=rf"(?i)({KEY}|shared_a).*({reason})") as error:
        cfg = TrainingConfig.from_dict(
            {"adapter": {KEY: "shared_a", **adapter}, "optimizer": optimizer}
        )
        validate_training_runtime_config(cfg)
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


def test_resume_requires_same_basis():
    saved = resume._config_dict(TrainingConfig.from_dict({}))
    saved["adapter"].pop(KEY, None)
    assert resume._resume_contract_from_config(saved)["adapter"].get(KEY) == "per_expert"
    cfg = TrainingConfig.from_dict({"adapter": {KEY: "shared_a"}})
    with pytest.raises(ValueError, match="resume contract mismatch in section 'adapter'"):
        resume.validate_resume_checkpoint_compatibility(
            payload={"config": saved},
            config=cfg,
            resume_path="checkpoint",
            dataset_snapshot_id="",
            cache_snapshot_id="",
            model_snapshot_id="",
        )


def _model(mode="shared_a", experts=4, width=8, rank=2, device="cpu"):
    cls = lora.LoRAExpertTensorParametrization
    assert KEY in inspect.signature(cls).parameters, "Missing shared basis constructor option"
    shape = (experts, width, width)
    module = cls(
        adapter_name="weight",
        shape=shape,
        layout=("expert", "out", "in"),
        rank=rank,
        alpha=rank,
        moe_adapter_basis_mode=mode,
    )
    owner = torch.nn.Module()
    owner.weight = torch.nn.Parameter(torch.randn(shape), requires_grad=False)
    parametrize.register_parametrization(owner, "weight", module)
    with torch.no_grad():
        module.lora_b.normal_()
    owner.to(device=device, dtype=torch.float32 if device == "cpu" else torch.bfloat16)
    return owner, module


class _ProjectionTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.products = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.mm.default:
            self.products.append((tuple(args[0].shape), tuple(args[1].shape)))
        return func(*args, **(kwargs or {}))


def test_grouped_forward_and_gradients(monkeypatch):
    owner, module = _model()
    a, b = module.lora_a, module.lora_b
    assert a.shape == (2, 8) and b.shape == (4, 8, 2)
    offsets = torch.tensor([2, 2, 5, 9], dtype=torch.int32)
    x = torch.randn(9, 8, requires_grad=True)
    base = owner.parametrizations.weight.original

    def grouped(tokens, weights, *, offs):
        assert torch.equal(offs, offsets)
        pieces = tokens.tensor_split(offs[:-1].tolist())
        return torch.cat([z @ w for z, w in zip(pieces, weights, strict=True)])

    monkeypatch.setattr(torch, "_grouped_mm", grouped, raising=False)
    with _ProjectionTrace() as trace:
        actual = ExpertTensorLoRAExecutor().grouped_linear(owner, "weight", x, offsets=offsets)
    assert [pair for pair in trace.products if pair[1] == (8, 2)] == [((9, 8), (8, 2))]
    expected = torch.stack(
        [
            row @ base[e].T + (row @ a.T) @ b[e].T
            for row, e in zip(x, [0, 0, 2, 2, 2, 3, 3, 3, 3], strict=True)
        ]
    )
    torch.testing.assert_close(actual, expected)
    dy = torch.randn_like(actual)
    got = torch.autograd.grad(actual, (x, a, b), dy)
    want = torch.autograd.grad(expected, (x, a, b), dy)
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("sparse", [False, True])
def test_safetensors_roundtrip(tmp_path, sparse):
    owner, source = _model()
    target, restored = _model()
    if sparse:
        for module in (source, restored):
            if not hasattr(module, "active_expert_mask"):
                module.register_buffer("active_expert_mask", torch.ones(4))
        source.active_expert_mask[::2] = 0
        source._expert_selection_active = True
    state = lora.lora_state_dict(owner, sparse_expert_export=sparse)
    path = tmp_path / "adapter.safetensors"
    save_file(state, path)
    loaded = load_file(path)
    if sparse:
        assert loaded["weight.active_expert_ids"].tolist() == [1, 3]
        assert loaded["weight.lora_a_selected"].shape == (2, 8)
        assert loaded["weight.lora_b_selected"].shape == (2, 8, 2)
    expanded = sparse_expert_export.expand_sparse_expert_state(loaded)
    expected_b = source.lora_b.detach().clone()
    if sparse:
        expected_b[::2] = 0
    torch.testing.assert_close(expanded["weight.lora_a"], source.lora_a)
    torch.testing.assert_close(expanded["weight.lora_b"], expected_b)
    lora.load_lora_state_dict(target, loaded)
    torch.testing.assert_close(restored.lora_a, source.lora_a)
    torch.testing.assert_close(restored.lora_b, expected_b)
    torch.testing.assert_close(lora.lora_state_dict(target, sparse_expert_export=sparse), loaded)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="Grouped CUDA GEMM required",
)
def test_cuda_compression_and_step_time():
    assert hasattr(torch, "_grouped_mm")
    offsets = torch.arange(1, 65, device="cuda", dtype=torch.int32) * 128
    x = torch.randn(8192, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    executor = ExpertTensorLoRAExecutor()

    def measure(mode):
        owner, module = _model(mode, 64, 512, 64, "cuda")
        params = tuple(module.parameters())
        times = []
        for _ in range(15):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            y = executor.grouped_linear(owner, "weight", x, offsets=offsets)
            torch.autograd.grad(y.float().square().mean(), (x, *params))
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        return sum(p.numel() for p in params), sum(p.nbytes for p in params), median(times[5:])

    plain, shared = measure("per_expert"), measure("shared_a")
    for i in (0, 1):
        assert 1.8 <= plain[i] / shared[i] <= 2.0
    assert shared[2] < plain[2]


def test_feature_registration():
    root = Path(__file__).resolve().parents[1]
    features = json.loads((root / "agent/features.json").read_text(encoding="utf-8"))["features"]
    keys = {"adapter.moe_adapter_basis_mode"}
    assert any(keys.issubset(item.get("config_keys", ())) for item in features), keys


def test_readme_feature():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Features\n")[2].partition("\n## ")[0]
    lines = [
        line
        for line in section.splitlines()
        if re.search(
            r"shared[-_ ](?:a\b|basis).*(?:adapter|lora)|(?:adapter|lora).*shared[-_ ](?:a\b|basis)|moe_adapter_basis_mode",
            line,
            re.I,
        )
    ]
    assert any(not re.search(r"lingbot|magi2|vidu|agnes", line, re.I) for line in lines), lines
