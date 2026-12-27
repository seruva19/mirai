import json
from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.compressed_weights.quantization import sm120_fp8_dx as dx
from mirai.core.training.runtime.contract import validate_training_runtime_config

FP8 = "fp8_scaled_mm"
FP4 = "nvfp4_scaled_mm"
KEY = "frozen_weight_backward_precision"


def _config(precision, backend="", quant="nvfp4", **extra):
    memory = {KEY: precision, "moe_gemm_backend_dx": backend, "frozen_weight_quantization": quant}
    cfg = TrainingConfig.from_dict({"memory": {**memory, **extra}})
    validate_training_runtime_config(cfg)
    return cfg.memory


@pytest.mark.parametrize(
    "precision,backend,quant",
    [
        ("bf16", "w4a16_triton", "nvfp4"),
        ("bf16", "sm120_fp8_dx", "fp8"),
        (FP8, "", "fp8"),
        (FP8, "auto", "nvfp4"),
        (FP8, "sm120_fp8_dx", "fp8"),
        (FP4, "", "nvfp4"),
        (FP4, "auto", "nvfp4"),
    ],
)
def test_precision_precedence(precision, backend, quant):
    memory = _config(precision, backend, quant)
    assert memory.frozen_weight_backward_precision == precision
    assert memory.moe_gemm_backend_dx == backend


def test_default_precision():
    memory = TrainingConfig.from_dict({}).memory
    assert hasattr(memory, KEY), "Missing frozen weight backward precision default"
    assert memory.frozen_weight_backward_precision == "bf16"


@pytest.mark.parametrize(
    "precision,backend,quant,reason",
    [
        ("int8", "", "fp8", "bf16"),
        (FP8, "w4a16_triton", "nvfp4", "moe_gemm_backend_dx"),
        (FP4, "sm120_fp8_dx", "nvfp4", "moe_gemm_backend_dx"),
        (FP4, "w4a16_triton", "nvfp4", "moe_gemm_backend_dx"),
        (FP4, "", "fp8", "nvfp4"),
        (FP8, "", "nf4", "fp8"),
    ],
)
def test_invalid_precision(precision, backend, quant, reason):
    with pytest.raises(ConfigError, match=KEY) as error:
        _config(precision, backend, quant)
    message = str(error.value)
    assert not re.search("unknown|unsupported key", message, re.I)
    assert reason in message


@pytest.mark.parametrize("precision", [FP8, FP4])
@pytest.mark.parametrize(
    "key,value",
    [
        ("moe_expert_autograd", "segmented_recompute"),
        ("moe_fused_gated_mlp", True),
        ("moe_activation_quant", "nvfp4"),
    ],
)
def test_scaled_backward_rejects_incompatible_execution(precision, key, value):
    with pytest.raises(ValueError, match=KEY) as error:
        _config(precision, **{key: value})
    message = str(error.value)
    assert not re.search("unknown|unsupported key", message, re.I)
    assert key in message or key.removeprefix("moe_").split("_")[0] in message.lower()


def _probe(precision):
    assert hasattr(dx, "probe_sm120_scaled_mm_backward_support"), "Missing device-only dX probe"
    return dx.probe_sm120_scaled_mm_backward_support(precision)


def _kernel(precision):
    if precision == FP8:
        return dx.sm120_fp8_dx_from_dense_weight
    assert hasattr(dx, "sm120_nvfp4_dx_scaled_mm"), "Missing native NVFP4 dX and eager reference"
    return dx.sm120_nvfp4_dx_scaled_mm


@pytest.mark.parametrize("precision", [FP8, FP4])
@pytest.mark.parametrize("capability", [None, (9, 0)])
def test_unsupported_device(monkeypatch, precision, capability):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: capability is not None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    status = _probe(precision)
    assert not status.available
    assert re.search("CUDA|SM120|12.0", status.reason, re.I)
    with pytest.raises(RuntimeError, match=r"(?i)cuda|sm120|12\.0"):
        _kernel(precision)(torch.ones(17, 129), torch.ones(129, 35), native=True)


def _operands(device, m=17, n=257, k=35):
    rng = torch.Generator(device=device).manual_seed(183)
    return tuple(
        torch.randn(*shape, generator=rng, device=device, dtype=torch.bfloat16)
        for shape in ((m, n), (n, k))
    )


def _parity(actual, expected, precision):
    assert actual.shape == expected.shape
    cosine = F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
    assert cosine >= (0.999 if precision == FP8 else 0.95)


@pytest.mark.parametrize("precision", [FP8, FP4])
def test_ragged_reference(monkeypatch, precision):
    dy, weight = _operands("cpu")
    kernel = _kernel(precision)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not _probe(precision).available
    actual = kernel(dy, weight, native=False)
    padded = kernel(F.pad(dy, (0, 127, 0, 15)), F.pad(weight, (0, 13, 0, 127)), native=False)
    torch.testing.assert_close(actual, padded[:17, :35])
    _parity(actual, dy.float() @ weight.float(), precision)


def _elapsed(run):
    for _ in range(3):
        run()
    samples = []
    for _ in range(7):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return sorted(samples)[len(samples) // 2]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120 scaled matrix multiplication",
)
@pytest.mark.parametrize("precision", [FP8, FP4])
def test_native_backward(monkeypatch, precision):
    assert _probe(precision).available
    kernel = _kernel(precision)
    dy, weight = _operands("cuda")
    calls = []
    original = torch._scaled_mm

    def track(a, b, *args, **kwargs):
        calls.append((a.dtype, b.dtype, a.shape, b.shape))
        return original(a, b, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "_scaled_mm", track)
        actual = kernel(dy, weight, native=True)
    dtype = torch.float8_e4m3fn if precision == FP8 else torch.float4_e2m1fn_x2
    assert calls
    for left, right, a, b in calls:
        assert left == right == dtype
        assert a[0] % 16 == b[1] % 16 == 0
        assert a[1] == b[0] and a[1] % (128 if precision == FP8 else 8) == 0
    _parity(actual, dy.float() @ weight.float(), precision)
    dy, weight = _operands("cuda", 4096, 4096, 4096)
    dense_ms = _elapsed(lambda: dy @ weight)
    native_ms = _elapsed(lambda: kernel(dy, weight, native=True))
    assert native_ms < dense_ms


def test_nvfp4_backward_rejects_fp8_grouped_experts():
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy

    experts = CompressedGroupedExperts.from_empty(
        num_experts=2, quant_format="fp8", expert_weight_access="active_dequant"
    )
    policy = MoEOptimizationPolicy(frozen_weight_backward_precision=FP4)
    tokens = torch.ones(1, 16, requires_grad=True)
    indices = torch.zeros(1, 1, dtype=torch.long)
    with active_moe_optimization_policy(policy):
        with pytest.raises(RuntimeError, match="sm120_nvfp4_dx"):
            experts.run_direct_routed(tokens, torch.ones(1, 1), indices)
        args = (tokens.unsqueeze(0), [0], indices.flatten())
        with pytest.raises(RuntimeError, match="sm120_nvfp4_dx"):
            experts._expert_linear_batched_requant("w1", *args)
        with pytest.raises(RuntimeError, match="sm120_nvfp4_dx"):
            experts._expert_linear_batched_requant_pair("w1", "w3", *args)


def test_feature_registration():
    root = Path(__file__).resolve().parents[1]
    features = json.loads((root / "agent/features.json").read_text(encoding="utf-8"))["features"]
    keys = {"memory.frozen_weight_backward_precision"}
    assert any(keys.issubset(item.get("config_keys", ())) for item in features), keys


def test_readme_feature():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Features\n")[2].partition("\n## ")[0]
    assert "frozen_weight_backward_precision" in section, "Missing scaled dX precision in README"
