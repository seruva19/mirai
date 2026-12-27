import importlib
import importlib.util
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models.providers import get_model_family_provider


def _ops():
    name = "mirai.core.models.fused_dit_triton"
    assert importlib.util.find_spec(name) is not None, "Missing fused DiT primitives"
    mod = importlib.import_module(name)
    for symbol in (
        "fused_rmsnorm_adaln_modulate",
        "fused_qk_norm_3d_mrope",
        "fused_swiglu",
        "FusedDiTBlockPolicy",
        "fused_dit_block_enabled",
    ):
        assert hasattr(mod, symbol), f"Missing DiT contract {symbol}"
    return mod


def test_fusion_opt_in():
    cfg = TrainingConfig.from_dict({"training": {"fused_dit_block": True}})
    assert cfg.training.fused_dit_block is True


def test_default_is_unfused():
    training = TrainingConfig.from_dict({}).training
    assert hasattr(training, "fused_dit_block"), "Missing DiT opt-in default"
    assert training.fused_dit_block is False


def test_fusion_requires_boolean():
    with pytest.raises(ConfigError, match="fused_dit_block") as error:
        TrainingConfig.from_dict({"training": {"fused_dit_block": "yes"}})
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


def _case(op, device, dtype):
    mod = _ops()
    size = 4096 if device == "cuda" else 3
    width = 1024 if device == "cuda" else 8
    rng = torch.Generator(device=device).manual_seed(74)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, device=device, dtype=dtype, requires_grad=True)

    def norm(x, weight):
        z = x.float() if dtype == torch.bfloat16 else x
        if op == "layer":
            z = z - z.mean(-1, keepdim=True)
        return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6) * weight

    if op in ("layer", "rms"):
        args = (sample(2, size, width), sample(width), *(sample(2, 1, width) for _ in range(3)))

        def eager(x, w, scale, shift, gate):
            z = norm(x, w)
            return ((z * (1 + scale.to(z.dtype)) + shift) * gate).to(dtype)

        def fused(*xs):
            return mod.fused_rmsnorm_adaln_modulate(
                *xs, center=op == "layer", use_triton=device == "cuda"
            )

    elif op == "rope":
        args = (sample(1, size, 2, width), sample(1, size, 2, width), sample(width), sample(width))
        angle = sample(1, size, 1, width // 2).detach()
        cos, sin = angle.cos(), angle.sin()

        def rotate(x, w):
            a, b = norm(x, w).unflatten(-1, (-1, 2)).unbind(-1)
            return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2).to(dtype)

        def eager(q, k, qw, kw):
            return rotate(q, qw), rotate(k, kw)

        def fused(*xs):
            return mod.fused_qk_norm_3d_mrope(*xs, cos, sin, use_triton=device == "cuda")

    else:
        args = (sample(2, size, width), sample(2, size, width))

        def eager(gate, up):
            return (
                (F.silu(gate.float()) * up).to(dtype)
                if dtype == torch.bfloat16
                else F.silu(gate) * up
            )

        def fused(*xs):
            return mod.fused_swiglu(*xs, use_triton=device == "cuda")

    return args, eager, fused


def _evaluate(fn, args):
    out = fn(*args)
    outputs = out if isinstance(out, tuple) else (out,)
    grads = torch.autograd.grad(outputs, args, tuple(x.detach().sin() for x in outputs))
    return tuple(x.detach() for x in outputs) + grads


def _compare(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape
        if b.dtype == torch.float32:
            torch.testing.assert_close(a, b, atol=1e-4, rtol=0)
        assert F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0) >= 0.9999


@pytest.mark.parametrize("op", ["layer", "rms", "rope", "swiglu"])
def test_eager_gradients(op):
    args, _, fused = _case(op, "cpu", torch.double)
    assert torch.autograd.gradcheck(fused, args, fast_mode=True)
    for dtype in (torch.float32, torch.bfloat16):
        args, eager, fused = _case(op, "cpu", dtype)
        _compare(_evaluate(fused, args), _evaluate(eager, args))


@pytest.mark.parametrize("family", ["magi2_preview", "lingbot_video", "vidu_s3", "agnes_video"])
def test_family_dispatch(family, monkeypatch):
    provider = get_model_family_provider(family.replace("_", "-"))
    assert provider is not None
    if family == "vidu_s3":
        assert not provider.is_trainable_config()
        params = SimpleNamespace(allow_distilled_training=True)
        assert provider.is_trainable_config(SimpleNamespace(model=SimpleNamespace(params=params)))
    else:
        assert provider.supports_training
    pipeline_type = provider.require_pipeline_type()
    assert hasattr(pipeline_type, "configure_fused_dit_block"), f"{family} lacks DiT policy hook"
    mod = _ops()
    pipeline = pipeline_type.__new__(pipeline_type)
    if isinstance(pipeline, torch.nn.Module):
        torch.nn.Module.__init__(pipeline)
    calls = []
    original = mod.fused_rmsnorm_adaln_modulate

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(mod, "fused_rmsnorm_adaln_modulate", track)
    x = torch.linspace(-2, 3, 64).reshape(2, 4, 8).requires_grad_()
    extra = ()
    if family == "vidu_s3":
        from mirai.core.models.vidu_s3.backbone import _FinalLayer

        layer = _FinalLayer(8, 8, device="cpu", dtype=x.dtype)
        extra = (x[:, 0].detach(),)
    elif family == "lingbot_video":
        from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoRMSNorm

        layer = LingBotVideoRMSNorm(8)
    elif family == "agnes_video":
        from mirai.vendors.agnes_video.dit import MultiModalityRMSNorm

        layer = MultiModalityRMSNorm(8)
    else:
        from mirai.vendors.magi2_preview.model.magi2_preview import MultiModalityRMSNorm

        layer = MultiModalityRMSNorm(8, backend="torch")
    pipeline.transformer = torch.nn.Sequential(layer)
    baseline = _evaluate(lambda t: layer(t, *extra), (x,))
    assert not calls
    for enabled in (True, False):
        calls.clear()
        pipeline.configure_fused_dit_block(mod.FusedDiTBlockPolicy(enabled=enabled))
        result = _evaluate(lambda t: pipeline.transformer[0](t, *extra), (x,))
        assert bool(calls) is enabled
        _compare(result, baseline)
        if not enabled:
            assert all(torch.equal(a, b) for a, b in zip(result, baseline, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
@pytest.mark.parametrize("op", ["layer", "rms", "rope", "swiglu"])
def test_cuda_parity_and_peak(op):
    args, eager, fused = _case(op, "cuda", torch.bfloat16)

    def measure(fn):
        _evaluate(fn, args)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        result = _evaluate(fn, args)
        torch.cuda.synchronize()
        return result, torch.cuda.max_memory_allocated() - start

    expected, baseline = measure(eager)
    actual, peak = measure(fused)
    _compare(actual, expected)
    assert peak < baseline


def test_vidu_lazy_fusion(monkeypatch):
    from mirai.core.models.vidu_s3 import pipeline

    mod = _ops()
    model = pipeline.ViduS3Pipeline(allow_distilled_training=True)
    assert model.transformer is None
    model.configure_fused_dit_block(mod.FusedDiTBlockPolicy(enabled=True))
    backbone = torch.nn.Sequential(torch.nn.Identity())
    monkeypatch.setattr(pipeline, "load_vidu_s3_backbone", lambda *args, **kwargs: backbone)
    model.load_model()
    assert model.transformer is backbone
    assert all(mod.fused_dit_block_enabled(layer) for layer in backbone.modules())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_swiglu_frozen_up(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA Triton")
    gate = torch.randn(3, 13824, device=device, requires_grad=True)
    up = torch.randn_like(gate)
    out = _ops().fused_swiglu(gate, up)
    expected = F.silu(gate) * up
    grad = torch.randn_like(out)
    (dg,) = torch.autograd.grad(expected, gate, grad)
    if device == "cuda":
        assert _ops()._Row.backward(out.grad_fn, grad)[2] is None
    out.backward(grad)
    assert up.grad is None
    _compare((out, gate.grad), (expected, dg))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
@pytest.mark.parametrize("width", [13824, 16384])
def test_wide_swiglu(width):
    args = tuple(torch.randn(3, width, device="cuda", requires_grad=True) for _ in range(2))
    _compare(_evaluate(_ops().fused_swiglu, args), _evaluate(lambda g, u: F.silu(g) * u, args))


def test_feature_registration():
    root = Path(__file__).resolve().parents[1]
    features = json.loads((root / "agent/features.json").read_text(encoding="utf-8"))["features"]
    keys = {"training.fused_dit_block"}
    assert any(keys.issubset(item.get("config_keys", ())) for item in features), keys


def test_readme_feature():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Features\n")[2].partition("\n## ")[0]
    assert re.search(r"fused[_ -]+(?:triton[_ -]+)?dit", section, re.I), (
        "Missing feature description in README"
    )
