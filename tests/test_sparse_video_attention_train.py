import json
from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.models import attention_backends as backends
from mirai.core.models import block_sparse_video_attention as sparse
from mirai.core.training.runtime.contract import validate_training_runtime_config

MODE = "sparse_video_attention_train_mode"
DENSITY = "sparse_video_attention_density"
WEIGHT = "sla_linear_weight"


def _config(settings):
    cfg = TrainingConfig.from_dict({"training": settings})
    validate_training_runtime_config(cfg)
    return cfg.training


@pytest.mark.parametrize("mode,density,weight", [("radial", 1.0, 0.0), ("sla", 0.4, 1.0)])
def test_training_policy_config(mode, density, weight):
    training = _config({MODE: mode, DENSITY: density, WEIGHT: weight})
    assert training.sparse_video_attention_train_mode == mode
    assert training.sparse_video_attention_density == density
    assert training.sla_linear_weight == weight


def test_default_is_dense():
    default = _config({})
    for key in (MODE, DENSITY, WEIGHT):
        assert hasattr(default, key), f"Missing training.{key} default"
    assert default.sparse_video_attention_train_mode == "none"
    assert default.sparse_video_attention_density == 0.25
    assert default.sla_linear_weight == 0.05


@pytest.mark.parametrize(
    "key,value",
    [
        (MODE, "dense"),
        (DENSITY, 0.0),
        (DENSITY, 1.01),
        (WEIGHT, -0.01),
        (WEIGHT, 1.01),
    ],
)
def test_domain_validation(key, value):
    with pytest.raises(ConfigError, match=key) as error:
        _config({key: value})
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


@pytest.mark.parametrize("mode", ["radial", "sla"])
@pytest.mark.parametrize(
    "key,value", [("lazy_sparse_attention_backward", True), ("maskdit_mask_ratio", 0.3)]
)
def test_conflicting_training_modes(mode, key, value):
    with pytest.raises(ValueError, match=MODE) as error:
        _config({MODE: mode, key: value})
    message = str(error.value)
    assert not re.search("unknown|unsupported key", message, re.I)
    assert key in message


def _policy(mode, block_size=2):
    assert hasattr(sparse, "SparseVideoAttentionTrainPolicy"), "Missing sparse training policy"
    assert hasattr(sparse, "sparse_video_attention_train"), "Missing sparse training kernel"
    return sparse.SparseVideoAttentionTrainPolicy(
        mode=mode,
        density=0.25,
        sla_linear_weight=0.05,
        block_size=block_size,
    )


def _dispatch(xs, policy, grid, self_attention=True):
    return backends.dispatch_attention(
        *xs,
        training=True,
        self_attention=self_attention,
        grid_thw=grid,
        sparse_video_attention_train_policy=policy,
    )


def _inputs():
    rng = torch.Generator().manual_seed(7)
    return tuple(
        torch.randn(1, 8, 2, 4, dtype=torch.double, generator=rng, requires_grad=True)
        for _ in range(3)
    )


def _reference(xs, mode):
    # Four two-token blocks at quarter density retain only the diagonal blocks.
    q, k, v = (t.transpose(1, 2) for t in xs)
    block = torch.arange(8) // 2
    mask = block[:, None] == block[None, :]
    logits = q @ k.transpose(-1, -2) / q.size(-1) ** 0.5
    radial = logits.masked_fill(~mask, -torch.inf).softmax(-1) @ v
    if mode == "radial":
        return radial.transpose(1, 2)
    features = (F.elu(q) + 1) @ (F.elu(k) + 1).transpose(-1, -2)
    linear = (features @ v) / features.sum(-1, keepdim=True)
    return (0.95 * radial + 0.05 * linear).transpose(1, 2)


def _step(fn, xs, grad):
    y = fn(xs)
    return y.detach(), *torch.autograd.grad(y, xs, grad)


@pytest.mark.parametrize("mode", ["radial", "sla"])
def test_sparse_autograd(mode):
    policy = _policy(mode)
    xs = _inputs()

    def run(*tensors):
        return _dispatch(tensors, policy, (2, 2, 2))

    assert torch.autograd.gradcheck(run, xs, fast_mode=True)
    grad = xs[0].detach().sin()
    actual = _step(lambda ts: run(*ts), xs, grad)
    expected = _step(lambda ts: _reference(ts, mode), xs, grad)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("mode", ["none", "radial", "sla"])
def test_dense_passthrough(mode):
    policy = _policy(mode)
    q, k, v = _inputs()
    self_attention = mode == "none"
    xs = (q, k, v) if self_attention else (q, k[:, :3], v[:, :3])
    grad = q.detach().cos()
    expected = _step(
        lambda ts: backends.dispatch_attention(*ts, training=True, self_attention=self_attention),
        xs,
        grad,
    )
    actual = _step(lambda ts: _dispatch(ts, policy, (2, 2, 2), self_attention), xs, grad)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
@pytest.mark.parametrize("mode", ["radial", "sla"])
def test_long_video_training(mode):
    policy = _policy(mode, block_size=128)
    grid = (8, 32, 32)
    rng = torch.Generator(device="cuda").manual_seed(25)

    def sample():
        return torch.randn(1, 8192, 8, 64, device="cuda", generator=rng, dtype=torch.bfloat16)

    # Correlated queries and keys give the dense baseline a local attention signal.
    q = sample() * 1.5
    xs = tuple(t.requires_grad_() for t in (q, q + 0.25 * sample(), sample()))
    grad = sample()

    def dense(ts):
        return backends.dispatch_attention(*ts, training=True, self_attention=True)

    def fast(ts):
        return _dispatch(ts, policy, grid)

    def reference(ts):
        return sparse.sparse_video_attention_train(
            *ts, policy=policy, grid_thw=grid, use_triton=False
        )

    def cosine(a, b):
        return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0)

    actual = _step(fast, xs, grad)
    # BF16 SDPA backward loses precision when diagonal attention nearly saturates.
    reference_xs = tuple(t.detach().float().requires_grad_() for t in xs)
    expected = _step(reference, reference_xs, grad.float())
    for a, b in zip(actual, expected, strict=True):
        assert cosine(a, b) >= 0.999
    assert cosine(actual[0], _step(dense, xs, grad)[0]) >= 0.95
    dense_ms = _elapsed(lambda: _step(dense, xs, grad))
    sparse_ms = _elapsed(lambda: _step(fast, xs, grad))
    assert dense_ms / sparse_ms > 1.5


def test_feature_registration():
    root = Path(__file__).resolve().parents[1]
    features = json.loads((root / "agent/features.json").read_text(encoding="utf-8"))["features"]
    keys = {
        "training.sparse_video_attention_train_mode",
        "training.sparse_video_attention_density",
        "training.sla_linear_weight",
    }
    assert any(keys.issubset(item.get("config_keys", ())) for item in features), keys


def test_readme_feature():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Features\n")[2].partition("\n## ")[0]
    assert re.search(r"radial[^\n]*sla|sla[^\n]*radial", section, re.I), (
        "Missing feature description in README"
    )


@pytest.mark.parametrize("suffix", [0, 3])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_vsa_flex(suffix, device):
    assert _config({MODE: "vsa_flex"}).sparse_video_attention_train_mode == "vsa_flex"
    torch.manual_seed(41)
    grid = (8, 8, 16)
    size = 1024 + suffix
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    xs = [torch.randn(1, size, 2, 32, device=device, dtype=dtype, requires_grad=True) for _ in range(3)]
    policy = _policy("vsa_flex", 128)
    out = sparse.sparse_video_attention_train(*xs, policy=policy, grid_thw=grid)
    order, inv = sparse._vsa_order(grid, size, 128, xs[0].device)
    q, k, v = [x.transpose(1, 2) for x in xs]
    allowed = sparse._vsa_blocks(q[:, :, order], k[:, :, order], 1024, 128, .25)
    assert allowed.diagonal(dim1=-2, dim2=-1).all()
    assert (allowed[..., :8, :8].sum(-1) == 2).all()
    if suffix:
        assert allowed[..., -1, :].all() and allowed[..., -1].all()
    if sparse._vsa_mask_supported():
        layout = sparse._vsa_mask(allowed, 128, size)
        assert layout.shape[-2:] == (size, size)
        assert torch.equal(layout.to_dense().bool(), allowed)
    dense = allowed.index_select(2, inv // 128).index_select(3, inv // 128)
    ref = F.scaled_dot_product_attention(q, k, v, dense).transpose(1, 2)
    dy = torch.randn_like(ref)
    for result, target in zip((out, *torch.autograd.grad(out, xs, dy)),
                              (ref, *torch.autograd.grad(ref, xs, dy))):
        assert result.isfinite().all()
        torch.testing.assert_close(result, target, atol=2e-5 if device == "cpu" else .04, rtol=.01)
