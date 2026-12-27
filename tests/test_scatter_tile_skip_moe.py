import importlib
import importlib.util
import json
from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F

from mirai.config.schema import ConfigError, TrainingConfig


def _ops():
    name = "mirai.core.moe.runtime.triton_scatter_tile_skip_moe"
    assert importlib.util.find_spec(name) is not None, "Missing null-aware scatter MoE module"
    mod = importlib.import_module(name)
    for symbol in ("scatter_tile_skip_moe", "build_active_tile_worklist"):
        assert hasattr(mod, symbol), f"Missing scatter MoE contract {symbol}"
    return mod


@pytest.mark.parametrize("elide,skip", [(True, False), (False, True), (True, True)])
def test_independent_switches(elide, skip):
    memory = TrainingConfig.from_dict(
        {
            "memory": {
                "moe_permutation_elision": elide,
                "moe_tile_skip_null_experts": skip,
            }
        }
    ).memory
    assert memory.moe_permutation_elision is elide
    assert memory.moe_tile_skip_null_experts is skip


def test_default_uses_original_routing():
    default = TrainingConfig.from_dict({}).memory
    for key in ("moe_permutation_elision", "moe_tile_skip_null_experts"):
        assert hasattr(default, key), f"Missing memory.{key} default"
    assert default.moe_permutation_elision is default.moe_tile_skip_null_experts is False


@pytest.mark.parametrize("key", ["moe_permutation_elision", "moe_tile_skip_null_experts"])
def test_requires_boolean(key):
    with pytest.raises(ConfigError, match=key) as error:
        TrainingConfig.from_dict({"memory": {key: "enabled"}})
    assert not re.search("unknown|unsupported key", str(error.value), re.I)


def test_only_active_tiles_are_scheduled():
    mod = _ops()
    tiles = mod.build_active_tile_worklist(
        torch.tensor([0, 17, 64, 1], dtype=torch.int32),
        null_experts=torch.tensor([False, False, True, False]),
        out_features=33,
        block_m=16,
        block_n=32,
    )
    assert sorted(map(tuple, tiles.tolist())) == [
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
        (3, 0, 0),
        (3, 0, 1),
    ]


def _reference(x, weight, ids, scores, null):
    # Independent dense oracle, including a zero gradient path for unused experts.
    gates = x.new_zeros(x.size(0), weight.size(0)).scatter_add(1, ids, scores)
    gates = gates.masked_fill(null[None, :], 0)
    return torch.einsum("te,teo->to", gates, torch.einsum("ti,eoi->teo", x, weight))


def _step(fn, inputs):
    x, w = inputs[:2]
    y = fn(*inputs)
    return y.detach(), *torch.autograd.grad(y, (x, w), torch.cos(y.detach()))


def _compare(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape
        if not b.count_nonzero():
            assert not a.count_nonzero()
            continue
        assert F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0) >= 0.9999
        if not a.is_cuda:
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "routes,null",
    [
        ([[1, 2], [2, 1], [1, 2]], [False, True, False, False]),
        ([[0, 1]] * 31 + [[2, 0]], [False, False, False, False]),
        ([[3, 0], [1, 2]], [True] * 4),
        ([[0, 1], [2, 1], [0, 3]], [True, True, False, False]),
    ],
)
def test_weighted_scatter_gradients(routes, null):
    mod = _ops()
    rng = torch.Generator().manual_seed(268)
    inputs = (
        torch.randn(len(routes), 7, generator=rng, requires_grad=True),
        torch.randn(4, 5, 7, generator=rng, requires_grad=True),
        torch.tensor(routes),
        torch.rand(len(routes), 2, generator=rng),
        torch.tensor(null),
    )
    expected = _step(_reference, inputs)
    for elide, skip in ((True, False), (False, True), (True, True)):

        def run(*args, elide=elide, skip=skip):
            return mod.scatter_tile_skip_moe(
                *args, permutation_elision=elide, tile_skip_null_experts=skip, use_triton=False
            )

        _compare(_step(run, inputs), expected)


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
def test_cuda_half_null_speed_and_memory():
    mod = _ops()
    rng = torch.Generator(device="cuda").manual_seed(76)
    n, width, experts = 16384, 1024, 16
    x = torch.randn(n, width, generator=rng, device="cuda", requires_grad=True)
    weight = torch.randn(experts, width, width, generator=rng, device="cuda") / width**0.5
    ids = torch.arange(n * 4, device="cuda").reshape(n, 4) % experts
    scores = torch.rand(n, 4, generator=rng, device="cuda").softmax(-1)
    null = torch.arange(experts, device="cuda") % 2 == 0
    inputs = (x, weight.requires_grad_(), ids, scores, null)

    def run(elide, skip):
        def kernel(*args):
            return mod.scatter_tile_skip_moe(
                *args, permutation_elision=elide, tile_skip_null_experts=skip, use_triton=True
            )

        return _step(kernel, inputs)

    def peak(elide):
        run(elide, True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        run(elide, True)
        return torch.cuda.max_memory_allocated() - start

    _compare(run(True, True), _step(_reference, inputs))
    assert peak(True) < peak(False)
    dense_ms = _elapsed(lambda: run(True, False))
    sparse_ms = _elapsed(lambda: run(True, True))
    assert dense_ms / sparse_ms >= 1.4


def test_feature_registration():
    root = Path(__file__).resolve().parents[1]
    features = json.loads((root / "agent/features.json").read_text(encoding="utf-8"))["features"]
    keys = {"memory.moe_permutation_elision", "memory.moe_tile_skip_null_experts"}
    assert any(keys.issubset(item.get("config_keys", ())) for item in features), keys


def test_readme_feature():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    section = readme.partition("\n## Features\n")[2].partition("\n## ")[0]
    assert re.search(r"scatter[_ -]*moe|permutation[_ -]+elision", section, re.I), (
        "Missing feature description in README"
    )
