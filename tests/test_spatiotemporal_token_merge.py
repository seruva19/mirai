import importlib
import importlib.util
import re
from types import SimpleNamespace
from torch.utils.checkpoint import checkpoint

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.training.lifecycle import resume_validation as resume
from mirai.core.training.runtime.contract import validate_training_runtime_config

MODULE = "mirai.core.models.spatiotemporal_token_merge"
MODE = "spatiotemporal_token_merge_mode"
RATIO = "spatiotemporal_token_merge_ratio"


def _api():
    assert importlib.util.find_spec(MODULE) is not None
    return importlib.import_module(MODULE)


def _require(owner, name):
    assert hasattr(owner, name), name
    return getattr(owner, name)


def _reject(payload, pattern):
    with pytest.raises(ValueError) as exc:
        validate_training_runtime_config(TrainingConfig.from_dict(payload))
    message = str(exc.value)
    assert not re.search("unknown|unsupported key", message, re.I)
    assert re.search(pattern, message, re.I), message


def test_merge_math_contract():
    base = TrainingConfig.from_dict({})
    assert _require(base.training, MODE) == "off" and _require(base.training, RATIO) == 0
    contract = resume._resume_contract_from_config
    configs = [TrainingConfig.from_dict({"training": {MODE: "static_patches", RATIO: r}})
               for r in (.3, .5)]
    for cfg, ratio in zip(configs, (.3, .5)):
        validate_training_runtime_config(cfg)
        assert getattr(cfg.training, MODE) == "static_patches" and getattr(cfg.training, RATIO) == ratio
        assert contract(cfg) != contract(base)
    assert contract(configs[0]) != contract(configs[1])


@pytest.mark.parametrize("mode,ratio,reason", [
    ("off", .1, RATIO + ".*static_patches"), ("static_patches", 0, "static_patches.*ratio"),
    ("random", 0, MODE + ".*static_patches"),
    *[("static_patches", v, RATIO + ".*(finite|number|0.5|float)")
      for v in (True, "0.3", -.1, .51, float("nan"), float("inf"))],
])
def test_invalid_merge(mode, ratio, reason):
    _reject({"training": {MODE: mode, RATIO: ratio}}, reason)


def _merge(x, ratio, video, samples, coords):
    api = _api()
    spec = _require(api, "TokenMergeFamilySpec")(
        video_mask=torch.tensor(video, dtype=torch.bool), sample_ids=torch.tensor(samples),
        coordinates=torch.tensor(coords))
    y, ctx = _require(api, "merge_spatiotemporal_tokens")(
        x, spec, mode="static_patches" if ratio else "off", ratio=ratio)
    assert isinstance(ctx, _require(api, "TokenMergeContext"))
    return y, ctx


def _restore(y, ctx, x):
    dest = torch.empty_like(x)
    before = y.detach().clone()
    result = _require(_api(), "unmerge_spatiotemporal_tokens")(y, ctx, out=dest)
    assert result.data_ptr() == dest.data_ptr() and torch.equal(y, before)
    return result


@pytest.mark.parametrize("ratio,video", [(0., True), (.5, False)])
def test_identity_without_pairs(ratio, video):
    x = torch.arange(20.).reshape(5, 4).requires_grad_()
    y, ctx = _merge(x, ratio, [video]*5, [0]*5, [(0, 0, i) for i in range(5)])
    assert torch.equal(y, x)
    restored = _restore(y, ctx, x)
    assert torch.equal(restored, x)
    assert torch.equal(torch.autograd.grad(restored.square().sum(), x)[0], 2*x)


def test_odd_grid_ties_and_multimodal_boundaries():
    # Text, audio and reference occupy the first three positions.
    x = torch.tensor([20., 30., 40., 1., 1., 1., 1., 1., 1.])[:, None].requires_grad_()
    labels = torch.arange(9.)[:, None]
    for _ in range(2):
        y, ctx = _merge(x, .5, [False]*3 + [True]*6, [0]*6 + [1]*3,
                        [(0, 0, i) for i in range(9)])
        assert len(y) == 7 and torch.equal(y[:3], x[:3])
        restored = _restore(y, ctx, x)
        assert torch.equal(restored, x)
        grad = torch.autograd.grad((restored * labels).sum(), x)[0]
        assert grad.flatten().tolist() == [0, 1, 2, 3.5, 3.5, 5, 6.5, 6.5, 8]


def test_temporal_pair_gradcheck():
    x = torch.tensor([[1., 2.], [1.01, 2.]], dtype=torch.double, requires_grad=True)

    def evaluate(z):
        y, ctx = _merge(z, .5, [True]*2, [0, 0], [(0, 0, 0), (1, 0, 0)])
        assert y.shape == (1, 2)
        return _restore(y.sin(), ctx, z)

    assert torch.autograd.gradcheck(evaluate, x)


def test_replay_discrete_ids_only():
    replay = _require(_api(), "RoutingReplayBuffer")()
    for layer, batch, idx in [(0, 0, 2), (1, 0, 1), (0, 1, 0)]:
        _require(replay, "record")(layer, batch, torch.tensor([[idx]]))
    for layer, batch, idx in [(0, 1, 0), (1, 0, 1), (0, 0, 2)]:
        logits = torch.tensor([[4., 1., 2.]], requires_grad=True)
        ids, gates = _require(replay, "replay")(layer, batch, logits)
        assert ids.item() == idx
        expected = logits.softmax(-1)[:, idx]
        torch.testing.assert_close(gates.flatten(), expected)
        torch.testing.assert_close(torch.autograd.grad(gates.sum(), logits)[0],
                                   torch.autograd.grad(expected.sum(), logits)[0])


def _family_block(family):
    if family == "lingbot_video":
        from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoMLP
        return LingBotVideoMLP(16, 32)
    if family == "vidu_s3":
        from mirai.core.models.vidu_s3.backbone import _DenseMLP
        return _DenseMLP(SimpleNamespace(hidden_size=16, gemm_backend="torch"), 32,
                         device="cpu", dtype=torch.float32)
    if family == "agnes_video":
        from mirai.vendors.agnes_video.dit import ExpertMLP
        return ExpertMLP(SimpleNamespace(hidden_size=16, params_dtype=torch.bfloat16))
    from mirai.vendors.magi2_preview.model.magi2_preview import MLP, MLPConfig, MLPActivationType
    block = MLP(MLPConfig(16, 32, MLPActivationType.SWIGLU7, torch.float32, gated_act=True))
    block.pre_norm.backend = "torch"
    return block


@pytest.mark.parametrize("family", ["lingbot_video", "magi2_preview", "vidu_s3", "agnes_video"])
def test_family_checkpoint_backward(family):
    _api()
    torch.manual_seed(77)
    block = _family_block(family)
    with torch.no_grad():
        for p in block.parameters():
            p.normal_(0, .1)
            p.requires_grad_()
    source = torch.randn(4, 16).repeat_interleave(2, 0)
    calls = []

    def step(x):
        y, ctx = _merge(x, .5, [True]*8, [0]*8, [(0, 0, i) for i in range(8)])
        calls.append(len(y))
        z = block(y, None) if family == "magi2_preview" else block(y)
        return _restore(z.float(), ctx, x)

    def run(recompute):
        x = source.clone().requires_grad_()
        out = checkpoint(step, x, use_reentrant=False) if recompute else step(x)
        loss = out.square().mean()
        return (out, loss, *torch.autograd.grad(loss, (x, *block.parameters())))

    eager = run(False)
    actual = run(True)
    assert calls == [4, 4, 4]
    assert eager[2].count_nonzero() and all(t.isfinite().all() for t in actual)
    torch.testing.assert_close(actual, eager, rtol=0, atol=0)


@pytest.mark.parametrize("profile", ["balanced", "max_throughput"])
@pytest.mark.parametrize("params,policies", [
    ({"moe_routing_mode": "expert_choice"}, {}),
    ({"moe_chain_of_experts": True, "moe_chain_router_rank": 4}, {}),
    ({"moe_zero_experts": 1, "moe_lightweight_top_k": 1}, {}),
    ({}, {"mixture_of_depths": {"enabled": True}}),
])
def test_incompatible_routing_skips_profile_and_rejects_explicit(profile, params, policies):
    payload = {"model": {"params": params},
               "training": {"training_stack_profile": profile, "policy_options": policies}}
    cfg = TrainingConfig.from_dict(payload)
    assert getattr(cfg.training, MODE) == "off" and getattr(cfg.training, RATIO) == 0
    payload["training"].update({MODE: "static_patches", RATIO: .25})
    with pytest.raises(ValueError, match="spatiotemporal_token_merge"):
        validate_training_runtime_config(TrainingConfig.from_dict(payload))


@pytest.mark.parametrize("second,pairs", [([0, 1, 3, 5], 1), ([0, 2, 4, 6], 0)])
def test_asymmetric_grid_preserves_dense_samples(second, pairs):
    keep = torch.tensor([[0, 1, 2, 3], second])
    plan = _api().TokenMergePolicy(.5).grid((1, 1, 7), [0, 0], "cpu", keep)
    x = torch.arange(8.).reshape(2, 4, 1).requires_grad_()
    merged = plan.merge(x)
    assert merged.shape == (2, 4 - pairs, 1)
    restored = plan.restore(merged)
    expected = x.detach().clone()
    if pairs:
        expected[:, :2] = expected[:, :2].mean(1, keepdim=True)
    assert torch.equal(restored, expected)
    restored.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_unmerge_rejects_saved_and_shared_buffers():
    api = _api()
    x = torch.ones(4, 4, requires_grad=True)
    ctx = api.TokenMergePolicy(.5).grid((1, 1, 4), [0], "cpu").context
    y = ctx.merge(x)
    saved = torch.full_like(x, 3.)
    loss = (x * saved).sum()
    shared = torch.empty_like(x)
    for out in (x, saved, shared.detach(), shared.view_as(x), shared.T, torch.empty(5, 4)[1:].detach()):
        with pytest.raises(ValueError, match="independent"):
            api.unmerge_spatiotemporal_tokens(y, ctx, out=out)
    loss.backward()
    assert torch.equal(x.grad, torch.full_like(x, 3.))
