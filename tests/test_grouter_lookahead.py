import importlib
import importlib.util
import re

import pytest
import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.training.lifecycle import resume_validation as resume
from mirai.core.training.runtime.contract import validate_training_runtime_config

MODULE = "mirai.core.moe.routing.grouter_prefetch"
MODE = "expert_prefetch_predictor_mode"
LEGACY = "packed_stream_online_lookahead_rank"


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


def test_off_preserves_legacy_and_resume():
    base = TrainingConfig.from_dict({})
    assert _require(base.memory, MODE) == "off"
    assert MODE in resume._RESIDENCY_TRANSPORT_MEMORY_FIELDS
    for rank in (0, 4):
        memory = {LEGACY: rank}
        if rank:
            memory.update(weight_residency_strategy="stream_disk", packed_stream_cache_gib=1,
                          packed_stream_backend="staged")
        model = {"type": "magi2-preview"}
        old = TrainingConfig.from_dict({"model": model, "memory": memory})
        explicit = TrainingConfig.from_dict({"model": model, "memory": {**memory, MODE: "off"}})
        assert old == explicit and getattr(explicit.memory, MODE) == "off"
    for mode in ("residual", "online", "grouter"):
        cfg = TrainingConfig.from_dict({"model": {"type": "magi2-preview"}, "memory": {MODE: mode}})
        assert getattr(cfg.memory, MODE) == mode
        contract = resume._resume_contract_from_config
        assert contract(cfg) == contract(TrainingConfig.from_dict({"model": {"type": "magi2-preview"}}))


@pytest.mark.parametrize("memory,reason", [
    ({MODE: "grouter", LEGACY: 4}, MODE + ".*" + LEGACY),
    ({MODE: "oracle"}, MODE + ".*grouter"),
    ({MODE: True}, MODE + ".*(str|grouter)"),
])
def test_predictor_conflicts(memory, reason):
    _reject({"model": {"type": "magi2-preview"}, "memory": memory}, reason)


def test_provider_without_prefetch():
    _reject({"memory": {MODE: "grouter"}}, r"grouter.*(provider|support|family|magi2)")


def _predictor():
    return _require(_api(), "GRouterPrefetchPredictor")(num_heads=2, num_experts=8, top_k=2)


def test_head_aware_calibration():
    tracker = _require(_api(), "GRouterCalibrationTracker")(top_k=2)
    truth = torch.tensor([[[0, 1], [0, 2]], [[0, 1], [0, 3]]])
    predicted = torch.tensor([[[0, 4, 1, 5], [2, 4, 5, 6]], [[1, 4, 5, 6], [3, 4, 0, 6]]])
    update = _require(tracker, "update")
    update(predicted, truth, held_out=False)
    assert _require(tracker, "metrics")()["samples"] == 0
    update(predicted, truth, held_out=True)
    metrics = tracker.metrics()
    assert metrics["hit_at_k"] == pytest.approx(4/8)
    assert metrics["hit_at_2k"] == pytest.approx(6/8)
    # Head zero covers {0, 1}, head one covers {2, 3} but misses its own 0.
    assert metrics["batch_expert_hit"] == pytest.approx(4/5)


def test_causal_predictions_beat_same_layer_reuse():
    predictor = _predictor()
    predict = _require(predictor, "predict")
    observe = _require(predictor, "observe")
    tied = torch.zeros(1, 2, 8)
    assert predict(0, tied, k=4).tolist() == [[[0, 1, 2, 3], [0, 1, 2, 3]]]
    scores = torch.arange(8.).expand(8, 2, 8).clone()
    for i in range(8):
        scores[i] = scores[i].roll(i, -1)
    target = (scores.topk(2).indices + 4) % 8
    for _ in range(32):
        predict(0, scores, k=4)
        observe(1, target)
    held_out = scores.flip(0) * 1.01
    forecast = predict(0, held_out, k=4).clone()
    truth = (held_out.topk(2).indices + 4) % 8
    naive = held_out.topk(4).indices
    for k in (2, 4):
        def hit(ids, limit=k):
            return (truth.unsqueeze(-1) == ids[..., None, :limit]).any(-1).float().mean()
        assert hit(forecast) > hit(naive)
    observe(1, truth, held_out=True)
    assert torch.equal(predict(0, held_out, k=4), forecast)


def test_single_attachment_and_execution_parity():
    predictor = _predictor()
    torch.manual_seed(117)
    routers = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(2)])
    x = torch.randn(4, 2, 8, requires_grad=True)
    events = []

    def step():
        z = x
        ids = []
        for i, layer in enumerate(routers):
            events.append(("execute", i))
            scores = layer(z)
            weights, chosen = scores.softmax(-1).topk(2)
            ids.append(chosen)
            z = z + torch.zeros_like(scores).scatter(-1, chosen, weights)
        grads = torch.autograd.grad(z.square().sum(), (x, *routers.parameters()))
        return (*ids, z, *grads)

    expected = step()
    events.clear()

    def prefetch(layer, ids):
        assert not ids.requires_grad
        events.append(("prefetch", layer))

    attach = _require(predictor, "attach")
    handle = attach(routers, prefetch=prefetch)
    with pytest.raises((RuntimeError, ValueError), match="already|duplicate"):
        attach(routers, prefetch=prefetch)
    actual = step()
    assert events == [("execute", 0), ("prefetch", 1), ("execute", 1)]
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    _require(handle, "remove")()
    events.clear()
    step()
    assert events == [("execute", 0), ("execute", 1)]


def test_rank_requires_host_stream_at_schema_time():
    with pytest.raises(ConfigError, match="stream_disk"):
        TrainingConfig.from_dict({"model": {"type": "magi2-preview"}, "memory": {LEGACY: 8}})


def test_held_out_forecast_includes_odd_tail(monkeypatch):
    from mirai.core.models.magi2_preview import expert_lookahead as look

    runtime = object.__new__(look.Magi2TrainingPrefetchRuntime)
    runtime._steps = 5
    runtime.grouter = _api().GRouterPrefetchPredictor(num_heads=1, num_experts=4, top_k=1)
    runtime._routed_layers = [(None,) * 4] * 2
    runtime._target_logits = {i: torch.zeros(1, 64, 4) for i in range(2)}
    monkeypatch.setattr(look, "magi2_expert_store", lambda _: None)
    monkeypatch.setattr(runtime, "_warm_prediction", lambda *args: None)
    ids = torch.zeros(1, 64, 1, dtype=torch.long)
    runtime._forecast_next(0, 0, ids)
    ids[:, 33::4] = 1
    ids[:, 35::4] = 2
    runtime._forecast_next(1, 1, ids)
    assert runtime.grouter.calibration.metrics() == dict(
        samples=64, hit_at_k=48/64, hit_at_2k=56/64, batch_expert_hit=1/3)
