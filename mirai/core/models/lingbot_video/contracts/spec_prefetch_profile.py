"""Contracts for conservative native speculative-transfer profiling."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from mirai.core.models.lingbot_video import spec_prefetch_profile as profile
from mirai.core.moe.runtime.spec_prefetch import TransferWindow
from mirai.core.moe.runtime.temporal_expert_cache import TemporalExpertLayer
from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoRouter


def _trials():
    return tuple({"bytes": size, "copy_us": elapsed, "submit_us": 3.0}
                 for size, elapsed in ((100, 10.0), (200, 15.0)) for _ in range(3))


def test_window_requires_each_live_copy_to_finish_before_the_next_router():
    samples = ({"deadline_us": 60.0, "probe_us": 35.0},
               {"deadline_us": 65.0, "probe_us": 38.0})
    result, reason = profile._window_from_measurements((100, 200), _trials(), samples,
                                                        capacity=1000, prefetch_limit=2)
    assert reason == ""
    window = TransferWindow(**result)
    assert window.max_experts == 1 and window.max_bytes == 300
    assert window.window_us <= 60.0
    assert window.fits(size=300, transfers=2)
    missed = samples + ({"deadline_us": 40.0, "probe_us": 41.0},)
    assert profile._window_from_measurements((100, 200), _trials(), missed,
                                             capacity=1000, prefetch_limit=2)[0] is None
    assert profile._window_from_measurements((100, 200), _trials(), samples,
                                             capacity=299, prefetch_limit=2)[0] is None
    assert profile._window_from_measurements((100, 200), _trials(), samples,
                                             capacity=1000, prefetch_limit=1)[0] is None
    assert profile._window_from_measurements((100, 200), _trials(),
                                             ({"deadline_us": 0.0, "probe_us": 1.0},),
                                             capacity=1000, prefetch_limit=2)[0] is None


def _batch_trials(experts=2):
    return tuple({"expert": expert, "projection_index": index, "projection": name,
                  "bytes": size, "copy_us": elapsed, "submit_us": 3.0}
                 for expert in range(experts)
                 for index, (name, size, elapsed) in enumerate((("gate", 100, 10.0), ("up", 200, 15.0)))
                 for _ in range(3))


def test_window_uses_only_the_measured_complete_expert_batch():
    samples = ({"deadline_us": 140.0, "probe_us": 78.0,
                "probe_experts": 2, "probe_pairs": 4, "probe_bytes": 600},)
    result, reason = profile._window_from_measurements((100, 200), _batch_trials(), samples,
                                                        capacity=600, prefetch_limit=4, measured_experts=2)
    window = TransferWindow(**result)
    assert reason == "" and window.max_experts == 2 and window.max_bytes == 600
    assert window.fits(size=600, transfers=4)
    assert not window.fits(size=600, transfers=8)
    assert profile._window_from_measurements((100, 200), _batch_trials(), samples,
                                             capacity=599, prefetch_limit=4, measured_experts=2)[0] is None
    assert profile._window_from_measurements((100, 200), _batch_trials(), samples,
                                             capacity=600, prefetch_limit=3, measured_experts=2)[0] is None
    missed = samples + ({**samples[0], "deadline_us": 77.0},)
    assert profile._window_from_measurements((100, 200), _batch_trials(), missed,
                                             capacity=600, prefetch_limit=4, measured_experts=2)[0] is None
    conservative = ({**samples[0], "deadline_us": 85.0},)
    assert profile._window_from_measurements((100, 200), _batch_trials(), conservative,
                                             capacity=600, prefetch_limit=4, measured_experts=2)[0] is None
    with pytest.raises(ValueError, match="measured expert batch"):
        profile._window_from_measurements((100, 200), _batch_trials(),
                                          ({"deadline_us": 140.0, "probe_us": 35.0},),
                                          capacity=600, prefetch_limit=4, measured_experts=2)
    with pytest.raises(ValueError, match="measured expert batch"):
        profile._window_from_measurements((100, 200), _batch_trials(),
                                          ({**samples[0], "probe_experts": 1},),
                                          capacity=600, prefetch_limit=4, measured_experts=2)
    with pytest.raises(ValueError, match="projection pair"):
        profile._window_from_measurements((100, 200), _batch_trials()[:-1], samples,
                                          capacity=600, prefetch_limit=4, measured_experts=2)
    with pytest.raises(ValueError, match="identify each"):
        profile._window_from_measurements((100, 200), _trials(), samples,
                                          capacity=600, prefetch_limit=4, measured_experts=2)
    equal_size = tuple({**row, "bytes": 100} for row in _batch_trials()
                       if (row["expert"], row["projection_index"]) != (1, 1))
    with pytest.raises(ValueError, match="projection pair"):
        profile._window_from_measurements((100, 100), equal_size,
                                          ({**samples[0], "probe_bytes": 400},),
                                          capacity=400, prefetch_limit=4, measured_experts=2)


class _PairSource:
    representation = "int8_row_scale.v1"

    def __init__(self, rows):
        self.full = (torch.ones((3, rows, 4), dtype=torch.int8), torch.ones((3, rows)))

    def physical_tensors(self, _name):
        return self.full

    def physical_pair(self, _name, expert):
        return tuple(value[expert] for value in self.full)


def _sources():
    layers = tuple(TemporalExpertLayer(f"layer.{index}", SimpleNamespace(
        num_experts=3, expert_mlp_spec=SimpleNamespace(tensor_names=("gate", "up"))))
        for index in range(3))
    sources = {(layer.name, name): _PairSource(rows)
               for layer in layers[1:] for name, rows in (("gate", 2), ("up", 3))}
    return layers, SimpleNamespace(_physical_sources=sources, prefetch_limit=4)


def test_projection_sources_enforce_batch_topology_and_retained_byte_bounds(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _self: True)
    layers, residency = _sources()
    groups = profile._projection_sources(residency, layers, 160, 2, 80)
    assert [[(item.expert, item.projection_index, item.name, item.size) for item in group] for group in groups] == [
        [(0, 0, "gate", 16), (0, 1, "up", 24), (1, 0, "gate", 16), (1, 1, "up", 24)]
    ] * 2
    assert all(len({tuple(value.data_ptr() for value in item.pair) for item in group}) == 4 for group in groups)
    with pytest.raises(ValueError, match="in-flight"):
        profile._projection_sources(residency, layers, 159, 2, 80)
    with pytest.raises(ValueError, match="capacity"):
        profile._projection_sources(residency, layers, 160, 2, 79)
    residency.prefetch_limit = 3
    with pytest.raises(ValueError, match="prefetch limit"):
        profile._projection_sources(residency, layers, 160, 2, 80)
    residency.prefetch_limit = 64
    with pytest.raises(ValueError, match="complete expert batch"):
        profile._projection_sources(residency, layers, 160, 4, 160)
    source = residency._physical_sources[(layers[1].name, "gate")]
    monkeypatch.setattr(source, "physical_pair", lambda _name, _expert: tuple(value[0] for value in source.full))
    with pytest.raises(ValueError, match="projection pair"):
        profile._projection_sources(residency, layers, 160, 2, 80)


class _Router(LingBotVideoRouter):
    def forward(self, tokens, **_kwargs):
        return tokens


class _Stream:
    def wait_event(self, event):
        assert event.timestamp is not None


class _Event:
    counter = 0

    def __init__(self, *, enable_timing):
        assert enable_timing
        self.timestamp = None

    def record(self, _stream):
        _Event.counter += 1
        self.timestamp = _Event.counter

    def synchronize(self):
        assert self.timestamp is not None

    def elapsed_time(self, other):
        return (other.timestamp - self.timestamp) / 1000.0


class _Residency:
    def __init__(self, layers):
        self.layers, self.device = layers, torch.device("cpu")
        self._compute_stream, self._prefetch_stream = _Stream(), _Stream()
        self.active = None

    def prediction_generation(self):
        return 1

    def begin_branch(self, step, branch):
        assert self.active is None
        self.active = (step, branch)

    def end_branch(self):
        assert self.active is not None
        self.active = None


@pytest.mark.parametrize("expert_count", (1, 2))
def test_router_probes_preserve_output_and_pair_branch_order(monkeypatch, expert_count):
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList()
    layers = []
    for index in range(3):
        block = torch.nn.Module()
        block.ffn = torch.nn.Module()
        block.ffn.router = _Router(2, 4, 2, "softmax", True, None, None, 1.0)
        model.blocks.append(block)
        layers.append(TemporalExpertLayer(f"blocks.{index}.ffn.experts", object()))
    model.eval()
    residency = _Residency(tuple(layers))
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: residency._compute_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    monkeypatch.setattr(profile, "predict_priorities", lambda *_args: (0, 1, 2, 3))
    names = ("gate",) if expert_count == 1 else ("gate", "up")
    groups = tuple(tuple(profile._ProjectionProbe(expert, index, name, (torch.ones(2), torch.ones(1)), 12)
                         for expert in range(expert_count) for index, name in enumerate(names))
                   for _ in range(2))
    rows = []
    capture = profile.SpecPrefetchProfileCapture(model, residency, trajectory_id="a" * 64,
                                                  prompt_sha256="b" * 64, steps=1,
                                                  branches=("cond", "uncond"), rank=1,
                                                  groups=groups, measurements=rows)
    tokens = torch.ones((3, 2), dtype=torch.bfloat16)
    copied = []
    original_to = torch.Tensor.to

    def count_copy(value, *args, **kwargs):
        copied.append(value.data_ptr())
        return original_to(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", count_copy)
    capture.attach()
    try:
        with torch.no_grad():
            for branch in ("cond", "uncond"):
                capture.begin_branch(0, branch)
                for block in model.blocks:
                    assert block.ffn.router(tokens) is tokens
                capture.end_branch()
            capture.finish()
    finally:
        capture.close()
    assert [(row["branch"], row["source"], row["target"]) for row in rows] == [
        (branch, f"blocks.{index}.ffn.experts", f"blocks.{index + 1}.ffn.experts")
        for branch in ("cond", "uncond") for index in range(2)
    ]
    assert all(row["deadline_us"] > 0 and row["probe_us"] > 0 for row in rows)
    assert copied == [value.data_ptr() for _branch in range(2) for group in groups
                      for item in group for value in item.pair]
    assert all((row["probe_experts"], row["probe_pairs"], row["probe_bytes"])
               == (expert_count, expert_count * len(names), expert_count * len(names) * 12) for row in rows)
    assert residency.active is None
    assert not any(block.ffn.router._forward_pre_hooks for block in model.blocks)


def test_transfer_trials_copy_both_tensors_for_every_expert_projection_pair(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _self: True)
    layers, residency = _sources()
    groups = profile._projection_sources(residency, layers, 160, 2, 80)
    residency._prefetch_stream, residency.device = _Stream(), torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    copied = []
    original_to = torch.Tensor.to

    def count_copy(value, *args, **kwargs):
        copied.append(value.data_ptr())
        return original_to(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", count_copy)
    trials = profile._transfer_trials(residency, groups, 3)
    assert copied == [value.data_ptr() for group in groups for item in group
                      for _ in range(4) for value in item.pair]
    assert [[(row["expert"], row["projection_index"], row["bytes"]) for row in group] for group in trials] == [
        [(item.expert, item.projection_index, item.size) for item in group for _ in range(3)]
        for group in groups
    ]


def test_window_rejects_missing_projection_trials():
    with pytest.raises(ValueError, match="cover every projection"):
        profile._window_from_measurements((100, 200), _trials()[:3],
                                          ({"deadline_us": 60.0, "probe_us": 30.0},),
                                          capacity=1000, prefetch_limit=2)
