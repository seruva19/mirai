"""Contracts for conservative native speculative-transfer profiling."""

from __future__ import annotations

from contextlib import nullcontext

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


def test_router_probes_preserve_output_and_pair_branch_order(monkeypatch):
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
    pair = (torch.ones(2), torch.ones(1))
    groups = ((('gate', pair, 12),), (('gate', pair, 12),))
    rows = []
    capture = profile.SpecPrefetchProfileCapture(model, residency, trajectory_id="a" * 64,
                                                  prompt_sha256="b" * 64, steps=1,
                                                  branches=("cond", "uncond"), rank=1,
                                                  groups=groups, measurements=rows)
    tokens = torch.ones((3, 2), dtype=torch.bfloat16)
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
    assert residency.active is None
    assert not any(block.ffn.router._forward_pre_hooks for block in model.blocks)


def test_window_rejects_missing_projection_trials():
    with pytest.raises(ValueError, match="cover every projection"):
        profile._window_from_measurements((100, 200), _trials()[:3],
                                          ({"deadline_us": 60.0, "probe_us": 30.0},),
                                          capacity=1000, prefetch_limit=2)
