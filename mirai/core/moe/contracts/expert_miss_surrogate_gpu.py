"""Remote CUDA contracts for request-local packed expert recovery."""

from concurrent.futures import Future
import os
from threading import Event

import pytest
import torch

from mirai.core.models.compressed_weights.execution.expert_device_cache import ExpertDeviceCache
from mirai.core.moe.runtime.expert_miss_surrogate import (
    RecoveryCompletion, RecoveryLayer, RecoveryRequest, RecoveryWorker, compute_recovery_misses,
)


pytestmark = pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires the configured exclusive remote CUDA environment",
)


def _case():
    pytest.importorskip("triton")
    from mirai.core.models.compressed_weights.execution.dispatch_preprocess import build_dispatch_plan
    from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
    from mirai.core.models.compressed_weights.execution.temporal import PackedTemporalExpertExecutor

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("expert recovery requires CUDA SM80+")
    torch.manual_seed(127)
    owner = CompressedGroupedExperts.from_empty(num_experts=2, group_sizes=4, quant_format="int8",
                                                expert_weight_access="chunked_dequant",
                                                expert_dequant_chunk_size=2)
    sources = {}
    for name, shape in (("w1", (2, 12, 8)), ("w3", (2, 12, 8)), ("w2", (2, 8, 12))):
        owner.load_dense_weight(name, torch.randn(shape) * 0.1)
        for suffix in ("int8", "scale"):
            key = f"{name}_{suffix}"
            setattr(owner, key, getattr(owner, key).pin_memory())
        sources[name] = (getattr(owner, f"{name}_int8"), getattr(owner, f"{name}_scale"))
    cache = ExpertDeviceCache(4096, admission_policy="oled_temporal")
    owner.bind_expert_device_cache(cache, namespace="layer")
    routes = torch.tensor([[0], [1]], device=device)
    scores = torch.ones_like(routes, dtype=torch.float32)
    plan = build_dispatch_plan(routes, scores, 2, backend="counting_sort")
    executor = PackedTemporalExpertExecutor(owner, plan, host_sources=sources)
    inputs = torch.randn(2, 8, device=device, dtype=torch.bfloat16)
    factors = RecoveryLayer(torch.zeros(2, 1, 8), torch.zeros(2, 8, 1))
    request = RecoveryRequest("clip", cache.availability_snapshot()[0], "layer", "cond", 0, 1)
    return owner, cache, executor, inputs, routes.reshape(-1), factors, request


def _reference(owner, x, routes):
    rows = []
    for index, expert in enumerate(routes.tolist()):
        weights = [owner._dequantize_expert(name, expert, dtype=x.dtype, device=x.device)
                   for name in ("w1", "w3", "w2")]
        gate = torch.nn.functional.linear(x[index:index + 1], weights[0])
        up = torch.nn.functional.linear(x[index:index + 1], weights[1])
        rows.append(torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, weights[2]))
    return torch.cat(rows)


def test_cuda_pending_surrogate_is_request_local_and_saturation_falls_back(monkeypatch):
    owner, cache, executor, inputs, routes, factors, request = _case()
    worker = RecoveryWorker()
    release = Event()
    submit = worker.submit

    def held_submit(identity, compute):
        def held():
            assert release.wait(10)
            return compute()
        return submit(identity, held)

    monkeypatch.setattr(worker, "submit", held_submit)
    try:
        with torch.inference_mode():
            approximate = compute_recovery_misses(executor=executor, inputs=inputs, expert_ids=routes,
                                                  layer=factors, request=request, worker=worker)
            torch.testing.assert_close(approximate, torch.zeros_like(approximate))
            assert worker.approximate == 2
            later = RecoveryRequest("clip", request.generation, "layer", "uncond", 0, 2)
            exact = compute_recovery_misses(executor=executor, inputs=inputs, expert_ids=routes,
                                          layer=factors, request=later, worker=worker)
            torch.testing.assert_close(exact, _reference(owner, inputs, routes), rtol=3e-2, atol=3e-3)
            assert worker.submitted == 1
            assert cache.snapshot()["transfer_request_calls"] > 0
    finally:
        release.set()
        worker.close()
        cache.clear()


def test_cuda_ready_cpu_completion_uses_only_its_request(monkeypatch):
    owner, cache, executor, inputs, routes, factors, request = _case()
    worker = RecoveryWorker()
    projected = []
    project = executor._project

    def trace(*args, **kwargs):
        projected.append(tuple(args[3]))
        return project(*args, **kwargs)

    def immediate(identity, compute):
        future = Future()
        future.set_result(RecoveryCompletion(identity, compute()))
        worker._future = future
        return future

    monkeypatch.setattr(executor, "_project", trace)
    monkeypatch.setattr(worker, "submit", immediate)
    try:
        with torch.inference_mode():
            actual = compute_recovery_misses(executor=executor, inputs=inputs, expert_ids=routes,
                                             layer=factors, request=request, worker=worker)
            torch.testing.assert_close(actual, _reference(owner, inputs, routes), rtol=3e-2, atol=3e-3)
            assert projected == [(), (), ()]
            assert worker.exact == 2 and worker.approximate == 0
    finally:
        worker.close()
        cache.clear()


@pytest.mark.parametrize("stale", ["generation", "request"])
def test_cuda_ready_completion_rejects_stale_request_or_generation(monkeypatch, stale):
    _owner, cache, executor, inputs, routes, factors, request = _case()
    worker = RecoveryWorker()

    def immediate(identity, compute):
        future = Future()
        completion_identity = (RecoveryRequest(identity.clip, identity.generation, identity.layer,
                                               identity.branch, identity.step, identity.visit + 1)
                               if stale == "request" else identity)
        future.set_result(RecoveryCompletion(completion_identity, compute()))
        worker._future = future
        if stale == "generation":
            cache.clear()
        return future

    monkeypatch.setattr(worker, "submit", immediate)
    try:
        with torch.inference_mode(), pytest.raises(RuntimeError, match="generation|Stale"):
            compute_recovery_misses(executor=executor, inputs=inputs, expert_ids=routes,
                                    layer=factors, request=request, worker=worker)
    finally:
        worker.close()
        cache.clear()
