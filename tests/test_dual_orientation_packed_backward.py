import importlib
import importlib.util
import re

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.training.lifecycle import resume_validation as resume
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.models.compressed_weights.execution.linear import CompressedLinear

MODULE = "mirai.core.models.compressed_weights.execution.dual_orientation"
FLAG = "dual_orientation_packed_backward"
BUDGET = "dual_orientation_host_budget_gib"
GIB = 2**30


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


def test_default_and_transport_identity():
    base = TrainingConfig.from_dict({})
    assert _require(base.memory, FLAG) is False
    assert _require(base.memory, BUDGET) == 0.
    options = {"frozen_weight_quantization": "nf4"}
    enabled = TrainingConfig.from_dict({"memory": {**options, FLAG: True, BUDGET: 1.5}})
    validate_training_runtime_config(enabled)
    assert getattr(enabled.memory, FLAG) is True and getattr(enabled.memory, BUDGET) == 1.5
    assert {FLAG, BUDGET} <= resume._RESIDENCY_TRANSPORT_MEMORY_FIELDS
    contract = resume._resume_contract_from_config
    assert contract(enabled) == contract(TrainingConfig.from_dict({"memory": options}))


@pytest.mark.parametrize("options,reason", [
    ({FLAG: 1}, FLAG + ".*bool"),
    ({BUDGET: .1}, BUDGET + ".*" + FLAG),
    ({FLAG: True, "frozen_weight_quantization": "nvfp4"}, FLAG + ".*nvfp4"),
    *[({FLAG: True, BUDGET: v}, BUDGET + ".*(finite|number|nonnegative|>= 0|float)")
      for v in (True, "1", -1, float("inf"), float("nan"))],
])
def test_invalid_orientation_config(options, reason):
    _reject({"memory": options}, reason)


def _cache(**kwargs):
    return _require(_api(), "DualOrientationCache")(**kwargs)


@pytest.mark.parametrize("fmt", ["nf4", "int8"])
def test_linear_backward_hits_and_reload(fmt):
    torch.manual_seed(53)
    cache = _cache(enabled=True, available_ram_bytes=GIB)
    layer = CompressedLinear(torch.nn.Linear(128, 64, bias=False), quant_format=fmt)
    x = torch.randn(9, 128, requires_grad=True)
    dy = torch.randn(9, 64)

    def backward():
        return torch.autograd.grad(layer(x), x, dy)[0]

    expected = backward()
    _require(cache, "attach")(layer)
    for _ in range(2):
        actual = backward()
        weight = layer._materialize_weight(dtype=x.dtype, device=x.device)
        cached = cache.prime(layer, "weight", weight).fetch(x.device)
        assert cached.is_contiguous() and torch.equal(cached, weight.T)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        assert torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0) >= .99999
    assert cache.dual_orientation_hits > 0 and cache.host_bytes > 0
    misses = cache.dual_orientation_misses
    layer.load_dense_weight(source=torch.zeros(64, 128))
    assert not backward().count_nonzero()
    assert cache.dual_orientation_misses > misses


def test_bf16_slot_reuse_and_disabled_storage():
    slab = torch.arange(64 * 32, dtype=torch.bfloat16).reshape(64, 32)
    for enabled in (False, True):
        cache = _cache(enabled=enabled, available_ram_bytes=GIB)
        orient = _require(cache, "backward_view")
        first = orient(slab, slot=0, epoch=1)
        if not enabled:
            assert cache.host_bytes == 0 and cache.dual_orientation_hits == 0
            continue
        assert first.is_contiguous() and torch.equal(first, slab.T)
        assert orient(slab, slot=0, epoch=1).data_ptr() == first.data_ptr()
        slab.zero_()
        assert not orient(slab, slot=0, epoch=2).count_nonzero()
        assert cache.dual_orientation_misses == 2


@pytest.mark.parametrize("available,cap,pinned,reason", [
    (None, 0, False, "available|capacity"),
    (GIB + 1023, 0, False, "budget|capacity"),
    (2 * GIB, 1023 / GIB, False, "budget"),
    (2 * GIB, 0, True, "pinned"),
])
def test_capacity_before_allocation(available, cap, pinned, reason):
    cls = _require(_api(), "DualOrientationCache")
    with pytest.raises((ValueError, RuntimeError), match=reason):
        cache = cls(enabled=True, available_ram_bytes=available, minimum_system_memory_gib=1,
                    dual_orientation_host_budget_gib=cap, max_pinned_host_gib=1023 / GIB)
        _require(cache, "reserve")(forward_bytes=512, resident_bytes=512, backward_bytes=384,
                                   scale_bytes=32, padding_bytes=32, staging_bytes=64,
                                   hot_slots=2, pinned=pinned)


def test_capacity_boundary_excludes_resident_bytes():
    cache = _cache(enabled=True, available_ram_bytes=GIB + 1024, minimum_system_memory_gib=1)
    _require(cache, "reserve")(forward_bytes=512, resident_bytes=512, backward_bytes=384,
                               scale_bytes=32, padding_bytes=32, staging_bytes=64,
                               hot_slots=2, pinned=False)
    assert cache.reserved_bytes == 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fmt", ["nf4", "int8"])
def test_resident_linear_device_cache(fmt):
    torch.manual_seed(53)
    layer = CompressedLinear(torch.nn.Linear(128, 64, bias=False), quant_format=fmt).cuda()
    x = torch.randn(9, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(9, 64, device="cuda", dtype=x.dtype)
    expected = torch.autograd.grad(layer(x), x, dy)[0]
    cache = _cache(enabled=True, available_ram_bytes=128 * 64 * 2)
    cache.attach(layer)
    actual = torch.autograd.grad(layer(x), x, dy)[0]
    assert torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0) >= .99999
    weight = layer._materialize_weight(dtype=x.dtype, device=x.device)
    ticket = cache.prime(layer, "weight", weight)
    cached = ticket.fetch(x.device)
    assert cached.is_cuda and cached.is_contiguous() and torch.equal(cached, weight.T)
    assert ticket.fetch(x.device).data_ptr() == cached.data_ptr()
    assert cache.host_bytes == cache.reserved_bytes == 0 and cache.device_bytes == cached.nbytes
    assert cache.dual_orientation_misses == 1 and cache.dual_orientation_hits >= 2
    with pytest.raises(RuntimeError, match="device budget"):
        cache.backward_view(weight, slot=1, epoch=0)
    cache.invalidate(layer)
    assert cache.device_bytes == 0
    with pytest.raises(RuntimeError, match="Stale"):
        ticket.fetch(x.device)
