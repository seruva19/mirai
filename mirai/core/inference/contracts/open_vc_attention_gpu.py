"""SM100/103 numerical probes for the pinned Open-VC baseline."""

import math
import os

import pytest
import torch

from mirai.core.models.attention_backends import dispatch_attention
from mirai.core.models.open_vc_attention import (
    open_vc_attention,
    open_vc_reference,
    open_vc_status,
)


@pytest.fixture
def blackwell():
    if os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1":
        pytest.skip("requires a remote GPU test lease")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {(10, 0), (10, 3)}:
        pytest.skip("requires an exclusive SM100 or SM103 CUDA device")
    device = torch.device("cuda")
    available, reason = open_vc_status(device)
    assert available, reason
    return device


def test_open_vc_one_tile_decoded_probability_denominator(blackwell):
    q = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16, device=blackwell)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    q[..., 0] = 1.25
    k[:, 64:, :, 0] = -2.25
    v[:, 64:] = -1
    p = torch.arange(128, device=blackwell).reshape(1, 1, 128)
    actual = open_vc_attention(q, k, v, permutation=p, self_attention=True)
    assert torch.all(actual == 0.103515625)


def test_open_vc_reverse_scan_rescales_previous_tile(blackwell):
    q = torch.zeros(1, 256, 1, 128, dtype=torch.bfloat16, device=blackwell)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    q[..., 0] = 4
    k[:, 128:, :, 0] = -2
    v[:, 128:] = -1
    p = torch.arange(256, device=blackwell).reshape(1, 1, 256)
    actual = open_vc_attention(q, k, v, permutation=p, self_attention=True)
    ratio = math.exp(-1 / math.sqrt(2))
    expected = torch.tensor((1 - ratio) / (1 + ratio), dtype=torch.bfloat16, device=blackwell)
    torch.testing.assert_close(actual, expected.expand_as(actual), rtol=0, atol=0.00390625)


def test_open_vc_online_grouping_matches_uniform_attention_mean(blackwell):
    generator = torch.Generator(device="cpu").manual_seed(941)
    value = (
        torch.randn(1, 128, 2, 128, generator=generator) * 0.5
    ).to(torch.bfloat16).to(blackwell)
    query = torch.zeros_like(value)
    key = torch.zeros_like(value)
    expected = value.float().mean(dim=1, keepdim=True).expand_as(value)
    actual = dispatch_attention(
        query, key, value, backend="open_vc", self_attention=True,
        training=False,
    )
    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=0.03125)


@pytest.mark.parametrize("length,heads", [(128, 2), (256, 2), (263, 1)])
def test_open_vc_fixed_permutation_against_cpu_reference(blackwell, length, heads):
    generator = torch.Generator(device="cpu").manual_seed(2183 + length)
    q, k, v = [
        (torch.randn(1, length, heads, 128, generator=generator) * 0.5).to(torch.bfloat16)
        for _ in range(3)
    ]
    p = torch.arange(length - 1, -1, -1).expand(1, heads, length).clone()
    expected = open_vc_reference(q, k, v, permutation=p, self_attention=True)
    actual = open_vc_attention(q.to(blackwell), k.to(blackwell), v.to(blackwell),
                               permutation=p.to(blackwell), self_attention=True)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.03, atol=0.015)
