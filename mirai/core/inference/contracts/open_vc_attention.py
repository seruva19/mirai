"""CPU contracts for the explicitly selected Open-VC baseline."""

import json
import math

import pytest
import torch

from mirai.core.models.lowbit_dit_attention import (
    LowBitAttentionPolicy,
    LowBitMode,
    lowbit_attention_reference,
)
from mirai.core.models.open_vc_attention import (
    OPEN_VC_COMMIT,
    open_vc_attention,
    open_vc_reference,
    open_vc_status,
)


def _permutation(length: int, heads: int = 1) -> torch.Tensor:
    return torch.arange(length).expand(1, heads, length).clone()


def test_expcast_denominator_differs_from_existing_vc_reference() -> None:
    q = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    q[..., 0] = 1.25
    k[:, 64:, :, 0] = -2.25
    v[:, 64:] = -1
    permutation = _permutation(128)
    actual = open_vc_reference(q, k, v, permutation=permutation, self_attention=True)
    existing = lowbit_attention_reference(
        q, k, v, policy=LowBitAttentionPolicy(LowBitMode.VC_FP8), permutation=permutation,
    )
    # ExpCast codes 120 and 117 decode to 256 and 208 respectively.
    assert torch.all(actual == 0.103515625)
    assert torch.all(existing == 0.10546875)


def test_reverse_tile_scan_rescales_both_probability_mass_and_values() -> None:
    q = torch.zeros(1, 256, 1, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    q[..., 0] = 4
    k[:, 128:, :, 0] = -2
    v[:, 128:] = -1
    actual = open_vc_reference(q, k, v, permutation=_permutation(256), self_attention=True)
    ratio = math.exp(-1 / math.sqrt(2))
    expected = torch.tensor((1 - ratio) / (1 + ratio), dtype=torch.bfloat16)
    assert torch.all(actual == expected)
    # A global maximum followed by one ExpCast normalization is a different algorithm.
    assert not torch.all(actual == torch.tensor(17 / 47, dtype=torch.bfloat16))


def test_mean_reconstruction_uses_per_channel_scale_and_partial_tile() -> None:
    q = torch.zeros(1, 129, 1, 128, dtype=torch.bfloat16)
    v = torch.full_like(q, 4)
    v[:, 0, :, 0] = 2
    v[:, 1, :, 0] = 6
    v[:, 128] = 8
    result = open_vc_reference(q, q, v, permutation=_permutation(129), self_attention=True)
    # Equal scores, first block mean 4 and final block mean 8.
    expected = torch.tensor((128 * 4 + 8) / 129, dtype=torch.bfloat16)
    assert torch.all(result == expected)


@pytest.mark.parametrize("options", [
    {"attn_mask": torch.ones(1, dtype=torch.bool)},
    {"sink": torch.empty(0, 1)},
    {"causal": True},
    {"window": (0, 0)},
    {"softcap": -1.0},
    {"training": True},
    {"self_attention": False},
])
def test_unsupported_features_rejected_before_provider_loading(monkeypatch, options) -> None:
    import mirai.core.models.open_vc_attention as open_vc

    def fail():
        raise AssertionError("vendor import must not occur")

    monkeypatch.setattr(open_vc, "_load_baseline", fail)
    q = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    kwargs = {"permutation": _permutation(128), "self_attention": True}
    kwargs.update(options)
    with pytest.raises(ValueError):
        open_vc_attention(q, q, q, **kwargs)


def test_layout_range_and_permutation_are_rejected() -> None:
    q = torch.zeros(1, 128, 2, 128, dtype=torch.bfloat16)
    p = _permutation(128, 2)
    with pytest.raises(ValueError, match="matching nonempty"):
        open_vc_reference(q, q[:, :, :1], q[:, :, :1], permutation=p, self_attention=True)
    p[0, 0, 0] = 1
    with pytest.raises(ValueError, match="permutation"):
        open_vc_reference(q, q, q, permutation=p, self_attention=True)
    q[0, 0, 0, 0] = 512
    with pytest.raises(ValueError, match="finite"):
        open_vc_reference(q, q, q, permutation=_permutation(128, 2), self_attention=True)


def test_reference_workspace_limit() -> None:
    q = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="budget"):
        open_vc_reference(q, q, q, permutation=_permutation(128), self_attention=True,
                          max_score_elements=128 * 128 - 1)


def test_reference_requires_explicit_permutation_for_online_provider_grouping() -> None:
    q = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="explicit permutation"):
        open_vc_reference(q, q, q, permutation=None, self_attention=True)


def test_dense_dispatch_uses_online_grouping_and_forwards_contract(monkeypatch) -> None:
    import mirai.core.models.open_vc_attention as open_vc
    from mirai.core.models.attention_backends import dispatch_attention

    captured = {}

    def owner(query, key, value, *, permutation, self_attention, attn_mask, training):
        captured.update(
            permutation=permutation,
            self_attention=self_attention,
            attn_mask=attn_mask,
            training=training,
        )
        return query

    monkeypatch.setattr(open_vc, "open_vc_attention", owner)
    q = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    mask = torch.zeros(1, 1, 1, 128, dtype=torch.bool)
    result = dispatch_attention(
        q, q, q, backend="open_vc", self_attention=False,
        attn_mask=mask, training=True,
    )
    assert result is q
    assert captured["permutation"] is None
    assert captured["self_attention"] is False
    assert captured["attn_mask"] is mask
    assert captured["training"] is True


def test_open_vc_dispatch_rejects_cross_and_packed_attention() -> None:
    from mirai.core.models.attention_backends import dispatch_attention, dispatch_varlen_attention

    q = torch.zeros(1, 128, 1, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="self-attention"):
        dispatch_attention(q, q, q, backend="open_vc")
    packed = q.reshape(-1, 1, 128)
    offsets = torch.tensor([0, 128], dtype=torch.int32)
    with pytest.raises(ValueError, match="packed variable-length"):
        dispatch_varlen_attention(
            packed, packed, packed,
            cu_seqlens_q=offsets, cu_seqlens_k=offsets,
            max_seqlen_q=128, max_seqlen_k=128,
            backend="open_vc", self_attention=True,
        )


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_status_checks_source_and_pytorch_version_independently(monkeypatch, capability) -> None:
    import mirai.core.models.open_vc_attention as open_vc

    class Distribution:
        version = "0.3.0"

        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps({
                "url": "https://github.com/MachGen/open-vc-attention.git",
                "vcs_info": {"vcs": "git", "commit_id": OPEN_VC_COMMIT},
            })

    monkeypatch.setattr(open_vc.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(open_vc.importlib.metadata, "distribution", lambda name: Distribution())
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu130")
    assert open_vc_status(torch.device("cuda"))[0]
    monkeypatch.setattr(torch, "__version__", "2.8.0+cu130")
    assert not open_vc_status(torch.device("cuda"))[0]


def test_status_rejects_unpinned_distribution(monkeypatch) -> None:
    import mirai.core.models.open_vc_attention as open_vc

    class Distribution:
        version = "0.3.0"

        def read_text(self, name):
            return json.dumps({"url": "https://github.com/MachGen/open-vc-attention",
                               "vcs_info": {"vcs": "git", "commit_id": "0" * 40}})

    monkeypatch.setattr(open_vc.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu130")
    monkeypatch.setattr(open_vc.importlib.metadata, "distribution", lambda name: Distribution())
    available, reason = open_vc_status(torch.device("cuda"))
    assert not available and "pinned" in reason
