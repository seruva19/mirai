"""Behavioral contracts for packed shifted-window attention."""

import pytest
import torch

from mirai.core.models.basa_attention import (
    BasaLayout,
    BasaPolicy,
    BasaSample,
    basa_attention,
    basa_attention_reference,
    basa_reference_mask,
)


def _layout():
    samples = (
        BasaSample(torch.arange(24), torch.arange(24, 27), torch.arange(24, 26), (2, 3, 4)),
        BasaSample(torch.arange(27, 51), torch.arange(51, 53), torch.arange(51, 53), (2, 3, 4)),
    )
    return BasaLayout(samples, 53)


@pytest.mark.parametrize("layer", [0, 1])
def test_rectangular_mask_shift_batch_and_padding(layer):
    layout = _layout()
    policy = BasaPolicy(mode="basa", window=(1, 2, 2))
    mask = basa_reference_mask(layout, policy, layer, device="cpu")
    assert not mask[:27, 27:].any() and not mask[27:, :27].any()
    assert not mask[:, 26].any()
    assert mask[:27, 24:26].all()
    assert mask[24:27, :26].all()
    assert mask[27:, 51:53].all()
    for q in range(24):
        tq, hq, wq = q // 12, (q // 4) % 3, q % 4
        for k in range(24):
            tk, hk, wk = k // 12, (k // 4) % 3, k % 4
            shift = 1 if layer else 0
            expected = (tq == tk and ((hq - shift) % 3) // 2 == ((hk - shift) % 3) // 2
                        and ((wq - shift) % 4) // 2 == ((wk - shift) % 4) // 2)
            assert bool(mask[q, k]) == expected


@pytest.mark.parametrize("layout_mode", ["1d", "3d"])
@pytest.mark.parametrize("layer", [0, 1])
def test_window_dispatch_matches_reference_and_gradients(layout_mode, layer):
    torch.manual_seed(73)
    layout = _layout()
    policy = BasaPolicy(mode="basa", layout=layout_mode, window=(1, 2, 2), window_1d=7)
    inputs = [torch.randn(53, heads, 8, requires_grad=True) for heads in (4, 2, 2)]
    reference = [value.detach().clone().requires_grad_() for value in inputs]
    actual = basa_attention(*inputs, layout=layout, policy=policy, layer=layer)
    expected = basa_attention_reference(*reference, layout=layout, policy=policy, layer=layer)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for value, expected_value in zip(inputs, reference):
        torch.testing.assert_close(value.grad, expected_value.grad, rtol=3e-5, atol=3e-5)
    assert len(layout._plans) == 1
    basa_attention(*(value.detach() for value in inputs), layout=layout, policy=policy, layer=layer + 2)
    assert len(layout._plans) == 1


def test_text_visibility_and_other_sample_isolation():
    torch.manual_seed(91)
    layout = _layout()
    policy = BasaPolicy(mode="basa", layout="1d", window_1d=4)
    q, k, v = (torch.randn(53, 2, 8) for _ in range(3))
    baseline = basa_attention(q, k, v, layout=layout, policy=policy, layer=1)
    changed = v.clone()
    changed[24] += 10
    changed[27:] += 100
    changed[26] += 1000
    actual = basa_attention(q, k, changed, layout=layout, policy=policy, layer=1)
    assert not torch.equal(actual[:24], baseline[:24])
    torch.testing.assert_close(actual[:27], basa_attention(
        q, k, torch.cat((changed[:26], v[26:27], v[27:])), layout=layout, policy=policy, layer=1,
    )[:27], rtol=0, atol=0)
    isolated = v.clone()
    isolated[27:] += 100
    torch.testing.assert_close(basa_attention(q, k, isolated, layout=layout, policy=policy, layer=1)[:27],
                               baseline[:27], rtol=0, atol=0)


def test_provider_layout_contracts_reject_multiple_visual_grids():
    from mirai.core.models.agnes_video.basa import agnes_basa_layout
    from mirai.core.models.magi2_preview.basa import magi2_basa_layout
    from mirai.core.models.lingbot_video.basa import lingbot_basa_layout

    coords = torch.tensor([[0, 0, 0, 1, 1, 2], [0, 0, 1, 1, 1, 2],
                           [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]], dtype=torch.float32)
    modalities = torch.tensor([0, 0, 1, 2])
    bounds = torch.tensor([0, 4])
    for provider_layout in (agnes_basa_layout, magi2_basa_layout):
        layout = provider_layout(coords, modalities, bounds)
        assert layout.samples[0].grid == (1, 1, 2)
        assert layout.samples[0].global_keys.tolist() == [2, 3]
        with pytest.raises(ValueError, match="rectangular"):
            provider_layout(coords, torch.tensor([0, 0, 0, 2]), bounds)
    lingbot = lingbot_basa_layout((1, 1, 2), [1], 2, torch.tensor([[1, 0]]), device="cpu")
    assert lingbot.samples[0].global_queries.tolist() == [2, 3]
    assert lingbot.samples[0].global_keys.tolist() == [2]


def test_dense_mode_is_not_a_sparse_execution_request():
    tensor = torch.randn(53, 1, 8)
    with pytest.raises(ValueError, match="requires sparse_attention_mode"):
        basa_attention(tensor, tensor, tensor, layout=_layout(), policy=BasaPolicy(), layer=0)


def test_lingbot_attention_default_and_single_window():
    from types import SimpleNamespace

    from mirai.core.models.lingbot_video.basa import bind_lingbot_basa, lingbot_basa_layout
    from mirai.vendors.lingbot_video.transformer_lingbot_video import LingBotVideoAttention

    torch.manual_seed(81)
    attention = LingBotVideoAttention(16, 2, 1e-6, False, True).eval()
    hidden = torch.randn(1, 7, 16)
    rotary = torch.ones(1, 7, 4, dtype=torch.complex64)
    with torch.inference_mode():
        dense = attention(hidden, rotary)
        assert not hasattr(attention, "_mirai_basa_policy")
        same = attention(hidden, rotary)
        assert torch.equal(dense, same)
        transformer = SimpleNamespace(blocks=[SimpleNamespace(attn=attention)])
        bind_lingbot_basa(transformer, BasaPolicy(mode="basa", window=(0, 2, 3)))
        attention._mirai_basa_layout = lingbot_basa_layout((1, 2, 3), [1], 1, None, device="cpu")
        actual = attention(hidden, rotary)
    torch.testing.assert_close(actual, dense, rtol=2e-5, atol=2e-5)


def test_magi2_sink_and_softcap_window_callback_matches_dense():
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.basa import magi2_basa_attention
    from mirai.vendors.magi2_preview.model.magi2_preview import _torch_varlen_attention_with_sink

    torch.manual_seed(42)
    q, k, v = (torch.randn(1, 7, heads, 8) for heads in (4, 2, 2))
    sink = torch.randn(2, 4)
    offsets = torch.tensor([0, 7], dtype=torch.int32)
    layout = BasaLayout((BasaSample(torch.arange(6), torch.tensor([6]), torch.tensor([6]), (1, 2, 3)),), 7)
    module = SimpleNamespace(config=SimpleNamespace(attn_softcap=3.0), sinks=sink,
                             _mirai_attention_backend=None,
                             _mirai_basa_policy=BasaPolicy(mode="basa", window=(0, 2, 3)),
                             _mirai_basa_layer=0)
    with torch.inference_mode():
        actual = magi2_basa_attention(module, q, k, v, layout, torch.tensor([7]))
        dense = _torch_varlen_attention_with_sink(q, k.repeat_interleave(2, dim=2),
                                                  v.repeat_interleave(2, dim=2), cu_seqlens_q=offsets,
                                                  cu_seqlens_k=offsets, softcap=3.0, sink=sink)
    torch.testing.assert_close(actual, dense, rtol=2e-5, atol=2e-5)


def test_agnes_normal_model_uses_provider_layout():
    from mirai.core.models.agnes_video.basa import bind_agnes_basa
    from mirai.core.models.agnes_video.packing import pack_inputs
    from mirai.vendors.agnes_video.dit import AgnesDiT, AgnesDiTConfig

    config = AgnesDiTConfig(num_layers=2, hidden_size=32, head_dim=8, num_query_groups=2,
                            video_in_channels=4, audio_in_channels=2, text_in_channels=6,
                            mm_layers=(0, 1), sparse_moe_layers=(), gelu7_layers=())
    torch.manual_seed(17)
    model = AgnesDiT(config).eval()
    packed = pack_inputs(torch.randn(1, 1, 1, 4, 4), torch.randn(1, 2, 2),
                         torch.randn(1, 3, 6))
    args = packed.tokens, packed.coordinates, packed.modalities, packed.cu_seqlens
    with torch.inference_mode():
        dense = model(*args)
        bind_agnes_basa(model, BasaPolicy(mode="basa", window=(0, 2, 2)))
        actual = model(*args)
    torch.testing.assert_close(actual, dense, rtol=3e-2, atol=3e-2)
