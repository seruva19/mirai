"""Behavioral contract for the native MAGI-2 refiner range-union attention.

The vendored operator the refiner dispatches through
(``torch.ops.magi2.flex_flash_attn_func``, MagiAttention's CUDA extension) is
absent from every environment that does not ship the MAGI-2 release, and the
eager path vendored beside it imports FlashAttention-2. Both references are
reproduced here in exact torch so the contract runs on CPU:

* ``_dense_range_attention`` is a straightforward masked softmax over the union
  of every key range paired with a query position. It is the definition the
  native path claims to implement.
* ``_vendored_eager_reference`` is the vendored code itself
  (``_split_q_range_with_no_overlap`` and ``_flash_attn_with_correction``),
  executed with a torch stand-in installed for the FlashAttention-2 kernel it
  calls. The range splitting and the log-sum-exp merge under test are therefore
  SandAI's own, not a restatement of them.

Attribution: SandAI MAGI-2-preview, Apache-2.0
(https://github.com/SandAI-org/MAGI-2-preview).
"""

from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path

import pytest
import torch

from mirai.core.models.magi2_preview.refiner_attention import (
    MAGI2_REFINER_ATTENTION_BACKEND_DEFAULT,
    Magi2RefinerAttentionUnsupported,
    Magi2RefinerFlexAttentionBackend,
    attach_refiner_attention_backend,
    build_range_union_mask,
    flex_range_attention,
    normalize_refiner_attention_backend,
    refiner_required_magi2_ops,
    resolve_magi2_refiner_attention,
)
from mirai.core.models.magi2_preview.refiner import (
    attach_refiner_attention_chunking,
    attach_refiner_mlp_chunking,
)


HEAD_DIM = 16


def test_compact_refiner_tokens_match_padded_adapter_projection(
    vendored_refiner_module,
) -> None:
    config = vendored_refiner_module.AdapterConfig(
        hidden_size=24,
        num_attention_heads=2,
        text_in_channels=7,
        video_in_channels=5,
        audio_in_channels=3,
        params_dtype=torch.float32,
    )
    adapter = vendored_refiner_module.Adapter(config).eval()
    video = torch.randn(4, 5)
    audio = torch.randn(2, 3)
    text = torch.randn(3, 7)
    groups = (
        (int(vendored_refiner_module.Modality.VIDEO), video),
        (int(vendored_refiner_module.Modality.AUDIO), audio),
        (int(vendored_refiner_module.Modality.TEXT), text),
    )
    modality_mapping = torch.tensor([0] * 4 + [1] * 2 + [2] * 3)
    padded = torch.cat(
        [torch.nn.functional.pad(value, (0, 7 - value.shape[1])) for _, value in groups]
    )
    coords = torch.tensor([[0, 0, 0, 2, 2, 2, 2, 2, 2]], dtype=torch.float32).repeat(
        padded.shape[0], 1
    )
    reference, _ = adapter(
        padded,
        coords,
        modality_mapping == 0,
        modality_mapping == 1,
        modality_mapping == 2,
    )

    order = torch.tensor([8, 0, 4, 1, 5, 2, 6, 3, 7])
    compact = vendored_refiner_module.CompactRefinerTokens(groups, order)
    actual = vendored_refiner_module.embed_compact_refiner_tokens(adapter, compact)

    assert torch.equal(actual, reference[order])


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("audio_rows", [0, 2])
@torch.no_grad()
def test_refiner_token_masks_and_output_channels(
    vendored_refiner_module, monkeypatch, compact, audio_rows
):
    from mirai.core.models.magi2_preview.refiner import (
        _finish_refiner_branch,
        _prepare_refiner_branch,
    )
    from mirai.vendors.magi2_preview.infra.distributed import psm

    m = vendored_refiner_module
    config = m.AdapterConfig(
        hidden_size=24, num_attention_heads=2, text_in_channels=7,
        video_in_channels=48, audio_in_channels=64, params_dtype=torch.float32,
    )
    pre = m.Adapter(config)
    post = m.PostAdapter(config)
    model = types.SimpleNamespace(
        config=config, pre_adapter=pre, post_adapter=post,
        block=lambda x, rope, **kwargs: x,
    )
    video = torch.arange(96).float().reshape(2, 48)
    audio = torch.arange(audio_rows * 64).float().reshape(audio_rows, 64)
    text = torch.ones(1, 7)
    groups = ((0, video), (1, audio), (2, text))
    order = torch.tensor([2 + audio_rows, 0, *range(2, 2 + audio_rows), 1])
    mapping = torch.tensor([0, 0] + [1] * audio_rows + [2])[order]
    n = len(mapping)
    coords = torch.tensor([[0, 0, 0, 2, 2, 2, 2, 2, 2]], dtype=torch.float32).repeat(n, 1)
    if compact:
        tokens = m.CompactRefinerTokens(groups, order)
    else:
        tokens = torch.cat([
            torch.nn.functional.pad(rows, (0, 64 - rows.shape[1])) for _, rows in groups
        ])[order]
    scheduler = types.SimpleNamespace(dispatch=lambda x: x, undispatch=lambda x: x, cp_split_sizes=[n])
    monkeypatch.setattr(m, "ulysses_scheduler", lambda: scheduler)
    monkeypatch.setattr(psm, "get_world_size", lambda group: 1)
    expected = torch.zeros(n, 64)
    expected[:2, :48] = post.final_linear_video(post.final_norm_video(pre.video_embedder(video)))
    if audio_rows:
        expected[2:-1] = post.final_linear_audio(post.final_norm_audio(pre.audio_embedder(audio)))

    seen = []
    post.register_forward_pre_hook(lambda module, args: seen.append(args[1:]))
    packed = (tokens, coords, mapping, None, None)
    forward = torch.compile(inspect.unwrap(m.Transformer.forward), backend="eager", dynamic=True)
    assert torch.equal(forward(model, *packed), expected[order])
    if compact:
        branch = _prepare_refiner_branch(model, packed)
        assert torch.equal(_finish_refiner_branch(model, branch), expected[order])
    assert len(seen) == 1 + int(compact)
    for masks in seen:
        for index, mask in enumerate(masks):
            assert isinstance(mask, torch.Tensor) and mask.dtype == torch.bool
            assert mask.shape == (n,)
            assert torch.equal(mask, mapping == index)


def test_refiner_post_adapter_rejects_invalid_masks(vendored_refiner_module):
    post = vendored_refiner_module.PostAdapter(
        types.SimpleNamespace(hidden_size=24, video_in_channels=48, audio_in_channels=64)
    )
    x = torch.zeros(3, 24)
    valid = torch.zeros(3, dtype=torch.bool)
    for invalid in (False, torch.tensor(False), valid.long(), valid[:, None], valid[:2]):
        with pytest.raises(ValueError, match="video_mask"):
            post(x, invalid, valid)
        with pytest.raises(ValueError, match="audio_mask"):
            post(x, valid, invalid)


def test_refiner_target_grid_is_independent_of_preview_size():
    from mirai.core.models.magi2_preview.refiner import Magi2Refiner

    path = Path(__file__).resolve().parents[1] / "mirai/vendors/magi2_preview/configs/magi2_refiner.json"
    refiner = Magi2Refiner(types.SimpleNamespace(path="./models/MAGI-2-preview"), config_path=str(path))
    options = dict(steps=None, shift=None, cfg_scale=None, scheduler="unipc",
                   preview_height=544, preview_width=960)
    for height, width, target, latent in (
        (None, None, (1088, 1920), (68, 120)),
        (544, 960, (544, 960), (34, 60)),
        (1088, 1920, (1088, 1920), (68, 120)),
    ):
        settings = refiner.settings(height=height, width=width, **options)
        assert (settings.height, settings.width) == target
        assert refiner.latent_size(settings) == latent
    with pytest.raises(RuntimeError, match="height=1080.*multiple of 16"):
        refiner.settings(height=1080, width=1920, **options)


# --------------------------------------------------------------------------- #
# References
# --------------------------------------------------------------------------- #
def _expand_kv(tensor: torch.Tensor, heads_q: int) -> torch.Tensor:
    return tensor.repeat_interleave(heads_q // int(tensor.shape[1]), dim=1).float()


def _allowed_pairs(
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    *,
    query_tokens: int,
    key_tokens: int,
) -> torch.Tensor:
    """Dense ``[Q, K]`` union of every paired rectangle, built one row at a time."""
    allowed = torch.zeros(query_tokens, key_tokens, dtype=torch.bool)
    for (q_start, q_end), (k_start, k_end) in zip(
        q_ranges.tolist(), k_ranges.tolist()
    ):
        allowed[q_start:q_end, k_start:k_end] = True
    return allowed


def _dense_range_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One softmax per query over the union of its allowed key ranges."""
    heads_q = int(query.shape[1])
    allowed = _allowed_pairs(
        q_ranges,
        k_ranges,
        query_tokens=int(query.shape[0]),
        key_tokens=int(key.shape[0]),
    )
    keys = _expand_kv(key, heads_q)
    values = _expand_kv(value, heads_q)
    scores = torch.einsum("qhd,khd->hqk", query.float(), keys) / (HEAD_DIM**0.5)
    scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
    log_sum_exp = torch.logsumexp(scores, dim=-1)
    weights = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    attended = torch.einsum("hqk,khd->qhd", weights, values)
    return attended.to(query.dtype), log_sum_exp.transpose(0, 1)


def _torch_flash_attn_func(query, key, value, return_attn_probs=False, **_kwargs):
    """Exact torch stand-in for ``flash_attn.flash_attn_interface.flash_attn_func``.

    Shapes follow the FlashAttention-2 interface the vendored reference calls
    it through: ``[batch, tokens, heads, head_dim]`` in, attended output plus
    ``[batch, heads, tokens]`` natural-log softmax denominators out.
    """
    heads_q = int(query.shape[2])
    scale = float(query.shape[3]) ** -0.5
    keys = key.repeat_interleave(heads_q // int(key.shape[2]), dim=2).float()
    values = value.repeat_interleave(heads_q // int(value.shape[2]), dim=2).float()
    scores = torch.einsum("bqhd,bkhd->bhqk", query.float(), keys) * scale
    log_sum_exp = torch.logsumexp(scores, dim=-1)
    attended = torch.einsum(
        "bhqk,bkhd->bqhd", torch.softmax(scores, dim=-1), values
    ).to(query.dtype)
    if return_attn_probs:
        return attended, log_sum_exp, None
    return attended


@pytest.fixture(scope="module")
def vendored_refiner_module():
    """Import the vendored refiner with a torch stand-in for FlashAttention-2."""
    if "flash_attn" not in sys.modules:
        package = types.ModuleType("flash_attn")
        package.__path__ = []
        interface = types.ModuleType("flash_attn.flash_attn_interface")
        interface.flash_attn_func = _torch_flash_attn_func
        layers = types.ModuleType("flash_attn.layers")
        layers.__path__ = []
        rotary = types.ModuleType("flash_attn.layers.rotary")
        rotary.apply_rotary_emb = lambda *args, **kwargs: args[0]
        package.flash_attn_interface = interface
        package.layers = layers
        layers.rotary = rotary
        sys.modules.update(
            {
                "flash_attn": package,
                "flash_attn.flash_attn_interface": interface,
                "flash_attn.layers": layers,
                "flash_attn.layers.rotary": rotary,
            }
        )
    import mirai.vendors.magi2_preview.model.magi2_refiner as module

    module.flash_attn_interface = None  # keeps the FA3 probe off this path
    return module


def _vendored_eager_reference(
    module, query, key, value, q_ranges, k_ranges
) -> tuple[torch.Tensor, torch.Tensor]:
    return module._custom_flex_flash_attn_func(
        query, key, value, q_ranges, k_ranges
    )


def _inputs(
    *,
    query_tokens: int,
    key_tokens: int,
    heads_q: int,
    heads_kv: int,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    shape_q = (query_tokens, heads_q, HEAD_DIM)
    shape_kv = (key_tokens, heads_kv, HEAD_DIM)
    return (
        torch.randn(shape_q, generator=generator).to(torch.bfloat16),
        torch.randn(shape_kv, generator=generator).to(torch.bfloat16),
        torch.randn(shape_kv, generator=generator).to(torch.bfloat16),
    )


def _ranges(pairs: list[tuple[int, int]]) -> torch.Tensor:
    return torch.tensor(pairs, dtype=torch.int32).reshape(-1, 2)


# --------------------------------------------------------------------------- #
# Mask construction
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "q_pairs,k_pairs",
    [
        ([(0, 32)], [(0, 32)]),
        ([(0, 8), (8, 16), (16, 32)], [(0, 12), (4, 20), (12, 32)]),
        # Overlapping query ranges: positions 8..16 are covered twice.
        ([(0, 16), (8, 32)], [(0, 10), (20, 32)]),
        # Overlapping key ranges over the same query span.
        ([(0, 32), (0, 32)], [(0, 20), (10, 32)]),
        # Ranges in descending order, and a duplicated pair.
        ([(16, 32), (0, 16), (0, 16)], [(0, 16), (16, 32), (16, 32)]),
    ],
)
def test_segment_lookup_reproduces_the_dense_union(q_pairs, k_pairs) -> None:
    q_ranges, k_ranges = _ranges(q_pairs), _ranges(k_pairs)
    mask = build_range_union_mask(
        q_ranges, k_ranges, query_tokens=32, key_tokens=32
    )
    observed = mask.allowed[mask.segment_of]
    expected = _allowed_pairs(
        q_ranges, k_ranges, query_tokens=32, key_tokens=32
    )
    assert torch.equal(observed, expected)
    assert torch.equal(mask.query_has_keys, expected.any(dim=1))


def test_uncovered_query_positions_map_to_the_empty_segment() -> None:
    mask = build_range_union_mask(
        _ranges([(8, 16)]), _ranges([(0, 32)]), query_tokens=32, key_tokens=32
    )
    outside = torch.ones(32, dtype=torch.bool)
    outside[8:16] = False
    assert not bool(mask.query_has_keys[outside].any())
    assert bool(mask.query_has_keys[8:16].all())


def test_repeated_ranges_stay_compact() -> None:
    """Range count must not expand into range-by-covered-segment pairs."""
    q_pairs: list[tuple[int, int]] = []
    k_pairs: list[tuple[int, int]] = []
    for segment in range(64):
        start = segment * 128
        end = start + 128
        # Duplicate metadata rows exercise compact range coverage without
        # materializing a range-by-covered-segment index table.
        for _ in range(128):
            q_pairs.extend(((start, end), (start, end)))
            k_pairs.extend(((max(0, start - 128), min(8192, end + 128)), (8000, 8192)))
    mask = build_range_union_mask(
        _ranges(q_pairs), _ranges(k_pairs), query_tokens=8192, key_tokens=8192
    )
    assert mask.interval_starts.shape == (65, 2)
    assert mask.interval_ends.shape == (65, 2)
    block_mask = mask.block_mask(query_tokens=8192)
    assert block_mask.shape == (1, 1, 8192, 8192)


# --------------------------------------------------------------------------- #
# Attention semantics
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "heads_q,heads_kv,q_pairs,k_pairs",
    [
        (4, 4, [(0, 32)], [(0, 32)]),
        (4, 4, [(0, 8), (8, 16), (16, 24), (24, 32)], [(0, 16), (0, 24), (8, 32), (16, 32)]),
        (8, 2, [(0, 16), (16, 32)], [(0, 24), (8, 32)]),
        (8, 1, [(0, 32)], [(4, 28)]),
    ],
)
def test_native_path_matches_the_dense_union_softmax(
    heads_q, heads_kv, q_pairs, k_pairs
) -> None:
    query, key, value = _inputs(
        query_tokens=32, key_tokens=32, heads_q=heads_q, heads_kv=heads_kv
    )
    q_ranges, k_ranges = _ranges(q_pairs), _ranges(k_pairs)
    observed, observed_lse = flex_range_attention(
        query,
        key,
        value,
        q_ranges,
        k_ranges,
        torch.zeros(q_ranges.shape[0], dtype=torch.int32),
        32,
    )
    expected, expected_lse = _dense_range_attention(
        query, key, value, q_ranges, k_ranges
    )
    assert observed.shape == query.shape
    assert observed.dtype == query.dtype
    assert observed_lse.shape == (32, heads_q)
    assert observed_lse.dtype == torch.float32
    torch.testing.assert_close(observed, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(observed_lse, expected_lse, rtol=1e-3, atol=1e-3)


def test_disjoint_ranges_match_the_vendored_eager_reference(
    vendored_refiner_module,
) -> None:
    """The regime the released refiner produces: no query sees a key twice."""
    query, key, value = _inputs(
        query_tokens=32, key_tokens=32, heads_q=4, heads_kv=2, seed=3
    )
    # Frame-local windows over the video span plus one dense row onto the tail,
    # the shape refiner_data_proxy emits: every query segment reaches each of
    # its keys through exactly one range.
    q_ranges = _ranges([(0, 8), (8, 16), (16, 24), (24, 32), (0, 24)])
    k_ranges = _ranges([(0, 16), (0, 24), (8, 24), (16, 32), (24, 32)])
    observed, _ = flex_range_attention(query, key, value, q_ranges, k_ranges, None, 32)
    expected, _ = _vendored_eager_reference(
        vendored_refiner_module, query, key, value, q_ranges, k_ranges
    )
    torch.testing.assert_close(observed, expected, rtol=2e-2, atol=2e-2)


def test_overlapping_ranges_take_the_union_where_the_vendored_reference_double_counts(
    vendored_refiner_module,
) -> None:
    """Documented divergence.

    Two rows covering one query segment with overlapping key ranges describe a
    single key set. The vendored reference attends to each range separately and
    merges the partial results by their log-sum-exps, so every key in the
    intersection enters the denominator twice and is weighted twice. The native
    path masks the union once, which is the operator's stated semantics.
    """
    query, key, value = _inputs(
        query_tokens=32, key_tokens=32, heads_q=4, heads_kv=4, seed=7
    )
    q_ranges = _ranges([(0, 32), (0, 32)])
    k_ranges = _ranges([(0, 24), (8, 32)])

    observed, _ = flex_range_attention(query, key, value, q_ranges, k_ranges, None, 32)
    expected, _ = _dense_range_attention(query, key, value, q_ranges, k_ranges)
    torch.testing.assert_close(observed, expected, rtol=2e-2, atol=2e-2)

    vendored, _ = _vendored_eager_reference(
        vendored_refiner_module, query, key, value, q_ranges, k_ranges
    )
    assert not torch.allclose(
        vendored.float(), expected.float(), rtol=2e-2, atol=2e-2
    )


def test_empty_key_range_yields_a_zero_row_and_an_infinite_negative_lse() -> None:
    query, key, value = _inputs(
        query_tokens=32, key_tokens=32, heads_q=4, heads_kv=2, seed=11
    )
    q_ranges = _ranges([(0, 16), (16, 32)])
    k_ranges = _ranges([(8, 8), (0, 32)])
    observed, observed_lse = flex_range_attention(
        query, key, value, q_ranges, k_ranges, None, 16
    )
    assert torch.equal(observed[:16], torch.zeros_like(observed[:16]))
    assert bool(torch.isneginf(observed_lse[:16]).all())
    assert bool(torch.isfinite(observed_lse[16:]).all())
    assert not torch.equal(observed[16:], torch.zeros_like(observed[16:]))


def test_query_positions_outside_every_range_yield_zero_rows() -> None:
    query, key, value = _inputs(
        query_tokens=32, key_tokens=32, heads_q=4, heads_kv=4, seed=13
    )
    observed, observed_lse = flex_range_attention(
        query, key, value, _ranges([(8, 24)]), _ranges([(0, 32)]), None, 16
    )
    assert torch.equal(observed[:8], torch.zeros_like(observed[:8]))
    assert torch.equal(observed[24:], torch.zeros_like(observed[24:]))
    assert bool(torch.isneginf(observed_lse[:8]).all())
    assert bool(torch.isfinite(observed_lse[8:24]).all())


def test_asymmetric_key_length_is_accepted() -> None:
    query, key, value = _inputs(
        query_tokens=24, key_tokens=40, heads_q=4, heads_kv=2, seed=17
    )
    q_ranges, k_ranges = _ranges([(0, 12), (12, 24)]), _ranges([(0, 30), (10, 40)])
    observed, _ = flex_range_attention(query, key, value, q_ranges, k_ranges, None, 12)
    expected, _ = _dense_range_attention(query, key, value, q_ranges, k_ranges)
    torch.testing.assert_close(observed, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("query_chunk_size", [0, 13])
def test_backend_reuses_block_metadata_for_identical_range_content(query_chunk_size) -> None:
    query, key, value = _inputs(
        query_tokens=32, key_tokens=32, heads_q=4, heads_kv=2, seed=19
    )
    q_ranges = _ranges([(0, 16), (16, 32)])
    k_ranges = _ranges([(0, 24), (8, 32)])
    backend = Magi2RefinerFlexAttentionBackend(query_chunk_size=query_chunk_size)
    first, _ = backend.execute(
        query,
        key,
        value,
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        attn_type_map=None,
        max_seqlen_q=16,
    )
    cached_mask = backend._cached_range_mask
    cached_blocks = backend._cached_block_mask
    second, _ = backend.execute(
        query,
        key,
        value,
        q_ranges=q_ranges.clone(),
        k_ranges=k_ranges.clone(),
        attn_type_map=None,
        max_seqlen_q=16,
    )
    assert backend._cached_range_mask is cached_mask
    assert backend._cached_block_mask is cached_blocks
    assert torch.equal(first, second)


@pytest.mark.parametrize("chunk_size", [17, 130, 200])
@torch.inference_mode()
def test_query_chunking_preserves_absolute_range_membership(chunk_size) -> None:
    query, key, value = _inputs(
        query_tokens=139, key_tokens=19, heads_q=4, heads_kv=2, seed=43
    )
    q_ranges = _ranges([(4, 71), (33, 113), (118, 138)])
    k_ranges = _ranges([(0, 9), (4, 16), (11, 19)])
    expected = flex_range_attention(query, key, value, q_ranges, k_ranges)
    observed = flex_range_attention(
        query, key, value, q_ranges, k_ranges, query_chunk_size=chunk_size
    )
    for actual, reference in zip(observed, expected):
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("query_budget,key_budget", [(64, 64), (5, 7), (3, 2)])
def test_range_flash4_bounds_gathers_and_deduplicates_keys(monkeypatch, query_budget, key_budget):
    from mirai.core.models import attention_backends
    from mirai.core.models.magi2_preview.refiner_attention import Magi2RefinerRangeFlash4Backend

    query, key, value = _inputs(query_tokens=19, key_tokens=13, heads_q=4, heads_kv=2, seed=83)
    q_ranges = _ranges([(2, 11), (5, 16), (18, 19)])
    k_ranges = _ranges([(1, 8), (4, 12), (12, 12)])
    calls = []

    def packed(q, k, v, *, cu_seqlens_q, cu_seqlens_k, softcap):
        assert 0 < len(q) <= query_budget
        assert 0 < len(k) <= key_budget
        calls.append((len(q), len(k)))
        q_ranges = torch.stack((cu_seqlens_q[:-1], cu_seqlens_q[1:]), dim=1)
        k_ranges = torch.stack((cu_seqlens_k[:-1], cu_seqlens_k[1:]), dim=1)
        return _dense_range_attention(q, k, v, q_ranges, k_ranges)

    monkeypatch.setattr(attention_backends, "flash4_varlen_with_lse", packed)
    backend = Magi2RefinerRangeFlash4Backend(
        query_budget=query_budget, key_budget=key_budget,
    )
    actual = backend.execute(
        query, key, value, q_ranges=q_ranges, k_ranges=k_ranges,
        attn_type_map=None, max_seqlen_q=None,
    )
    expected = _dense_range_attention(query, key, value, q_ranges, k_ranges)
    assert calls
    # The packed kernel rounds each partial output to BF16 before the LSE merge.
    torch.testing.assert_close(actual[0], expected[0], rtol=0.01, atol=0.008)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=1e-5)
    assert isinstance(resolve_magi2_refiner_attention("range_flash4"), type(backend))


def test_range_cache_invalidates_when_source_is_modified() -> None:
    query, key, value = _inputs(query_tokens=32, key_tokens=32, heads_q=4, heads_kv=2, seed=57)
    backend = Magi2RefinerFlexAttentionBackend(query_chunk_size=13)
    q_ranges, k_ranges = _ranges([(0, 32)]), _ranges([(0, 10)])
    options = dict(q_ranges=q_ranges, k_ranges=k_ranges, attn_type_map=None, max_seqlen_q=32)
    first, _ = backend.execute(query, key, value, **options)
    k_ranges[0, 1] = 23
    second, _ = backend.execute(query, key, value, **options)
    reference, _ = flex_range_attention(query, key, value, q_ranges, k_ranges)
    assert not torch.equal(first, second)
    torch.testing.assert_close(second, reference)


def test_refiner_fp8_projection_preserves_modality_and_output_dtype(vendored_refiner_module):
    from mirai.core.models.magi2_preview.refiner import _compress_refiner_linears

    torch.manual_seed(59)
    source = vendored_refiner_module.NativeMoELinear(8, 16, 1, 3, True)
    model = torch.nn.Sequential(source)
    with torch.no_grad():
        source.weight.normal_(std=0.25)
        source.bias.normal_(std=0.1)
    _compress_refiner_linears(model, "fp8")
    packed = model[0]
    assert not hasattr(packed, "weight")
    dispatcher = vendored_refiner_module.ModalityDispatcher(torch.tensor([0, 0, 2]), 3)
    x = torch.randn(3, 8)
    with torch.inference_mode():
        observed = packed(x, torch.float32, dispatcher)
        reference = source(x, torch.float32, dispatcher)
    assert observed.dtype == torch.float32
    torch.testing.assert_close(observed, reference, rtol=0.1, atol=0.08)


def test_refiner_mlp_token_chunking_preserves_modality_outputs(
    vendored_refiner_module,
) -> None:
    config = vendored_refiner_module.MLPConfig(
        hidden_size=16,
        intermediate_size=16,
        activation_type=vendored_refiner_module.MLPActivationType.SWIGLU7,
        params_dtype=torch.bfloat16,
        num_modality=3,
        gated_act=True,
    )
    mlp = vendored_refiner_module.MLP(config).eval()
    with torch.no_grad():
        for parameter in mlp.parameters():
            parameter.copy_(
                torch.linspace(
                    -0.05,
                    0.05,
                    parameter.numel(),
                    dtype=parameter.dtype,
                ).reshape_as(parameter)
            )
    mapping = torch.tensor([0] * 5 + [1] * 3 + [2] * 4)
    dispatcher = vendored_refiner_module.ModalityDispatcher(mapping, 3)
    value = torch.randn(12, 16, generator=torch.Generator().manual_seed(31)).to(
        torch.bfloat16
    )
    expected = mlp(value, dispatcher)
    assert attach_refiner_mlp_chunking(mlp, chunk_tokens=4) == 1
    observed = mlp(value, dispatcher)
    assert observed.dtype == torch.float32
    torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)


def test_refiner_attention_chunking_preserves_projection_and_rotary_outputs(
    vendored_refiner_module,
) -> None:
    config = vendored_refiner_module.AttentionConfig(
        hidden_size=16,
        num_heads_q=2,
        num_heads_kv=2,
        head_dim=8,
        params_dtype=torch.bfloat16,
        checkpoint_qk_layernorm_rope=False,
        num_modality=3,
        num_layers=1,
        use_local_attn=True,
        enable_attn_gating=True,
    )
    attention = vendored_refiner_module.Attention(config).eval()
    with torch.no_grad():
        for parameter in attention.parameters():
            parameter.copy_(
                torch.linspace(
                    -0.04,
                    0.04,
                    parameter.numel(),
                    dtype=parameter.dtype,
                ).reshape_as(parameter)
            )

    class EchoBackend:
        @staticmethod
        def execute(query, key, value, **_kwargs):
            del key, value
            return query, torch.zeros(
                query.shape[:2], dtype=torch.float32, device=query.device
            )

    attention._mirai_refiner_attention_backend = EchoBackend()
    mapping = torch.tensor([2, 0, 1, 0, 2, 0, 1, 2, 0])
    dispatcher = vendored_refiner_module.ModalityDispatcher(mapping, 3)
    hidden = torch.randn(9, 16, generator=torch.Generator().manual_seed(37)).to(
        torch.bfloat16
    )[dispatcher.permute_mapping]
    rope = torch.randn(9, 8, generator=torch.Generator().manual_seed(41))
    handler = types.SimpleNamespace(
        q_ranges=_ranges([(0, 9)]),
        k_ranges=_ranges([(0, 9)]),
        attn_type_map=torch.zeros(1, dtype=torch.int32),
        max_seqlen_q=9,
        auto_range_merge=False,
        sparse_load=False,
    )
    args = (
        hidden,
        rope,
        dispatcher.permute_mapping,
        dispatcher.inv_permute_mapping,
        None,
        handler,
        dispatcher,
        [],
    )
    expected = attention(*args)
    assert attach_refiner_attention_chunking(attention, chunk_tokens=3) == 1
    observed = attention(*args)
    assert observed.dtype == torch.bfloat16
    torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("head_chunk_size", [0, 2, 4])
@pytest.mark.parametrize("cpu_activations", [False, True])
def test_refiner_head_chunking_and_cpu_activations_preserve_gqa_outputs_and_bound_buffers(
    vendored_refiner_module, monkeypatch,
    head_chunk_size: int,
    cpu_activations: bool,
) -> None:
    config = vendored_refiner_module.AttentionConfig(
        hidden_size=32,
        num_heads_q=4,
        num_heads_kv=2,
        head_dim=8,
        params_dtype=torch.bfloat16,
        checkpoint_qk_layernorm_rope=False,
        num_modality=3,
        num_layers=1,
        use_local_attn=True,
        enable_attn_gating=True,
    )
    attention = vendored_refiner_module.Attention(config).eval()
    attention.requires_grad_(False)
    with torch.no_grad():
        for parameter in attention.parameters():
            parameter.copy_(
                torch.linspace(
                    -0.04,
                    0.04,
                    parameter.numel(),
                    dtype=parameter.dtype,
                ).reshape_as(parameter)
            )

    observed_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    inner_backend = Magi2RefinerFlexAttentionBackend(
        compile_kernel=False, compile_block_mask=False
    )

    class RecordingBackend:
        @staticmethod
        def execute(query, key, value, **kwargs):
            assert not any(t.requires_grad for t in (query, key, value))
            observed_calls.append((tuple(query.shape), tuple(key.shape)))
            return inner_backend.execute(query, key, value, **kwargs)

    attention._mirai_refiner_attention_backend = RecordingBackend()
    mapping = torch.tensor([2, 0, 1, 0, 2, 0, 1, 2, 0, 1, 0, 2])
    dispatcher = vendored_refiner_module.ModalityDispatcher(mapping, 3)
    hidden = torch.randn(12, 32, generator=torch.Generator().manual_seed(53)).to(
        torch.bfloat16
    )[dispatcher.permute_mapping]
    rope = torch.randn(12, 8, generator=torch.Generator().manual_seed(59))
    handler = types.SimpleNamespace(
        q_ranges=_ranges([(0, 6), (6, 12)]),
        k_ranges=_ranges([(0, 8), (4, 12)]),
        attn_type_map=torch.zeros(2, dtype=torch.int32),
        max_seqlen_q=6,
        auto_range_merge=False,
        sparse_load=False,
    )
    args = (
        hidden,
        rope,
        dispatcher.permute_mapping,
        dispatcher.inv_permute_mapping,
        None,
        handler,
        dispatcher,
        [],
    )
    with torch.inference_mode():
        expected = attention(*args)
        observed_calls.clear()
        assert (
            attach_refiner_attention_chunking(
                attention,
                chunk_tokens=4,
                head_chunk_size=head_chunk_size,
                cpu_activations=cpu_activations,
            )
            == 1
        )
        buffers = []
        allocate = torch.empty

        def track(shape, *args, **kwargs):
            result = allocate(shape, *args, **kwargs)
            buffers.append(result)
            return result

        gather = torch.index_select
        sources = []

        def observe_gather(value, *args, **kwargs):
            sources.append(value.data_ptr())
            return gather(value, *args, **kwargs)

        monkeypatch.setattr(torch, "empty", track)
        monkeypatch.setattr(torch, "index_select", observe_gather)
        observed = attention(*args)
        if cpu_activations:
            query_buffer, = [t for t in buffers if t.shape == (4, 12, 8)]
            assert query_buffer.data_ptr() in sources
            assert sum(t.shape == (2, 12, 8) for t in buffers) >= 2
    assert observed.dtype == torch.bfloat16
    torch.testing.assert_close(observed, expected, rtol=0.0, atol=0.0)
    if head_chunk_size == 2:
        assert observed_calls == [((12, 2, 8), (12, 1, 8)), ((12, 2, 8), (12, 1, 8))]
    else:
        assert observed_calls == [((12, 4, 8), (12, 2, 8))]
    if cpu_activations and head_chunk_size == 2:
        buffers.clear()
        sources.clear()
        # Cached inference masks cannot be saved for backward.
        inner_backend = Magi2RefinerFlexAttentionBackend(compile_kernel=False, compile_block_mask=False)
        with torch.enable_grad():
            separate = attention(*args)
        query_buffer, result_buffer = [t for t in buffers if t.shape == (4, 12, 8)]
        assert query_buffer.data_ptr() not in sources
        assert result_buffer.data_ptr() in sources
        torch.testing.assert_close(separate, expected, rtol=0, atol=0)
        with torch.inference_mode(), monkeypatch.context() as dma:
            staged, fences = _simulate_refiner_dma(dma, hidden)
            simulated = attention(staged, *args[1:])
            assert fences == [1, 4, 4, 4, 4, 2]
            torch.testing.assert_close(simulated, expected, rtol=0, atol=0)
    if head_chunk_size == 0 and not cpu_activations:
        assert attention._mirai_head_chunk_size is None
        assert attention._mirai_cpu_activations is None


def test_refiner_head_chunking_rejects_invalid_group_multiple_and_cuda_graph_conflicts(
    vendored_refiner_module,
) -> None:
    from mirai.core.models.magi2_preview.refiner import Magi2Refiner

    config = vendored_refiner_module.AttentionConfig(
        hidden_size=32,
        num_heads_q=4,
        num_heads_kv=2,
        head_dim=8,
        params_dtype=torch.bfloat16,
        checkpoint_qk_layernorm_rope=False,
        num_modality=3,
        num_layers=1,
        use_local_attn=True,
        enable_attn_gating=False,
    )
    attention = vendored_refiner_module.Attention(config).eval()
    with pytest.raises(ValueError, match="multiple of the GQA group size"):
        attach_refiner_attention_chunking(attention, head_chunk_size=3)
    with pytest.raises(ValueError, match="nonnegative integer"):
        attach_refiner_attention_chunking(attention, head_chunk_size=-1)
    with pytest.raises(ValueError, match="nonnegative integer"):
        attach_refiner_attention_chunking(attention, head_chunk_size=True)
    with pytest.raises(ValueError, match="boolean"):
        attach_refiner_attention_chunking(attention, cpu_activations="yes")  # type: ignore[arg-type]

    model_cfg = types.SimpleNamespace(path=".")
    with pytest.raises(ValueError, match="CUDA graphs fail closed"):
        Magi2Refiner(
            model_cfg,
            config_path="unused.json",
            head_chunk_size=2,
            cuda_graph="staged",
        )
    with pytest.raises(ValueError, match="CUDA graphs fail closed"):
        Magi2Refiner(
            model_cfg,
            config_path="unused.json",
            cpu_activations=True,
            cuda_graph="resident",
        )


# --------------------------------------------------------------------------- #
# Explicit rejections
# --------------------------------------------------------------------------- #
def test_non_full_attention_type_is_rejected() -> None:
    query, key, value = _inputs(
        query_tokens=32, key_tokens=32, heads_q=4, heads_kv=4
    )
    with pytest.raises(Magi2RefinerAttentionUnsupported, match="full attention type"):
        flex_range_attention(
            query,
            key,
            value,
            _ranges([(0, 32)]),
            _ranges([(0, 32)]),
            torch.ones(1, dtype=torch.int32),
            32,
        )


def test_max_seqlen_q_shorter_than_the_longest_range_is_rejected() -> None:
    query, key, value = _inputs(
        query_tokens=32, key_tokens=32, heads_q=4, heads_kv=4
    )
    with pytest.raises(Magi2RefinerAttentionUnsupported, match="max_seqlen_q"):
        flex_range_attention(
            query, key, value, _ranges([(0, 32)]), _ranges([(0, 32)]), None, 16
        )


@pytest.mark.parametrize(
    "q_pairs,k_pairs,message",
    [
        ([(0, 32)], [(0, 32), (0, 16)], "share shape"),
        ([(16, 8)], [(0, 32)], "start <= end"),
        ([(0, 64)], [(0, 32)], "q_ranges must lie"),
        ([(0, 32)], [(0, 64)], "k_ranges must lie"),
    ],
)
def test_inconsistent_ranges_are_rejected(q_pairs, k_pairs, message) -> None:
    with pytest.raises(Magi2RefinerAttentionUnsupported, match=message):
        build_range_union_mask(
            _ranges(q_pairs), _ranges(k_pairs), query_tokens=32, key_tokens=32
        )


def test_head_ratio_that_is_not_a_whole_multiple_is_rejected() -> None:
    query, key, value = _inputs(
        query_tokens=32, key_tokens=32, heads_q=6, heads_kv=4
    )
    with pytest.raises(Magi2RefinerAttentionUnsupported, match="whole"):
        flex_range_attention(
            query, key, value, _ranges([(0, 32)]), _ranges([(0, 32)]), None, 32
        )


# --------------------------------------------------------------------------- #
# Selection, precedence, and attachment
# --------------------------------------------------------------------------- #
def test_backend_names_normalize_and_reject_unknown_values() -> None:
    assert normalize_refiner_attention_backend(None) == "auto"
    assert normalize_refiner_attention_backend("") == "auto"
    assert normalize_refiner_attention_backend(" Native_Flex ") == "native_flex"
    assert (
        normalize_refiner_attention_backend(MAGI2_REFINER_ATTENTION_BACKEND_DEFAULT)
        == "auto"
    )
    with pytest.raises(Magi2RefinerAttentionUnsupported, match="must be one of"):
        normalize_refiner_attention_backend("flash3")


def test_precedence_prefers_a_registered_operator_under_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mirai.core.models.magi2_preview.refiner_attention as refiner_attention
    import mirai.vendors.magi2_preview.common.magi_compiler_compat as compat

    monkeypatch.setattr(
        refiner_attention, "_magi_attention_hopper_kernel_available", lambda: False
    )
    monkeypatch.setattr(compat, "missing_magi2_custom_ops", lambda names: ())
    assert resolve_magi2_refiner_attention("auto") is None
    # An explicit selection is not a preference; it overrides the operator.
    assert isinstance(
        resolve_magi2_refiner_attention("native_flex"),
        Magi2RefinerFlexAttentionBackend,
    )

    monkeypatch.setattr(
        compat, "missing_magi2_custom_ops", lambda names: tuple(names)
    )
    assert isinstance(
        resolve_magi2_refiner_attention("auto"), Magi2RefinerFlexAttentionBackend
    )
    assert resolve_magi2_refiner_attention("vendor_eager") is None


def test_auto_prefers_the_authors_single_gpu_hopper_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mirai.core.models.magi2_preview.refiner_attention as refiner_attention
    import mirai.vendors.magi2_preview.common.magi_compiler_compat as compat

    monkeypatch.setattr(
        compat, "missing_magi2_custom_ops", lambda names: tuple(names)
    )
    monkeypatch.setattr(
        refiner_attention, "_magi_attention_hopper_kernel_available", lambda: True
    )
    assert resolve_magi2_refiner_attention("auto") is None


def test_attachment_covers_every_refiner_attention_module(
    vendored_refiner_module,
) -> None:
    module = vendored_refiner_module.Attention.__new__(
        vendored_refiner_module.Attention
    )
    torch.nn.Module.__init__(module)
    module._mirai_refiner_attention_backend = None
    transformer = torch.nn.Module()
    transformer.block = module

    backend = Magi2RefinerFlexAttentionBackend()
    assert attach_refiner_attention_backend(transformer, backend) == 1
    assert module._mirai_refiner_attention_backend is backend
    assert attach_refiner_attention_backend(transformer, None) == 1
    assert module._mirai_refiner_attention_backend is None


def test_attachment_without_any_refiner_attention_layer_fails_explicitly() -> None:
    with pytest.raises(Magi2RefinerAttentionUnsupported, match="matched no MAGI-2"):
        attach_refiner_attention_backend(
            torch.nn.Module(), Magi2RefinerFlexAttentionBackend()
        )


def test_bound_backend_removes_the_flex_operator_from_the_precondition() -> None:
    class _Arch:
        num_layers = 4
        local_attn_layers = (0, 1, 2, 3)

    all_local = _Arch()
    assert refiner_required_magi2_ops(all_local, None) == ("flex_flash_attn_func",)
    assert refiner_required_magi2_ops(
        all_local, Magi2RefinerFlexAttentionBackend()
    ) == ()

    class _Mixed(_Arch):
        local_attn_layers = (0, 1)

    mixed = _Mixed()
    assert refiner_required_magi2_ops(mixed, None) == (
        "flex_flash_attn_func",
        "flash_attn_func",
    )
    assert refiner_required_magi2_ops(
        mixed, Magi2RefinerFlexAttentionBackend()
    ) == ("flash_attn_func",)


def test_vendored_dispatch_uses_the_bound_backend(vendored_refiner_module) -> None:
    """The seam, not the operator namespace, decides which path runs."""
    query, key, value = _inputs(
        query_tokens=32, key_tokens=32, heads_q=4, heads_kv=2, seed=23
    )
    q_ranges, k_ranges = _ranges([(0, 16), (16, 32)]), _ranges([(0, 24), (8, 32)])
    observed = vendored_refiner_module.flex_flash_attn_with_cp(
        query.unsqueeze(0),
        key.unsqueeze(0),
        value.unsqueeze(0),
        q_ranges,
        k_ranges,
        torch.zeros(2, dtype=torch.int32),
        16,
        False,
        False,
        [],
        Magi2RefinerFlexAttentionBackend(),
    )
    expected, _ = _dense_range_attention(query, key, value, q_ranges, k_ranges)
    torch.testing.assert_close(observed, expected, rtol=2e-2, atol=2e-2)


# --------------------------------------------------------------------------- #
# Refine-stage probe: which path it selects and what it then requires
# --------------------------------------------------------------------------- #
def _refine_probe():
    from mirai.core.models.magi2_preview.contracts import native_refine_step

    return native_refine_step


def test_refine_probe_selects_the_native_path_and_requires_no_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no MagiCompiler the probe binds the native backend and needs no op.

    The reduced architecture the probe builds is all-local, so once the native
    backend is bound the flex operator is served by it and the dense operator is
    never reached. The probe must therefore require an empty operator set rather
    than the full tuple, which is what previously drove it into MagiAttention.
    """
    import mirai.vendors.magi2_preview.common.magi_compiler_compat as compat

    probe = _refine_probe()
    monkeypatch.delenv(probe.MAGI2_REFINER_ATTENTION_BACKEND_ENV, raising=False)
    monkeypatch.setattr(compat, "missing_magi2_custom_ops", lambda names: tuple(names))

    requested = probe._requested_attention_backend()
    assert requested == MAGI2_REFINER_ATTENTION_BACKEND_DEFAULT
    backend = resolve_magi2_refiner_attention(requested)
    assert isinstance(backend, Magi2RefinerFlexAttentionBackend)

    arch = probe._reduced_refiner_config()
    assert set(arch.local_attn_layers) == set(range(arch.num_layers))
    assert refiner_required_magi2_ops(arch, backend) == ()
    # Without a bound backend the same architecture does reach the operator, so
    # the empty requirement is a consequence of the binding, not of the config.
    assert refiner_required_magi2_ops(arch, None) == ("flex_flash_attn_func",)


@pytest.mark.parametrize(
    "value, expected_native",
    [("native_flex", True), ("vendor_eager", False), (" Auto ", True)],
)
def test_refine_probe_environment_override_selects_the_path(
    monkeypatch: pytest.MonkeyPatch, value: str, expected_native: bool
) -> None:
    """The probe-scoped override forces either path on one machine."""
    import mirai.vendors.magi2_preview.common.magi_compiler_compat as compat

    probe = _refine_probe()
    monkeypatch.setattr(compat, "missing_magi2_custom_ops", lambda names: tuple(names))
    monkeypatch.setenv(probe.MAGI2_REFINER_ATTENTION_BACKEND_ENV, value)

    requested = probe._requested_attention_backend()
    assert requested == value.strip().lower()
    backend = resolve_magi2_refiner_attention(requested)
    assert isinstance(backend, Magi2RefinerFlexAttentionBackend) is expected_native


def test_refine_probe_rejects_an_unknown_environment_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = _refine_probe()
    monkeypatch.setenv(probe.MAGI2_REFINER_ATTENTION_BACKEND_ENV, "magi_attention")
    with pytest.raises(Magi2RefinerAttentionUnsupported, match="must be one of"):
        probe._requested_attention_backend()


def test_fixed_window_attention_supports_partial_final_head_chunk(
    vendored_refiner_module,
) -> None:
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.refiner import (
        attach_refiner_attention_chunking,
    )
    from mirai.core.models.magi2_preview.refiner_fixed_attention import (
        _PreparedWindowKernel,
        _RefinerBranchLayout,
        _WindowExecution,
        build_range_union_mask,
    )

    tokens = 16
    q_ranges = _ranges([(0, 8), (8, 16)])
    k_ranges = _ranges([(0, 12), (4, 16)])
    mask = build_range_union_mask(q_ranges, k_ranges, query_tokens=tokens, key_tokens=tokens)
    block_mask = mask.block_mask(query_start=0, query_tokens=tokens)
    layout = _RefinerBranchLayout(
        signature=(),
        total_tokens=tokens,
        device=torch.device("cpu"),
        coords_mapping=torch.zeros(tokens, 9),
        modality_mapping=torch.zeros(tokens, dtype=torch.int64),
        token_order=torch.arange(tokens),
        varlen_handler=None,
        local_attn_handler=None,
        query_offsets=(0, tokens),
        key_offsets=(0, tokens),
        range_mask=mask,
        range_chunks=((0, tokens, block_mask),),
        empty_rows=~mask.query_has_keys,
        has_empty_rows=bool((~mask.query_has_keys).any()),
        query_chunk_size=tokens,
        max_seqlen_q=tokens,
    )
    execution = _WindowExecution(layout)

    torch.manual_seed(77)
    q_full = torch.randn(tokens, 12, HEAD_DIM, dtype=torch.bfloat16)
    k_full = torch.randn(tokens, 6, HEAD_DIM, dtype=torch.bfloat16)
    v_full = torch.randn(tokens, 6, HEAD_DIM, dtype=torch.bfloat16)
    with torch.inference_mode():
        # Chunk 1: 8 query heads / 4 kv heads; Chunk 2: partial tail 4 query heads / 2 kv heads.
        out_first, lse_first = execution.execute(q_full[:, :8], k_full[:, :4], v_full[:, :4])
        out_tail, lse_tail = execution.execute(q_full[:, 8:], k_full[:, 4:], v_full[:, 4:])
        expected, expected_lse = _PreparedWindowKernel(layout, q_full, k_full, v_full).execute(
            q_full, k_full, v_full
        )
    assert len(execution.kernels) == 2
    torch.testing.assert_close(torch.cat([out_first, out_tail], dim=1), expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(torch.cat([lse_first, lse_tail], dim=1), expected_lse, rtol=1e-3, atol=1e-3)

    # Invalid geometry must fail closed when cpu_activations alone activates head slicing.
    fake_attn = vendored_refiner_module.Attention.__new__(vendored_refiner_module.Attention)
    torch.nn.Module.__init__(fake_attn)
    fake_attn.config = SimpleNamespace(num_heads_q=0, num_heads_kv=2)
    with pytest.raises(ValueError, match="positive heads_q"):
        attach_refiner_attention_chunking(fake_attn, head_chunk_size=0, cpu_activations=True)
    fake_attn.config = SimpleNamespace(num_heads_q=5, num_heads_kv=2)
    with pytest.raises(ValueError, match="whole multiple"):
        attach_refiner_attention_chunking(fake_attn, head_chunk_size=0, cpu_activations=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for cross-device CPU staging parity")
def test_refiner_cpu_activations_cuda_parity_and_paired_cfg(
    vendored_refiner_module,
) -> None:
    from mirai.core.models.magi2_preview.refiner import attach_refiner_attention_chunking

    device = torch.device("cuda:0")
    cfg = vendored_refiner_module.AttentionConfig(
        num_layers=1,
        hidden_size=128,
        head_dim=32,
        num_heads_q=4,
        num_heads_kv=2,
        num_modality=1,
        params_dtype=torch.bfloat16,
        checkpoint_qk_layernorm_rope=False,
        enable_attn_gating=True,
        use_local_attn=True,
    )
    torch.manual_seed(91)
    attn_ref = vendored_refiner_module.Attention(cfg).to(device).eval()
    attn_cpu = vendored_refiner_module.Attention(cfg).to(device).eval()
    with torch.no_grad():
        for parameter in attn_ref.parameters():
            parameter.uniform_(-0.04, 0.04)
    attn_cpu.load_state_dict(attn_ref.state_dict())
    attach_refiner_attention_backend(attn_ref, Magi2RefinerFlexAttentionBackend())
    attach_refiner_attention_backend(attn_cpu, Magi2RefinerFlexAttentionBackend())
    attach_refiner_attention_chunking(attn_cpu, chunk_tokens=8, head_chunk_size=2, cpu_activations=True)

    tokens = 16
    x = torch.randn(tokens, 128, device=device, dtype=torch.bfloat16)
    rope = torch.randn(tokens, 32, device=device, dtype=torch.float32)
    perm = torch.arange(tokens, device=device, dtype=torch.int64)
    dispatcher = vendored_refiner_module.ModalityDispatcher(
        torch.zeros(tokens, device=device, dtype=torch.int64), num_modalities=1
    )
    handler = types.SimpleNamespace(
        q_ranges=_ranges([(0, tokens)]).to(device),
        k_ranges=_ranges([(0, tokens)]).to(device),
        attn_type_map=torch.zeros(1, device=device, dtype=torch.int32),
        max_seqlen_q=tokens,
        auto_range_merge=False,
        sparse_load=False,
    )
    args = (x, rope, perm, perm, None, handler, dispatcher, [])
    with torch.inference_mode():
        y_ref = attn_ref(*args)
        y_cpu = attn_cpu(*args)
    assert y_cpu.device == device
    torch.testing.assert_close(y_cpu, y_ref, rtol=3e-2, atol=3e-2)


def test_refiner_pair_releases_hidden_before_next_prepare_and_resets(monkeypatch):
    from mirai.core.models.magi2_preview import refiner
    from mirai.vendors.magi2_preview.infra.parallelism.context_parallel.ulysses_scheduler import (
        ulysses_scheduler,
    )

    owner = object.__new__(refiner.Magi2Refiner)
    owner._cuda_graph_owner = owner._block_swap_manager = None
    owner._transformer = object()
    owner.cpu_activations = True
    monkeypatch.delenv("MIRAI_MAGI2_REFINER_FIXED_ATTENTION", raising=False)
    actions = []
    class Hidden:
        device = torch.device("cuda")

        def to(self, device):
            actions.append(str(device))
            return torch.empty(0)

    def prepare(model, packed):
        actions.append("prepare")
        if actions.count("prepare") == 2:
            raise RuntimeError("failed preparation")
        return types.SimpleNamespace(x=Hidden())

    monkeypatch.setattr(refiner, "_prepare_refiner_branch", prepare)
    monkeypatch.setattr(ulysses_scheduler(), "reset", lambda: actions.append("reset"))
    with pytest.raises(RuntimeError, match="failed preparation"):
        owner.forward_pair((), ())
    assert actions == ["prepare", "cpu", "prepare", "reset"]


def test_refiner_metadata_validated_once_per_pair(vendored_refiner_module, monkeypatch):
    from mirai.core.models.magi2_preview import refiner_fixed_attention as fixed
    from mirai.core.models.magi2_preview.contracts.refiner_fixed_attention_cpu import _synthetic_branch

    pair = tuple(_synthetic_branch(vendored_refiner_module, seed=i) for i in (1, 2))
    prep = fixed._FixedAttentionPreparer(query_chunk_size=0, require_window=True)
    for packed in pair:
        prep.prepare(packed)
    reads = []
    original = torch.Tensor.__bool__

    def observe(value):
        reads.append(value)
        return original(value)

    monkeypatch.setattr(torch.Tensor, "__bool__", observe)
    monkeypatch.setattr(torch, "equal", lambda *_: pytest.fail("individual comparison"))
    step = prep.freeze_step(pair, tuple(prep.layouts))
    assert len(step) == 2 and len(reads) == 1
    pair[1][1][0, 0] += 1
    with pytest.raises(RuntimeError, match="layout changed"):
        prep.freeze_step(pair, tuple(prep.layouts))
    assert not prep.layouts[1].matches(pair[1])


def test_refiner_staged_graph_consumes_each_payload_once(vendored_refiner_module, monkeypatch):
    from mirai.core.models.magi2_preview import refiner_cuda_graph as graph
    from mirai.core.models.magi2_preview.refiner_weight_staging import Magi2RefinerWeightStaging

    ns = types.SimpleNamespace
    loads = []

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x, rope, **kwargs):
            return x * self.weight + rope

    layers = [Layer(), Layer()]
    staging = object.__new__(Magi2RefinerWeightStaging)
    staging._inspected = ns(layers=layers)
    staging._layout = ns(layers=[ns(fields=[ns(name="weight")])] * 2)

    def stage(index, consume):
        loads.append(index)
        return consume((torch.tensor([index + 2.]),))

    staging._staging = ns(stage=stage)
    owner = object.__new__(graph.Magi2RefinerGraph)
    owner.mode = graph.Magi2RefinerGraphMode.STAGED
    owner._weight_staging = staging
    owner.transformer = ns(pre_adapter=None, post_adapter=None, config=ns(params_dtype=torch.float32),
                           block=ns(layers=layers))
    monkeypatch.setattr(vendored_refiner_module, "embed_compact_refiner_tokens", lambda _, x: x)
    monkeypatch.setattr(graph, "_post_adapter_static_indices", lambda _, x, *args: x)
    pair = tuple(ns(static_compact=torch.tensor([i]), rope=i, permute_mapping=torch.arange(1),
                    inv_permute_mapping=torch.arange(1), varlen_handler=None, local_attn_handler=None,
                    modality_dispatcher=None, cp_split_sizes=[], video_indices=None, audio_indices=None)
                 for i in (1, 2))
    for states in (pair, pair[:1], pair):
        loads.clear()
        outputs = owner._compute_branches(states)
        assert loads == [0, 1]
        assert [x.item() for x in outputs] == [10, 20][:len(states)]

    captures = []

    def capture(compute, **kwargs):
        captures.append(ns(outputs=compute()))
        return len(captures) - 1

    owner._staged_captures = {}
    owner.source_epoch = 0
    owner._update_memory_measurement = lambda: None
    staging._staging._captures = captures
    staging.capture_shared = capture
    staging.replay = lambda capture_index, **kwargs: captures[capture_index].outputs
    for state in pair:
        state.inputs = (state.static_compact,)
        state.output_bytes = 0
    owner._execute = lambda states: owner._replay_staged(states, None)
    for second in (pair[1], None, pair[1], None):
        cond, uncond = owner.forward_pair(pair[0], second)
        assert cond.item() == 10
        assert uncond is None if second is None else uncond.item() == 20
    assert len(captures) == 2


def _simulate_refiner_dma(monkeypatch, hidden):
    """Delay pinned writes until the event fence, retaining real CPU attention math."""
    pending = []
    fences = []
    device = torch.device("cuda:1")
    allocate, transfer, copy = torch.empty, torch.Tensor.to, torch.Tensor.copy_
    scatter, gather = torch.Tensor.index_copy_, torch.index_select

    class Input:
        shape = hidden.shape

        def __getitem__(self, index):
            return hidden[index]

    class Event:
        def record(self, stream):
            assert stream == device

        def synchronize(self):
            fences.append(len(pending))
            for dst, src in pending:
                copy(dst, src)
            pending.clear()

    def empty(*args, **kwargs):
        if kwargs.get("device") == device:
            kwargs["device"] = "cpu"
        pinned = kwargs.pop("pin_memory", False)
        result = allocate(*args, **kwargs)
        if pinned:
            result.zero_()
        return result

    def to(self, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0] == device:
            assert kwargs["non_blocking"]
            return self.clone()
        return transfer(self, *args, **kwargs)

    def enqueue(self, source, non_blocking=False):
        if non_blocking:
            pending.append((self, source))
            return self
        return copy(self, source)

    def checked_scatter(self, *args, **kwargs):
        assert not pending
        return scatter(self, *args, **kwargs)

    def checked_gather(*args, **kwargs):
        assert not pending
        return gather(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: device)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "copy_", enqueue)
    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(torch.Tensor, "index_copy_", checked_scatter)
    monkeypatch.setattr(torch, "index_select", checked_gather)
    Input.device = device
    return Input(), fences


@pytest.mark.parametrize("length", [torch.tensor(1, dtype=torch.int8), torch.tensor(257.0)])
def test_refiner_rejects_invalid_window_length(vendored_refiner_module, length):
    from dataclasses import replace
    from mirai.core.models.magi2_preview import refiner_fixed_attention as fixed
    from mirai.core.models.magi2_preview.contracts.refiner_fixed_attention_cpu import _synthetic_branch

    *args, window = _synthetic_branch(vendored_refiner_module, seed=1)
    packed = (*args, replace(window, max_seqlen_q=257))
    prep = fixed._FixedAttentionPreparer(query_chunk_size=0, require_window=True)
    prep.prepare(packed)
    assert prep.layouts[0].matches(packed)
    assert not prep.layouts[0].matches((*args, replace(window, max_seqlen_q=length)))
