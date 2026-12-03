"""CPU reference contract for MAGI-2 refiner fixed attention preparation.

Runs entirely on CPU with small synthetic metadata. It pins three things the
CUDA parity/capture probe then relies on:

1. the fixed window executor reproduces the dense masked-softmax definition of
   the vendored range-union operator (one softmax over the union of key
   ranges), matching ``flex_range_attention`` within float32 tolerance;
2. the fixed dense executor reproduces full batch-one self-attention with the
   operator-default scale and no sink;
3. preparation is a genuine freeze: identical fresh metadata reuses one cached
   layout, rebinded branches read frozen coordinate/token-order tensors, and
   changed metadata produces a distinct layout rather than mutating the frozen
   one.

Attribution: SandAI MAGI-2-preview, Apache-2.0
(https://github.com/SandAI-org/MAGI-2-preview).
"""

from __future__ import annotations

import json
import sys
import types

import torch


HEAD_DIM = 8
TOKENS = 12


def _install_flash_attn_stub() -> None:
    if "flash_attn" in sys.modules:
        return
    package = types.ModuleType("flash_attn")
    package.__path__ = []
    interface = types.ModuleType("flash_attn.flash_attn_interface")
    interface.flash_attn_func = lambda q, k, v, **kwargs: q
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


def _dense_range_attention(query, key, value, q_ranges, k_ranges):
    """Masked-softmax definition of the vendored range-union operator."""
    heads_q = int(query.shape[1])
    key = key.repeat_interleave(heads_q // int(key.shape[1]), dim=1).float()
    value = value.repeat_interleave(heads_q // int(value.shape[1]), dim=1).float()
    allowed = torch.zeros(int(query.shape[0]), int(key.shape[0]), dtype=torch.bool)
    for (q_start, q_end), (k_start, k_end) in zip(q_ranges.tolist(), k_ranges.tolist()):
        allowed[q_start:q_end, k_start:k_end] = True
    scale = 1.0 / float(int(query.shape[2])) ** 0.5
    scores = torch.einsum("qhd,khd->hqk", query.float(), key) * scale
    scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    return torch.einsum("hqk,khd->qhd", probs, value).to(query.dtype)


def _dense_full_attention(query, key, value):
    """Batch-one full self-attention at the operator-default scale, no sink."""
    heads_q = int(query.shape[2])
    key = key.repeat_interleave(heads_q // int(key.shape[2]), dim=2).float()
    value = value.repeat_interleave(heads_q // int(value.shape[2]), dim=2).float()
    scale = 1.0 / float(int(query.shape[3])) ** 0.5
    scores = torch.einsum("bqhd,bkhd->bhqk", query.float(), key) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bhqk,bkhd->bqhd", probs, value).squeeze(0).to(query.dtype)


def _synthetic_branch(module, *, seed: int):
    """One packed branch in the exact five-field contract, small enough for CPU."""
    VarlenHandler = module.VarlenHandler
    generator = torch.Generator().manual_seed(seed)
    video = torch.randn(TOKENS - 4, 5, generator=generator)
    text = torch.randn(4, 7, generator=generator)
    order = torch.randperm(TOKENS, generator=generator)
    x = module.CompactRefinerTokens(
        groups=(
            (int(module.Modality.VIDEO), video),
            (int(module.Modality.TEXT), text),
        ),
        token_order=order,
    )
    coords = torch.zeros(TOKENS, 9)
    coords[:, 0] = torch.arange(TOKENS, dtype=torch.float32) // 4
    modality = torch.tensor([0] * (TOKENS - 4) + [2] * 4, dtype=torch.int64)
    varlen = VarlenHandler(
        cu_seqlens_q=torch.tensor([0, TOKENS], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, TOKENS], dtype=torch.int32),
        max_seqlen_q=TOKENS,
        max_seqlen_k=TOKENS,
    )
    # Coverage ends two tokens early so the zero-output/-inf-lse contract for
    # uncovered queries is exercised, plus one deliberately empty range row.
    q_ranges = torch.tensor(
        [[0, 6], [6, TOKENS - 2], [TOKENS, TOKENS]], dtype=torch.int64
    )
    k_ranges = torch.tensor(
        [[0, 8], [4, TOKENS - 2], [0, 0]], dtype=torch.int64
    )
    window = module.FFAHandler(
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        max_seqlen_q=6,
        max_seqlen_k=TOKENS,
        attn_type_map=torch.zeros(3, dtype=torch.int64),
        softmax_scale=None,
        auto_range_merge=True,
        sparse_load=False,
    )
    return (x, coords, modality, varlen, window)


def main() -> None:
    _install_flash_attn_stub()
    import mirai.vendors.magi2_preview.model.magi2_refiner as vendored

    vendored.flash_attn_interface = None

    from mirai.core.models.magi2_preview.refiner_attention import flex_range_attention
    from mirai.core.models.magi2_preview.refiner_fixed_attention import (
        Magi2RefinerFixedAttentionBackend,
        _FixedAttentionPreparer,
    )

    torch.manual_seed(0)
    packed = _synthetic_branch(vendored, seed=0)
    preparer = _FixedAttentionPreparer(query_chunk_size=5, require_window=True)
    frozen = preparer.prepare(packed)
    if len(preparer.layouts) != 1:
        raise RuntimeError("Expected exactly one prepared layout.")
    layout = preparer.layouts[0]

    # The rebind must substitute frozen metadata, not the caller's tensors.
    if frozen[1] is not layout.coords_mapping or frozen[4] is not layout.local_attn_handler:
        raise RuntimeError("Rebind did not substitute frozen metadata tensors.")
    if frozen[0].token_order is not layout.token_order:
        raise RuntimeError("Rebind did not substitute the frozen token order.")

    # Preparing an identical fresh branch must hit the same layout.
    identical = _synthetic_branch(vendored, seed=0)
    preparer.prepare(identical)
    if len(preparer.layouts) != 1:
        raise RuntimeError("Identical fresh metadata must reuse the cached layout.")

    # Window parity: fixed executor vs eager implementation vs dense definition.
    generator = torch.Generator().manual_seed(1)
    query = torch.randn(TOKENS, 2, HEAD_DIM, generator=generator).to(torch.bfloat16)
    key = torch.randn(TOKENS, 1, HEAD_DIM, generator=generator).to(torch.bfloat16)
    value = torch.randn(TOKENS, 1, HEAD_DIM, generator=generator).to(torch.bfloat16)

    handler = layout.local_attn_handler
    backend: Magi2RefinerFixedAttentionBackend = preparer.backend
    with torch.inference_mode():
        fixed_out, fixed_lse = backend.execute(
            query,
            key,
            value,
            q_ranges=handler.q_ranges,
            k_ranges=handler.k_ranges,
            attn_type_map=handler.attn_type_map,
            max_seqlen_q=handler.max_seqlen_q,
        )
    eager_out, eager_lse = flex_range_attention(
        query,
        key,
        value,
        handler.q_ranges,
        handler.k_ranges,
        handler.attn_type_map,
        handler.max_seqlen_q,
        compile_kernel=False,
        compile_block_mask=False,
        query_chunk_size=5,
    )
    reference_out = _dense_range_attention(
        query.float(), key.float(), value.float(), handler.q_ranges, handler.k_ranges
    )
    if not torch.allclose(fixed_out.float(), eager_out.float(), atol=2e-2, rtol=2e-2):
        raise RuntimeError("Fixed window executor diverges from eager flex_range_attention.")
    if not torch.allclose(fixed_out.float(), reference_out.float(), atol=3e-2, rtol=3e-2):
        raise RuntimeError("Fixed window executor diverges from the dense masked-softmax reference.")
    if not torch.allclose(fixed_lse, eager_lse, atol=1e-3, rtol=1e-3, equal_nan=True):
        raise RuntimeError("Fixed window executor LSE diverges from eager flex_range_attention.")
    # The empty tail range covers no query, so no position is empty here; the
    # empty-row contract is instead pinned by query coverage below.
    covered = torch.zeros(TOKENS, dtype=torch.bool)
    for q_start, q_end in handler.q_ranges.cpu().tolist():
        covered[q_start:q_end] = True
    if bool((~covered).any()) and not bool((fixed_lse[~covered] == float("-inf")).all()):
        raise RuntimeError("Uncovered queries must produce -inf LSE rows.")

    # Dense parity: full batch-one self-attention, default scale, no sink.
    dense_query = torch.randn(1, TOKENS, 2, HEAD_DIM, generator=generator).to(torch.bfloat16)
    dense_key = torch.randn(1, TOKENS, 1, HEAD_DIM, generator=generator).to(torch.bfloat16)
    dense_value = torch.randn(1, TOKENS, 1, HEAD_DIM, generator=generator).to(torch.bfloat16)
    with torch.inference_mode():
        fixed_dense = backend.execute_dense(dense_query, dense_key, dense_value)
    reference_dense = _dense_full_attention(
        dense_query.float(), dense_key.float(), dense_value.float()
    )
    if fixed_dense.shape != (TOKENS, 2, HEAD_DIM):
        raise RuntimeError(
            f"Fixed dense executor must return unbatched THD; got {tuple(fixed_dense.shape)}."
        )
    if not torch.allclose(fixed_dense.float(), reference_dense.float(), atol=3e-2, rtol=3e-2):
        raise RuntimeError("Fixed dense executor diverges from full self-attention.")

    # Freeze semantics: mutating the caller's coordinate tensor after
    # preparation must not change the frozen layout, and changed metadata must
    # produce a second layout rather than being absorbed silently.
    mutated = _synthetic_branch(vendored, seed=0)
    mutated[1][0, 0] = 999.0
    preparer.prepare(mutated)
    if len(preparer.layouts) != 2:
        raise RuntimeError("Changed coordinates must create a distinct layout.")
    if float(layout.coords_mapping[0, 0]) == 999.0:
        raise RuntimeError("Frozen coordinates were mutated through the caller's tensor.")

    print(
        json.dumps(
            {
                "status": "passed",
                "probe": "refiner_fixed_attention_cpu",
                "layouts_after_mutation": len(preparer.layouts),
                "query_chunk_size": layout.query_chunk_size,
                "chunks": len(layout.range_chunks),
                "window_max_seqlen_q": layout.max_seqlen_q,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
