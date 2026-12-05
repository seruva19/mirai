"""SM120 contracts for native NVFP4 QK inside bounded sparse VSQA."""

import math

import pytest
import torch

from mirai.core.models.lowbit_dit_attention import LowBitAttentionPolicy, LowBitMode, lowbit_attention_reference
from mirai.core.models.nvfp4_sparse_attention import (
    EFQParameters, VSQALayout, VSQARequest, _efq_tensor_decode, _native_vsqa_qk, _nvfp4_rows,
    native_mpfa_attention, native_mpfa_status, native_vsqa_compiled_efq_attention,
    native_vsqa_compiled_efq_status, native_vsqa_qk_attention, native_vsqa_qk_status,
    native_vsqa_triton_efq_attention, native_vsqa_triton_efq_status,
)


@pytest.fixture
def sm120():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires an exclusive SM120 CUDA device")
    available, reason = native_vsqa_qk_status(torch.device("cuda"))
    assert available, reason
    return torch.device("cuda")


@pytest.fixture
def triton_efq_update(sm120):
    available, reason = native_vsqa_triton_efq_status(sm120)
    if not available:
        pytest.skip(reason)
    from mirai.core.models.vsqa_efq_triton import update_vsqa_efq_block

    return update_vsqa_efq_block


def test_compiled_efq_sm120_status_probe_is_deferred(sm120, monkeypatch):
    from mirai.core.models import nvfp4_sparse_attention as owner

    compile_calls = []
    monkeypatch.setattr(torch, "compile", lambda *a, **k: compile_calls.append((a, k)))
    monkeypatch.setattr(owner, "_native_vsqa_qk", lambda *a, **k: pytest.fail("status probe executed QK"))
    available, reason = native_vsqa_compiled_efq_status(sm120)
    assert available or reason in {
        "compiled EFQ requires torch.compile with CUDA Triton support",
        "compiled EFQ requires torch._dynamo.config.suppress_errors=False",
    }
    if available:
        assert reason == "PyTorch SM120 block-scaled NVFP4 QK with compiled EFQ recurrence"
    assert compile_calls == []


def test_native_vsqa_qk_payload_matches_decoded_rows(sm120):
    torch.manual_seed(709)
    q = torch.randn(2, 2, 6, 17, device=sm120)
    k = torch.randn(2, 2, 11, 17, device=sm120)
    q[0] *= 7
    k[1] *= 3
    rows = torch.tensor([0, 2, 5], device=sm120)
    keys = torch.tensor([1, 3, 7, 10], device=sm120)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            qhat, q_payload = _nvfp4_rows(q)
            khat, k_payload = _nvfp4_rows(k)
            actual = _native_vsqa_qk(
                q_payload, k_payload, batch=1, query_head=1, rows=rows, positions=keys,
            )[0, 0]
            expected = qhat[1, 1].index_select(0, rows) @ khat[1, 1].index_select(0, keys).T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("grid,cube,tile", [((2, 3, 5), (1, 2, 2), 7), ((1, 1, 132), (1, 1, 40), 33)])
def test_native_vsqa_qk_matches_sparse_reference(sm120, grid, cube, tile):
    torch.manual_seed(733)
    tokens = math.prod(grid)
    q = torch.randn(2, tokens, 2, 17, device=sm120)
    k = torch.randn(2, tokens, 1, 17, device=sm120)
    v = torch.randn(2, tokens, 1, 4, device=sm120)
    gate = torch.randn(2, tokens, 2, 4, device=sm120)
    cubes = math.prod((size + extent - 1) // extent for size, extent in zip(grid, cube))
    request = VSQARequest(VSQALayout(grid, cube, "sm120", cubes), .5, gate, "sm120")
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=tile, vsqa=request)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            actual = native_vsqa_qk_attention(q, k, v, policy=policy)
            expected = lowbit_attention_reference(q, k, v, policy=policy)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    assert actual.dtype == q.dtype and actual.shape == q.shape[:-1] + (v.shape[-1],)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("grid,cube,tile", [((2, 3, 5), (1, 2, 2), 7), ((1, 1, 132), (1, 1, 40), 33)])
def test_native_vsqa_qk_matches_joint_global_token_reference(sm120, grid, cube, tile):
    torch.manual_seed(839)
    video_tokens = math.prod(grid)
    global_tokens = 5
    q = torch.randn(1, video_tokens + global_tokens, 2, 17, device=sm120)
    k = torch.randn(1, video_tokens + global_tokens, 1, 17, device=sm120)
    v = torch.randn(1, video_tokens + global_tokens, 1, 4, device=sm120)
    gate = torch.randn(1, video_tokens, 2, 4, device=sm120)
    cubes = math.prod((size + extent - 1) // extent for size, extent in zip(grid, cube))
    request = VSQARequest(VSQALayout(grid, cube, "joint-sm120", cubes), .5, gate,
                          "joint-sm120", global_tokens)
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=tile, vsqa=request)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            actual = native_vsqa_qk_attention(q, k, v, policy=policy)
            expected = lowbit_attention_reference(q, k, v, policy=policy)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


def test_compiled_efq_matches_native_qk_on_joint_global_tokens(sm120):
    available, reason = native_vsqa_compiled_efq_status(sm120)
    assert available, reason
    torch.manual_seed(887)
    grid, cube, tile = (2, 3, 5), (1, 2, 2), 7
    video_tokens = math.prod(grid)
    global_tokens = 3
    query = torch.randn(1, video_tokens + global_tokens, 2, 17, device=sm120)
    key = torch.randn(1, video_tokens + global_tokens, 1, 17, device=sm120)
    value = torch.randn(1, video_tokens + global_tokens, 1, 4, device=sm120)
    gate = torch.randn(1, video_tokens, 2, 4, device=sm120)
    cube_count = math.prod((size + extent - 1) // extent for size, extent in zip(grid, cube))
    request = VSQARequest(VSQALayout(grid, cube, "compiled-sm120", cube_count), .5,
                          gate, "compiled-sm120", global_tokens)
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=tile, vsqa=request)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            expected = native_vsqa_qk_attention(query, key, value, policy=policy)
            actual = native_vsqa_compiled_efq_attention(query, key, value, policy=policy)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


def test_vsqa_triton_efq_block_matches_reference_over_ragged_masked_blocks(
    sm120, triton_efq_update,
):
    params = EFQParameters(tau=-3.06, h=2.30, microscale=32)
    first = torch.full((1, 1, 3, 33), -torch.inf, device=sm120, dtype=torch.float32)
    first[0, 0, 0] = torch.linspace(-8., 0., 33, device=sm120)
    first[0, 0, 0, 3] = -torch.inf
    first[0, 0, 0, 17] = -torch.inf
    first[0, 0, 1] = torch.linspace(-9., -3., 33, device=sm120)
    first[0, 0, 1, 8] = -torch.inf
    first[0, 0, 1, 25] = -torch.inf

    second = torch.tensor(
        [[-.5, 1.25, -torch.inf, .75, .5, -1., -torch.inf],
         [-2., -1.25, -torch.inf, -1.5, -2.5, -2., -torch.inf],
         [-torch.inf] * 7],
        device=sm120, dtype=torch.float32,
    ).reshape(1, 1, 3, 7)
    third = torch.tensor(
        [[-.75, -.4, -torch.inf, -1.3, -.2],
         [-.8, -torch.inf, -.5, -.7, -2.],
         [-torch.inf] * 5],
        device=sm120, dtype=torch.float32,
    ).reshape(1, 1, 3, 5)
    score_blocks = (first, second, third)
    value_blocks = tuple(
        torch.linspace(-1., 1., block.shape[-1] * 5, device=sm120, dtype=torch.float32)
        .reshape(1, 1, block.shape[-1], 5)
        for block in score_blocks
    )

    row_max = torch.full((1, 1, 3, 1), -torch.inf, device=sm120, dtype=torch.float32)
    denominator = torch.zeros_like(row_max)
    numerator = torch.zeros((1, 1, 3, 5), device=sm120, dtype=torch.float32)
    actual = (row_max.clone(), denominator.clone(), numerator.clone())
    reference = (row_max.clone(), denominator.clone(), numerator.clone())

    with torch.no_grad():
        for scores, values in zip(score_blocks, value_blocks):
            new_max = torch.maximum(reference[0], scores.amax(dim=-1, keepdim=True))
            safe_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
            factor = torch.exp(reference[0] - safe_max)
            operand = _efq_tensor_decode(scores - safe_max, params.tau, params.h, params.microscale)
            expected = (
                new_max,
                factor * reference[1] + operand.sum(-1, keepdim=True),
                factor * reference[2] + torch.matmul(operand, values),
            )
            updated = triton_efq_update(
                *actual, scores, values, tau=params.tau, h=params.h,
                microscale=params.microscale,
            )
            assert isinstance(updated, tuple) and len(updated) == 3
            for observed, wanted in zip(updated, expected):
                torch.testing.assert_close(observed, wanted, rtol=2e-5, atol=2e-6)
            actual = updated
            reference = expected

    assert [block.shape[-1] for block in score_blocks] == [33, 7, 5]
    assert actual[0][0, 0, 0, 0].item() == pytest.approx(1.25)
    assert actual[0][0, 0, 1, 0].item() == pytest.approx(-.5)
    assert torch.isneginf(actual[0][0, 0, 2, 0])
    assert torch.equal(actual[1][0, 0, 2], torch.zeros_like(actual[1][0, 0, 2]))
    assert torch.equal(actual[2][0, 0, 2], torch.zeros_like(actual[2][0, 0, 2]))


def test_vsqa_triton_efq_keeps_subnormal_weight_in_large_value_product(sm120, triton_efq_update):
    params = EFQParameters(tau=-3.06, h=2.30, microscale=32)
    scores = torch.full((1, 1, 1, 64), -torch.inf, device=sm120, dtype=torch.float32)
    scores[..., 0] = -103.4
    scores[..., 32] = -103.4
    values = torch.zeros((1, 1, 64, 1), device=sm120, dtype=torch.float32)
    values[..., 0, 0] = float(2**100)
    values[..., 32, 0] = float(2**100)
    row_max = torch.zeros((1, 1, 1, 1), device=sm120, dtype=torch.float32)
    denominator = torch.zeros_like(row_max)
    numerator = torch.zeros_like(row_max)

    # The CPU reference keeps the subnormal EFQ weights; each explicit product is normal.
    reference_scores = scores.cpu()
    reference_values = values.cpu()
    reference_weights = _efq_tensor_decode(
        reference_scores, params.tau, params.h, params.microscale,
    )
    finite_weights = reference_weights[torch.isfinite(reference_scores)]
    assert finite_weights.numel() == 2
    assert torch.all((finite_weights > 0) & (finite_weights < torch.finfo(torch.float32).tiny))
    first_product = reference_weights[..., :1] * reference_values[..., :1, :]
    second_product = reference_weights[..., 32:33] * reference_values[..., 32:33, :]
    assert torch.isfinite(first_product).all() and torch.all(first_product >= torch.finfo(torch.float32).tiny)
    expected = (
        row_max.clone(),
        reference_weights.sum(-1, keepdim=True).to(sm120),
        (first_product + second_product).to(sm120),
    )

    with torch.no_grad():
        actual = triton_efq_update(
            row_max, denominator, numerator, scores, values,
            tau=params.tau, h=params.h, microscale=params.microscale,
        )
    assert isinstance(actual, tuple) and len(actual) == 3
    for observed, wanted in zip(actual, expected):
        torch.testing.assert_close(observed, wanted, rtol=0, atol=0)
    assert actual[2].item() > 0


def test_native_vsqa_triton_efq_matches_existing_native_qk(sm120, triton_efq_update):
    torch.manual_seed(887)
    grid, cube = (1, 1, 6), (1, 1, 3)
    query = torch.randn(1, 6, 2, 17, device=sm120)
    key = torch.randn(1, 6, 1, 17, device=sm120)
    value = torch.randn(1, 6, 1, 4, device=sm120)
    gate = torch.randn(1, 6, 2, 4, device=sm120)
    request = VSQARequest(VSQALayout(grid, cube, "triton-sm120", 2), .5, gate, "triton-sm120")
    policy = LowBitAttentionPolicy(LowBitMode.NVFP4_VSQA, value_block_size=3, vsqa=request)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            expected = native_vsqa_qk_attention(query, key, value, policy=policy)
            actual = native_vsqa_triton_efq_attention(query, key, value, policy=policy)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


def test_lingbot_loaded_gate_native_qk_matches_eager_inference(sm120, tmp_path):
    from mirai.core.inference.contracts.lingbot_vsqa import _inference_pipeline, _inputs, _trained_state

    source, state = _trained_state(tmp_path)
    reference = _inference_pipeline(source).to(sm120)
    native = _inference_pipeline(source, "nvfp4_vsqa_native_qk").to(sm120)
    reference.load_adapter_state(state)
    native.load_adapter_state(state)
    sample, step, conditioning = _inputs()
    sample, step = sample.to(sm120), step.to(sm120)
    conditioning = {name: tensor.to(sm120) for name, tensor in conditioning.items()}
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            actual = native(sample, step, conditioning)
            expected = reference(sample, step, conditioning)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tile", [7, 16, 128])
def test_native_mpfa_strict_reference_parity(sm120, dtype, tile):
    available, reason = native_mpfa_status(sm120)
    assert available, reason
    generator = torch.Generator(device=sm120).manual_seed(941 + tile)
    q = torch.randn(2, 9, 2, 17, device=sm120, dtype=dtype, generator=generator)
    k = torch.randn(2, 19, 1, 17, device=sm120, dtype=dtype, generator=generator)
    v = torch.randn(2, 19, 1, 13, device=sm120, dtype=dtype, generator=generator)
    v[:, :2] *= 32
    v[1] = 0
    mask = torch.zeros(2, 2, 9, 19, device=sm120)
    mask[..., 1::4] = -torch.inf
    mask[..., -1, :] = -torch.inf
    sink = torch.tensor([[-torch.inf, .5], [-torch.inf, -.7], [-torch.inf, -2.],
                         [-torch.inf, -1.]], device=sm120)
    reference_policy = LowBitAttentionPolicy(LowBitMode.QK4V8_MPFA, value_block_size=tile)
    policy = LowBitAttentionPolicy(
        LowBitMode.QK4V8_MPFA, value_block_size=tile,
        max_score_elements=2 * (k.shape[1] + sink.shape[0]),
    )
    options = dict(policy=policy, attn_mask=mask, sink=sink, softcap=.7, causal=True, window=(4, 2))
    reference_options = dict(options, policy=reference_policy)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.no_grad():
            expected = lowbit_attention_reference(q, k, v, **reference_options)
            actual = native_mpfa_attention(q, k, v, **options)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    assert actual.shape == (2, 9, 2, 13) and actual.dtype == dtype
    assert torch.count_nonzero(actual[:, -1, 0]) == 0
    assert torch.count_nonzero(actual[1]) == 0
    tolerance = 8e-3 if dtype == torch.bfloat16 else 2e-4
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
