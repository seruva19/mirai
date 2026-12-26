from __future__ import annotations

from functools import partial
import math
import sys

import pytest
import torch

from mirai.core.models.magi2_preview.fused_norm_ops import (
    fused_mhc_norm_project,
    fused_norm_ops_enabled,
    fused_qk_norm_inv_permute_rope,
)


def _reference_mhc_norm_project(
    x: torch.Tensor,
    weight: torch.Tensor,
    phi_fused: torch.Tensor,
    *,
    num_modality: int,
    permuted_modality_mapping: torch.Tensor,
    eps: float = 1e-6,
    weight_bias: float = 1.0,
) -> torch.Tensor:
    t = x.float()
    t = t * torch.rsqrt(torch.mean(t * t, dim=-1, keepdim=True) + eps)
    w_chunks = weight.float().chunk(num_modality, dim=-1)
    out_rows = torch.empty_like(t)
    for mod in range(num_modality):
        mask = permuted_modality_mapping == mod
        if mask.any():
            out_rows[mask] = t[mask] * (w_chunks[mod].unsqueeze(0) + weight_bias)
    return torch.matmul(out_rows, phi_fused.float())


def _reference_qk_norm_inv_permute_rope(
    t: torch.Tensor,
    weight: torch.Tensor,
    permute_mapping: torch.Tensor,
    inv_permute_mapping: torch.Tensor,
    modality_mapping: torch.Tensor,
    cos_emb: torch.Tensor,
    sin_emb: torch.Tensor,
    *,
    num_modality: int,
    eps: float = 1e-6,
    weight_bias: float = 1.0,
) -> torch.Tensor:
    permuted_mod = modality_mapping.index_select(0, permute_mapping)
    tf = t.float()
    tf = tf * torch.rsqrt(torch.mean(tf * tf, dim=-1, keepdim=True) + eps)
    w_chunks = weight.float().chunk(num_modality, dim=-1)
    normed = torch.empty_like(tf)
    for mod in range(num_modality):
        mask = permuted_mod == mod
        if mask.any():
            normed[mask] = tf[mask] * (w_chunks[mod].view(1, 1, -1) + weight_bias)
    unperm = normed.index_select(0, inv_permute_mapping).unsqueeze(0)
    ro_dim = cos_emb.shape[-1] * 2
    cos_full = torch.cat((cos_emb, cos_emb), dim=-1).unsqueeze(2)
    sin_full = torch.cat((sin_emb, sin_emb), dim=-1).unsqueeze(2)
    x_ro = unperm[..., :ro_dim]
    x1, x2 = x_ro.chunk(2, dim=-1)
    rot = torch.cat((-x2, x1), dim=-1)
    return torch.cat((x_ro * cos_full + rot * sin_full, unperm[..., ro_dim:]), dim=-1)


@pytest.mark.parametrize("num_tokens", [0, 1, 17, 128])
@pytest.mark.parametrize("num_modality", [1, 3])
def test_fused_mhc_norm_project_matches_reference_cpu(num_tokens: int, num_modality: int):
    rng = torch.Generator().manual_seed(17 + num_tokens + num_modality)
    n_stream = 4
    hidden = 48
    dim = n_stream * hidden
    proj_dim = n_stream + n_stream + n_stream * n_stream

    weight = torch.randn(num_modality * dim, generator=rng, dtype=torch.float32) * 0.2
    phi_fused = torch.randn(dim, proj_dim, generator=rng, dtype=torch.float32) * 0.1
    x = torch.randn(num_tokens, dim, generator=rng, dtype=torch.bfloat16)

    modality_map = (
        torch.randint(0, num_modality, (num_tokens,), generator=rng, dtype=torch.long)
        if num_tokens > 0
        else torch.empty((0,), dtype=torch.long)
    )
    permute_map = torch.argsort(modality_map)
    perm_mod = modality_map.index_select(0, permute_map)
    x_perm = x.index_select(0, permute_map) if num_tokens > 0 else x

    ref = _reference_mhc_norm_project(
        x_perm,
        weight,
        phi_fused,
        num_modality=num_modality,
        permuted_modality_mapping=perm_mod,
    )
    got = fused_mhc_norm_project(
        x_perm,
        weight,
        phi_fused,
        num_modality=num_modality,
        permuted_modality_mapping=perm_mod,
        out_dtype=torch.float32,
        use_triton=False,
    )
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("num_tokens", [0, 5, 64])
@pytest.mark.parametrize("num_modality", [1, 3])
@pytest.mark.parametrize("ro_dim", [64, 48])
def test_fused_qk_norm_inv_permute_rope_matches_reference_cpu(
    num_tokens: int,
    num_modality: int,
    ro_dim: int,
):
    rng = torch.Generator().manual_seed(43 + num_tokens + num_modality + ro_dim)
    h_q = 6
    h_kv = 2
    head_dim = 64

    q_weight = torch.randn(num_modality * head_dim, generator=rng, dtype=torch.float32) * 0.25
    k_weight = torch.randn(num_modality * head_dim, generator=rng, dtype=torch.float32) * 0.25
    q_in = torch.randn(num_tokens, h_q, head_dim, generator=rng, dtype=torch.bfloat16)
    k_in = torch.randn(num_tokens, h_kv, head_dim, generator=rng, dtype=torch.bfloat16)

    modality_map = (
        torch.randint(0, num_modality, (num_tokens,), generator=rng, dtype=torch.long)
        if num_tokens > 0
        else torch.empty((0,), dtype=torch.long)
    )
    permute_map = torch.argsort(modality_map)
    inv_permute_map = torch.argsort(permute_map)
    angles = torch.randn(num_tokens, ro_dim // 2, generator=rng, dtype=torch.float32)
    sin_emb = torch.sin(angles).unsqueeze(0)
    cos_emb = torch.cos(angles).unsqueeze(0)

    q_ref = _reference_qk_norm_inv_permute_rope(
        q_in, q_weight, permute_map, inv_permute_map, modality_map, cos_emb, sin_emb,
        num_modality=num_modality,
    )
    k_ref = _reference_qk_norm_inv_permute_rope(
        k_in, k_weight, permute_map, inv_permute_map, modality_map, cos_emb, sin_emb,
        num_modality=num_modality,
    )
    q_got, k_got = fused_qk_norm_inv_permute_rope(
        q_in,
        k_in,
        q_weight,
        k_weight,
        inv_permute_map,
        modality_map,
        cos_emb,
        sin_emb,
        num_modality=num_modality,
        out_dtype=torch.float32,
        use_triton=False,
    )
    assert q_got.shape == q_ref.shape and q_got.dtype == q_ref.dtype
    assert k_got.shape == k_ref.shape and k_got.dtype == k_ref.dtype
    assert torch.allclose(q_got, q_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k_got, k_ref, atol=1e-5, rtol=1e-5)


def test_fused_norm_ops_env_disable_and_autograd_guard(monkeypatch):
    x = torch.randn(4, 32)
    monkeypatch.setenv("MIRAI_MAGI2_FUSED_NORM_OPS", "0")
    assert fused_norm_ops_enabled(x, backend="triton") is False
    monkeypatch.setenv("MIRAI_MAGI2_FUSED_NORM_OPS", "1")
    assert fused_norm_ops_enabled(x, backend="torch") is False


def test_e2m1_and_e4m3_bitwise_sign_preserves_negative_zero():
    """Verify IEEE-754 bitwise sign-OR preserves -0.0 across all 16 E2M1 codes and E4M3 0x80."""
    expected_e2m1 = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]
    nibbles = torch.arange(16, dtype=torch.int32)
    exponent = (nibbles >> 1) & 3
    mantissa = (nibbles & 1).float()
    power = ((exponent + 126) << 23).view(torch.float32)
    mag = torch.where(exponent == 0, 0.5 * mantissa, (1.0 + 0.5 * mantissa) * power)
    sign_bits = ((nibbles & 8) << 28).to(torch.int32)
    decoded = (mag.view(torch.int32) | sign_bits).view(torch.float32)
    for code, val in enumerate(decoded.tolist()):
        assert val == expected_e2m1[code]
        assert math.copysign(1.0, val) == math.copysign(1.0, expected_e2m1[code])
    assert decoded[8].view(torch.int32).item() == -2147483648  # 0x80000000 (-0.0)

    code_neg0 = torch.tensor([128], dtype=torch.int32)
    e = (code_neg0 >> 3) & 15
    m = (code_neg0 & 7).float()
    p = ((e + 120) << 23).view(torch.float32)
    e4_mag = torch.where(e == 0, m * 0.001953125, (1.0 + m * 0.125) * p)
    e4_out = (e4_mag.view(torch.int32) | ((code_neg0 & 128) << 24)).view(torch.float32)
    assert e4_out.item() == 0.0 and math.copysign(1.0, e4_out.item()) == -1.0


def test_strided_rope_view_zero_copy_and_validation():
    from mirai.core.models.magi2_preview.fused_norm_ops import _as_strided_2d_rope

    rope = torch.randn(1, 19, 1, 64)
    sin_e, cos_e = rope.tensor_split(2, -1)
    sin_2d = _as_strided_2d_rope(sin_e, 19, 32)
    cos_2d = _as_strided_2d_rope(cos_e, 19, 32)
    assert sin_2d.shape == (19, 32) and cos_2d.shape == (19, 32)
    assert sin_2d.data_ptr() == sin_e.data_ptr()
    assert cos_2d.data_ptr() == cos_e.data_ptr()
    assert sin_2d.stride() == (64, 1) and cos_2d.stride() == (64, 1)

    # Mismatched mapping length must raise ValueError before kernel launch.
    x = torch.randn(8, 32)
    w = torch.randn(2, 32)
    phi = torch.randn(32, 12)
    with pytest.raises(ValueError, match="permuted_modality_mapping"):
        fused_mhc_norm_project(
            x, w, phi, num_modality=2, permuted_modality_mapping=torch.zeros(7, dtype=torch.long)
        )
    q = torch.randn(8, 4, 32)
    k = torch.randn(8, 2, 32)
    qw = torch.randn(2, 32)
    kw = torch.randn(2, 32)
    cos_b = torch.ones(1, 8, 1, 16)
    sin_b = torch.zeros(1, 8, 1, 16)
    with pytest.raises(ValueError, match="inv_permute_mapping"):
        fused_qk_norm_inv_permute_rope(
            q,
            k,
            qw,
            kw,
            torch.arange(7),
            torch.zeros(8, dtype=torch.long),
            cos_b,
            sin_b,
            num_modality=2,
        )


def test_empty_inputs_preserve_autograd_graph():
    x = torch.empty(0, 32, dtype=torch.float32, requires_grad=True)
    w = torch.randn(32, dtype=torch.float32, requires_grad=True)
    phi = torch.randn(32, 12, dtype=torch.float32, requires_grad=True)
    out = fused_mhc_norm_project(x, w, phi, num_modality=1)
    assert out.shape == (0, 12) and out.requires_grad
    out.sum().backward()
    assert x.grad is not None and w.grad is not None and phi.grad is not None

    q = torch.empty(0, 4, 32, dtype=torch.float32, requires_grad=True)
    k = torch.empty(0, 2, 32, dtype=torch.float32, requires_grad=True)
    qw = torch.randn(32, dtype=torch.float32, requires_grad=True)
    kw = torch.randn(32, dtype=torch.float32, requires_grad=True)
    q_out, k_out = fused_qk_norm_inv_permute_rope(
        q,
        k,
        qw,
        kw,
        torch.empty(0, dtype=torch.long),
        None,
        torch.empty(1, 0, 1, 16),
        torch.empty(1, 0, 1, 16),
        num_modality=1,
    )
    assert q_out.shape == (1, 0, 4, 32) and k_out.shape == (1, 0, 2, 32)
    (q_out.sum() + k_out.sum()).backward()
    assert q.grad is not None and k.grad is not None and qw.grad is not None and kw.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton FP8/FP4 decode test")
def test_cuda_e09_real_triton_fp8_fp4_sign_bits_and_nan():
    triton = pytest.importorskip("triton")
    tl = pytest.importorskip("triton.language")
    from mirai.core.models.compressed_weights.quantization.blockwise_fp8_triton import (
        _decode_e4m3_value,
    )
    from mirai.core.models.compressed_weights.quantization.grouped_fp4_triton import (
        _fp4_scale,
        _fp4_value,
    )

    @triton.jit
    def _probe_e4m3(Codes, Out):
        i = tl.arange(0, 256)
        c = tl.load(Codes + i).to(tl.int32)
        tl.store(Out + i, _decode_e4m3_value(c))

    @triton.jit
    def _probe_fp4_scale(Codes, Out):
        i = tl.arange(0, 256)
        c = tl.load(Codes + i).to(tl.int32)
        tl.store(Out + i, _fp4_scale(c, 1.0, MX=False))

    @triton.jit
    def _probe_fp4_val(Nibbles, Out):
        i = tl.arange(0, 16)
        n = tl.load(Nibbles + i).to(tl.int32)
        tl.store(Out + i, _fp4_value(n))

    device = torch.device("cuda")
    codes = torch.arange(256, dtype=torch.uint8, device=device)
    out_fp8 = torch.empty(256, dtype=torch.float32, device=device)
    out_scale = torch.empty(256, dtype=torch.float32, device=device)
    _probe_e4m3[(1,)](codes, out_fp8)
    _probe_fp4_scale[(1,)](codes, out_scale)

    ref_fp8 = codes.view(torch.float8_e4m3fn).to(torch.float32)
    # Check bit-exactness for all non-NaN values (including +0.0 vs -0.0) and NaN at 0x7F/0xFF.
    finite = ~torch.isnan(ref_fp8)
    assert torch.equal(out_fp8[finite].view(torch.int32), ref_fp8[finite].view(torch.int32))
    assert torch.equal(out_scale[finite].view(torch.int32), ref_fp8[finite].view(torch.int32))
    assert torch.isnan(out_fp8[0x7F]) and torch.isnan(out_fp8[0xFF])
    assert torch.isnan(out_scale[0x7F]) and torch.isnan(out_scale[0xFF])
    assert out_fp8[0].view(torch.int32).item() == 0
    assert out_fp8[0x80].view(torch.int32).item() == -0x80000000

    nibbles = torch.arange(16, dtype=torch.uint8, device=device)
    out_fp4 = torch.empty(16, dtype=torch.float32, device=device)
    _probe_fp4_val[(1,)](nibbles, out_fp4)
    assert out_fp4[0].view(torch.int32).item() == 0
    assert out_fp4[8].view(torch.int32).item() == -0x80000000


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton fused norm ops")
def test_cuda_fused_mhc_and_qk_rope_parity():
    pytest.importorskip("triton")
    from mirai.vendors.magi2_preview.model.magi2_preview import (
        MHCHandler,
        ModalityDispatcher,
        MultiModalityRMSNorm,
        apply_rotary_emb_torch,
    )

    device = torch.device("cuda")
    rng = torch.Generator().manual_seed(2026)
    num_tokens = 128
    num_modality = 3
    n_stream = 4
    hidden = 128
    dim = n_stream * hidden
    proj_dim = n_stream + n_stream + n_stream * n_stream

    norm = MultiModalityRMSNorm(
        dim, num_modality=num_modality, out_dtype=torch.float32, backend="triton"
    ).to(device)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(norm.weight.shape, generator=rng).to(device) * 0.2)
    phi = (torch.randn(dim, proj_dim, generator=rng, dtype=torch.float32) * 0.1).to(device)
    x = torch.randn(num_tokens, dim, generator=rng, dtype=torch.bfloat16).to(device)
    mod_map = torch.randint(0, num_modality, (num_tokens,), generator=rng, dtype=torch.long).to(device)
    dispatcher = ModalityDispatcher(mod_map, num_modality)
    x_perm = dispatcher._permute(x)

    handler_ref = MHCHandler(n_stream=n_stream, hidden_size=hidden, dtype=torch.float32, backend="torch")
    handler_tri = MHCHandler(n_stream=n_stream, hidden_size=hidden, dtype=torch.float32, backend="triton")
    with torch.no_grad():
        r_pre, r_post, r_res = handler_ref.apply_norm_and_compute_h_(
            x_perm, partial(norm, modality_dispatcher=dispatcher), phi
        )
        t_pre, t_post, t_res = handler_tri.apply_norm_and_compute_h_(
            x_perm, partial(norm, modality_dispatcher=dispatcher), phi
        )
    assert torch.allclose(t_pre, r_pre, atol=1e-3, rtol=1e-3)
    assert torch.allclose(t_post, r_post, atol=1e-3, rtol=1e-3)
    assert torch.allclose(t_res, r_res, atol=1e-3, rtol=1e-3)

    if sys.platform == "win32":
        # The torch Q/K reference enters Inductor via torch.compile.
        from torch._inductor.codecache import CacheBase

        try:
            CacheBase.get_system()
        except ImportError as exc:
            if exc.name != "triton.compiler.compiler" or "cannot import name 'triton_key'" not in str(exc):
                raise
            pytest.skip("Windows Inductor cannot import triton_key from the installed Triton compiler")

    for ro_dim in (128, 96):
        q_norm = MultiModalityRMSNorm(
            128, num_modality=num_modality, out_dtype=torch.float32, backend="torch"
        ).to(device)
        k_norm = MultiModalityRMSNorm(
            128, num_modality=num_modality, out_dtype=torch.float32, backend="torch"
        ).to(device)
        with torch.no_grad():
            q_norm.weight.copy_(torch.randn(q_norm.weight.shape, generator=rng).to(device) * 0.2)
            k_norm.weight.copy_(torch.randn(k_norm.weight.shape, generator=rng).to(device) * 0.2)
        # Use non-contiguous split views matching Attention.forward QKV + rope layout.
        qkv = torch.randn(num_tokens, (8 + 2 + 2) * 128, generator=rng, dtype=torch.bfloat16).to(
            device
        )
        q_raw, k_raw, _ = torch.split(qkv, [8 * 128, 2 * 128, 2 * 128], dim=1)
        q = q_raw.view(num_tokens, 8, 128)
        k = k_raw.view(num_tokens, 2, 128)
        rope = torch.randn(1, num_tokens, ro_dim, generator=rng, dtype=torch.float32).to(device)
        sin_e, cos_e = rope.tensor_split(2, -1)
        with torch.no_grad():
            q_ref = apply_rotary_emb_torch(
                dispatcher._inv_permute(q_norm(q, modality_dispatcher=dispatcher)).unsqueeze(0),
                cos_e,
                sin_e,
            )
            k_ref = apply_rotary_emb_torch(
                dispatcher._inv_permute(k_norm(k, modality_dispatcher=dispatcher)).unsqueeze(0),
                cos_e,
                sin_e,
            )
            q_tri, k_tri = fused_qk_norm_inv_permute_rope(
                q,
                k,
                q_norm._weight_for_compute(),
                k_norm._weight_for_compute(),
                dispatcher.inv_permute_mapping,
                dispatcher.modality_mapping,
                cos_e,
                sin_e,
                num_modality=num_modality,
                eps=q_norm.eps,
                weight_bias=q_norm.weight_bias,
                out_dtype=torch.float32,
                use_triton=True,
            )
        assert torch.allclose(q_tri, q_ref, atol=1e-3, rtol=1e-3)
        assert torch.allclose(k_tri, k_ref, atol=1e-3, rtol=1e-3)
