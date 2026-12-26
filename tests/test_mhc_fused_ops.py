"""Tests: fused mHC=4 reversible Sinkhorn-Knopp backward, dead-cotangent alias, and _SAVES_ENABLED."""

from __future__ import annotations

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from mirai.core.models.magi2_preview.fused_norm_ops import (
    _FusedMHCHyperConnectFn,
    _FusedSinkhornKnoppAffineFn,
    fused_mhc_apply_hpre,
    fused_mhc_hyper_connect,
    fused_mhc_sinkhorn_knopp_affine,
    is_mhc_saves_enabled,
    mhc_dead_cotangent_alias,
    mhc_saves_enabled,
)


@pytest.mark.parametrize("streams", [1, 4])
@pytest.mark.parametrize("mode", ["standalone", "coupled"])
def test_magi2_ladder_streams(streams, mode):
    from types import SimpleNamespace

    from mirai.core.moe.adaptation.ladder_side import LadderSideConfig, LadderSideNetwork
    from mirai.vendors.magi2_preview.model.magi2_preview import TransformerBlock

    class FrozenLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.ones(8 * streams, dtype=torch.bfloat16))

        def forward(self, x, *_):
            return x + self.bias

    block = TransformerBlock(SimpleNamespace(num_layers=0))
    block.layers.append(FrozenLayer())
    block.requires_grad_(False)
    dispatcher = SimpleNamespace(_permute=lambda x: x, _inv_permute=lambda x: x)
    x = torch.randn(13, 8 * streams)
    args = (x, None, None, dispatcher, None)
    base = block(*args)
    side = LadderSideNetwork(LadderSideConfig(num_layers=1, hidden_size=8, side_dim=16))
    block._mirai_ladder_side = side
    block._mirai_ladder_side_mode = mode
    actual = block(*args)
    assert torch.equal(actual, base)
    actual.float().square().sum().backward()
    assert all(p.grad is None for p in block.layers.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in side.parameters())
    assert side.blocks[0].fc2.weight.grad.abs().sum() > 0
    with torch.no_grad():
        side.blocks[0].fc2.weight.fill_(0.1)
        tap = base.reshape(13, streams, 8).mean(1)
        delta = side.finalize(side.step(0, tap, side.init_state(tap)), target_dtype=base.dtype)
        assert torch.equal(block(*args), base + delta.repeat(1, streams))


def _reference_sinkhorn_knopp_affine(
    x: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    *,
    matmul_scale: float,
    num_sk_iters: int = 20,
    sk_eps: float = 1e-12,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    h = (
        alpha.to(compute_dtype) * float(matmul_scale) * x.to(compute_dtype)
        + bias.unsqueeze(0).to(compute_dtype)
    )
    m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(num_sk_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + sk_eps)
        m = m / (m.sum(dim=-1, keepdim=True) + sk_eps)
    return m.to(out_dtype or x.dtype)


def test_wr02_sinkhorn_reversible_gradcheck_float64() -> None:
    torch.manual_seed(201)
    x = (torch.randn(5, 4, 4, dtype=torch.float64) * 1.2).requires_grad_(True)
    alpha = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    bias = (torch.randn(4, 4, dtype=torch.float64) * 0.3).requires_grad_(True)

    def fn(x_in: torch.Tensor, a_in: torch.Tensor, b_in: torch.Tensor) -> torch.Tensor:
        return fused_mhc_sinkhorn_knopp_affine(
            x_in,
            a_in,
            b_in,
            matmul_scale=0.25,
            num_sk_iters=20,
            sk_eps=1e-12,
            out_dtype=torch.float64,
            use_triton=False,
        )

    assert torch.autograd.gradcheck(fn, (x, alpha, bias), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
def test_wr02_sinkhorn_fp16_denom_parity_and_saved_bytes(out_dtype: torch.dtype) -> None:
    torch.manual_seed(202)
    t, n = 32, 4
    scale = 1.0 / 64.0
    x = (torch.randn(t, n, n, dtype=torch.float32) * 3.0).requires_grad_(True)
    alpha = torch.tensor(0.5, dtype=torch.float32, requires_grad=True)
    bias = (torch.randn(n, n, dtype=torch.float32) * 0.4).requires_grad_(True)

    x_ref = x.detach().clone().requires_grad_(True)
    a_ref = alpha.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)

    saved_tensors: list[torch.Tensor] = []

    def _pack(tensor: torch.Tensor) -> torch.Tensor:
        saved_tensors.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t_in: t_in):
        y = fused_mhc_sinkhorn_knopp_affine(
            x, alpha, bias, matmul_scale=scale, num_sk_iters=20, out_dtype=out_dtype, use_triton=False
        )
    y_ref = _reference_sinkhorn_knopp_affine(
        x_ref, a_ref, b_ref, matmul_scale=scale, num_sk_iters=20, out_dtype=out_dtype
    )
    torch.testing.assert_close(y, y_ref, rtol=0.0, atol=0.0)

    # Confirm 39 FP16 denominators saved (312 B/tok) vs full 20x4x4 FP32 trajectory (1280 B/tok).
    denom_tensors = [s for s in saved_tensors if s.shape == (t, 39, n) and s.dtype == torch.float16]
    assert len(denom_tensors) == 1
    trajectory_bytes = t * 20 * n * n * 4
    saved_bytes = sum(s.numel() * s.element_size() for s in saved_tensors if s is not x and s is not alpha)
    assert saved_bytes < trajectory_bytes * 0.35

    grad_out = torch.randn_like(y)
    y.backward(grad_out)
    y_ref.backward(grad_out)
    tol = dict(rtol=2e-3, atol=2e-3) if out_dtype == torch.bfloat16 else dict(rtol=5e-4, atol=5e-4)
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)
    torch.testing.assert_close(alpha.grad, a_ref.grad, **tol)
    torch.testing.assert_close(bias.grad, b_ref.grad, **tol)


def test_wr02_saves_enabled_suppresses_pass1_under_non_reentrant_checkpoint() -> None:
    torch.manual_seed(203)
    x = torch.randn(16, 4, 4, dtype=torch.float32, requires_grad=True)
    alpha = torch.tensor(0.5, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(4, 4, dtype=torch.float32, requires_grad=True)

    # Direct pass with saves disabled saves 0 bytes (empty sentinels) and backward fails cleanly.
    pass1_saved: list[torch.Tensor] = []
    with (
        mhc_saves_enabled(False),
        torch.autograd.graph.saved_tensors_hooks(
            lambda t_in: (pass1_saved.append(t_in), t_in)[1], lambda t_in: t_in
        ),
    ):
        assert not is_mhc_saves_enabled()
        y_nosave = fused_mhc_sinkhorn_knopp_affine(
            x, alpha, bias, matmul_scale=0.1, num_sk_iters=20, use_triton=False
        )
    assert sum(t_in.untyped_storage().nbytes() for t_in in pass1_saved) <= 32
    with pytest.raises(RuntimeError, match="mhc_saves_enabled"):
        y_nosave.sum().backward()
    assert is_mhc_saves_enabled()

    # Under use_reentrant=False checkpointing, pass-1 runs with mhc_saves_enabled(False)
    # (0-byte sentinels, no denominator buffer materialized) and pass-2 recomputes exact grads.
    pass_flags: list[bool] = []
    call_idx = 0

    def block_fn(x_in: torch.Tensor, a_in: torch.Tensor, b_in: torch.Tensor) -> torch.Tensor:
        nonlocal call_idx
        call_idx += 1
        with mhc_saves_enabled(call_idx > 1):
            pass_flags.append(is_mhc_saves_enabled())
            return fused_mhc_sinkhorn_knopp_affine(
                x_in, a_in, b_in, matmul_scale=0.1, num_sk_iters=20, use_triton=False
            )

    y_ckpt = checkpoint(block_fn, x, alpha, bias, use_reentrant=False)
    assert call_idx == 1
    assert pass_flags == [False]

    grad_out = torch.randn_like(y_ckpt)
    y_ckpt.backward(grad_out)
    assert call_idx == 2
    assert pass_flags == [False, True]

    x_ref = x.detach().clone().requires_grad_(True)
    a_ref = alpha.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    y_ref = fused_mhc_sinkhorn_knopp_affine(
        x_ref, a_ref, b_ref, matmul_scale=0.1, num_sk_iters=20, use_triton=False
    )
    y_ref.backward(grad_out)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(alpha.grad, a_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(bias.grad, b_ref.grad, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wr02_apply_hpre_and_hyper_connect_parity_and_dead_cotangent_alias(
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(204)
    t, n, c = 12, 4, 32
    h_pre = torch.randn(t, n, dtype=dtype, requires_grad=True)
    x = torch.randn(t, n, c, dtype=dtype, requires_grad=True)
    y_pre = fused_mhc_apply_hpre(h_pre, x, use_triton=False)

    hp_ref = h_pre.detach().clone().requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)
    y_pre_ref = torch.einsum("tn,tnc->tc", hp_ref.float(), x_ref.float()).to(dtype)
    torch.testing.assert_close(y_pre, y_pre_ref, rtol=0.0, atol=0.0)

    g_pre = torch.randn_like(y_pre)
    y_pre.backward(g_pre)
    y_pre_ref.backward(g_pre)
    tol = dict(rtol=1.6e-2, atol=1.6e-2) if dtype == torch.bfloat16 else dict(rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_pre.grad, hp_ref.grad, **tol)
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)

    # Hyper-connect parity + dead-cotangent alias reuse.
    res = torch.randn(t, n, c, dtype=dtype, requires_grad=True)
    out = torch.randn(t, c, dtype=dtype, requires_grad=True)
    h_post = torch.randn(t, n, dtype=dtype, requires_grad=True)
    h_res = torch.randn(t, n, n, dtype=dtype, requires_grad=True)

    res_ref = res.detach().clone().requires_grad_(True)
    out_ref = out.detach().clone().requires_grad_(True)
    hp2_ref = h_post.detach().clone().requires_grad_(True)
    hr_ref = h_res.detach().clone().requires_grad_(True)

    y_hc = fused_mhc_hyper_connect(res, out, h_post, h_res, reuse_grad_output=False, use_triton=False)
    y_hc_ref = (
        torch.einsum("tij,tjc->tic", hr_ref.float(), res_ref.float())
        + torch.einsum("tn,tc->tnc", hp2_ref.float(), out_ref.float())
    ).to(dtype)
    torch.testing.assert_close(y_hc, y_hc_ref, rtol=0.0, atol=0.0)

    g_hc = torch.randn_like(y_hc)
    g_hc_orig = g_hc.clone()
    y_hc.backward(g_hc)
    # reuse_grad_output=False must NOT mutate caller grad_output.
    assert torch.equal(g_hc, g_hc_orig)
    y_hc_ref.backward(g_hc)
    torch.testing.assert_close(res.grad, res_ref.grad, **tol)
    torch.testing.assert_close(out.grad, out_ref.grad, **tol)
    torch.testing.assert_close(h_post.grad, hp2_ref.grad, **tol)
    torch.testing.assert_close(h_res.grad, hr_ref.grad, **tol)

    # Even with dead-cotangent alias enabled, backward must NOT mutate grad_output in-place
    # because PyTorch autograd can share grad_output across fan-out branches (e.g. y + q).
    res_alias = res.detach().clone().requires_grad_(True)
    out_alias = out.detach().clone().requires_grad_(True)
    hp_alias = h_post.detach().clone().requires_grad_(True)
    hr_alias = h_res.detach().clone().requires_grad_(True)
    with mhc_dead_cotangent_alias(True):
        y_alias = fused_mhc_hyper_connect(
            res_alias, out_alias, hp_alias, hr_alias, use_triton=False
        )
    g_dead = g_hc_orig.clone()
    y_alias.backward(g_dead)
    assert torch.equal(g_dead, g_hc_orig)
    torch.testing.assert_close(res_alias.grad, res_ref.grad, **tol)
    torch.testing.assert_close(out_alias.grad, out_ref.grad, **tol)
    torch.testing.assert_close(hp_alias.grad, hp2_ref.grad, **tol)
    torch.testing.assert_close(hr_alias.grad, hr_ref.grad, **tol)

    # Fan-out regression: (y + 3*z).backward(ones) must preserve z.grad == 3.
    z = torch.ones(2, 2, 4, dtype=dtype, requires_grad=True)
    res_f = torch.ones(2, 2, 4, dtype=dtype, requires_grad=True)
    out_f = torch.zeros(2, 4, dtype=dtype, requires_grad=True)
    hp_f = torch.zeros(2, 2, dtype=dtype, requires_grad=True)
    hr_f = (2.0 * torch.eye(2, dtype=dtype)).unsqueeze(0).expand(2, 2, 2).clone().requires_grad_(True)
    q = 3.0 * z
    y_f = fused_mhc_hyper_connect(res_f, out_f, hp_f, hr_f, reuse_grad_output=True, use_triton=False)
    (y_f + q).backward(torch.ones_like(y_f))
    torch.testing.assert_close(z.grad, torch.full_like(z, 3.0), rtol=0.0, atol=0.0)

    # View grad_output must NOT be mutated even when dead-cotangent alias is enabled.
    res_v = res.detach().clone().requires_grad_(True)
    with mhc_dead_cotangent_alias(True):
        y_v = fused_mhc_hyper_connect(
            res_v, out.detach(), h_post.detach(), h_res.detach(), use_triton=False
        )
    flat_g = g_hc_orig.reshape(t, n * c).clone()
    flat_orig = flat_g.clone()
    y_v.backward(flat_g.view(t, n, c))
    assert torch.equal(flat_g, flat_orig)


def test_wr02_sinkhorn_extreme_scale_and_edge_cases() -> None:
    # Extreme scale where sk_eps is comparable to initial column sum: reversible backward must match PyTorch autograd.
    x = torch.tensor([[[0.0, -32.0], [-28.0, -35.0]]], dtype=torch.float32, requires_grad=True)
    alpha = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    bias = torch.zeros(2, 2, dtype=torch.float32, requires_grad=True)
    y = fused_mhc_sinkhorn_knopp_affine(
        x, alpha, bias, matmul_scale=1.0, num_sk_iters=20, sk_eps=1e-12, use_triton=False
    )
    y[0, 0, 0].backward()

    x_ref = x.detach().clone().requires_grad_(True)
    a_ref = alpha.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)
    y_ref = _reference_sinkhorn_knopp_affine(
        x_ref, a_ref, b_ref, matmul_scale=1.0, num_sk_iters=20, sk_eps=1e-12
    )
    y_ref[0, 0, 0].backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-3, atol=1e-5)

    # num_sk_iters=0 must support backward cleanly and match reference.
    x0 = torch.tensor([[[0.5, -1.0], [0.5, -2.0]]], dtype=torch.float32, requires_grad=True)
    a0 = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    b0 = torch.zeros(2, 2, dtype=torch.float32, requires_grad=True)
    y0 = fused_mhc_sinkhorn_knopp_affine(
        x0, a0, b0, matmul_scale=1.0, num_sk_iters=0, sk_eps=1e-12, use_triton=False
    )
    g0 = torch.tensor([[[1.0, 0.25], [-0.5, 0.75]]], dtype=torch.float32)
    y0.backward(g0)

    x0_ref = x0.detach().clone().requires_grad_(True)
    a0_ref = a0.detach().clone().requires_grad_(True)
    b0_ref = b0.detach().clone().requires_grad_(True)
    y0_ref = _reference_sinkhorn_knopp_affine(
        x0_ref, a0_ref, b0_ref, matmul_scale=1.0, num_sk_iters=0, sk_eps=1e-12
    )
    y0_ref.backward(g0)
    torch.testing.assert_close(x0.grad, x0_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(a0.grad, a0_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(b0.grad, b0_ref.grad, rtol=1e-5, atol=1e-6)

    # Sub-FP16 denominator (~1.05e-8) stored in log-FP16 must NOT underflow to zero.
    x_sub = torch.tensor([[[0.0, -46.0], [-46.0, -46.0]]], dtype=torch.float32, requires_grad=True)
    a_sub = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    b_sub = torch.zeros(2, 2, dtype=torch.float32, requires_grad=True)
    y_sub = fused_mhc_sinkhorn_knopp_affine(
        x_sub, a_sub, b_sub, matmul_scale=1.0, num_sk_iters=2, sk_eps=1e-12, use_triton=False
    )
    y_sub[0, 0, 0].backward()
    x_sub_ref = x_sub.detach().clone().requires_grad_(True)
    y_sub_ref = _reference_sinkhorn_knopp_affine(
        x_sub_ref, a_sub.detach(), b_sub.detach(), matmul_scale=1.0, num_sk_iters=2, sk_eps=1e-12
    )
    y_sub_ref[0, 0, 0].backward()
    torch.testing.assert_close(x_sub.grad, x_sub_ref.grad, rtol=1e-4, atol=1e-12)

    # num_sk_iters=0 with FP16 out_dtype must differentiate pre-cast compute-dtype exp(h - h_max).
    x_z16 = torch.tensor([[[0.0, -20.0]]], dtype=torch.float32, requires_grad=True)
    a_z16 = torch.tensor(1.0, dtype=torch.float32)
    b_z16 = torch.zeros(1, 2, dtype=torch.float32)
    y_z16 = fused_mhc_sinkhorn_knopp_affine(
        x_z16, a_z16, b_z16, matmul_scale=1.0, num_sk_iters=0, sk_eps=1e-12, out_dtype=torch.float16, use_triton=False
    )
    y_z16[0, 0, 1].backward()
    x_z16_ref = x_z16.detach().clone().requires_grad_(True)
    y_z16_ref = _reference_sinkhorn_knopp_affine(
        x_z16_ref, a_z16, b_z16, matmul_scale=1.0, num_sk_iters=0, sk_eps=1e-12, out_dtype=torch.float16
    )
    y_z16_ref[0, 0, 1].backward()
    torch.testing.assert_close(x_z16.grad, x_z16_ref.grad, rtol=1e-5, atol=1e-12)


def test_wr02_apply_hpre_broadcast_and_empty_inputs() -> None:
    # Stride-(0, 0) broadcast h_pre with saves enabled must NOT trigger sentinel RuntimeError.
    h_pre_b = torch.ones(1).expand(1, 2)
    x_b = torch.ones(1, 2, 1, requires_grad=True)
    fused_mhc_apply_hpre(h_pre_b, x_b, use_triton=False).sum().backward()
    torch.testing.assert_close(x_b.grad, torch.ones_like(x_b))

    # Empty (0, 2) / (0, 2, 1) input with saves enabled must produce empty gradient cleanly.
    h_pre_e = torch.empty(0, 2)
    x_e = torch.empty(0, 2, 1, requires_grad=True)
    fused_mhc_apply_hpre(h_pre_e, x_e, use_triton=False).sum().backward()
    assert x_e.grad is not None and x_e.grad.shape == (0, 2, 1)


def test_wr02_no_unsupported_triton_cs_cache_modifier() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for rel in (
        "mirai/vendors/magi2_preview/model/magi2_preview.py",
        "mirai/core/models/magi2_preview/fused_norm_ops.py",
    ):
        text = (root / rel).read_text(encoding="utf-8")
        assert 'cache_modifier=".cs"' not in text, f"Found unsupported cache_modifier='.cs' in {rel}"


def test_wr02_symbols_exported() -> None:
    assert _FusedSinkhornKnoppAffineFn is not None
    assert _FusedMHCHyperConnectFn is not None
