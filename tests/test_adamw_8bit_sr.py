"""Tests: Closed-form 7-decade 8-bit AdamW with Dual SR and moe_weight_decay."""

from __future__ import annotations

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.training.optim.adamw_8bit_sr import (
    AdamW8BitSR,
    decode_7decade_signed,
    decode_7decade_unsigned,
    encode_7decade_signed_sr,
    encode_7decade_unsigned_sr,
    routed_expert_decay,
)
from mirai.core.training.optim.optimizer import build_optimizer, build_param_groups
from mirai.core.training.runtime.contract import validate_training_runtime_config


def test_wr04_closed_form_7decade_codebook_unbiased_and_exact_endpoints() -> None:
    torch.manual_seed(401)
    # Endpoints and exact zero.
    zeros = torch.zeros(16, dtype=torch.float32)
    r = torch.randint(0, 1 << 31, (16,), dtype=torch.int64)
    assert torch.equal(decode_7decade_unsigned(encode_7decade_unsigned_sr(zeros, r)), zeros)
    assert torch.equal(decode_7decade_signed(encode_7decade_signed_sr(zeros, r)), zeros)

    ones = torch.ones(16, dtype=torch.float32)
    assert torch.allclose(decode_7decade_unsigned(encode_7decade_unsigned_sr(ones, r)), ones, atol=0.0)
    assert torch.allclose(decode_7decade_signed(encode_7decade_signed_sr(-ones, r)), -ones, atol=0.0)

    # Unbiasedness across all 7 decades via Monte-Carlo SR expectation.
    probes_u = torch.tensor([3e-7, 4.2e-6, 5.7e-5, 3.1e-4, 7.3e-3, 4.8e-2, 0.63], dtype=torch.float32)
    trials = 4096
    vals_u = probes_u.unsqueeze(1).expand(-1, trials).reshape(-1)
    rand_u = torch.randint(0, 1 << 32, (vals_u.numel(),), dtype=torch.int64)
    mean_u = decode_7decade_unsigned(encode_7decade_unsigned_sr(vals_u, rand_u)).view(-1, trials).mean(dim=1)
    torch.testing.assert_close(mean_u, probes_u, rtol=1.5e-2, atol=1e-8)

    probes_s = torch.cat((-probes_u, probes_u))
    vals_s = probes_s.unsqueeze(1).expand(-1, trials).reshape(-1)
    rand_s = torch.randint(0, 1 << 32, (vals_s.numel(),), dtype=torch.int64)
    mean_s = decode_7decade_signed(encode_7decade_signed_sr(vals_s, rand_s)).view(-1, trials).mean(dim=1)
    torch.testing.assert_close(mean_s, probes_s, rtol=2.5e-2, atol=1e-8)


def test_wr04_bf16_sub_half_ulp_no_stagnation_over_100_steps() -> None:
    # At value=1.0, 1 BF16 ULP = 2^-7 = 0.0078125, half-ULP = 0.00390625.
    # With lr = 5e-4 (<< half-ULP), deterministic BF16 AdamW stalls completely (delta == 0),
    # whereas Dual-SR AdamW8BitSR accumulates unbiased progress ~ 100 * 5e-4 = 0.05.
    n = 512
    p_sr = torch.nn.Parameter(torch.ones(n, dtype=torch.bfloat16))
    p_det = torch.nn.Parameter(torch.ones(n, dtype=torch.bfloat16))

    opt_sr = AdamW8BitSR([p_sr], named_params=[("w", p_sr)], lr=5e-4, weight_decay=0.0, seed=42, use_triton=False)
    opt_det = torch.optim.AdamW([p_det], lr=5e-4, weight_decay=0.0)

    for _ in range(100):
        p_sr.grad = torch.ones_like(p_sr)
        p_det.grad = torch.ones_like(p_det)
        opt_sr.step()
        opt_det.step()

    det_delta = (1.0 - p_det.float().mean().item())
    sr_delta = (1.0 - p_sr.float().mean().item())
    assert det_delta == 0.0
    assert 0.04 <= sr_delta <= 0.06


def test_wr04_seed_determinism_and_state_dict_roundtrip() -> None:
    torch.manual_seed(403)
    grads = [torch.randn(300, dtype=torch.bfloat16) * 0.5 for _ in range(8)]

    def _run(seed: int, split_at: int | None = None) -> torch.Tensor:
        p = torch.nn.Parameter(torch.linspace(-1.0, 1.0, 300, dtype=torch.bfloat16))
        opt = AdamW8BitSR(
            [p], named_params=[("layer.0.lora_a", p)], lr=2e-3, weight_decay=0.01, seed=seed, use_triton=False
        )
        for idx, g in enumerate(grads):
            if split_at is not None and idx == split_at:
                sd = opt.state_dict()
                p2 = torch.nn.Parameter(p.detach().clone())
                opt = AdamW8BitSR(
                    [p2],
                    named_params=[("layer.0.lora_a", p2)],
                    lr=2e-3,
                    weight_decay=0.01,
                    seed=999,  # overwritten by load_state_dict
                    use_triton=False,
                )
                opt.load_state_dict(sd)
                p = p2
            p.grad = g.clone()
            opt.step()
        return p.detach().clone()

    out_a = _run(seed=77)
    out_b = _run(seed=77)
    out_rt = _run(seed=77, split_at=4)
    out_other = _run(seed=78)
    assert torch.equal(out_a, out_b)
    assert torch.equal(out_a, out_rt)
    assert not torch.equal(out_a, out_other)


def test_wr04_routed_expert_decay_and_optimizer_registry_wiring() -> None:
    expected = routed_expert_decay(0.1, top_k=6, num_experts=128)
    assert pytest.approx(expected) == 0.1 * (6.0 / 128.0)

    p_attn = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p_expert_a = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p_expert_b = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p_shared = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p_router = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    named = [
        ("blocks.0.attn.q_proj.lora_a", p_attn),
        ("blocks.0.moe.experts.0.w1.lora_a", p_expert_a),
        ("blocks.0.moe.experts.0.w1.lora_b", p_expert_b),
        ("blocks.0.moe.shared_experts.w1.lora_a", p_shared),
        ("blocks.0.moe.router.weight", p_router),
    ]
    groups = build_param_groups(
        named_params=named,
        base_lr=1e-4,
        weight_decay=0.1,
        weight_decay_filter="router_aware",
        loraplus_lr_ratio=1.0,
        moe_weight_decay=expected,
    )
    wd_by_id = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert wd_by_id[id(p_attn)] == pytest.approx(0.1)
    assert wd_by_id[id(p_shared)] == pytest.approx(0.1)
    assert wd_by_id[id(p_expert_a)] == pytest.approx(expected)
    assert wd_by_id[id(p_expert_b)] == 0.0
    assert wd_by_id[id(p_router)] == 0.0

    built = build_optimizer(
        params=[p for _, p in named],
        named_params=named,
        optimizer_type="adamw_8bit_sr",
        lr=1e-4,
        weight_decay=0.1,
        weight_decay_filter="router_aware",
        moe_weight_decay=expected,
        allow_fallback=False,
    )
    assert built.resolved_type == "adamw_8bit_sr"
    assert isinstance(built.optimizer, AdamW8BitSR)

    cfg = TrainingConfig()
    cfg.optimizer.type = "adamw_8bit_sr"
    cfg.optimizer.moe_weight_decay = expected
    cfg.training.optimizer_cpu_offload = False
    validate_training_runtime_config(cfg)


def test_wr04_moe_weight_decay_mirai_expert_lora_and_selected_expert_builders() -> None:
    p_lora = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
    built_adam = build_optimizer(
        params=[p_lora],
        named_params=[("blocks.0.mlp.moe_mlp._mirai_expert_lora.W_up.lora_a", p_lora)],
        optimizer_type="adamw",
        lr=0.1,
        weight_decay=0.1,
        moe_weight_decay=0.0,
        allow_fallback=False,
    )
    p_lora.grad = torch.zeros_like(p_lora)
    built_adam.optimizer.step()
    torch.testing.assert_close(p_lora.detach(), torch.ones_like(p_lora))

    p_sel = torch.nn.Parameter(torch.ones(2, 4, 4, dtype=torch.float32))
    built_sel = build_optimizer(
        params=[p_sel],
        named_params=[("blocks.0.moe.experts.weight", p_sel)],
        optimizer_type="selected_expert_adamw",
        lr=0.1,
        weight_decay=0.1,
        moe_weight_decay=0.0,
        selected_expert_ids=(0,),
        allow_fallback=False,
    )
    p_sel.grad = torch.zeros_like(p_sel)
    built_sel.optimizer.step()
    torch.testing.assert_close(p_sel.detach()[0], torch.ones(4, 4))


def test_wr04_adamw8bit_non_contiguous_and_mismatched_state_dict() -> None:
    p_nc = torch.nn.Parameter(torch.ones(2, 3, dtype=torch.float32).t())
    assert not p_nc.is_contiguous()
    opt_nc = AdamW8BitSR([p_nc], named_params=[("w", p_nc)], lr=0.1, weight_decay=0.0, use_triton=False)
    p_nc.grad = torch.ones_like(p_nc)
    opt_nc.step()
    assert int(opt_nc.state[p_nc]["step"]) == 1
    assert torch.all(p_nc.detach() < 1.0)

    # Save with numel=2, attempt restore into numel=3 -> ValueError before mutating state.
    p2 = torch.nn.Parameter(torch.ones(2, dtype=torch.float32))
    opt2 = AdamW8BitSR([p2], named_params=[("w", p2)], lr=0.1, use_triton=False)
    p2.grad = torch.ones_like(p2)
    opt2.step()
    sd2 = opt2.state_dict()

    p3 = torch.nn.Parameter(torch.ones(3, dtype=torch.float32))
    opt3 = AdamW8BitSR([p3], named_params=[("w", p3)], lr=0.1, use_triton=False)
    with pytest.raises(ValueError, match="moment shapes do not match"):
        opt3.load_state_dict(sd2)
