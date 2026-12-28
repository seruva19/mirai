"""CPU contracts for block activation compression, MAGI-2 ESFT, and PERFT-E."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from mirai.config.schema import ConfigError, TrainingConfig
from mirai.core.moe.adaptation.perft_e import PerftEAdapter
from mirai.core.moe.calibration.esft import (
    ESFTCalibrationCapture,
    ESFTCalibrationTarget,
    build_esft_selection_plan,
)
from mirai.core.models.magi2_preview.grouped_moe import (
    Magi2GroupedMoEPlan,
    Magi2QuantizedGroupedMoEBackend,
)
from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
from mirai.core.models.magi2_preview.quantized_experts import (
    quantize_magi2_experts_in_place,
)
from mirai.core.models.providers import get_model_family_provider
from mirai.core.training.residency.activation_compression import (
    Fp8E4M3BlockActivationCompression,
    Int8ActivationCompression,
    measure_activation_compression_sqnr,
)
from mirai.core.training.runtime.contract import validate_training_runtime_config
from mirai.core.training.trainer import Trainer


def _compressor(codec: str, block_size: int):
    cls = {
        "int8_block": Int8ActivationCompression,
        "fp8_e4m3_block": Fp8E4M3BlockActivationCompression,
    }[codec]
    return cls(min_bytes=1, block_size=block_size)


@pytest.mark.parametrize("codec", ["int8_block", "fp8_e4m3_block"])
@pytest.mark.parametrize("block_size", [64, 128, 256])
def test_block_activation_compression_special_values_and_storage(codec, block_size):
    torch.manual_seed(0)
    raw = torch.randn(8, 129, dtype=torch.float32)
    raw[0, 0] = float("nan")
    raw[1, 0] = float("inf")
    raw[2, 0] = -float("inf")
    values = raw.clone().requires_grad_(True) * 1.0
    compressor = _compressor(codec, block_size)
    packed = compressor._pack(values)
    restored = compressor._unpack(packed)

    assert compressor.compressed_tensors == 1
    assert torch.isnan(restored[0, 0])
    assert restored[1, 0] == float("inf")
    assert restored[2, 0] == -float("inf")
    finite = torch.isfinite(raw)
    assert torch.isfinite(restored[finite]).all()
    max_tol = 0.04 if codec == "int8_block" else 0.16
    assert (raw[finite] - restored[finite]).abs().max() < max_tol
    rel_l2 = (raw[finite] - restored[finite]).norm() / raw[finite].norm()
    assert rel_l2 < 0.03
    assert 0 < compressor.stored_bytes < values.nbytes
    with pytest.raises(ValueError, match="block size"):
        type(compressor)(min_bytes=1, block_size=32)


def test_sqnr_handles_special_values_and_tiny_scale():
    base = torch.randn(8, 128, dtype=torch.float32) * 1e-18
    tiny = measure_activation_compression_sqnr(base, codecs=("int8_block", "fp8_e4m3_block"), block_size=64)
    scaled = measure_activation_compression_sqnr(base * 1e18, codecs=("int8_block", "fp8_e4m3_block"), block_size=64)
    for key in ("int8_block", "fp8_e4m3_block"):
        assert abs(tiny[key].sqnr_db - scaled[key].sqnr_db) < 0.5

    special = torch.randn(8, 128, dtype=torch.float32)
    special[0, 0] = float("nan")
    special[1, 0] = float("inf")
    special[2, 0] = -float("inf")
    res = measure_activation_compression_sqnr(special, codecs=("int8_block", "fp8_e4m3_block"), block_size=64)
    for key in ("int8_block", "fp8_e4m3_block"):
        assert math.isfinite(res[key].sqnr_db)
        assert math.isfinite(res[key].max_abs_err)
        assert math.isfinite(res[key].rel_l2_err)


@pytest.mark.parametrize("codec", ["int8_block", "fp8_e4m3_block"])
def test_block_activation_compression_backward_parity(codec):
    torch.manual_seed(7)
    base = torch.randn(24, 96, dtype=torch.float32)
    reference_x = base.clone().requires_grad_(True)
    compressed_x = base.clone().requires_grad_(True)

    def loss(x):
        hidden = torch.tanh(x * 0.37 + 0.11)
        return (hidden.square() * torch.linspace(0.5, 1.5, 96)).mean()

    reference_loss = loss(reference_x)
    reference_loss.backward()
    compressor = _compressor(codec, 64)
    with compressor.context():
        compressed_loss = loss(compressed_x)
        compressed_loss.backward()

    torch.testing.assert_close(compressed_loss, reference_loss, rtol=0, atol=0)
    assert compressed_x.grad is not None
    assert (compressed_x.grad - reference_x.grad).abs().max() < 0.025
    assert compressor.stored_bytes < compressor.original_bytes


def test_activation_compression_sqnr_is_finite_and_outlier_sensitive():
    torch.manual_seed(11)
    values = torch.randn(32, 128)
    results = measure_activation_compression_sqnr(
        values,
        codecs=("int8_block", "fp8_e4m3_block"),
        block_size=64,
    )
    assert set(results) == {"int8_block", "fp8_e4m3_block"}
    for result in results.values():
        assert result.sqnr_db > 0 and result.sqnr_db < float("inf")
        assert result.rel_l2_err >= 0
        assert result.compression_ratio > 1

    outlier = values.clone()
    outlier[0, 0] = 1000.0
    outlier_results = measure_activation_compression_sqnr(
        outlier,
        codecs=("int8_block",),
        block_size=64,
    )
    assert outlier_results["int8_block"].sqnr_db < float("inf")
    assert outlier_results["int8_block"].max_abs_err > 0


def _runtime_config(**overrides):
    payload = {
        "model": {
            "params": {
                "variant": "tiny-video",
                "hidden_size": 16,
                "attention_heads": 2,
                "num_layers": 1,
                "num_experts": 4,
                "experts_per_token": 2,
                "shared_experts": 0,
                "latent_channels": 1,
                "patch_size": 1,
            }
        },
        "training": {},
        "adapter": {},
    }
    for section, values in overrides.items():
        payload.setdefault(section, {}).update(values)
    return TrainingConfig.from_dict(payload)


def test_activation_compression_schema_and_runtime_contract():
    config = _runtime_config(
        training={
            "activation_compression": True,
            "activation_compression_codec": "fp8_e4m3_block",
            "activation_compression_rank": 0,
            "activation_compression_block_size": 128,
        }
    )
    assert config.training.activation_compression_block_size == 128
    validate_training_runtime_config(config)

    with pytest.raises(ConfigError, match="activation_compression_block_size"):
        _runtime_config(training={"activation_compression_block_size": 96})
    bad = _runtime_config(
        training={
            "activation_compression": True,
            "activation_compression_codec": "low_rank",
            "activation_compression_rank": 0,
        }
    )
    with pytest.raises(ValueError, match="activation_compression_rank"):
        validate_training_runtime_config(bad)


def test_trainer_passes_activation_compression_block_size(monkeypatch):
    config = _runtime_config(
        training={
            "activation_compression": True,
            "activation_compression_codec": "int8_block",
            "activation_compression_block_size": 64,
            "activation_compression_min_mib": 0,
        }
    )
    trainer = Trainer.__new__(Trainer)
    trainer.config = config
    trainer._tape_sac_controller = None
    trainer._activation_offload_session = SimpleNamespace(context=lambda: None)
    seen = {}

    def capture(**kwargs):
        seen.update(kwargs)
        return None

    monkeypatch.setattr(
        "mirai.core.training.trainer.activation_compression_context",
        capture,
    )
    assert trainer._activation_saved_tensor_context(None) is None
    assert seen["codec"] == "int8_block"
    assert seen["block_size"] == 64


def _reduced_moe(*, hidden_size=16, num_heads=2, num_experts=4, top_k=2):
    from mirai.vendors.magi2_preview.model.magi2_preview import (
        CoreMultiHeadMoE,
        CoreMultiHeadMoEConfig,
    )

    torch.manual_seed(0)
    module = CoreMultiHeadMoE(
        CoreMultiHeadMoEConfig(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_experts=num_experts,
            top_k=top_k,
            expert_intermediate_size=12,
            num_layers=1,
            params_dtype=torch.float32,
            score_func="sigmoid",
            route_norm=True,
            route_scale=4.9,
        )
    )
    with torch.no_grad():
        for tensor in (module.gate, module.W_gate, module.W_up, module.W_down):
            tensor.normal_(std=0.1)
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def _container(module):
    holder = torch.nn.Module()
    holder.moe_mlp = module
    container = torch.nn.Module()
    container.mlp = holder
    return container


def _bare_magi_pipeline(*, packed=True, compact=False):
    module = _reduced_moe()
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = _container(module)
    pipeline._expert_stores = (
        quantize_magi2_experts_in_place(pipeline.transformer, quant_format="fp8")
        if packed
        else {}
    )
    pipeline._compact_expert_lora = compact
    return pipeline, module


def _adapter_config(**overrides):
    values = {
        "type": "lora",
        "target_preset": "attn_router_routed_experts",
        "rank": 2,
        "alpha": 2.0,
        "expert_selection": "all",
        "sparse_expert_export": False,
        "perft_e_enabled": False,
        "perft_e_experts": 0,
        "perft_e_top_k": 1,
        "perft_e_rank": 2,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_magi2_provider_esft_capture_plan_and_compaction():
    pipeline, module = _bare_magi_pipeline(compact=True)
    config = _adapter_config(expert_selection="esft_gate", sparse_expert_export=True)
    pipeline.set_adapter_config(config)
    provider = get_model_family_provider("magi2-preview")
    assert provider.supports_esft_expert_selection(SimpleNamespace(adapter=config))
    targets = provider.build_esft_calibration_targets(pipeline)
    assert list(targets) == ["mlp.moe_mlp"]
    assert targets["mlp.moe_mlp"].num_experts == module.local_flatten_num_experts

    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    )
    inputs = torch.randn(5, 16)
    for mode in ("gate", "token"):
        with ESFTCalibrationCapture(targets) as capture:
            with torch.no_grad():
                module(inputs)
            assert module.last_top_indices.shape == module.last_top_scores.shape == (2, 5, 2)
        assert capture.accumulators["mlp.moe_mlp"].token_count == 10
        assert module.last_top_indices is None
        assert module.last_top_scores is None
        plan = build_esft_selection_plan(
            capture.accumulators,
            score_mode=mode,
            selection_mass=0.5,
            calibration_samples=5,
        )
        assert plan.selected_experts["mlp.moe_mlp"]
        if mode == "token":
            pipeline.set_selected_expert_plan(plan.selected_experts)

    assert module.last_top_indices is None
    assert module.last_top_scores is None
    assert pipeline._selected_expert_plan == {
        "mlp.moe_mlp": tuple(sorted(plan.selected_experts["mlp.moe_mlp"]))
    }
    expected_rows = len(plan.selected_experts["mlp.moe_mlp"])
    for adapter in module._mirai_expert_lora.values():
        assert adapter.lora_a.shape[0] == expected_rows
        assert adapter.compact_expert_ids() == tuple(sorted(plan.selected_experts["mlp.moe_mlp"]))
    with pytest.raises(ValueError, match="cover every"):
        pipeline.set_selected_expert_plan({"unknown": [0]})


def test_magi2_lora_esft_runtime_contract_and_lingbot_rejection():
    magi = TrainingConfig.from_dict({
        "model": {"type": "magi2-preview"},
        "adapter": {
            "type": "lora",
            "target_preset": "attn_router_routed_experts",
            "expert_selection": "esft_token",
        },
        "memory": {"frozen_weight_quantization": "fp8"},
        "training": {"optimizer_cpu_offload": True},
    })
    validate_training_runtime_config(magi)

    lingbot = TrainingConfig.from_dict({
        "model": {
            "type": "lingbot-video",
            "params": {
                "variant": "tiny-video",
                "hidden_size": 16,
                "attention_heads": 2,
                "num_layers": 1,
                "num_experts": 4,
                "experts_per_token": 2,
                "shared_experts": 0,
                "latent_channels": 1,
                "patch_size": 1,
            },
        },
        "adapter": {
            "type": "lora",
            "target_preset": "attn_router_routed_experts",
            "expert_selection": "esft_token",
        },
    })
    with pytest.raises(ValueError, match="provider-supported LoRA|does not expose ESFT"):
        validate_training_runtime_config(lingbot)


@pytest.mark.parametrize("top_k", [1, 2])
def test_perft_e_zero_init_and_gradient_flow(top_k):
    torch.manual_seed(13)
    adapter = PerftEAdapter(
        hidden_size=8,
        num_experts=3,
        top_k=top_k,
        rank=2,
        alpha=4.0,
    )
    x = torch.randn(5, 8, requires_grad=True)
    assert torch.count_nonzero(adapter(x)) == 0
    assert adapter.trainable_parameter_count() == (
        adapter.router_weight.numel() + adapter.lora_a.numel() + adapter.lora_b.numel()
    )
    with torch.no_grad():
        adapter.lora_b.normal_(std=0.1)
    loss = (adapter(x) * torch.linspace(-1.0, 1.0, 8)).square().mean()
    loss.backward()
    assert adapter.router_weight.grad is not None and adapter.router_weight.grad.abs().sum() > 0
    assert adapter.lora_a.grad is not None and adapter.lora_a.grad.abs().sum() > 0
    assert adapter.lora_b.grad is not None and adapter.lora_b.grad.abs().sum() > 0
    assert x.grad is not None and x.grad.abs().sum() > 0

    adapter.set_lora_scale(0.0)
    assert torch.count_nonzero(adapter(x.detach())) == 0


def test_magi2_perft_e_attach_scale_forward_and_state_roundtrip():
    pipeline, module = _bare_magi_pipeline()
    config = _adapter_config(
        perft_e_enabled=True,
        perft_e_experts=3,
        perft_e_top_k=2,
        perft_e_rank=2,
    )
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    )
    x = torch.randn(5, 16, requires_grad=True)
    pipeline.set_adapter_config(config)
    adapter = module._mirai_perft_e
    baseline = module(x.detach())
    assert adapter.hidden_size == module.num_heads * module.d_head
    assert torch.count_nonzero(adapter(x.detach())) == 0

    with torch.no_grad():
        adapter.lora_b.normal_(std=0.05)
    adapted = module(x)
    assert not torch.equal(adapted.detach(), baseline)
    adapted.square().mean().backward()
    assert adapter.router_weight.grad is not None
    assert adapter.lora_b.grad is not None

    full_contribution = adapter(x.detach()).clone()
    full_output = module(x.detach()).clone()
    pipeline.set_lora_scale(0.5)
    torch.testing.assert_close(adapter(x.detach()), full_contribution * 0.5, rtol=0, atol=0)
    torch.testing.assert_close(
        module(x.detach()),
        full_output - full_contribution * 0.5,
        rtol=1e-6,
        atol=1e-7,
    )
    assert adapter.runtime_scale == 0.5

    state = pipeline.state_dict()
    prefix = "mlp.moe_mlp._mirai_perft_e"
    assert {f"{prefix}.router_weight", f"{prefix}.lora_a", f"{prefix}.lora_b"} <= set(state)
    restored, restored_module = _bare_magi_pipeline()
    restored.set_adapter_config(config)
    restored.load_adapter_state(state)
    for key in ("router_weight", "lora_a", "lora_b"):
        torch.testing.assert_close(
            getattr(restored_module._mirai_perft_e, key),
            getattr(adapter, key),
            rtol=0,
            atol=0,
        )


def test_magi2_perft_e_attach_with_pruned_or_any_supported_target_preset():
    for preset in ("attn_only", "attn_router", "attn_router_routed_experts"):
        pipeline, module = _bare_magi_pipeline(packed=preset == "attn_router_routed_experts")
        if preset == "attn_only":
            pipeline._expert_pruning_plan_path = "lineage-plan"
        config = _adapter_config(
            target_preset=preset,
            perft_e_enabled=True,
            perft_e_experts=2,
            perft_e_top_k=1,
            perft_e_rank=2,
        )
        pipeline.set_adapter_config(config)
        assert isinstance(module._mirai_perft_e, PerftEAdapter)
        assert module._mirai_perft_e.router_weight.requires_grad


def test_perft_e_schema_and_runtime_contract():
    config = TrainingConfig.from_dict({
        "model": {"type": "magi2-preview"},
        "adapter": {
            "perft_e_enabled": True,
            "perft_e_experts": 4,
            "perft_e_top_k": 2,
            "perft_e_rank": 8,
        },
    })
    assert config.adapter.perft_e_enabled
    validate_training_runtime_config(config)
    assert not TrainingConfig.from_dict({}).adapter.perft_e_enabled

    lingbot_cfg = TrainingConfig.from_dict({
        "model": {"type": "lingbot-video"},
        "adapter": {
            "perft_e_enabled": True,
            "perft_e_experts": 4,
            "perft_e_top_k": 2,
            "perft_e_rank": 8,
        },
    })
    with pytest.raises(ValueError, match="does not support adapter.perft_e_enabled"):
        validate_training_runtime_config(lingbot_cfg)

    invalids = (
        {"perft_e_enabled": "false", "perft_e_experts": 2},
        {"perft_e_experts": -1},
        {"perft_e_top_k": 0},
        {"perft_e_rank": 0},
        {"perft_e_enabled": True, "perft_e_experts": 0},
        {"perft_e_enabled": True, "perft_e_experts": 1, "perft_e_top_k": 2},
        {"type": "selected_expert", "perft_e_enabled": True, "perft_e_experts": 1},
    )
    for adapter in invalids:
        with pytest.raises(ConfigError, match="perft_e"):
            TrainingConfig.from_dict({"adapter": adapter})

    with pytest.raises(ConfigError, match="perft_e_enabled"):
        TrainingConfig.from_dict({
            "training": {"grad_accum_schedule": "layerwise"},
            "adapter": {"perft_e_enabled": True, "perft_e_experts": 2},
        })


def test_perft_e_state_rejects_top_k_or_alpha_mismatch():
    src = PerftEAdapter(hidden_size=16, num_experts=4, top_k=2, rank=4, alpha=8.0)
    state = src.state_dict()
    wrong_top_k = PerftEAdapter(hidden_size=16, num_experts=4, top_k=1, rank=4, alpha=8.0)
    with pytest.raises(ValueError, match="top_k mismatch"):
        wrong_top_k.load_state_dict(state)
    wrong_alpha = PerftEAdapter(hidden_size=16, num_experts=4, top_k=2, rank=4, alpha=16.0)
    with pytest.raises(ValueError, match="alpha mismatch"):
        wrong_alpha.load_state_dict(state)


def test_magi2_esft_capture_ignores_unrelated_hooks_and_clears_on_exception():
    _pipeline, module = _bare_magi_pipeline(compact=False)
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    )
    seen = []
    handle = module.register_forward_hook(lambda _m, _inp, _out: seen.append(True))
    try:
        x = torch.randn(5, 16)
        with torch.no_grad():
            module(x)
        assert seen == [True]
        assert getattr(module, "last_top_indices", None) is None
        assert getattr(module, "last_top_scores", None) is None
    finally:
        handle.remove()

    target = ESFTCalibrationTarget(name="layer0", router=module, num_experts=module.local_flatten_num_experts)
    with pytest.raises(RuntimeError, match="boom"):
        with ESFTCalibrationCapture({"layer0": target}):
            with torch.no_grad():
                module(torch.randn(5, 16))
            raise RuntimeError("boom")
    assert getattr(module, "last_top_indices", None) is None
    assert getattr(module, "last_top_scores", None) is None
    assert not getattr(module, "_mirai_esft_capture_active", False)


def test_magi2_rms_norm_and_fp8_activation_compression_under_non_reentrant_checkpoint() -> None:
    from torch.utils.checkpoint import checkpoint
    from mirai.core.training.residency.activation_compression import (
        activation_compression_context,
    )
    from mirai.vendors.magi2_preview.model.magi2_preview import (
        MultiModalityRMSNorm,
        swiglu7,
    )

    norm = MultiModalityRMSNorm(dim=16, num_patterns=2, num_modality=1, backend="torch")
    proj = torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    down = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)

    def block(hidden: torch.Tensor) -> torch.Tensor:
        normed = norm.forward_single_expert(hidden, target_dtype=torch.bfloat16).flatten(-2)
        act_fn = getattr(swiglu7, "__wrapped__", swiglu7)
        return down(act_fn(proj(normed)))

    # Exercise >8 distinct shapes and dtypes across non-reentrant checkpointing
    # and blockwise FP8 saved-tensor compression without triggering dynamo
    # recompile-limit fallback mismatches between forward and recompute.
    for idx in range(10):
        dtype = torch.bfloat16 if idx % 2 == 0 else torch.float32
        x = torch.randn(4 + idx, 2, 16, dtype=dtype, requires_grad=True)
        norm.zero_grad(set_to_none=True)
        proj.zero_grad(set_to_none=True)
        down.zero_grad(set_to_none=True)
        with activation_compression_context(
            enabled=True,
            rank=8,
            min_bytes=0,
            codec="fp8_e4m3_block",
            block_size=64,
        ):
            out = checkpoint(block, x, use_reentrant=False)
        out.float().pow(2).mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert proj.weight.grad is not None and torch.isfinite(proj.weight.grad).all()


def test_magi2_checkpoint_recompute_replays_routes_under_fp8_activation_compression() -> None:
    from torch import nn

    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.moe.adaptation.perft_e import PerftEAdapter
    from mirai.core.training.residency.activation_compression import (
        Fp8E4M3BlockActivationCompression,
        activation_compression_context,
    )
    from mirai.vendors.magi2_preview.model.magi2_preview import (
        CoreMultiHeadMoE,
        TransformerBlock,
    )

    torch.manual_seed(11)
    moe = _reduced_moe().to(torch.bfloat16)
    moe.gate.requires_grad_(True)
    moe._mirai_perft_e = PerftEAdapter(
        hidden_size=moe.num_heads * moe.d_head,
        num_experts=4,
        top_k=1,
        rank=4,
        alpha=4.0,
        dtype=torch.bfloat16,
    )
    # Construct near-tied router weights so FP8 quantization of the checkpoint
    # boundary input demonstrably flips both routers without route replay.
    x_leaf = torch.randn(32, moe.num_heads * moe.d_head, dtype=torch.bfloat16, requires_grad=True)
    x_in = x_leaf * 1.0  # non-leaf so Fp8E4M3BlockActivationCompression packs it
    codec = Fp8E4M3BlockActivationCompression(min_bytes=0, block_size=64)
    x_fp8 = codec._unpack(codec._pack(x_in))
    with torch.no_grad():
        gate_view = moe.gate.view(moe.num_heads, moe.num_experts, moe.d_head)
        base_g = gate_view[:, :1, :].clone()
        gate_view.copy_(base_g + (torch.randn_like(gate_view.float()) * 1e-3).to(gate_view.dtype))
        # Deterministically align head-0 MoE gate experts 0 and 1 along the FP8
        # quantization residual (x_fp8[0, 0] - x_in[0, 0]) so FP8 rounding always
        # flips the winning MoE route on token 0 regardless of RNG/PyTorch version.
        xh0 = x_in.view(-1, moe.num_heads, moe.d_head)[0, 0].detach().float()
        xh0_fp8 = x_fp8.view(-1, moe.num_heads, moe.d_head)[0, 0].detach().float()
        dh0 = xh0_fp8 - xh0
        gh0 = xh0 / xh0.norm().clamp_min(1e-12)
        oh0 = dh0 - (dh0 @ xh0) / (xh0 @ xh0).clamp_min(1e-12) * xh0
        gate_view[0, 0].copy_(gh0.to(gate_view.dtype))
        gate_view[0, 1].copy_((gh0 + oh0 * 10.0 - xh0 * 1e-3).to(gate_view.dtype))
        gate_view[0, 2:].copy_((-gh0).to(gate_view.dtype).unsqueeze(0))
        # Align PERFT-E experts 0 and 1 along the quantization residual (x_fp8 - x_in)
        # so FP8 rounding deterministically flips the winning expert on token 0.
        x0 = x_in[0].detach().float()
        delta = (x_fp8[0].float() - x0).detach()
        w0 = x0 / x0.norm().clamp_min(1e-12)
        orth = delta - (delta @ x0) / (x0 @ x0).clamp_min(1e-12) * x0
        moe._mirai_perft_e.router_weight[0].copy_(w0.to(torch.bfloat16))
        moe._mirai_perft_e.router_weight[1].copy_((w0 + orth * 5.0 - x0 * 1e-3).to(torch.bfloat16))
        moe._mirai_perft_e.router_weight[2:].copy_((-w0).to(torch.bfloat16).unsqueeze(0))
    with torch.no_grad():
        _, moe_idx_orig = moe._route(x_in.view(-1, moe.num_heads, moe.d_head), observe=False)
        _, moe_idx_fp8 = moe._route(x_fp8.view(-1, moe.num_heads, moe.d_head), observe=False)
        pe_idx_orig = torch.topk(
            torch.softmax(x_in.float() @ moe._mirai_perft_e.router_weight.float().t(), dim=-1), k=1, dim=-1
        ).indices
        pe_idx_fp8 = torch.topk(
            torch.softmax(x_fp8.float() @ moe._mirai_perft_e.router_weight.float().t(), dim=-1), k=1, dim=-1
        ).indices
    assert not torch.equal(moe_idx_orig, moe_idx_fp8), "fixture must flip MoE routes under FP8"
    assert not torch.equal(pe_idx_orig, pe_idx_fp8), "fixture must flip PERFT-E routes under FP8"

    # Record actual routes executed on forward and every recompute pass.
    moe_calls: list[torch.Tensor] = []
    pe_calls: list[torch.Tensor] = []
    orig_moe_route = moe._route
    orig_pe_select = moe._mirai_perft_e._select_indices

    def _spy_moe_route(x_heads, *args, **kwargs):
        probs, indices = orig_moe_route(x_heads, *args, **kwargs)
        moe_calls.append(indices.detach().clone())
        return probs, indices

    def _spy_pe_select(probs, checkpoint_route):
        indices = orig_pe_select(probs, checkpoint_route)
        pe_calls.append(indices.detach().clone())
        return indices

    moe._route = _spy_moe_route
    moe._mirai_perft_e._select_indices = _spy_pe_select

    class _MiniLayer(nn.Module):
        def __init__(self, inner_moe: CoreMultiHeadMoE) -> None:
            super().__init__()
            self.mlp = inner_moe

        def forward(self, value, rope, varlen_handler, modality_dispatcher, cp_split_sizes):
            return self.mlp(value)

    class _IdentityDispatcher:
        def _permute(self, value):
            return value

        def _inv_permute(self, value):
            return value

    # Add a second distinct checkpointed layer to prove each layer replays its
    # own forward indices rather than sharing or shadowing a loop-captured cache.
    moe2 = _reduced_moe().to(torch.bfloat16)
    moe2.gate.requires_grad_(True)
    moe2_calls: list[torch.Tensor] = []
    orig_moe2_route = moe2._route

    def _spy_moe2_route(x_heads, *args, **kwargs):
        probs, indices = orig_moe2_route(x_heads, *args, **kwargs)
        moe2_calls.append(indices.detach().clone())
        return probs, indices

    moe2._route = _spy_moe2_route

    block = TransformerBlock.__new__(TransformerBlock)
    nn.Module.__init__(block)
    block.layers = nn.ModuleList([_MiniLayer(moe), _MiniLayer(moe2)])
    block.gradient_checkpointing = True
    block.checkpoint_route_replay = False

    class TinyPipeline(Magi2PreviewPipeline):
        def __init__(self, *args, **kwargs):
            nn.Module.__init__(self)
            self.transformer = SimpleNamespace(block=block)

    config = SimpleNamespace(model=None, memory=None, inference=None, training=SimpleNamespace(seed=11))
    TinyPipeline.from_training_config(config)
    assert not block.checkpoint_route_replay
    config.training.activation_compression = True
    TinyPipeline.from_training_config(config)
    assert block.checkpoint_route_replay

    with activation_compression_context(
        enabled=True,
        rank=8,
        min_bytes=0,
        codec="fp8_e4m3_block",
        block_size=64,
    ):
        out = block(x_in, None, None, _IdentityDispatcher(), None)
    loss = out.float().pow(2).mean()
    # Exercise two backward passes (retain_graph=True) to prove fresh replay cursors.
    loss.backward(retain_graph=True)
    loss.backward()

    assert len(moe_calls) == 3, f"expected 1 forward + 2 recomputes, got {len(moe_calls)}"
    assert torch.equal(moe_calls[0], moe_idx_orig)
    assert torch.equal(moe_calls[1], moe_calls[0])
    assert torch.equal(moe_calls[2], moe_calls[0])
    assert len(moe2_calls) == 3, f"expected 1 forward + 2 recomputes for layer 1, got {len(moe2_calls)}"
    assert torch.equal(moe2_calls[1], moe2_calls[0])
    assert torch.equal(moe2_calls[2], moe2_calls[0])
    assert len(pe_calls) == 3, f"expected 1 forward + 2 recomputes, got {len(pe_calls)}"
    assert torch.equal(pe_calls[0], pe_idx_orig)
    assert torch.equal(pe_calls[1], pe_calls[0])
    assert torch.equal(pe_calls[2], pe_calls[0])
    assert x_leaf.grad is not None and torch.isfinite(x_leaf.grad).all()
    assert moe.gate.grad is not None and torch.isfinite(moe.gate.grad).all()
    assert moe2.gate.grad is not None and torch.isfinite(moe2.gate.grad).all()
    assert moe._mirai_perft_e.router_weight.grad is not None
    assert torch.isfinite(moe._mirai_perft_e.router_weight.grad).all()
    assert moe._mirai_perft_e.lora_b.grad is not None
    assert torch.isfinite(moe._mirai_perft_e.lora_b.grad).all()


def test_save_checkpoint_detaches_mixed_dtype_flat_ring_storage_aliases(tmp_path) -> None:
    from mirai.core.persistence.checkpoints import load_checkpoint, save_checkpoint

    # Mirror FlatRingResidencyPool packing int64 + float32 PerftEAdapter buffers
    # into a single large uint8 UntypedStorage.
    backing = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8)
    top_k_view = backing.narrow(0, 0, 8).view(torch.int64).view(())
    top_k_view.fill_(2)
    alpha_view = backing.narrow(0, 8, 4).view(torch.float32).view(())
    alpha_view.fill_(16.0)
    weight_view = backing.narrow(0, 64, 32).view(torch.float32).view(2, 4)
    weight_view.copy_(torch.arange(8, dtype=torch.float32).view(2, 4))

    ckpt_path = tmp_path / "step_1.pt"
    payload = {
        "global_step": 1,
        "trainer_state": {
            "pipeline": {
                "layer.0._mirai_perft_e.perft_e_top_k": top_k_view,
                "layer.0._mirai_perft_e.perft_e_alpha": alpha_view,
                "layer.0._mirai_perft_e.router_weight": weight_view,
            }
        },
    }
    save_checkpoint(ckpt_path, payload)
    # File must not serialize the 16 MiB backing pool buffer.
    assert ckpt_path.stat().st_size < 128 * 1024
    loaded = load_checkpoint(ckpt_path)
    pipe = loaded["trainer_state"]["pipeline"]
    assert int(pipe["layer.0._mirai_perft_e.perft_e_top_k"].item()) == 2
    assert float(pipe["layer.0._mirai_perft_e.perft_e_alpha"].item()) == pytest.approx(16.0)
    assert torch.equal(pipe["layer.0._mirai_perft_e.router_weight"], weight_view)


def _perft_e_reference_forward(
    adapter: PerftEAdapter,
    hidden_states: torch.Tensor,
    *,
    alias: torch.Tensor | None = None,
    forced_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    x_flat = hidden_states.reshape(-1, adapter.hidden_size)
    logits = torch.nn.functional.linear(
        x_flat.float(), adapter.router_weight.to(device=x_flat.device, dtype=torch.float32)
    )
    probs = torch.softmax(logits, dim=-1)
    if forced_indices is None:
        topk_weights, topk_indices = torch.topk(probs, k=adapter.top_k, dim=-1)
    else:
        topk_indices = forced_indices
        topk_weights = probs.gather(-1, topk_indices)
    if adapter.top_k > 1:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    phys_indices = (
        alias.to(device=topk_indices.device, dtype=torch.int64)
        .index_select(0, topk_indices.reshape(-1))
        .reshape_as(topk_indices)
        if alias is not None
        else topk_indices
    )
    scale = adapter.scaling * adapter.runtime_scale
    out = torch.zeros_like(x_flat, dtype=torch.float32)
    for t in range(x_flat.shape[0]):
        for slot in range(phys_indices.shape[1]):
            expert = int(phys_indices[t, slot].item())
            a = adapter.lora_a[expert].to(x_flat)
            b = adapter.lora_b[expert].to(x_flat)
            proj = torch.nn.functional.linear(torch.nn.functional.linear(x_flat[t : t + 1], a), b)
            out[t] = out[t] + proj.squeeze(0).float() * (topk_weights[t, slot] * scale)
    return out.to(dtype=hidden_states.dtype).reshape_as(hidden_states)


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_perft_e_grouped_execution_parity_and_no_tolist(monkeypatch, top_k, dtype):
    torch.manual_seed(101 + top_k)
    adapter = PerftEAdapter(hidden_size=16, num_experts=5, top_k=top_k, rank=4, alpha=6.0, dtype=dtype)
    with torch.no_grad():
        adapter.lora_b.normal_(std=0.2)
    adapter.set_lora_scale(0.75)

    ref_adapter = PerftEAdapter(hidden_size=16, num_experts=5, top_k=top_k, rank=4, alpha=6.0, dtype=dtype)
    ref_adapter.load_state_dict(adapter.state_dict())
    ref_adapter.set_lora_scale(0.75)

    x_base = torch.randn(3, 7, 16, dtype=dtype)
    x_grouped = x_base.clone().requires_grad_(True)
    x_ref = x_base.clone().requires_grad_(True)
    grad_w = torch.randn_like(x_base, dtype=torch.float32)

    ref_out = _perft_e_reference_forward(ref_adapter, x_ref)
    ref_loss = (ref_out.float() * grad_w).sum()
    ref_loss.backward()

    def _forbid_tolist(self):
        raise AssertionError("PerftEAdapter.forward must not call Tensor.tolist()")

    monkeypatch.setattr(torch.Tensor, "tolist", _forbid_tolist)
    grouped_out = adapter(x_grouped)
    grouped_loss = (grouped_out.float() * grad_w).sum()
    grouped_loss.backward()

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(grouped_out, ref_out, rtol=tol, atol=tol)
    torch.testing.assert_close(grouped_loss, ref_loss, rtol=tol, atol=tol)
    torch.testing.assert_close(x_grouped.grad, x_ref.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(adapter.router_weight.grad, ref_adapter.router_weight.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(adapter.lora_a.grad, ref_adapter.lora_a.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(adapter.lora_b.grad, ref_adapter.lora_b.grad, rtol=tol, atol=tol)


def test_perft_e_alias_mapping_repeated_indices_scatter_order_and_grads():
    torch.manual_seed(202)
    # Four logical experts share two physical adapters: {0, 2} -> phys 0, {1, 3} -> phys 1.
    alias = [0, 1, 0, 1]
    adapter = PerftEAdapter(
        hidden_size=16,
        num_experts=4,
        top_k=2,
        rank=4,
        alpha=8.0,
        expert_alias_indices=alias,
    )
    assert adapter.lora_a.shape == (2, 4, 16)
    assert adapter.lora_b.shape == (2, 16, 4)
    with torch.no_grad():
        adapter.lora_b.normal_(std=0.25)

    ref_adapter = PerftEAdapter(
        hidden_size=16,
        num_experts=4,
        top_k=2,
        rank=4,
        alpha=8.0,
        expert_alias_indices=alias,
    )
    ref_adapter.load_state_dict(adapter.state_dict())

    # Explicitly exercise:
    # - token 0: logical (0, 2) -> repeated physical (0, 0) with distinct routing weights
    # - token 1: logical (1, 1) -> repeated logical & physical (1, 1)
    # - token 2: logical (3, 0) -> reverse scatter order (phys 1, phys 0)
    # - token 3: logical (2, 3) -> normal mixed (phys 0, phys 1)
    # - token 4: logical (0, 1) -> normal mixed (phys 0, phys 1)
    forced_routes = torch.tensor([[0, 2], [1, 1], [3, 0], [2, 3], [0, 1]], dtype=torch.int64)
    x_base = torch.randn(5, 16)
    x_grouped = x_base.clone().requires_grad_(True)
    x_ref = x_base.clone().requires_grad_(True)
    grad_w = torch.randn(5, 16)

    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        grouped_out = adapter(x_grouped, checkpoint_route=lambda _m, _idx=None: forced_routes)
        grouped_loss = (grouped_out * grad_w).sum()
        grouped_loss.backward()
    finally:
        torch.use_deterministic_algorithms(prev_det)

    ref_out = _perft_e_reference_forward(
        ref_adapter, x_ref, alias=torch.tensor(alias, dtype=torch.int64), forced_indices=forced_routes
    )
    ref_loss = (ref_out * grad_w).sum()
    ref_loss.backward()

    torch.testing.assert_close(grouped_out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(grouped_loss, ref_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_grouped.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(adapter.router_weight.grad, ref_adapter.router_weight.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(adapter.lora_a.grad, ref_adapter.lora_a.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(adapter.lora_b.grad, ref_adapter.lora_b.grad, rtol=1e-5, atol=1e-5)

    # Unselected physical expert receives exact zero gradient.
    sparse_adapter = PerftEAdapter(hidden_size=16, num_experts=4, top_k=1, rank=4, alpha=4.0)
    with torch.no_grad():
        sparse_adapter.lora_b.normal_(std=0.2)
    sparse_routes = torch.tensor([[0], [0], [2]], dtype=torch.int64)
    sparse_out = sparse_adapter(torch.randn(3, 16), checkpoint_route=lambda _m, _idx=None: sparse_routes)
    sparse_out.square().sum().backward()
    assert torch.equal(sparse_adapter.lora_a.grad[1], torch.zeros_like(sparse_adapter.lora_a.grad[1]))
    assert torch.equal(sparse_adapter.lora_b.grad[3], torch.zeros_like(sparse_adapter.lora_b.grad[3]))

    # Invalid alias mappings fail closed.
    with pytest.raises(ValueError, match="expert_alias_indices"):
        PerftEAdapter(hidden_size=16, num_experts=4, top_k=1, rank=4, expert_alias_indices=[0, 1])
    with pytest.raises(ValueError, match="expert_alias_indices"):
        PerftEAdapter(hidden_size=16, num_experts=4, top_k=1, rank=4, expert_alias_indices=[0, -1, 0, 1])
    with pytest.raises(ValueError, match="expert_alias_indices"):
        adapter.set_expert_alias_indices([0, 1, 2, 0])

    # Persistent alias checkpoint integrity & clearing guard.
    state = adapter.state_dict()
    assert "expert_alias_indices" in state
    different_alias = PerftEAdapter(
        hidden_size=16,
        num_experts=4,
        top_k=2,
        rank=4,
        alpha=8.0,
        expert_alias_indices=[0, 0, 1, 1],
    )
    with pytest.raises(ValueError, match="expert_alias_indices"):
        different_alias.load_state_dict(state)
    with pytest.raises(ValueError, match="Cannot clear expert_alias_indices"):
        adapter.set_expert_alias_indices(None)


def test_perft_e_skewed_routing_noncontiguous_autocast_and_checkpoint_parity():
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(303)
    adapter = PerftEAdapter(hidden_size=16, num_experts=16, top_k=2, rank=4, alpha=8.0)
    with torch.no_grad():
        adapter.lora_b.normal_(std=0.2)
    ref_adapter = PerftEAdapter(hidden_size=16, num_experts=16, top_k=2, rank=4, alpha=8.0)
    ref_adapter.load_state_dict(adapter.state_dict())

    # Skewed routing triggers bounded per-expert fallback (many active experts + heavy hot expert).
    tokens = 240
    forced_routes = torch.zeros((tokens, 2), dtype=torch.int64)
    for t in range(15):
        forced_routes[t, 0] = t + 1
        forced_routes[t, 1] = 0
    # Non-contiguous transposed input view.
    raw = torch.randn(16, tokens, dtype=torch.float32)
    x_grouped = raw.transpose(0, 1).detach().clone().requires_grad_(True)
    x_ref = raw.transpose(0, 1).detach().clone().requires_grad_(True)
    assert not x_grouped.is_contiguous()

    def _run_ckpt(inp: torch.Tensor) -> torch.Tensor:
        return adapter(inp, checkpoint_route=lambda _m, _idx=None: forced_routes)

    # 1) Exact FP32 parity on skewed non-contiguous checkpointed routing.
    grouped_fp32 = checkpoint(_run_ckpt, x_grouped, use_reentrant=False)
    ref_fp32 = _perft_e_reference_forward(ref_adapter, x_ref, forced_indices=forced_routes)
    grad_w = torch.randn_like(grouped_fp32, dtype=torch.float32)
    (grouped_fp32 * grad_w).sum().backward()
    (ref_fp32 * grad_w).sum().backward()
    torch.testing.assert_close(grouped_fp32, ref_fp32, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_grouped.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(adapter.lora_a.grad, ref_adapter.lora_a.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(adapter.lora_b.grad, ref_adapter.lora_b.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(adapter.router_weight.grad, ref_adapter.router_weight.grad, rtol=1e-5, atol=1e-5)

    # 2) Real BF16 autocast + checkpoint recomputation parity.
    adapter.zero_grad(set_to_none=True)
    ref_adapter.zero_grad(set_to_none=True)
    x_grouped_bf16 = raw.transpose(0, 1).detach().clone().requires_grad_(True)
    x_ref_bf16 = raw.transpose(0, 1).detach().clone().requires_grad_(True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        grouped_out = checkpoint(_run_ckpt, x_grouped_bf16, use_reentrant=False)
        ref_out = _perft_e_reference_forward(ref_adapter, x_ref_bf16, forced_indices=forced_routes)
    (grouped_out.float() * grad_w).sum().backward()
    (ref_out.float() * grad_w).sum().backward()

    torch.testing.assert_close(grouped_out.float(), ref_out.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(x_grouped_bf16.grad, x_ref_bf16.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(adapter.lora_a.grad, ref_adapter.lora_a.grad, rtol=8e-2, atol=1e-1)
    torch.testing.assert_close(adapter.lora_b.grad, ref_adapter.lora_b.grad, rtol=8e-2, atol=1e-1)
    torch.testing.assert_close(adapter.router_weight.grad, ref_adapter.router_weight.grad, rtol=1e-1, atol=2.5e-1)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_perft_compact_projection(monkeypatch, dtype):
    from torch.utils._python_dispatch import TorchDispatchMode

    torch.manual_seed(38)
    module = PerftEAdapter(hidden_size=16, num_experts=6, top_k=2, rank=4, alpha=4, dtype=dtype)
    with torch.no_grad():
        module.lora_b.normal_(std=0.1)
    x = torch.randn(13, 16, dtype=dtype, requires_grad=True)
    inputs = (x, *module.parameters())
    expected = _perft_e_reference_forward(module, x)
    grad = torch.randn_like(expected)
    reference = torch.autograd.grad(expected, inputs, grad)
    saved = []
    observed = []

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                observed.append((func, tuple(result.shape)))
            return result

    def pack(tensor):
        saved.append((tuple(tensor.shape), tensor.dtype))
        return tensor

    with Trace(), torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        actual = module(x)
        gradients = torch.autograd.grad(actual, inputs, grad)
    assert ((26, 16), torch.float32) not in saved
    assert all(shape != (13, 2, 16) for _, shape in observed)
    assert not any(op in (torch.ops.aten._local_scalar_dense.default, torch.ops.aten.nonzero.default)
                   for op, _ in observed)
    torch.testing.assert_close((actual, gradients), (expected, reference), atol=0.02, rtol=0.02)
    routes = torch.zeros(600, dtype=torch.long)
    routes[-5:] = torch.arange(1, 6)
    monkeypatch.setattr(torch.Tensor, "tolist", lambda t: pytest.fail("host routing"))
    module._grouped_project(torch.ones(600, 16, dtype=dtype), routes, 6)


def test_perft_compact_probe(monkeypatch):
    from unittest.mock import Mock
    from mirai.core.moe.adaptation import perft_e

    probe = Mock()
    monkeypatch.setattr(perft_e, "probe_backend", probe)
    perft_e._grouped_available.cache_clear()
    try:
        for index in (0, 0, 1, 1):
            perft_e._grouped_available(torch.device("cuda", index))
        assert probe.call_count == 2
    finally:
        perft_e._grouped_available.cache_clear()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_int8_row_scales_without_scalar_reads(monkeypatch, dtype):
    from mirai.core.training.residency.activation_compression import (
        _pack_int8_saved_rows, _unpack_int8_saved_rows,
    )

    x = torch.linspace(-1, 1, 64).reshape(4, 16).to(dtype)
    x[1:, 0] = torch.tensor([float("nan"), float("inf"), -float("inf")], dtype=dtype)
    scale = x[:1].float().abs().amax(dim=1, keepdim=True) / 127
    codes = (x[:1].float() / scale).round().clamp(-127, 127).to(torch.int8)
    with monkeypatch.context() as guard:
        for method in ("item", "__bool__"):
            guard.setattr(torch.Tensor, method, lambda self: pytest.fail("host scalar read"))
        packed = _pack_int8_saved_rows(x)
        result = _unpack_int8_saved_rows(packed)
    assert torch.equal(packed.codes[:1], codes)
    assert torch.equal(result[:1], (codes.float() * scale).to(dtype))
    assert result[1:].isnan().all()


def test_deferred_snapshot_distinct_storage_wrappers(monkeypatch):
    from mirai.core.training.residency.activation_offload import SelectiveActivationOffload

    owner = SelectiveActivationOffload(min_bytes=0, max_bytes=65536, pin_memory=False,
                                       defer_layers=1, layer_count=3)
    tensor = torch.arange(16., requires_grad=True) * 2
    expected = tensor.detach().clone()
    storage = torch.Tensor.untyped_storage
    with owner.layer(0), monkeypatch.context() as guard:
        guard.setattr(torch.Tensor, "untyped_storage", lambda t: SimpleNamespace(_cdata=storage(t)._cdata))
        packed = owner._pack_layered(tensor)
    assert not packed.storage.offload_started
    tensor.zero_()
    owner.complete_forward_layer(1)
    assert packed.storage.offload_started
    assert torch.equal(owner._unpack_layered(packed), expected)


def test_deferred_snapshots_after_mutation(monkeypatch):
    from mirai.core.training.residency.activation_offload import SelectiveActivationOffload

    owner = SelectiveActivationOffload(min_bytes=0, max_bytes=65536, pin_memory=False,
                                       defer_layers=1, layer_count=3)
    x = torch.arange(16., requires_grad=True).reshape(4, 4) * 2
    expected = x.detach().clone()
    with owner.layer(0):
        first = owner._pack_layered(x)
        with monkeypatch.context() as guard:
            guard.setattr(torch.Tensor, "clone", lambda self: pytest.fail("duplicate snapshot"))
            second = owner._pack_layered(x.t())
    x.add_(1)
    owner.complete_forward_layer(1)
    assert torch.equal(owner._unpack_layered(first), expected)
    assert torch.equal(owner._unpack_layered(second), expected.t())


def test_retirement_does_not_scan_other_activations():
    from mirai.core.training.residency.activation_offload import SelectiveActivationOffload

    class CountScans(dict):
        scanned = 0

        def items(self):
            self.scanned += len(self)
            return super().items()

    owner = SelectiveActivationOffload(min_bytes=0, max_bytes=65536, pin_memory=False, defer_layers=1)
    owner._shared_storages = CountScans()
    handles = [owner._pack_layered(torch.ones(8, requires_grad=True) * i) for i in range(64)]
    handles.clear()
    assert owner._shared_storages.scanned == 0
    assert not owner._shared_storages and not owner._pending_by_layer and not owner._storages_by_layer
    assert owner.reserved_bytes == 0


def test_moe_sieve_calibration_and_resume(monkeypatch):
    from mirai.core.training.calibration import expert_selection as selection
    from mirai.core.moe.calibration.selection import add_expert_selection_counts, select_hot_experts

    cfg = TrainingConfig.from_dict({
        "model": {"type": "magi2-preview"},
        "adapter": {"target_preset": "attn_router_routed_experts", "expert_selection": "moe_sieve",
                    "sieve_warmup_steps": 3, "expert_topk_fraction": .5},
        "memory": {"frozen_weight_quantization": "fp8"},
    })
    validate_training_runtime_config(cfg)
    pipe, module = _bare_magi_pipeline()
    pipe.set_adapter_config(cfg.adapter)
    assert pipe.requires_pre_optimizer_expert_selection()
    adapters = module._mirai_expert_lora
    before = sum(x.numel() for x in adapters.parameters())
    n = module.local_flatten_num_experts
    routes = torch.repeat_interleave(torch.arange(n), torch.tensor([100 // (1+i) for i in range(n)]))
    counts = selection.DeviceRoutingCounts()
    add_expert_selection_counts(counts, "layer", routes, n)
    assert torch.equal(counts["layer"], torch.bincount(routes))
    assert select_hot_experts(torch.tensor([2, 4, 2, 2]), .5) == [0, 1]
    calls = []

    def calibrate(batch, training):
        calls.append(batch)
        # Each router head uses local IDs. Equal counts across heads break ties by flat ID.
        local = routes[routes < module.num_experts]
        module._mirai_expert_selection_observer(local.view(1, -1, 1).expand(module.num_heads, -1, -1))

    monkeypatch.setattr(selection, "resolve_step_sampling_context", lambda session: None)
    monkeypatch.setattr(selection, "_build_training_batch_factory", lambda **kw: lambda i: i)
    session = SimpleNamespace(config=cfg, trainer=SimpleNamespace(pipeline=pipe, compute_loss=calibrate))
    report = selection.maybe_calibrate_expert_selection(session)
    assert calls == [0, 1, 2]
    assert selection.maybe_calibrate_expert_selection(session) is report
    pipe.prepare_compact_expert_lora()
    ids = tuple(i for i in range(n) if i % module.num_experts < module.num_experts // 2)
    for adapter in adapters.values():
        assert adapter.compact_expert_ids() == ids
        assert adapter.active_expert_mask.nonzero().flatten().tolist() == list(ids)
    assert sum(x.numel() for x in adapters.parameters() if x.requires_grad) == before // 2
    opt = torch.optim.AdamW(adapters.parameters())
    module._mirai_moe_kernel_backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"))
    inputs = torch.randn(32, 16, requires_grad=True)
    module(inputs).sum().backward()
    assert inputs.grad.isfinite().all()
    opt.step()
    assert sum(s["exp_avg"].numel() for s in opt.state.values()) == before // 2
    state = pipe.state_dict()
    restored, other = _bare_magi_pipeline()
    restored.set_adapter_config(cfg.adapter)
    restored.prepare_compact_expert_lora(state)
    restored.load_state_dict(state)
    resumed = torch.optim.AdamW(other._mirai_expert_lora.parameters())
    resumed.load_state_dict(opt.state_dict())
    for original, loaded in zip(opt.state.values(), resumed.state.values()):
        torch.testing.assert_close(original["exp_avg"], loaded["exp_avg"])
        torch.testing.assert_close(original["exp_avg_sq"], loaded["exp_avg_sq"])
    for key, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, state[key])


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_sieve_warmup_domain(value):
    with pytest.raises(ValueError, match="sieve_warmup_steps"):
        TrainingConfig.from_dict({"adapter": {"sieve_warmup_steps": value}})
