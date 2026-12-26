"""Contracts for the MAGI-2 native SAGE training runtime."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from mirai.config.schema import TrainingConfig
from mirai.core.models.magi2_preview.sage_runtime import Magi2SageRuntime
from mirai.core.training.strategies.base import TrainingInputs


def _config():
    return TrainingConfig.from_dict({
        "training": {"seed": 31, "gradient_checkpointing": "off", "policy_options": {
            "sage_cfg_alignment": {"enabled": True, "weight": .1, "split_factor": 64},
        }},
    })


@pytest.mark.parametrize("failed_branch", ["conditional", "unconditional"])
def test_failed_branch_preserves_the_conditional_rng_and_proxy_state(monkeypatch, failed_branch):
    pipeline = SimpleNamespace(
        _audio_noise_generator=torch.Generator().manual_seed(192),
        data_proxy=SimpleNamespace(_saved_data={"branch": "before"}),
        _last_audio_prediction=None,
        _last_diagnostics={},
    )
    runtime = Magi2SageRuntime(pipeline, config=_config(), split_factor=64, epsilon=1e-12)
    inputs = TrainingInputs(torch.ones(1, 48, 1, 1, 1), torch.ones(1), None, None,
                            {"t5": torch.ones(1, 1, 5120)})
    monkeypatch.setattr(runtime, "_validate_runtime", lambda _inputs: (("layer", object()),))

    @contextmanager
    def capture(_layers, _batch_size):
        yield {}

    monkeypatch.setattr(runtime, "_capture", capture)
    proxy_objects = []

    def forward(value):
        branch = "conditional" if "t5" in value.text_embeds else "unconditional"
        torch.rand(3)
        audio = torch.randn(4, generator=pipeline._audio_noise_generator)
        pipeline.data_proxy._saved_data = {"branch": branch}
        proxy_objects.append((branch, pipeline.data_proxy._saved_data))
        pipeline._last_audio_prediction = audio
        pipeline._last_diagnostics = {"branch": branch}
        if branch == failed_branch:
            raise RuntimeError(branch)
        return torch.zeros(1)

    initial_cpu = torch.get_rng_state()
    initial_audio = pipeline._audio_noise_generator.get_state()
    try:
        forward(inputs)
    except RuntimeError:
        pass
    expected_cpu = torch.get_rng_state()
    expected_audio = pipeline._audio_noise_generator.get_state()
    expected_prediction = pipeline._last_audio_prediction.clone()
    expected_proxy = dict(pipeline.data_proxy._saved_data)
    expected_diagnostics = dict(pipeline._last_diagnostics)

    torch.set_rng_state(initial_cpu)
    pipeline._audio_noise_generator.set_state(initial_audio)
    pipeline.data_proxy._saved_data = {"branch": "before"}
    pipeline._last_audio_prediction = None
    pipeline._last_diagnostics = {}
    with pytest.raises(RuntimeError, match=failed_branch):
        runtime.predict(inputs, forward)
    assert torch.equal(torch.get_rng_state(), expected_cpu)
    assert torch.equal(pipeline._audio_noise_generator.get_state(), expected_audio)
    torch.testing.assert_close(pipeline._last_audio_prediction, expected_prediction)
    assert pipeline.data_proxy._saved_data == expected_proxy
    assert pipeline.data_proxy._saved_data is [value for branch, value in proxy_objects if branch == "conditional"][-1]
    assert pipeline._last_diagnostics == expected_diagnostics
    assert not runtime._running


def test_runtime_checkpoint_preserves_audio_and_projection_generators():
    first_pipeline = SimpleNamespace(_audio_noise_generator=torch.Generator().manual_seed(9))
    second_pipeline = SimpleNamespace(_audio_noise_generator=torch.Generator().manual_seed(11))
    first = Magi2SageRuntime(first_pipeline, config=_config(), split_factor=64, epsilon=1e-12)
    second = Magi2SageRuntime(second_pipeline, config=_config(), split_factor=64, epsilon=1e-12)
    torch.rand(3, generator=first._projection_generator)
    torch.rand(4, generator=first_pipeline._audio_noise_generator)
    second.load_state_dict(first.state_dict())
    assert torch.equal(torch.rand(5, generator=first._projection_generator),
                       torch.rand(5, generator=second._projection_generator))
    assert torch.equal(torch.rand(5, generator=first_pipeline._audio_noise_generator),
                       torch.rand(5, generator=second_pipeline._audio_noise_generator))
    with pytest.raises(ValueError, match="checkpoint"):
        second.load_state_dict({})


def test_routed_expert_lora_rejects_dense_execution():
    config = _config()
    config.adapter.target_preset = "attn_router_routed_experts"
    with pytest.raises(ValueError, match="FP8, NF4"):
        Magi2SageRuntime(object(), config=config, split_factor=64, epsilon=1e-12)


def _packed_fixture(device="cpu", quant_format="fp8", *, moe_layers=(1,)):
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEPlan, Magi2QuantizedGroupedMoEBackend, attach_grouped_moe_backend,
    )
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.models.magi2_preview.quantized_experts import quantize_magi2_experts_in_place
    from mirai.vendors.magi2_preview.common.magi2_config import DataProxyConfig, MHCConfig, ModelConfig, MoEConfig
    from mirai.vendors.magi2_preview.model import magi2_preview as native
    from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy

    architecture = ModelConfig(
        num_layers=2, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=1,
        num_query_groups=1, video_in_channels=48, audio_in_channels=64, text_in_channels=5120,
        mm_layers=[0, 1], mhc_config=MHCConfig(num_stream=2),
        moe_config=MoEConfig(
            moe_layers=list(moe_layers), num_heads=2, num_experts=3, top_k=2,
            expert_intermediate_size=64, shared_expert_intermediate_size=64,
            modality_specific_expert_intermediate_size=64,
        ),
    )
    model = native.Transformer(architecture)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=.03)
            parameter.requires_grad_(False)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = model
    pipeline.data_proxy = Magi2DataProxy(DataProxyConfig(time_channel_dim=0))
    pipeline.options = SimpleNamespace(audio_tokens=3)
    pipeline._expert_stores = quantize_magi2_experts_in_place(model, quant_format=quant_format)
    pipeline._packed_companion_linears = ()
    pipeline._expert_working_set = SimpleNamespace(fraction=1.0)
    pipeline._audio_noise_generator = torch.Generator().manual_seed(153)
    pipeline._lora_scale = 1.0
    pipeline._last_audio_prediction = None
    pipeline._last_diagnostics = {}
    pipeline._routing_collapse = None
    config = _config()
    config.adapter.target_preset = "attn_router_routed_experts"
    config.adapter.rank = 2
    config.adapter.alpha = 2.0
    config.memory.frozen_weight_quantization = quant_format
    config.memory.quantize_experts_on_load = True
    config.memory.moe_gemm_backend = "bmm"
    pipeline.set_adapter_config(config.adapter)
    backend = Magi2QuantizedGroupedMoEBackend(Magi2GroupedMoEPlan("bmm", "bmm"))
    attach_grouped_moe_backend(model, backend)
    model.to(device).train()
    latent = torch.randn(1, 48, 1, 2, 2, device=device)
    inputs = TrainingInputs(latent, torch.full((1,), .5, device=device), latent, latent,
                            {"t5": torch.randn(1, 3, 5120, device=device)})
    runtime = Magi2SageRuntime(pipeline, config=config, split_factor=64, epsilon=1e-12)
    return pipeline, runtime, inputs, backend


@pytest.mark.parametrize("field,value", [
    ("moe_gemm_backend", "auto"), ("moe_kernel_backend", "torch"),
    ("moe_routed_gemm", "auto"), ("expert_weight_access", "chunked_dequant"),
    ("microbatch_weight_cache", True), ("packed_bitplane_streaming", True),
    ("router_quantization", "int8_per_channel"), ("quantize_experts_on_load", False),
])
def test_packed_config_rejects_unsupported_execution(field, value):
    config = _config()
    config.adapter.target_preset = "attn_router_routed_experts"
    config.memory.frozen_weight_quantization = "fp8"
    config.memory.quantize_experts_on_load = True
    config.memory.moe_gemm_backend = "bmm"
    setattr(config.memory, field, value)
    with pytest.raises(ValueError, match="FP8, NF4"):
        Magi2SageRuntime(object(), config=config, split_factor=64, epsilon=1e-12)


def test_packed_config_rejects_disk_streamed_artifact():
    config = _config()
    config.adapter.target_preset = "attn_router_routed_experts"
    config.memory.frozen_weight_quantization = "fp8"
    config.memory.frozen_weight_packed_state_path = "packed"
    config.memory.packed_state_preload = "off"
    config.memory.moe_gemm_backend = "bmm"
    with pytest.raises(ValueError, match="FP8, NF4"):
        Magi2SageRuntime(object(), config=config, split_factor=64, epsilon=1e-12)


@pytest.mark.parametrize("owner,field,value", [
    ("adapter", "expert_selection", "routing_topk"),
    ("adapter", "rank_schedule_end", 10),
    ("adapter", "timestep_rank_schedule", "tlora"),
    ("adapter", "use_lora_fa", True),
    ("adapter", "condenser_rank", 2),
    ("params", "moe_dynamic_topk_min", 1),
    ("params", "moe_progressive_sparsification_transition_step", 1),
])
def test_packed_config_rejects_changing_adapter_and_routing_policies(owner, field, value):
    config = _config()
    config.adapter.target_preset = "attn_router_routed_experts"
    config.memory.frozen_weight_quantization = "fp8"
    config.memory.quantize_experts_on_load = True
    config.memory.moe_gemm_backend = "bmm"
    target = config.adapter if owner == "adapter" else config.model.params
    setattr(target, field, value)
    with pytest.raises(ValueError, match="fixed routing"):
        Magi2SageRuntime(object(), config=config, split_factor=64, epsilon=1e-12)


def test_disabled_sage_does_not_enter_packed_runtime():
    from mirai.core.training.policies.sage_cfg_alignment import build_sage_cfg_alignment_policy
    from mirai.core.training.training_policy import TrainingPolicySet

    pipeline, runtime, inputs, backend = _packed_fixture()
    runtime.config.training.policy_options = {}
    before = {(name, key): value.clone() for name, store in pipeline._expert_stores.items()
              for key, value in store.named_buffers()}
    rng = torch.get_rng_state()
    audio = pipeline._audio_noise_generator.get_state()
    projection = runtime._projection_generator.get_state()
    calls = []
    result = object()
    assert build_sage_cfg_alignment_policy(runtime.config) is None
    assert TrainingPolicySet().predict(pipeline=pipeline, inputs=inputs, training=True,
                                       predict=lambda value: calls.append(value) or result) is result
    assert calls == [inputs] and not backend._resolved
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(pipeline._audio_noise_generator.get_state(), audio)
    assert torch.equal(runtime._projection_generator.get_state(), projection)
    for name, store in pipeline._expert_stores.items():
        for key, value in store.named_buffers():
            assert torch.equal(value, before[name, key])


@pytest.mark.parametrize("unsafe", [
    "missing_store", "stream", "format", "access", "graph_cache", "backend", "autograd",
    "selection", "mask", "compact", "frozen_factor", "rank_scale", "observer", "route", "stale_alpha",
])
def test_packed_runtime_allows_only_static_resident_expert_lora(unsafe):
    pipeline, runtime, inputs, backend = _packed_fixture()
    layers = runtime._validate_runtime(inputs)
    module = layers[0][1].moe_mlp
    store = next(iter(pipeline._expert_stores.values()))
    adapter = module._mirai_expert_lora["W_gate"]
    if unsafe == "missing_store":
        pipeline._expert_stores.clear()
    elif unsafe == "stream":
        store._packed_range_reader = object()
    elif unsafe == "format":
        store.quant_format = "int4"
    elif unsafe == "access":
        store.expert_weight_access = "active_group_dequant"
    elif unsafe == "graph_cache":
        backend._packed_graph_cache = object()
    elif unsafe == "backend":
        module._mirai_moe_kernel_backend = object()
    elif unsafe == "autograd":
        backend.expert_autograd = "segmented_recompute"
    elif unsafe == "selection":
        adapter._expert_selection_active = True
    elif unsafe == "mask":
        adapter.active_expert_mask[0] = 0
    elif unsafe == "compact":
        adapter._expert_rows = {0: 0}
    elif unsafe == "frozen_factor":
        adapter.lora_a.requires_grad_(False)
    elif unsafe == "rank_scale":
        adapter._rank_schedule_scale = .5
    elif unsafe == "observer":
        adapter._activation_calibration_observer = (object(),)
    elif unsafe == "route":
        module._mirai_router_candidates = torch.zeros(2, 1, dtype=torch.long)
    else:
        adapter._alpha_value = -1.
    with pytest.raises(ValueError):
        runtime._validate_runtime(inputs)


@pytest.mark.parametrize("unsupported", ["route", "cache", "dropout", "mask", "time_token", "extra"])
def test_native_runtime_rejects_mutable_and_unsupported_execution(unsupported):
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.vendors.magi2_preview.common.magi2_config import DataProxyConfig, MHCConfig, ModelConfig, MoEConfig
    from mirai.vendors.magi2_preview.model import magi2_preview as native
    from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy

    architecture = ModelConfig(
        num_layers=1, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=1,
        num_query_groups=1, video_in_channels=48, audio_in_channels=64, text_in_channels=5120,
        mm_layers=[0], mhc_config=MHCConfig(num_stream=2),
        moe_config=MoEConfig(
            moe_layers=[0], num_heads=2, num_experts=3, top_k=2,
            expert_intermediate_size=64, shared_expert_intermediate_size=64,
            modality_specific_expert_intermediate_size=64,
        ),
    )
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = native.Transformer(architecture).train()
    pipeline.data_proxy = Magi2DataProxy(DataProxyConfig(time_channel_dim=0))
    pipeline._expert_working_set = SimpleNamespace(fraction=1.0)
    pipeline._adapter_configured = True
    runtime = Magi2SageRuntime(pipeline, config=_config(), split_factor=64, epsilon=1e-12)
    latent = torch.ones(1, 48, 1, 1, 1)
    inputs = TrainingInputs(latent, torch.ones(1), latent, latent, {"t5": torch.ones(1, 1, 5120)})
    assert runtime._validate_runtime(inputs)
    if unsupported == "route":
        pipeline.transformer.block.layers[0].mlp.moe_mlp._mirai_router_candidates = torch.zeros(2, 1, dtype=torch.long)
    elif unsupported == "cache":
        pipeline._expert_feature_cache = object()
    elif unsupported == "dropout":
        pipeline.transformer.add_module("stochastic_probe", torch.nn.Dropout(.1))
    elif unsupported == "mask":
        inputs.loss_mask = torch.ones(1)
    elif unsupported == "time_token":
        pipeline.data_proxy.config.add_time_token = True
    else:
        inputs.extra_forward_kwargs = {"reference": torch.ones(1)}
    with pytest.raises(ValueError):
        runtime._validate_runtime(inputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_policy_pairs_media_and_preserves_conditional_rng(monkeypatch):
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.training.policies.sage_cfg_alignment import build_sage_cfg_alignment_policy
    from mirai.core.training.training_policy import PredictionContext
    from mirai.vendors.magi2_preview.common.magi2_config import DataProxyConfig, MHCConfig, ModelConfig, MoEConfig
    from mirai.vendors.magi2_preview.model import magi2_preview as native
    from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy

    monkeypatch.setenv("MAGI2_MHC_BACKEND", "torch")
    monkeypatch.setattr(native, "_HAS_MAGI2_FAST_ATTENTION", False)
    device = torch.device("cuda", torch.cuda.current_device())
    architecture = ModelConfig(
        num_layers=2, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=1,
        num_query_groups=1, video_in_channels=48, audio_in_channels=64, text_in_channels=5120,
        mm_layers=[0, 1], mhc_config=MHCConfig(num_stream=2),
        moe_config=MoEConfig(
            moe_layers=[1], num_heads=2, num_experts=3, top_k=2,
            expert_intermediate_size=64, shared_expert_intermediate_size=64,
            modality_specific_expert_intermediate_size=64,
        ),
    )
    model = native.Transformer(architecture)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=.03)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = model
    pipeline.data_proxy = Magi2DataProxy(DataProxyConfig(time_channel_dim=0))
    pipeline.options = SimpleNamespace(audio_tokens=3)
    pipeline._expert_stores = {}
    pipeline._packed_companion_linears = {}
    pipeline._expert_working_set = SimpleNamespace(fraction=1.0)
    pipeline._audio_noise_generator = torch.Generator().manual_seed(153)
    pipeline._lora_scale = 1.0
    pipeline._last_audio_prediction = None
    pipeline._last_diagnostics = {}
    pipeline._routing_collapse = None
    pipeline.set_adapter_config(SimpleNamespace(type="lora", target_preset="attn_only", rank=2, alpha=2.))
    model.to(device).train()
    policy = build_sage_cfg_alignment_policy(_config())
    policy.configure_pipeline(pipeline)
    policy.before_forward(pipeline, {}, training=True)
    latent = torch.randn(1, 48, 1, 2, 2, device=device)
    inputs = TrainingInputs(latent, torch.full((1,), .5, device=device), latent, latent,
                            {"t5": torch.randn(1, 3, 5120, device=device)})
    observed = []
    original = Magi2DataProxy.process_input

    def record(proxy, item):
        observed.append((item.audio_x_t.clone(), int(item.txt_feat.shape[1]),
                         torch.rand((), device=device).clone(), torch.rand(()).clone()))
        return original(proxy, item)

    monkeypatch.setattr(Magi2DataProxy, "process_input", record)

    def forward(value):
        return pipeline(value.noisy_latents, value.timestep, value.text_embeds, **value.extra_forward_kwargs)

    cpu_before = torch.get_rng_state()
    cuda_before = torch.cuda.get_rng_state(device)
    audio_before = pipeline._audio_noise_generator.get_state()
    baseline = forward(inputs)
    expected_cpu = torch.get_rng_state()
    expected_cuda = torch.cuda.get_rng_state(device)
    expected_audio = pipeline._audio_noise_generator.get_state()
    baseline_audio = pipeline._last_audio_prediction.clone()
    torch.set_rng_state(cpu_before)
    torch.cuda.set_rng_state(cuda_before, device)
    pipeline._audio_noise_generator.set_state(audio_before)
    prediction = policy.predict(pipeline=pipeline, inputs=inputs, predict=forward, training=True)
    assert [entry[1] for entry in observed] == [3, 3, 0]
    for entry in observed[1:]:
        for i in (0, 2, 3):
            torch.testing.assert_close(entry[i], observed[0][i])
    torch.testing.assert_close(prediction, baseline)
    torch.testing.assert_close(pipeline._last_audio_prediction, baseline_audio)
    assert torch.equal(torch.get_rng_state(), expected_cpu)
    assert torch.equal(torch.cuda.get_rng_state(device), expected_cuda)
    assert torch.equal(pipeline._audio_noise_generator.get_state(), expected_audio)
    loss = policy.prediction_auxiliary_losses(PredictionContext({}, inputs, prediction, True))["sage_cfg_alignment"]
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [parameter.grad for parameter in pipeline.get_trainable_parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) for gradient in gradients)


@pytest.mark.parametrize("checkpoint", ["standard", "on"])
def test_magi2_policy_accepts_checkpointed_layer_pingpong(checkpoint):
    from mirai.core.training.policies.sage_cfg_alignment import build_sage_cfg_alignment_policy

    config = _config()
    config.model.type = "magi2-preview"
    config.training.gradient_checkpointing = checkpoint
    config.memory.weight_residency_strategy = "layer_pingpong"
    assert build_sage_cfg_alignment_policy(config) is not None


@pytest.mark.parametrize("fmt", ["nvfp4", "nf4"])
@pytest.mark.parametrize("aux_only", [False, True])
def test_packed_sage_checkpoint_and_pingpong_parity(fmt, aux_only, monkeypatch):
    from mirai.core.models.compressed_weights.packed.layer_residency import LayerLayout, PackedLayerPingPongResidency
    from mirai.core.models.magi2_preview.layer_pingpong import install_layer_schedule
    from mirai.core.models.magi2_preview import sage_runtime

    if fmt == "nf4":
        if not torch.cuda.is_available():
            pytest.skip("NF4 packing requires CUDA")
        pytest.importorskip("bitsandbytes")
    torch.manual_seed(7)
    pipeline, runtime, inputs, _ = _packed_fixture(quant_format=fmt, moe_layers=(0, 1))
    state = runtime.state_dict()
    model = pipeline.transformer
    captures = []
    original = sage_runtime.Magi2SagePackedWrite

    def record(*args):
        captures.append(args[0].detach())
        return original(*args)

    monkeypatch.setattr(sage_runtime, "Magi2SagePackedWrite", record)

    def run():
        captures.clear()
        runtime.load_state_dict(state)
        model.zero_grad(set_to_none=True)
        prediction, loss = runtime.predict(inputs, lambda v: pipeline(v.noisy_latents, v.timestep, v.text_embeds))
        assert torch.isfinite(loss)
        (loss if aux_only else loss + prediction.float().square().mean()).backward()
        assert len(captures) == 2 * len(pipeline._expert_stores)
        grads = {k: v.grad.clone() for k, v in model.named_parameters() if v.grad is not None}
        assert all(g.isfinite().all() for g in grads.values())
        assert any(g.count_nonzero() for k, g in grads.items() if "expert_lora" in k)
        return prediction.detach(), loss.detach(), grads, list(captures)

    baseline = run()
    pipeline.set_gradient_checkpointing(True)
    torch.testing.assert_close(run(), baseline, rtol=0, atol=0)
    store = next(iter(pipeline._expert_stores.values()))
    tensors = dict(store.named_buffers())
    residency = PackedLayerPingPongResidency(LayerLayout.from_tensors(tensors), "cpu")
    dynamic = {}
    for index, store in enumerate(pipeline._expert_stores.values()):
        residency.register_layer(index, dict(store.named_buffers()))
        store.bind_layer_residency(residency, index)
        dynamic[model.block.layers[index].mlp.moe_mlp] = index
    install_layer_schedule(model, residency, dynamic)
    runtime.config.memory.weight_residency_strategy = "layer_pingpong"
    for enabled in (False, True):
        pipeline.set_gradient_checkpointing(enabled)
        torch.testing.assert_close(run(), baseline, rtol=0, atol=0)
        assert residency.active is None
