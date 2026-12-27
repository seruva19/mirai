"""Contracts for the opt-in MAGI native sampler graph."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def test_direct_paged_fp4_config_is_opt_in_and_requires_paged_pool() -> None:
    from mirai.config.schema import ConfigError, MemoryConfig

    assert MemoryConfig().unified_paged_vram_direct_fp4 is False
    with pytest.raises(ConfigError, match="must be a boolean"):
        MemoryConfig(unified_paged_vram_direct_fp4=1)
    with pytest.raises(ConfigError, match="requires unified_paged_vram_pool"):
        MemoryConfig(unified_paged_vram_direct_fp4=True)
    configured = MemoryConfig(
        unified_paged_vram_pool=True, unified_paged_vram_pool_gib=1,
        unified_paged_vram_direct_fp4=True,
    )
    assert configured.unified_paged_vram_direct_fp4 is True


@pytest.mark.parametrize(
    ("format", "native_layout"),
    (("nvfp4", False), ("nvfp4", True), ("mxfp4", True)),
)
def test_direct_paged_fp4_arena_omits_padded_gather_rows(format: str, native_layout: bool) -> None:
    from mirai.core.models.magi2_preview.packed_mlp_graph import (
        Magi2PackedPageBinding, _PackedField, _PackedLayout,
    )

    groups, rows, columns, page_bytes, spare_pages = 2, 64, 64, 256, 3
    width = 32 if format == "mxfp4" else 16
    blocks = (rows * columns + width - 1) // width
    fields = []
    for projection in ("W_gate", "W_up", "W_down"):
        shapes = ((groups, blocks, width // 2), (groups, blocks), (groups,))
        for suffix, shape, dtype in zip(
            ("codes", "scales", "global_scale"), shapes,
            (torch.uint8, torch.uint8, torch.float32), strict=True,
        ):
            count = 1
            for dimension in shape:
                count *= dimension
            size_bytes = count * (4 if dtype is torch.float32 else 1)
            fields.append(_PackedField(projection, f"{projection}_{suffix}", shape, dtype, size_bytes))
    layout = _PackedLayout(
        format, native_layout, "standard", groups,
        ((groups, rows, columns),) * 3, (torch.bfloat16,) * 3, tuple(fields),
    )

    gather_bytes = Magi2PackedPageBinding.required_arena_bytes(layout, page_bytes, spare_pages)
    direct_bytes = Magi2PackedPageBinding.required_arena_bytes(
        layout, page_bytes, spare_pages, direct_fp4=True,
    )
    field_pages = tuple((field.size_bytes + page_bytes - 1) // page_bytes for field in fields)
    padded_gather_pages = len(field_pages) * max(field_pages)
    assert gather_bytes - direct_bytes == padded_gather_pages * page_bytes
    assert direct_bytes == (
        sum(field_pages) + (padded_gather_pages * 8 + page_bytes - 1) // page_bytes + spare_pages
    ) * page_bytes


def test_direct_paged_fp4_rejects_required_sampler_graph_before_binding() -> None:
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.moe.runtime.specs import MoEOptimizationPolicy

    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._moe_optimization_policy = MoEOptimizationPolicy()
    pipeline._sampler_graph_mode = "required"
    with pytest.raises(ValueError, match="sequential staging"):
        pipeline.prepare_inference_paged_experts(
            device="cpu", arena_bytes=1, residency_bytes=1, direct_fp4=True,
        )
    assert getattr(pipeline, "_paged_expert_binding", None) is None


def test_sampler_graph_options_and_actual_attention_boundaries() -> None:
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewModelFamilyProvider
    from mirai.core.models.magi2_preview.sampler_graph import _Layout
    from mirai.vendors.magi2_preview.model.magi2_preview import VarlenHandler

    provider = Magi2PreviewModelFamilyProvider()
    assert provider.validate_family_params({}) == []
    assert provider.validate_family_params({"sampler_graph": "required"})
    assert provider.validate_family_params({"sampler_graph": "off", "sampler_graph_pinned_gib": 1})
    assert provider.validate_family_params({"sampler_graph": "required", "sampler_graph_pinned_gib": float("inf")})
    assert provider.validate_family_params({"sampler_graph": "required", "sampler_graph_pinned_gib": 1}) == []
    x = torch.zeros(6, 8)
    coords = torch.ones(6, 9)
    modalities = torch.zeros(6, dtype=torch.int32)
    offsets = torch.tensor([0, 3, 6], dtype=torch.int32)
    varlen = VarlenHandler(offsets, offsets.clone(), 4, 4)
    first = _Layout.from_packed((x, coords, modalities, varlen, None))
    varlen.cu_seqlens_k = torch.tensor([0, 2, 6], dtype=torch.int32)
    assert first != _Layout.from_packed((x, coords, modalities, varlen, None))
    assert first.q_offsets == (0, 3, 6) and first.k_offsets == (0, 3, 6)


def test_required_sampler_graph_rejects_non_native_modes() -> None:
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.models.magi2_preview.sampler_graph import Magi2SamplerGraph

    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._sampler_graph_mode = "required"
    args = dict(noise=None, context=None, context_null=None, denoise_steps=1,
                guidance_scale=1.0, generator=None)
    with pytest.raises(ValueError, match="batched CFG"):
        pipeline.sample_native_preview(**args, cfg_mode="paired")
    with pytest.raises(ValueError, match="batched CFG"):
        pipeline.sample_native_preview(**args, diffusion_cache=object())
    with pytest.raises(ValueError, match="native batched"):
        pipeline.forward(None, None, None)
    with pytest.raises(ValueError, match="RhymeFlow"):
        pipeline.sample_native_rhymeflow()
    pipeline.transformer = torch.nn.Identity()
    pipeline.data_proxy = object()
    with pytest.raises(ValueError, match="native proxy and paged expert binding"):
        Magi2SamplerGraph(pipeline, max_pinned_bytes=1)


def test_required_sampler_graph_composes_with_eager_refinement(monkeypatch) -> None:
    """The capture owner ends at the preview boundary; refinement stays eager."""
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.models.magi2_preview.refiner import Magi2RefineSettings

    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._sampler_graph_mode = "required"
    pipeline._refine_settings = None
    pipeline.preview_latent_geometry = lambda *, frame_count, height, width: (0, 2, 0)
    settings = Magi2RefineSettings(
        steps=1, cfg_scale=2.0, shift=3.0, height=64, width=64,
        noise_index=220, scheduler="unipc",
    )

    class _Assets:
        def has_weights(self) -> bool:
            return True

        def settings(self, **kwargs):
            assert kwargs["preview_height"] == 480
            assert kwargs["preview_width"] == 832
            return settings

    pipeline._refiner_assets = lambda: _Assets()
    resolved = pipeline.validate_refinement_request(
        {"steps": 1}, frames=17, height=480, width=832,
    )
    assert resolved == settings.as_request()
    assert pipeline._refine_settings is settings

    events = []

    class _Transformer(torch.nn.Module):
        def to(self, *args, **kwargs):
            events.append("base")
            return super().to(*args, **kwargs)

    pipeline.transformer = _Transformer()
    pipeline.release_inference_paged_experts = lambda: events.append("paged")
    pipeline._release_block_swap_binding = lambda: events.append("block-swap")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pipeline.release_base_transformer()
    assert events == ["paged", "block-swap", "base"]


def test_sampler_graph_pinned_budget_respects_host_floor(monkeypatch) -> None:
    import sys

    from mirai.core.models.magi2_preview import sampler_graph

    values = ((torch.zeros(8),),)
    monkeypatch.setattr(sampler_graph, "current_memory_safety_policy", lambda: SimpleNamespace(
        max_pinned_host_gib=1., minimum_system_memory_gib=0.))
    with pytest.raises(MemoryError, match="host budget"):
        sampler_graph._validate_host_budget(values, 31)
    monkeypatch.setattr(sampler_graph, "current_memory_safety_policy", lambda: SimpleNamespace(
        max_pinned_host_gib=1., minimum_system_memory_gib=1.))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(available=1024**3 + 31)))
    with pytest.raises(MemoryError, match="above the floor"):
        sampler_graph._validate_host_budget(values, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sampler_graph_matches_native_trajectory_and_drains_on_failure(monkeypatch) -> None:
    pytest.importorskip("triton")
    from mirai.core.inference.cfg_schedule import CfgSchedule
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEPlan, Magi2QuantizedGroupedMoEBackend, attach_grouped_moe_backend,
    )
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding
    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
    from mirai.core.models.magi2_preview.prepared_transformer_graph import Magi2PreparedTransformerGraph
    from mirai.core.models.magi2_preview.quantized_experts import quantize_magi2_experts_in_place
    from mirai.core.models.magi2_preview.refiner import Magi2RefineSettings
    from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
    from mirai.vendors.magi2_preview.common.magi2_config import DataProxyConfig, MHCConfig, ModelConfig, MoEConfig
    from mirai.vendors.magi2_preview.model import magi2_preview as native
    from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy

    monkeypatch.setenv("MAGI2_MHC_BACKEND", "torch")
    monkeypatch.setattr(native, "_HAS_MAGI2_FAST_ATTENTION", False)
    device = torch.device("cuda", torch.cuda.current_device())
    config = ModelConfig(
        num_layers=2, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=1,
        num_query_groups=1, video_in_channels=4, audio_in_channels=64, text_in_channels=12,
        mm_layers=[0, 1], mhc_config=MHCConfig(num_stream=2),
        moe_config=MoEConfig(moe_layers=[0, 1], num_heads=2, num_experts=3, top_k=2,
            expert_intermediate_size=64, shared_expert_intermediate_size=64,
            modality_specific_expert_intermediate_size=64),
    )
    torch.manual_seed(715)
    model = native.Transformer(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.06)
            parameter.requires_grad_(False)
    stores = tuple(quantize_magi2_experts_in_place(model, quant_format="int4").values())
    model.eval().to(device)
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = model
    pipeline.data_proxy = Magi2DataProxy(DataProxyConfig(time_channel_dim=8))
    pipeline.options = SimpleNamespace(audio_tokens=7)
    pipeline.runtime_config = SimpleNamespace(evaluation_config=SimpleNamespace(
        shift=3., use_cfg_trick=False, cfg_trick_start_frame=2, cfg_trick_value=1.5,
        use_dynamic_cfg=False, dynamic_cfg_start_t=800, dynamic_cfg_cutoff_value=2.,
        audio_txt_guidance_scale=3., use_ref_for_uncond=False, use_skimmed_cfg_linear=False,
        skimmed_cfg_scale=3., cfg_rescale=0.))
    pipeline._block_swap_manager = pipeline._expert_feature_cache = pipeline._moe_token_chunk_policy = None
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    eager = Magi2QuantizedGroupedMoEBackend(plan, fused_int4=True, persistent_packed=True)
    attach_grouped_moe_backend(model, eager)
    noise = torch.randn(4, 2, 2, 2, device=device)
    cond = torch.randn(1, 3, 12, device=device)
    uncond = torch.randn(1, 2, 12, device=device)

    def sample(cfg_schedule=None, steps=2):
        return pipeline.sample_native_preview(noise=noise, context=cond, context_null=uncond,
            denoise_steps=steps, guidance_scale=2., generator=torch.Generator(device=device).manual_seed(41),
            cfg_schedule=cfg_schedule)

    expected = sample()
    schedule = CfgSchedule(interval=(0.0, 1.0), uncond_reuse_stride=2)
    scheduled_expected = sample(schedule, steps=3)
    for store in stores:
        store.cpu()
    descriptions = tuple(Magi2PackedPageBinding._describe(store) for store in stores)
    host_bytes = sum(t.untyped_storage().nbytes() for _, fields in descriptions for t in fields)
    arena = Magi2PackedPageBinding.required_arena_bytes(descriptions[0][0], 256)
    planner = DeviceResidencyPlanner(arena)
    binding = Magi2PackedPageBinding(planner=planner, owner="sampler-contract", max_arena_bytes=arena,
                                     page_bytes=256, device=device)
    backend = Magi2QuantizedGroupedMoEBackend(plan, fused_int4=True, persistent_packed=True,
                                               paged_graph_provider=binding)
    attach_grouped_moe_backend(model, backend)
    pipeline._paged_expert_binding = binding
    pipeline._sampler_graph_mode = "required"
    pipeline._sampler_graph_pinned_bytes = host_bytes
    pipeline._refine_settings = Magi2RefineSettings(
        steps=1, cfg_scale=2.0, shift=3.0, height=64, width=64,
        noise_index=220, scheduler="unipc",
    )
    captures = []
    replays = []
    capture = Magi2PreparedTransformerGraph.capture
    replay = Magi2PreparedTransformerGraph.replay

    def observe_capture(graph, **kwargs):
        capture(graph, **kwargs)
        captures.append(tuple(graph._staging._staging._sequence))

    def observe_replay(graph, **kwargs):
        replays.append(graph)
        return replay(graph, **kwargs)

    monkeypatch.setattr(Magi2PreparedTransformerGraph, "capture", observe_capture)
    monkeypatch.setattr(Magi2PreparedTransformerGraph, "replay", observe_replay)
    try:
        actual = sample()
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.02)
        assert captures == [(0, 1)] and len(replays) == 2 and replays[0] is replays[1]
        assert planner.snapshot()["reserved_bytes"] == 0
        assert all(m._mirai_moe_kernel_backend is backend for m in model.modules()
                   if type(m) is native.CoreMultiHeadMoE)

        captures.clear()
        replays.clear()
        scheduled_actual = sample(schedule, steps=3)
        torch.testing.assert_close(scheduled_actual, scheduled_expected, rtol=0.03, atol=0.02)
        assert captures == [(0, 1), (0, 1)] and len(replays) == 3
        assert replays[0] is replays[2] and replays[0] is not replays[1]
        assert planner.snapshot()["reserved_bytes"] == 0
        assert all(m._mirai_moe_kernel_backend is backend for m in model.modules()
                   if type(m) is native.CoreMultiHeadMoE)

        original = Magi2DataProxy.process_input
        calls = 0
        def changed(proxy, model_input):
            nonlocal calls
            packed = original(proxy, model_input)
            calls += 1
            if calls == 2:
                packed[1][0, 0] += 1
            return packed
        monkeypatch.setattr(Magi2DataProxy, "process_input", changed)
        with pytest.raises(RuntimeError, match="layout changed"):
            sample()
        assert planner.snapshot()["reserved_bytes"] == 0
        assert all(m._mirai_moe_kernel_backend is backend for m in model.modules()
                   if type(m) is native.CoreMultiHeadMoE)
    finally:
        binding.close()


def test_sampler_step_checks_all_static_values_together(monkeypatch):
    from mirai.core.models.magi2_preview.sampler_graph import _CapturedLayout, _Layout, native

    x = torch.zeros(4, 2)
    offsets = torch.tensor([0, 4], dtype=torch.int32)
    packed = (x, x.clone(), torch.zeros(4), native.VarlenHandler(offsets, offsets.clone(), 4, 4), None)
    captured = _CapturedLayout(_Layout.from_packed(packed), packed[1].clone(), packed[2].clone(),
                               x.clone(), None, None, offsets.clone(), offsets.clone())
    reads = []
    original = torch.Tensor.__bool__

    def observe(value):
        reads.append(value)
        return original(value)

    monkeypatch.setattr(torch.Tensor, "__bool__", observe)
    monkeypatch.setattr(torch.Tensor, "cpu", lambda *_: pytest.fail("unexpected host copy"))
    step = captured.validate_step(packed)
    assert step.x is x and len(reads) == 1
    for field in (packed[1], packed[2], offsets, packed[3].cu_seqlens_k):
        field[0] += 1
        with pytest.raises(RuntimeError, match="layout changed"):
            captured.validate_step(packed)
        field[0] -= 1
