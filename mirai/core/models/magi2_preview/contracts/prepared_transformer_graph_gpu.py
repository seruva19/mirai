"""GPU contract for the fixed-layout native MAGI transformer graph."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_two_layer_prepared_transformer_graph_matches_eager(monkeypatch) -> None:
    pytest.importorskip("triton")
    from mirai.core.models.magi2_preview.grouped_moe import (
        Magi2GroupedMoEPlan, Magi2QuantizedGroupedMoEBackend, attach_grouped_moe_backend,
    )
    from mirai.core.models.magi2_preview.packed_mlp_graph import Magi2PackedPageBinding
    from mirai.core.models.magi2_preview.prepared_transformer_graph import Magi2PreparedTransformerGraph
    from mirai.core.models.magi2_preview.quantized_experts import quantize_magi2_experts_in_place
    from mirai.core.moe.runtime.graph_compatible_offload import SequentialGraphStaging
    from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
    from mirai.core.training.residency.unified_paged_pool import UnifiedPagedPool
    from mirai.vendors.magi2_preview.common.magi2_config import MHCConfig, ModelConfig, MoEConfig
    from mirai.vendors.magi2_preview.model import magi2_preview as native

    monkeypatch.setenv("MAGI2_MHC_BACKEND", "torch")
    monkeypatch.setattr(native, "_HAS_MAGI2_FAST_ATTENTION", False)
    torch.manual_seed(715)
    device = torch.device("cuda", torch.cuda.current_device())
    config = ModelConfig(
        num_layers=2, hidden_size=64, head_dim=16, num_heads_q=4, num_heads_kv=1,
        num_query_groups=1, video_in_channels=8, audio_in_channels=6, text_in_channels=7,
        mm_layers=[0, 1], mhc_config=MHCConfig(num_stream=2),
        moe_config=MoEConfig(
            moe_layers=[0, 1], num_heads=2, num_experts=3, top_k=2,
            expert_intermediate_size=64, shared_expert_intermediate_size=64,
            modality_specific_expert_intermediate_size=64,
        ),
    )
    model = native.Transformer(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.06)
            parameter.requires_grad_(False)
    stores = tuple(quantize_magi2_experts_in_place(model, quant_format="int4").values())
    model.eval().to(device)
    tokens = 6
    coords = torch.ones(tokens, 9, device=device)
    coords[:, 0] = torch.arange(tokens, device=device)
    modalities = torch.tensor([
        native.Modality.VIDEO, native.Modality.TEXT, native.Modality.TIME,
        native.Modality.AUDIO, native.Modality.VIDEO, native.Modality.TEXT,
    ], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, 3, 6], dtype=torch.int32, device=device)
    varlen = native.VarlenHandler(offsets, offsets.clone(), 3, 3)
    samples = (
        (torch.randn(tokens, 8, device=device), torch.randn(tokens, 2, device=device)),
        (torch.randn(tokens, 8, device=device), torch.randn(tokens, 2, device=device)),
    )
    x, time_values = (value.clone() for value in samples[0])
    owner = torch.cuda.Stream(device=device)
    owner.wait_stream(torch.cuda.current_stream(device))
    plan = Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm")
    eager_backend = Magi2QuantizedGroupedMoEBackend(
        plan, fused_int4=True, persistent_packed=True,
    )
    route_history = []
    original_route = native.CoreMultiHeadMoE._route

    def observe_routes(module, rows, *, observe=True):
        probabilities, indices = original_route(module, rows, observe=observe)
        route_history[-1].append(indices.clone())
        return probabilities, indices

    captured_routes = []

    def trace_captured_routes(module, rows, *, observe=True):
        probabilities, indices = original_route(module, rows, observe=observe)
        if torch.cuda.is_current_stream_capturing():
            captured_routes.append(indices.clone())
        return probabilities, indices

    graph = pool = None
    try:
        with torch.no_grad(), torch.cuda.stream(owner):
            attach_grouped_moe_backend(model, eager_backend)
            expected = []
            with monkeypatch.context() as tracking:
                tracking.setattr(native.CoreMultiHeadMoE, "_route", observe_routes)
                for sample, time_sample in samples:
                    route_history.append([])
                    expected.append(model(sample, coords, modalities, varlen, time_sample).clone())
            attach_grouped_moe_backend(model, None)
            assert len(route_history[0]) == len(route_history[1]) == 2
            assert any(not torch.equal(a, b) for a, b in zip(*route_history, strict=True))
            for store in stores:
                store.cpu()
            sources = tuple(Magi2PackedPageBinding._describe(store)[1] for store in stores)
            assert any(not torch.equal(a, b) for a, b in zip(*sources, strict=True))
            host_bytes = sum(value.numel() * value.element_size() for source in sources for value in source)
            logical_bytes = SequentialGraphStaging._layout(sources[0])[1]
            capacity = ((logical_bytes + 255) // 256) * 256
            planner = DeviceResidencyPlanner(capacity)
            pool = UnifiedPagedPool(planner=planner, owner="magi-transformer-contract",
                                    capacity_bytes=capacity, page_bytes=256, device=device)
            prepared = model._prepare_fixed_forward(x, coords, modalities, varlen, time_values)
            graph = Magi2PreparedTransformerGraph(
                model, prepared, x, time_values, pool=pool, stream=owner,
                source_epoch=9, max_pinned_bytes=host_bytes,
            )
            with monkeypatch.context() as tracking:
                tracking.setattr(native.CoreMultiHeadMoE, "_route", trace_captured_routes)
                graph.capture()
            assert len(captured_routes) == 2
            capture = graph._staging._staging._graph
            assert isinstance(capture, torch.cuda.CUDAGraph)
            assert graph._staging._staging._sequence == [0, 1]
            assert graph.host_bytes == host_bytes and graph.device_bytes == capacity
            actual, replay_routes = [], []
            for sample, time_sample in samples:
                x.copy_(sample)
                time_values.copy_(time_sample)
                actual.append(graph.replay(source_epoch=9))
                replay_routes.append([indices.clone() for indices in captured_routes])
                assert graph._staging._staging._graph is capture
            owner.synchronize()
            for observed, reference, observed_routes, reference_routes in zip(
                actual, expected, replay_routes, route_history, strict=True,
            ):
                torch.testing.assert_close(observed, reference, rtol=0.02, atol=0.01)
                for observed_ids, reference_ids in zip(observed_routes, reference_routes, strict=True):
                    torch.testing.assert_close(observed_ids, reference_ids, rtol=0, atol=0)
            assert not torch.equal(actual[0], actual[1])
            moe = model.block.layers[0].mlp.moe_mlp
            moe._mirai_expert_selection_observer = object()
            with pytest.raises(RuntimeError, match="extensions|hooks"):
                graph.replay(source_epoch=9)
            del moe._mirai_expert_selection_observer
            graph.x = x.clone()
            with pytest.raises(RuntimeError, match="changed"):
                graph.replay(source_epoch=9)
            graph.x = x
            fixed_varlen = prepared.topology.varlen
            q_offsets = fixed_varlen.q_offsets
            fixed_varlen.q_offsets = (0, tokens)
            with pytest.raises(RuntimeError, match="changed"):
                graph.replay(source_epoch=9)
            fixed_varlen.q_offsets = q_offsets
            with pytest.raises(ValueError, match="epoch"):
                graph.replay(source_epoch=10)
            sources[0][0].add_(1)
            with pytest.raises(RuntimeError, match="changed"):
                graph.replay(source_epoch=9)
    finally:
        if graph is not None:
            graph.close()
        if pool is not None:
            pool.close()
