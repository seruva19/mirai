"""CPU contracts for layer-wise microbatch gradient accumulation."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Any, Iterator
from unittest import mock

import pytest
import torch
from torch import nn

from mirai.config.schema import TrainingConfig
from mirai.core.training.runtime.execution import accumulate_training_gradients
from mirai.core.training.runtime.layerwise_microbatch import (
    LayerwiseBoundaryStore,
    LayerwiseMicrobatchConfig,
    RoutingRecord,
    execute_layerwise_microbatches,
)


@dataclass
class SyntheticCondition:
    cond: torch.Tensor


@dataclass
class SyntheticLossResult:
    loss: torch.Tensor
    loss_pre_accum: torch.Tensor
    diagnostics: dict[str, Any]


class SyntheticBlock(nn.Module):
    def __init__(self, dim: int, rank: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dim), requires_grad=False)
        self.lora_a = nn.Parameter(torch.empty(rank, dim))
        self.lora_b = nn.Parameter(torch.empty(dim, rank))


class SyntheticLayerwiseModel(nn.Module):
    def __init__(self, *, num_layers: int = 4, dim: int = 16, rank: int = 2, stochastic: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.stochastic = stochastic
        self.prologue_weight = nn.Parameter(torch.empty(dim, dim))
        self.cond_scale = nn.Parameter(torch.empty(dim))
        self.blocks = nn.ModuleList(SyntheticBlock(dim, rank) for _ in range(num_layers))
        self.head_weight = nn.Parameter(torch.empty(dim, dim))
        self.reset_deterministic_parameters()

    def reset_deterministic_parameters(self) -> None:
        with torch.no_grad():
            for index, parameter in enumerate(self.parameters()):
                if parameter.ndim == 0:
                    continue
                parameter.normal_(mean=0.0, std=0.02, generator=torch.Generator().manual_seed(1000 + index))

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def prologue(self, batch: dict[str, Any]) -> tuple[torch.Tensor, SyntheticCondition]:
        hidden = batch["x"].float() @ self.prologue_weight.float().T
        cond = batch["cond"].float() * self.cond_scale.float()
        return hidden, SyntheticCondition(cond=cond)

    def forward_block(self, layer_idx: int, hidden: torch.Tensor, condition: SyntheticCondition) -> torch.Tensor:
        block = self.blocks[layer_idx]
        base = hidden @ block.weight.float().T
        lora = (hidden @ block.lora_a.float().T) @ block.lora_b.float().T
        noise = torch.randn_like(hidden) * 0.01 if self.stochastic else 0.0
        return hidden + 0.125 * torch.tanh(base + lora + condition.cond + noise)

    def epilogue_loss(
        self,
        hidden: torch.Tensor,
        condition: SyntheticCondition,
        batch: dict[str, Any],
        *,
        grad_accum: int,
    ) -> SyntheticLossResult:
        prediction = hidden @ self.head_weight.float().T + condition.cond
        pre_accum = (prediction - batch["target"].float()).square().mean()
        return SyntheticLossResult(
            loss=pre_accum / int(grad_accum),
            loss_pre_accum=pre_accum.detach(),
            diagnostics={},
        )

    def sequential_forward_loss(self, batch: dict[str, Any], *, grad_accum: int) -> torch.Tensor:
        hidden, condition = self.prologue(batch)
        for layer_idx in range(len(self.blocks)):
            hidden = self.forward_block(layer_idx, hidden, condition)
        return self.epilogue_loss(hidden, condition, batch, grad_accum=grad_accum).loss


class SyntheticLayerwiseAdapter:
    def __init__(self, model: SyntheticLayerwiseModel, *, mutate_input: bool = False, fail_replay: bool = False) -> None:
        self.model = model
        self.mutate_input = mutate_input
        self.fail_replay = fail_replay
        self.entries: list[int] = []
        self.exits: list[int] = []
        self.release_count = 0
        self.prologue_device = torch.device("cpu")

    def num_layers(self) -> int:
        return len(self.model.blocks)

    def has_trainable_prologue(self) -> bool:
        return True

    def prologue(self, batch: dict[str, Any], *, requires_grad: bool) -> tuple[torch.Tensor, SyntheticCondition]:
        _ = requires_grad
        return self.model.prologue(batch)

    def forward_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        cond_state: SyntheticCondition,
        *,
        record_routing: bool = False,
        replay_routing: RoutingRecord | None = None,
    ) -> tuple[torch.Tensor, RoutingRecord | None]:
        if self.fail_replay and not record_routing and replay_routing is not None and layer_idx == self.num_layers() - 1:
            raise RuntimeError("synthetic replay failure")
        if self.mutate_input and record_routing:
            hidden.add_(0.01)
        output = self.model.forward_block(layer_idx, hidden, cond_state)
        if not record_routing:
            return output, None
        return output, RoutingRecord(layer_idx=layer_idx, microbatch_idx=0)

    def epilogue_and_loss(
        self,
        hidden_last: torch.Tensor,
        cond_state: SyntheticCondition,
        batch: dict[str, Any],
        *,
        grad_accum: int,
    ) -> SyntheticLossResult:
        return self.model.epilogue_loss(hidden_last, cond_state, batch, grad_accum=grad_accum)

    def grad_cond_tensors(self, condition: SyntheticCondition) -> list[torch.Tensor]:
        return [condition.cond]

    @contextmanager
    def enter_layer_residency(self, layer_idx: int, active_experts: frozenset[int] | None = None) -> Iterator[None]:
        _ = active_experts
        self.entries.append(int(layer_idx))
        try:
            yield
        finally:
            self.exits.append(int(layer_idx))

    def prefetch_layer(self, layer_idx: int, active_experts: frozenset[int] | None = None) -> None:
        _ = layer_idx, active_experts

    def release_step_leases(self) -> None:
        self.release_count += 1


def make_batches(count: int, *, dim: int = 16, nonfinite_index: int | None = None) -> list[dict[str, torch.Tensor]]:
    batches = []
    for index in range(count):
        generator = torch.Generator().manual_seed(200 + index)
        batches.append(
            {
                "x": torch.randn(5, dim, generator=generator),
                "cond": torch.randn(dim, generator=generator),
                "target": torch.randn(5, dim, generator=generator),
                "nonfinite": torch.tensor(float(index == nonfinite_index)),
            }
        )
    return batches


def zero_grads(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.grad = None


def run_layerwise(
    model: SyntheticLayerwiseModel,
    batches: list[dict[str, torch.Tensor]],
    *,
    window: int,
    codec: str = "bf16",
    tail_layers: int = 0,
    rng_mode: str = "strict_rng_free",
    adapter: SyntheticLayerwiseAdapter | None = None,
    budget_gib: float = 0.0,
):
    adapter = adapter or SyntheticLayerwiseAdapter(model)
    params = model.trainable_parameters()
    result = execute_layerwise_microbatches(
        adapter=adapter,
        grad_accum=len(batches),
        build_batch=lambda index: batches[index],
        params=params,
        config=LayerwiseMicrobatchConfig(
            window=window,
            boundary_codec=codec,
            boundary_budget_gib=budget_gib,
            vram_tail_layers=tail_layers,
            rng_mode=rng_mode,
        ),
    )
    return adapter, result


def run_sequential(model: SyntheticLayerwiseModel, batches: list[dict[str, torch.Tensor]]) -> None:
    for batch in batches:
        model.sequential_forward_loss(batch, grad_accum=len(batches)).backward()


def assert_parameter_gradients_equal(reference: nn.Module, candidate: nn.Module) -> None:
    reference_grads = {
        name: parameter.grad for name, parameter in reference.named_parameters() if parameter.requires_grad
    }
    candidate_grads = {
        name: parameter.grad for name, parameter in candidate.named_parameters() if parameter.requires_grad
    }
    assert reference_grads.keys() == candidate_grads.keys()
    mismatched = [
        name
        for name, reference in reference_grads.items()
        if reference is None or candidate_grads[name] is None or not torch.equal(reference, candidate_grads[name])
    ]
    assert not mismatched, mismatched


def make_model_pair(**kwargs: Any) -> tuple[SyntheticLayerwiseModel, SyntheticLayerwiseModel]:
    torch.manual_seed(73)
    reference = SyntheticLayerwiseModel(**kwargs)
    candidate = deepcopy(reference)
    return reference, candidate


def optimizer_step(model: nn.Module, optimizer: torch.optim.AdamW, accumulate) -> None:
    optimizer.zero_grad(set_to_none=True)
    accumulate()
    optimizer.step()


@pytest.mark.parametrize("window", [1, 2, 4])
def test_synthetic_layerwise_matches_sequential_gradients_and_optimizer_roundtrip(window: int) -> None:
    reference, candidate = make_model_pair()
    batches = make_batches(4)

    zero_grads(reference)
    zero_grads(candidate)
    run_sequential(reference, batches)
    adapter, (metrics_result, non_finite, metrics) = run_layerwise(candidate, batches, window=window)
    assert not non_finite
    assert metrics.windows == math.ceil(4 / window)
    assert metrics.layer_residency_entries == 2 * 4 * math.ceil(4 / window)
    assert adapter.entries == adapter.exits
    assert len(adapter.entries) == metrics.layer_residency_entries
    assert metrics_result["diagnostics"]["layerwise_layer_residency_entries"] == metrics.layer_residency_entries
    assert_parameter_gradients_equal(reference, candidate)

    reference_optimizer = torch.optim.AdamW(reference.trainable_parameters(), lr=0.01)
    candidate_optimizer = torch.optim.AdamW(candidate.trainable_parameters(), lr=0.01)
    zero_grads(reference)
    zero_grads(candidate)
    for _step in range(2):
        optimizer_step(reference, reference_optimizer, lambda: run_sequential(reference, batches))
        optimizer_step(
            candidate,
            candidate_optimizer,
            lambda: run_layerwise(candidate, batches, window=window),
        )
    for (reference_name, reference_value), (candidate_name, candidate_value) in zip(
        reference.state_dict().items(), candidate.state_dict().items()
    ):
        assert reference_name == candidate_name
        assert torch.equal(reference_value, candidate_value), reference_name

    reference_state = deepcopy(reference.state_dict())
    reference_optimizer_state = deepcopy(reference_optimizer.state_dict())
    candidate_state = deepcopy(candidate.state_dict())
    candidate_optimizer_state = deepcopy(candidate_optimizer.state_dict())
    restored_reference, restored_candidate = make_model_pair()
    restored_reference.load_state_dict(reference_state)
    restored_candidate.load_state_dict(candidate_state)
    restored_reference_optimizer = torch.optim.AdamW(restored_reference.trainable_parameters(), lr=0.01)
    restored_candidate_optimizer = torch.optim.AdamW(restored_candidate.trainable_parameters(), lr=0.01)
    restored_reference_optimizer.load_state_dict(reference_optimizer_state)
    restored_candidate_optimizer.load_state_dict(candidate_optimizer_state)
    optimizer_step(restored_reference, restored_reference_optimizer, lambda: run_sequential(restored_reference, batches))
    optimizer_step(
        restored_candidate,
        restored_candidate_optimizer,
        lambda: run_layerwise(restored_candidate, batches, window=window),
    )
    for name, reference_value in restored_reference.state_dict().items():
        assert torch.equal(reference_value, restored_candidate.state_dict()[name]), name


@pytest.mark.parametrize("codec", ["fp8_block256", "fp8_block256_outlier", "int8_block256_outlier"])
def test_compressed_boundary_replay_and_peak_accounting(codec):
    sample = torch.linspace(-1, 1, 513).bfloat16()
    sample[17], sample[289], sample[-1] = -65536, 32768, 0
    store = LayerwiseBoundaryStore(num_layers=2, window=1, codec=codec, budget_gib=1)
    store.save(0, 0, sample)
    preserve = codec.endswith("_outlier")
    assert store.estimate_host_bytes_per_boundary(sample) == store.current_host_bytes == 3 * (268 if preserve else 260)
    restored = store.pop(0, 0)
    assert store.current_host_bytes == 0
    assert restored.dtype == sample.dtype and restored.shape == sample.shape
    assert torch.isfinite(restored).all() and restored[-1] == 0
    if preserve:
        assert torch.equal(restored[[17, 289]], sample[[17, 289]])
        assert (sample - restored).abs().max() < 0.05
    first, second = make_model_pair()
    batches = make_batches(4)
    for model in (first, second):
        _, (_, nonfinite, metrics) = run_layerwise(model, batches, window=4, codec=codec)
        assert not nonfinite and metrics.peak_boundary_host_bytes > 0
        assert all(torch.isfinite(p.grad).all() for p in model.trainable_parameters())
    assert_parameter_gradients_equal(first, second)


def test_int8_boundary_codec_accuracy_and_host_byte_reduction() -> None:
    torch.manual_seed(91)
    sample = (torch.randn(5, 16) * 0.25).bfloat16()
    store = LayerwiseBoundaryStore(num_layers=1, window=1, codec="int8_block256", budget_gib=1.0)
    store.save(0, 0, sample)
    restored = store.pop(0, 0)
    quantization_error = (restored.float() - sample.float()).abs()
    assert quantization_error.max() <= 0.004
    assert restored.dtype == sample.dtype
    assert restored.shape == sample.shape

    bf16_model, int8_model = make_model_pair()
    batches = make_batches(4)
    _, (_, _, bf16_metrics) = run_layerwise(bf16_model, batches, window=4, codec="bf16")
    _, (_, _, int8_metrics) = run_layerwise(int8_model, batches, window=4, codec="int8_block256")
    assert 0 < int8_metrics.peak_boundary_host_bytes < bf16_metrics.peak_boundary_host_bytes


def test_vram_tail_layers_reduce_host_boundary_bytes_proportionally() -> None:
    base_model, tail_model = make_model_pair()
    batches = make_batches(4)
    _, (_, _, base_metrics) = run_layerwise(base_model, batches, window=4, tail_layers=0)
    _, (_, _, tail_metrics) = run_layerwise(tail_model, batches, window=4, tail_layers=1)
    assert tail_metrics.peak_boundary_host_bytes * 4 == base_metrics.peak_boundary_host_bytes * 3


def test_in_place_input_mutation_fails_closed_and_releases_leases() -> None:
    model = SyntheticLayerwiseModel()
    parameter = model.head_weight
    parameter.grad = torch.ones_like(parameter)
    adapter = SyntheticLayerwiseAdapter(model, mutate_input=True)
    with pytest.raises(RuntimeError, match="mutated its input activation in-place"):
        run_layerwise(model, make_batches(2), window=2, adapter=adapter)
    assert adapter.release_count == 1
    assert parameter.grad is None


def test_strict_rng_free_rejects_stochastic_layers_and_fork_is_deterministic() -> None:
    strict_model = SyntheticLayerwiseModel(stochastic=True)
    with pytest.raises(RuntimeError, match="advanced RNG state"):
        run_layerwise(strict_model, make_batches(2), window=2)

    first, second = make_model_pair(stochastic=True)
    batches = make_batches(2)
    torch.manual_seed(1234)
    _, (first_metrics, _, _) = run_layerwise(first, batches, window=2, rng_mode="per_microbatch_fork")
    first_grads = {name: parameter.grad.clone() for name, parameter in first.named_parameters() if parameter.grad is not None}
    torch.manual_seed(1234)
    _, (second_metrics, _, _) = run_layerwise(second, batches, window=2, rng_mode="per_microbatch_fork")
    assert first_metrics["loss"] == second_metrics["loss"]
    for name, first_grad in first_grads.items():
        assert torch.equal(first_grad, dict(second.named_parameters())[name].grad), name


@pytest.mark.parametrize("interval", [1, 2])
def test_route_local_replay_preserves_windows_rng_and_reconstruction(interval):
    baseline, candidate = make_model_pair(stochastic=True)
    batches = make_batches(7)
    built, finished, replay, forward = [], [], [], []

    class Routed(SyntheticLayerwiseAdapter):
        track_backward_first_use = True

        def forward_layer(self, layer_idx, hidden, cond_state, *, record_routing=False, replay_routing=None):
            output, _ = super().forward_layer(layer_idx, hidden, cond_state, record_routing=record_routing,
                                              replay_routing=replay_routing)
            if record_routing:
                micro = sum(idx == layer_idx for idx in forward)
                forward.append(layer_idx)
                return output, RoutingRecord(layer_idx, micro, union_experts=frozenset({micro % 2, micro + 3}))
            if torch.is_grad_enabled():
                replay.append((layer_idx, replay_routing.microbatch_idx))
            return output, None

        def set_backward_oracle_plan(self, plan):
            self.first_use = plan.layer(0).first_use

    torch.manual_seed(343)
    run_layerwise(baseline, batches, window=4, rng_mode="per_microbatch_fork")
    expected_rng = torch.get_rng_state()
    adapter = Routed(candidate)
    torch.manual_seed(343)
    results, nonfinite, _ = execute_layerwise_microbatches(
        adapter=adapter, grad_accum=7, params=candidate.trainable_parameters(),
        build_batch=lambda i: built.append(i) or batches[i], on_microstep_completed=finished.append,
        config=LayerwiseMicrobatchConfig(window=4, rng_mode="per_microbatch_fork", route_local_replay=True,
                                         checkpoint_interval=interval, boundary_prefetch=True),
    )
    assert not nonfinite and built == finished == list(range(7))
    assert torch.equal(expected_rng, torch.get_rng_state())
    assert results["diagnostics"]["layerwise_reordered_layer_windows"] == 2 * adapter.num_layers()
    assert adapter.first_use == (0, 7, 9, 1, 8)
    for layer in range(adapter.num_layers()):
        assert [m for idx, m in replay if idx == layer] == [0, 2, 1, 3, 4, 6, 5]
    for actual, expected in zip(candidate.trainable_parameters(), baseline.trainable_parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-5, atol=1e-6)


def test_boundary_budget_fails_closed_for_explicit_and_cgroup_caps() -> None:
    batches = make_batches(2)
    with pytest.raises(ValueError, match="boundary store requires"):
        run_layerwise(SyntheticLayerwiseModel(), batches, window=2, budget_gib=1e-12)
    with mock.patch(
        "mirai.core.training.runtime.layerwise_microbatch.detect_cgroup_memory_max_bytes",
        return_value=1024,
    ):
        with pytest.raises(ValueError, match="boundary store requires"):
            run_layerwise(SyntheticLayerwiseModel(), batches, window=2, budget_gib=0.0)


def test_phase_b_failure_and_non_finite_loss_clear_state_and_zero_gradients() -> None:
    batches = make_batches(2)
    for adapter, expected in (
        (SyntheticLayerwiseAdapter(SyntheticLayerwiseModel(), fail_replay=True), "synthetic replay failure"),
        (SyntheticLayerwiseAdapter(SyntheticLayerwiseModel()), None),
    ):
        model = adapter.model
        clear_count = 0
        real_clear = LayerwiseBoundaryStore.clear

        def counted_clear(self, _real_clear=real_clear):
            nonlocal clear_count
            clear_count += 1
            return _real_clear(self)

        with mock.patch.object(LayerwiseBoundaryStore, "clear", counted_clear):
            if expected is None:
                model.epilogue_loss = lambda *args, **kwargs: SyntheticLossResult(
                    loss=torch.tensor(float("nan")),
                    loss_pre_accum=torch.tensor(float("nan")),
                    diagnostics={},
                )
                _, non_finite, _ = execute_layerwise_microbatches(
                    adapter=adapter,
                    grad_accum=2,
                    build_batch=lambda index: batches[index],
                    params=model.trainable_parameters(),
                    config=LayerwiseMicrobatchConfig(window=2),
                )
                assert non_finite
            else:
                with pytest.raises(RuntimeError, match=expected):
                    run_layerwise(model, batches, window=2, adapter=adapter)
        assert clear_count >= 1
        assert adapter.release_count == 1
        assert all(parameter.grad is None for parameter in model.trainable_parameters())


def make_execution_trainer(config: Any, pipeline: Any) -> SimpleNamespace:
    return SimpleNamespace(config=config, pipeline=pipeline)


def minimal_layerwise_config() -> Any:
    return TrainingConfig.from_dict(
        {"training": {"grad_accum_schedule": "layerwise", "gradient_accumulation": 2}}
    )


def run_accumulate_fail_closed(trainer: Any, **kwargs: Any) -> None:
    parameter = torch.nn.Parameter(torch.ones(2))
    accumulate_training_gradients(
        trainer=trainer,
        grad_accum=2,
        build_batch=lambda index: {"x": torch.ones(2)},
        params=[parameter],
        gradient_cpu_offload=False,
        **kwargs,
    )


def test_unsupported_families_fail_closed_in_training_execution() -> None:
    from mirai.core.models.agnes_video.pipeline import AgnesVideoPipeline
    from mirai.core.models.lingbot_video.pipeline import LingBotVideoPipeline

    for pipeline in (
        object(),
        object.__new__(LingBotVideoPipeline),
        object.__new__(AgnesVideoPipeline),
    ):
        trainer = make_execution_trainer(minimal_layerwise_config(), pipeline)
        with pytest.raises(ValueError, match="does not support"):
            run_accumulate_fail_closed(trainer)


def test_layerwise_execution_incompatible_combinations_fail_closed() -> None:
    cfg = minimal_layerwise_config()
    for kwargs, pattern in (
        ({"gradient_buffer": object()}, "gradient_buffer"),
        ({"in_backward_experts": object()}, "in_backward_experts"),
        ({"microbatch_weight_cache_bytes": 1}, "microbatch_weight_cache_bytes"),
    ):
        trainer = make_execution_trainer(cfg, object())
        with pytest.raises(ValueError, match=pattern):
            run_accumulate_fail_closed(trainer, **kwargs)

    memory = SimpleNamespace(unified_paged_vram_pool=False, weight_residency_strategy="disabled")
    adapter = SimpleNamespace(type="lora")
    base_training = SimpleNamespace(
        grad_accum_schedule="layerwise",
        fp4_training_recipe="off",
        backward_compaction_mode="off",
        layerwise_microbatch_window=0,
        layerwise_boundary_codec="bf16",
        layerwise_boundary_budget_gib=0.0,
        layerwise_vram_tail_layers=0,
        layerwise_rng_mode="strict_rng_free",
        retain_graph=False,
    )
    for memory_patch, training_patch, adapter_type, pattern in (
        ({"unified_paged_vram_pool": True}, {}, "lora", "unified_paged_vram_pool"),
        ({"packed_stream_backend": "gds"}, {}, "lora", "packed_stream_gds"),
        ({"activation_checkpointing_policy": "tape_sac"}, {}, "lora", "tape_sac"),
        ({}, {"retain_graph": True}, "lora", "retain_graph"),
        ({}, {"prior_ratio": 0.5}, "lora", "prior_ratio"),
        ({}, {"activation_compression": True}, "lora", "activation_compression"),
        ({}, {"activation_cpu_offload": True}, "lora", "activation_cpu_offload"),
        ({}, {}, "selected_expert", "selected_expert"),
    ):
        training = deepcopy(base_training)
        for key, value in training_patch.items():
            setattr(training, key, value)
        memory_case = deepcopy(memory)
        for key, value in memory_patch.items():
            setattr(memory_case, key, value)
        config = SimpleNamespace(training=training, memory=memory_case, adapter=SimpleNamespace(type=adapter_type))
        trainer = make_execution_trainer(config, object())
        with pytest.raises(ValueError, match=pattern):
            run_accumulate_fail_closed(trainer)


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("stride", [1, 2])
def test_frozen_prefix_requires_known_ownership_and_keeps_intermediate_blocks(external, stride):
    from mirai.core.models.magi2_preview.layerwise_adapter import Magi2LayerwiseAdapter

    reference, candidate = make_model_pair()
    for model in (reference, candidate):
        model.requires_grad_(False)
        model.head_weight.requires_grad_(external)
        for i in (1, 3):
            model.blocks[i].lora_a.requires_grad_(True)
            model.blocks[i].lora_b.requires_grad_(True)
    batches = make_batches(3)
    run_sequential(reference, batches)
    adapter = SyntheticLayerwiseAdapter(candidate)
    transformer = SimpleNamespace(block=SimpleNamespace(layers=candidate.blocks), pre_adapter=nn.Identity())
    config = SimpleNamespace(training=SimpleNamespace(noise_offset=0))
    owner = Magi2LayerwiseAdapter(SimpleNamespace(transformer=transformer), SimpleNamespace(config=config))
    adapter.has_trainable_prologue = owner.has_trainable_prologue
    adapter.first_backward_layer = owner.first_backward_layer
    first = 0 if external else 1
    cap = len(range(first, 4, stride)) * 2 * batches[0]["x"].numel() * 4
    adapter.reconstruct_layer_residency = owner.reconstruct_layer_residency
    result, aborted, metrics = execute_layerwise_microbatches(
        adapter=adapter, grad_accum=3, build_batch=batches.__getitem__, params=candidate.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(skip_frozen_prefix=True, boundary_prefetch=True,
                                         checkpoint_interval=stride,
                                         auto_window=True, boundary_budget_gib=cap / 2**30),
    )
    assert not aborted and result["diagnostics"]["layerwise_skipped_prefix_layers"] == first
    assert metrics.peak_boundary_host_bytes == cap
    assert adapter.entries == ([0, 1, 2, 3] + list(range(3, first - 1, -1))) * 2
    assert_parameter_gradients_equal(reference, candidate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("codec", ["bf16", "int8_block256", "fp8_block256", "fp8_block256_outlier", "int8_block256_outlier"])
def test_boundary_tiers_and_save_stream_replay(codec):
    with torch.cuda.stream(torch.cuda.Stream()):
        store = LayerwiseBoundaryStore(num_layers=4, window=1, codec=codec, budget_gib=1,
                                       vram_tail_layers=1, pinned_boundary_layers=2, overlap_save=True)
        baseline = LayerwiseBoundaryStore(num_layers=4, window=1, codec=codec, budget_gib=1, vram_tail_layers=1)
        for i in range(4):
            value = (torch.arange(1025, device="cuda") + i).bfloat16()
            store.save(i, 0, value)
            baseline.save(i, 0, value)
        assert store._slots[3, 0].in_vram
        assert store._slots[2, 0].tensor.is_pinned() and store._slots[1, 0].tensor.is_pinned()
        assert not store._slots[0, 0].tensor.is_pinned()
        assert store._save_stream is not None and store._save_stream != torch.cuda.current_stream()
        assert store.current_host_bytes == baseline.current_host_bytes
        for i in reversed(range(4)):
            store.prefetch(i, 0)
            assert torch.equal(store.pop(i, 0), baseline.pop(i, 0))
        store.save(2, 0, value)
        store.clear()
        assert not store._slots and store._last_save is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("interval,tail,stochastic", [(2, 0, False), (7, 1, True)])
def test_sparse_checkpoint_reconstruction(device, interval, tail, stochastic):
    reference, candidate = make_model_pair(stochastic=stochastic)
    batches = [{k: v.to(device) for k, v in b.items()} for b in make_batches(3)]
    host = 4 - tail
    cap = len(range(0, host, interval)) * 2 * batches[0]["x"].numel() * 4

    def run(model, stride):
        torch.manual_seed(100)
        adapter = SyntheticLayerwiseAdapter(model.to(device))
        adapter.prologue_device = torch.device(device)
        result, aborted, metrics = execute_layerwise_microbatches(
            adapter=adapter, grad_accum=3, build_batch=batches.__getitem__, params=model.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(
                checkpoint_interval=stride, vram_tail_layers=tail, boundary_prefetch=True,
                window=2 if stride == 1 else 0, auto_window=True,
                boundary_budget_gib=cap / 2**30 if stride > 1 else 0,
                rng_mode="per_microbatch_fork" if stochastic else "strict_rng_free",
            ),
        )
        assert not aborted and metrics.windows == 2 and adapter.entries == adapter.exits
        return result, torch.rand(8, device=device)

    dense, expected = run(reference, 1)
    sparse, actual = run(candidate, interval)
    assert torch.equal(actual, expected)
    assert dense["loss_values"] == sparse["loss_values"]
    assert "layerwise_reconstruction_calls" not in dense["diagnostics"]
    assert sparse["diagnostics"]["layerwise_peak_boundary_host_bytes"] == cap
    # Cross-layer returns target saved boundaries only. The larger window
    # also returns the second microbatch of each saved host boundary.
    hits = 2 * len(range(0, min(host, 3), interval)) + len(range(0, host, interval))
    assert sparse["diagnostics"]["layerwise_boundary_prefetch_hits"] == (hits if device == "cuda" else 0)
    assert sparse["diagnostics"]["layerwise_reconstruction_calls"] == 3 * sum(i % interval for i in range(host))
    for a, b in zip(reference.trainable_parameters(), candidate.trainable_parameters(), strict=True):
        assert torch.equal(a.grad, b.grad)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize("interval", [1, 2])
def test_boundary_spill_replay(tmp_path, device, interval):
    models = make_model_pair(stochastic=True)
    batches = [{k: v.to(device) for k, v in b.items()} for b in make_batches(3)]
    size = batches[0]["x"].numel() * 4
    results = []
    for model, extra in zip(models, [{}, dict(spill_dir=str(tmp_path), spill_layers=3,
                                               spill_window_mib=1, spill_run_mib=1,
                                               boundary_budget_gib=size / 2**30)], strict=True):
        torch.manual_seed(100)
        adapter = SyntheticLayerwiseAdapter(model.to(device))
        adapter.prologue_device = torch.device(device)
        out, aborted, metrics = execute_layerwise_microbatches(
            adapter=adapter, grad_accum=3, build_batch=batches.__getitem__, params=model.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(window=2, checkpoint_interval=interval, vram_tail_layers=1,
                                             boundary_prefetch=True, rng_mode="per_microbatch_fork", **extra),
        )
        assert not aborted and metrics.windows == 2
        results.append((out["loss_values"], torch.rand(8, device=device).tolist()))
    assert results[0] == results[1]
    for a, b in zip(*(m.trainable_parameters() for m in models), strict=True):
        assert torch.equal(a.grad, b.grad)
    diag = out["diagnostics"]
    assert diag["layerwise_peak_boundary_host_bytes"] == size
    assert diag["layerwise_spill_written_bytes"] == diag["layerwise_spill_reserved_run_bytes"] == (
        3 * len(range(0, 3, interval)) * size)
    assert [p.name for p in tmp_path.iterdir()] == ["mirai-boundary.sqlite3"]


def test_boundary_spill_limits_and_corruption(tmp_path):
    settings = dict(spill_dir=str(tmp_path), spill_layers=1, spill_window_mib=1, spill_run_mib=1)
    options = {"grad_accum_schedule": "layerwise", **{"layerwise_" + k: v for k, v in settings.items()}}
    assert TrainingConfig.from_dict({"training": options}).training.layerwise_spill_dir == str(tmp_path)
    for bad in ({"layerwise_spill_run_mib": False}, {"layerwise_spill_layers": 0},
                {"layerwise_auto_window": True}, {"grad_accum_schedule": "sequential"}):
        with pytest.raises(ValueError, match="layerwise_spill"):
            TrainingConfig.from_dict({"training": {**options, **bad}})

    def store(window):
        return LayerwiseBoundaryStore(num_layers=2, window=window, spill_config=LayerwiseMicrobatchConfig(**settings))

    src = torch.arange(256 * 1024, dtype=torch.float32).view(512, 512).T
    with pytest.raises(ValueError, match="window write limit"):
        store(2).check_budget(src)
    assert not list(tmp_path.iterdir())
    first = store(1)
    first.check_budget(src)
    try:
        first.save(0, 0, src)
        first.save(1, 0, src)
        assert torch.equal(first.reload_anchor(0, 0), src)
        assert torch.equal(first.pop(1, 0), src)
        f = first.spill.file
        f.seek(0)
        f.write(b"bad")
        with pytest.raises(OSError, match="Corrupt"):
            first.pop(0, 0)
        f.truncate(1)
        with pytest.raises(OSError, match="incomplete"):
            first.pop(0, 0)
    finally:
        first.clear()
    assert f.closed
    with pytest.raises(ValueError, match="cumulative"):
        store(1).check_budget(src)


def test_replay_planner_matches_exhaustive_segment_cost():
    from itertools import combinations

    from mirai.core.training.runtime.layerwise_microbatch import plan_replay_anchors

    costs = (2, 0, 31, 4, 1, 23, 0, 11)
    for n in range(1, len(costs) + 1):
        for slots in range(1, n + 1):
            plan = plan_replay_anchors(costs[:n], slots)
            assert len(plan) == n and len(set(plan)) == slots
            assert all(plan[i] == i or (i and plan[i] == plan[i - 1]) for i in range(n))
            actual = sum(sum(costs[start:i]) for i, start in enumerate(plan))
            expected = min(
                sum(sum(costs[max(a for a in (0, *chosen) if a <= i):i]) for i in range(n))
                for chosen in combinations(range(1, n), slots - 1)
            )
            assert actual == expected


def test_tiered_checkpoint_plan_matches_exhaustive_placement():
    from itertools import product
    from mirai.core.training.runtime.layerwise_microbatch import plan_tiered_checkpoints

    costs = (6, 0, 3, 10, 1, 2)
    n = len(costs)
    for offload, reload in ((0, 0), (1, 3), (40, 0)):
        def score(anchors, device, offload=offload, reload=reload):
            return (len(set(anchors) - device) * offload
                    + sum(sum(costs[a:i]) + (0 if a in device else reload) for i, a in enumerate(anchors)))

        candidates = []
        for states in product(range(3), repeat=n):
            if not states[0]:
                continue
            anchors = [max(j for j in range(i + 1) if states[j]) for i in range(n)]
            device = {i for i in range(n) if states[i] == 2}
            candidates.append((states.count(1), len(device), score(anchors, device)))
        for ram in range(n + 1):
            for gpu in range(n - ram + 1):
                if not ram + gpu:
                    with pytest.raises(ValueError, match="first checkpoint"):
                        plan_tiered_checkpoints(costs, ram, gpu, offload, reload)
                    continue
                anchors, device = plan_tiered_checkpoints(costs, ram, gpu, offload, reload)
                assert len(set(anchors) - device) <= ram and len(device) == gpu
                assert device <= set(anchors) and anchors[0] == 0
                assert all(a == i or a == anchors[i - 1] for i, a in enumerate(anchors))
                assert score(anchors, device) == min(c for h, d, c in candidates if h <= ram and d <= gpu)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("offload", [0, 5])
def test_tiered_checkpoints_replan_under_ram_limit_and_match_gradients(device, offload):
    reference, candidate = make_model_pair(stochastic=True)
    batches = [{k: v.to(device) for k, v in b.items()} for b in make_batches(3)]

    def run(model, enabled):
        cfg = TrainingConfig.from_dict({"training": {
            "grad_accum_schedule": "layerwise", "gradient_accumulation": 3,
            "layerwise_microbatch_window": 2, "layerwise_checkpoint_interval": 2,
            "layerwise_vram_tail_layers": 1, "layerwise_rng_mode": "per_microbatch_fork",
            "layerwise_replay_costs_ms": [99, 1, 1, 1],
            "layerwise_checkpoint_transfer_ms": [offload, 0.25] if enabled else [],
            "layerwise_boundary_prefetch": enabled,
            "layerwise_boundary_budget_gib": (640 if enabled else 1280) / 1024**3,
        }})
        adapter = SyntheticLayerwiseAdapter(model.to(device))
        adapter.prologue_device = torch.device(device)
        pipeline = SimpleNamespace(build_layerwise_microbatch_adapter=lambda _: adapter)
        trainer = make_execution_trainer(cfg, pipeline)
        torch.manual_seed(123)
        result = accumulate_training_gradients(
            trainer=trainer, grad_accum=3, build_batch=batches.__getitem__,
            params=model.trainable_parameters(), gradient_cpu_offload=False,
        )
        return result.last_metrics, torch.rand(8, device=device)

    expected, rng = run(reference, False)
    actual, observed = run(candidate, True)
    assert torch.equal(rng, observed)
    assert expected["loss_values"] == actual["loss_values"]
    assert_parameter_gradients_equal(reference, candidate)
    stats = actual["diagnostics"]
    assert stats["layerwise_window_device_checkpoints"][0] == [1]
    assert (stats["layerwise_boundary_prefetch_hits"] > 0) == (device == "cuda")
    assert stats["layerwise_window_checkpoints"][0] == [0]
    assert len(stats["layerwise_window_checkpoints"][1]) == (1 if offload else 2)
    assert stats["layerwise_peak_boundary_host_bytes"] == 640
    assert "layerwise_window_device_checkpoints" not in expected["diagnostics"]


@pytest.mark.parametrize("basis", ["logical", "storage"])
def test_tiered_checkpoints_use_previous_reads_after_frozen_prefix(basis):
    reference, candidate = make_model_pair()
    for model in (reference, candidate):
        model.requires_grad_(False)
        for i in (1, 3):
            model.blocks[i].lora_a.requires_grad_(True)
            model.blocks[i].lora_b.requires_grad_(True)
    batches = make_batches(3)
    run_sequential(reference, batches)
    adapter = SyntheticLayerwiseAdapter(candidate)
    adapter.has_trainable_prologue = lambda: False
    adapter.first_backward_layer = lambda params: 1
    result, aborted, _ = execute_layerwise_microbatches(
        adapter=adapter, grad_accum=3, build_batch=batches.__getitem__,
        params=candidate.trainable_parameters(), previous_replay_bytes=(0, 100 << 20, 0, 0),
        config=LayerwiseMicrobatchConfig(
            skip_frozen_prefix=True, boundary_prefetch=True, checkpoint_interval=2,
            window=2, auto_window=True, vram_tail_layers=1, pinned_boundary_layers=0,
            replay_costs_ms=(0, 1, 5, 1), replay_read_ms_per_mib=1, replay_read_basis=basis,
            checkpoint_transfer_ms=(0, 0.25),
        ),
    )
    assert not aborted
    stats = result["diagnostics"]
    assert stats["layerwise_window_checkpoints"] == [[1], [3]]
    assert stats["layerwise_window_device_checkpoints"] == [[2], [1]]
    assert stats["layerwise_replay_packed_bytes"] == [0] * 4
    assert_parameter_gradients_equal(reference, candidate)


def test_layerwise_replay_avoids_expensive_layer():
    reference, candidate = make_model_pair()
    batches = make_batches(3)
    run_sequential(reference, batches)
    result, aborted, _ = execute_layerwise_microbatches(
        adapter=SyntheticLayerwiseAdapter(candidate), grad_accum=3, build_batch=batches.__getitem__,
        params=candidate.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(window=2, checkpoint_interval=2, replay_costs_ms=(99, 1, 1, 1)),
    )
    assert not aborted and result["diagnostics"]["layerwise_host_checkpoints"] == [0, 1]
    assert result["diagnostics"]["layerwise_reconstruction_calls"] == 9
    assert_parameter_gradients_equal(reference, candidate)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("basis", ["logical", "storage"])
def test_replay_replans_distinct_packed_reads_across_windows_and_steps(tmp_path, device, basis):
    from safetensors.torch import save_file

    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_demand

    path = tmp_path / "weights.safetensors"
    save_file({"field": torch.arange(8 * 256, dtype=torch.float32).reshape(8, 256)}, path)
    reference, candidate = make_model_pair(stochastic=True)
    batches = [{k: v.to(device) for k, v in b.items()} for b in make_batches(4)]

    class PackedAdapter(SyntheticLayerwiseAdapter):
        def begin_window_forward(self, has_next):
            self.expensive = 0 if has_next else 2

        def forward_layer(self, layer, *args, **kwargs):
            forward = kwargs.get("record_routing")
            if forward or (basis == "storage" and not torch.is_grad_enabled()):
                # Only reconstruction has costly reads in storage mode.
                expensive = layer == self.expensive and (basis == "logical" or not forward)
                ids = [*range(8), -1] if expensive else [0]
                with reader.borrow_packed_fields(["field"], ids, device="cpu"):
                    pass
            return super().forward_layer(layer, *args, **kwargs)

    def trainer_for(model, rate):
        cfg = TrainingConfig.from_dict({
            "training": {
                "grad_accum_schedule": "layerwise", "gradient_accumulation": 4,
                "layerwise_microbatch_window": 2, "layerwise_checkpoint_interval": 2,
                "layerwise_rng_mode": "per_microbatch_fork", "layerwise_replay_costs_ms": [1] * 4,
                "layerwise_replay_read_ms_per_mib": rate,
                "layerwise_replay_read_basis": basis if rate else "logical",
            },
            "memory": {
                "weight_residency_strategy": "stream_disk", "packed_state_preload": "off",
                "frozen_weight_packed_state_path": "./weights",
            },
        })

        def build(_):
            adapter = PackedAdapter(model.to(device))
            adapter.prologue_device = torch.device(device)
            return adapter

        return make_execution_trainer(cfg, SimpleNamespace(build_layerwise_microbatch_adapter=build))

    def run(trainer, model):
        zero_grads(model)
        torch.manual_seed(123)
        with capture_packed_demand(max_rows=48 if basis == "logical" else 128) as demands:
            result = accumulate_training_gradients(
                trainer=trainer, grad_accum=4, build_batch=batches.__getitem__,
                params=model.trainable_parameters(), gradient_cpu_offload=False,
            )
        assert not result.non_finite_loss
        extra = result.last_metrics["diagnostics"]["layerwise_reconstruction_calls"] if basis == "storage" else 0
        assert len(demands) == 16 + extra
        return result.last_metrics, torch.rand(8, device=device)

    baseline = trainer_for(reference, 0)
    adaptive = trainer_for(candidate, 1024)
    with StreamingPackedTensorMapping(path) as reader:
        for first in ([0, 2], [0, 3]):
            expected, rng = run(baseline, reference)
            actual, observed = run(adaptive, candidate)
            assert torch.equal(rng, observed)
            assert expected["loss_values"] == actual["loss_values"]
            assert_parameter_gradients_equal(reference, candidate)
            stats = actual["diagnostics"]
            assert stats["layerwise_window_checkpoints"] == [first, [0, 1]]
            if basis == "storage":
                assert stats["layerwise_reconstruction_passes"] == [0, 2, 1, 0]
                assert stats["layerwise_replay_packed_bytes"] == [2048, 2048, 16384, 2048]
                assert not hasattr(adaptive.pipeline, "_layerwise_replay_bytes")
            else:
                assert stats["layerwise_replay_packed_bytes"] == [1024, 1024, 8192, 1024]
            assert stats["layerwise_peak_boundary_host_bytes"] == expected["diagnostics"]["layerwise_peak_boundary_host_bytes"]
            assert "layerwise_window_checkpoints" not in expected["diagnostics"]
            assert not hasattr(baseline.pipeline, "_layerwise_replay_bytes")
        history_key = "_layerwise_storage_bytes" if basis == "storage" else "_layerwise_replay_bytes"
        previous = getattr(adaptive.pipeline, history_key)
        batches[0]["x"].fill_(float("nan"))
        failed = accumulate_training_gradients(
            trainer=adaptive, grad_accum=4, build_batch=batches.__getitem__,
            params=candidate.trainable_parameters(), gradient_cpu_offload=False,
        )
        assert failed.non_finite_loss and getattr(adaptive.pipeline, history_key) is previous
        assert all(p.grad is None for p in candidate.trainable_parameters())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_packed_moe_reconstruction_skips_disk_only_for_no_grad_passes(tmp_path, device):
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic
    from mirai.core.models.magi2_preview.grouped_moe import Magi2GroupedMoEPlan, Magi2QuantizedGroupedMoEBackend
    from mirai.core.models.magi2_preview.packed_experts import load_magi2_nf4_packed_state, save_magi2_nf4_packed_state
    from mirai.core.models.magi2_preview.quantized_experts import quantize_magi2_experts_in_place
    from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig

    def make_experts():
        root = nn.Module()
        root.mlp = nn.Module()
        moe = root.mlp.moe_mlp = CoreMultiHeadMoE(CoreMultiHeadMoEConfig(
            hidden_size=16, num_heads=2, num_experts=4, top_k=2, expert_intermediate_size=16,
            num_layers=1, params_dtype=torch.float32, score_func="sigmoid", route_norm=True, route_scale=1.0,
        ))
        with torch.no_grad():
            for value in (moe.gate, moe.W_gate, moe.W_up, moe.W_down, moe.router.expert_bias):
                value.normal_(std=0.1)
        return root.requires_grad_(False)

    torch.manual_seed(12)
    source = make_experts()
    quantize_magi2_experts_in_place(source, quant_format="int4")
    path = save_magi2_nf4_packed_state(tmp_path / "weights", source)
    target = make_experts().to(device)
    stores = load_magi2_nf4_packed_state(
        path, target, blocksize=64, quant_format="int4", range_read_backend="staged", stream_cache_bytes=0,
    )
    moe = target.mlp.moe_mlp
    backend = Magi2QuantizedGroupedMoEBackend(
        Magi2GroupedMoEPlan(forward_backend="bmm", dx_backend="bmm"), expert_autograd="segmented_recompute",
    )

    class PackedAdapter(SyntheticLayerwiseAdapter):
        def forward_layer(self, layer_idx, hidden, cond_state, **kwargs):
            output, route = super().forward_layer(layer_idx, hidden, cond_state, **kwargs)
            rows = output.reshape(-1, 2, 8)
            probs, ids = moe._route(rows)
            return output + backend.execute(moe, rows, probs, ids).reshape_as(output), route

    batches = [{k: v.to(device) for k, v in batch.items()} for batch in make_batches(2)]

    def run(model, budget):
        adapter = PackedAdapter(model.to(device))
        adapter.prologue_device = torch.device(device)
        with capture_packed_traffic(max_rows=8192) as events:
            metrics, aborted, _ = execute_layerwise_microbatches(
                adapter=adapter, grad_accum=2, build_batch=batches.__getitem__, params=model.trainable_parameters(),
                config=LayerwiseMicrobatchConfig(
                    window=2, checkpoint_interval=4, replay_costs_ms=(1,) * 4, replay_read_ms_per_mib=1,
                    replay_read_basis="storage", moe_reconstruction_mib=budget,
                ),
            )
        assert not aborted
        volume = {phase: sum(e.storage_bytes for e in events if e.phase == phase)
                  for phase in ("forward", "reconstruct", "replay", "backward")}
        return metrics, volume

    reference, candidate = make_model_pair()
    with next(iter(stores.values()))._packed_range_reader.reader:
        expected, reads = run(reference, 0)
        actual, cached = run(candidate, 1)
    assert reads["reconstruct"] > 0 and cached["reconstruct"] == 0
    for phase in ("forward", "replay", "backward"):
        assert reads[phase] == cached[phase] > 0
    assert actual["loss_values"] == expected["loss_values"]
    assert_parameter_gradients_equal(reference, candidate)
    stats = actual["diagnostics"]
    assert stats["layerwise_moe_reconstruction_hits"] == 12
    assert stats["layerwise_moe_reconstruction_mismatches"] == 0
    assert 0 < stats["layerwise_moe_reconstruction_peak_bytes"] <= 1 << 20
    assert "layerwise_moe_reconstruction_hits" not in expected["diagnostics"]


def test_packed_traffic_identifies_layerwise_phases_and_windows(tmp_path):
    from safetensors.torch import save_file

    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
    from mirai.core.models.compressed_weights.packed.packed_trace import capture_packed_traffic, packed_row_lifetimes

    path = tmp_path / "weights.safetensors"
    save_file({"field": torch.arange(16).reshape(4, 4)}, path)
    reference, candidate = make_model_pair()
    batches = make_batches(3)
    run_sequential(reference, batches)
    adapter = SyntheticLayerwiseAdapter(candidate)
    forward = adapter.forward_layer

    def observe(layer, *args, **kwargs):
        def borrow(grad=None):
            with reader.borrow_packed_fields(["field"], [layer], device="cpu"):
                return grad

        borrow()
        output, routing = forward(layer, *args, **kwargs)
        if output.requires_grad:
            output.register_hook(borrow)
        return output, routing

    adapter.forward_layer = observe
    with StreamingPackedTensorMapping(path) as reader, capture_packed_traffic(max_rows=42) as trace:
        execute_layerwise_microbatches(
            adapter=adapter, grad_accum=3, build_batch=batches.__getitem__, params=candidate.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(window=2, checkpoint_interval=2),
        )
    assert len(trace) == 42
    for m in range(3):
        for phase in ("forward", "backward", "replay", "reconstruct"):
            layers = [r.layer for r in trace if r.phase == phase and r.microbatch == m]
            assert sorted(layers) == ([0, 2] if phase == "reconstruct" else list(range(4)))
    assert all(r.demand.rows == (r.layer,) for r in trace)
    rows = packed_row_lifetimes(trace)
    assert len(rows) == 4
    for layer in range(4):
        lifetime = rows[0, layer]
        assert lifetime.requests == (12 if layer % 2 == 0 else 9)
        assert lifetime.adjacent_microbatch_hits == (8 if layer % 2 == 0 else 6)
        assert lifetime.first_request == layer * 2
        assert lifetime.last_request == max(r.request_id for r in trace if r.layer == layer)
    assert_parameter_gradients_equal(reference, candidate)


def test_window_warmup_runs_inside_final_backward_only_with_another_window():
    reference, candidate = make_model_pair()
    batches = make_batches(5)
    run_sequential(reference, batches)
    adapter = SyntheticLayerwiseAdapter(candidate)
    windows, offers = [], []
    starts = []
    adapter.begin_window_forward = starts.append
    adapter.finish_window_forward = windows.append

    def offer():
        assert len(adapter.entries) == len(adapter.exits) + 1
        offers.append((len(windows), adapter.entries[-1]))

    adapter.prefetch_next_window = offer
    _, aborted, _ = execute_layerwise_microbatches(
        adapter=adapter, grad_accum=5, build_batch=batches.__getitem__, params=candidate.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(window=2, checkpoint_interval=2),
    )
    assert not aborted and windows == [True, True, False] and offers == [(1, 0), (2, 0)]
    assert starts == windows
    assert_parameter_gradients_equal(reference, candidate)


def test_sparse_checkpoint_failure_restores_rng_and_releases_leases():
    model = SyntheticLayerwiseModel(stochastic=True)
    adapter = SyntheticLayerwiseAdapter(model)
    forward = adapter.forward_layer
    states = []

    @contextmanager
    def hold(layer):
        states.append(torch.get_rng_state())
        with adapter.enter_layer_residency(layer):
            yield

    def fail(*args, **kwargs):
        output = forward(*args, **kwargs)
        if states:
            assert not torch.is_grad_enabled() and kwargs["replay_routing"].layer_idx == args[0]
            raise RuntimeError("reconstruction failure")
        return output

    adapter.reconstruct_layer_residency = hold
    adapter.forward_layer = fail
    with pytest.raises(RuntimeError, match="reconstruction failure"):
        execute_layerwise_microbatches(
            adapter=adapter, grad_accum=2, build_batch=make_batches(2).__getitem__,
            params=model.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(checkpoint_interval=2, rng_mode="per_microbatch_fork"),
        )
    assert torch.equal(states[0], torch.get_rng_state())
    assert adapter.entries == adapter.exits and adapter.release_count == 1


def test_auto_window_preserves_gradients_and_builds_each_batch_once():
    reference, candidate = make_model_pair()
    batches = make_batches(3)
    adapter = SyntheticLayerwiseAdapter(candidate)
    h, _ = candidate.prologue(batches[0])
    budget = 2 * h.numel() * h.element_size() * adapter.num_layers()
    seen = []

    def build(i):
        seen.append(i)
        return batches[i]

    run_sequential(reference, batches)
    _, aborted, metrics = execute_layerwise_microbatches(
        adapter=adapter, grad_accum=3, build_batch=build, params=candidate.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(auto_window=True, boundary_budget_gib=budget / 2**30,
                                         backward_oracle_lookahead=2),
    )
    assert not aborted and metrics.windows == 2 and seen == [0, 1, 2]
    assert_parameter_gradients_equal(reference, candidate)


def test_layerwise_uneven_window_g3_m2_parity() -> None:
    torch.manual_seed(77)
    batches = [
        {
            "x": torch.randn(2, 16, dtype=torch.bfloat16),
            "cond": torch.randn(2, 16, dtype=torch.bfloat16),
            "target": torch.randn(2, 16, dtype=torch.bfloat16),
        }
        for _ in range(3)
    ]
    seq_model = SyntheticLayerwiseModel()
    lw_model = deepcopy(seq_model)
    for b in batches:
        seq_model.sequential_forward_loss(b, grad_accum=3).backward()

    _, non_finite, metrics = execute_layerwise_microbatches(
        adapter=SyntheticLayerwiseAdapter(lw_model),
        grad_accum=3,
        build_batch=batches.__getitem__,
        params=lw_model.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(window=2),
    )
    assert not non_finite
    assert metrics.windows == 2
    for (name, p_seq), (_, p_lw) in zip(seq_model.named_parameters(), lw_model.named_parameters(), strict=True):
        if not p_seq.requires_grad:
            assert p_lw.grad is None, name
            continue
        assert p_seq.grad is not None and p_lw.grad is not None, name
        assert torch.equal(p_seq.grad, p_lw.grad), name


def test_layerwise_regularization_batch_fails_closed() -> None:
    model = SyntheticLayerwiseModel()
    batches = [
        {
            "x": torch.randn(2, 16, dtype=torch.bfloat16),
            "cond": torch.randn(2, 16, dtype=torch.bfloat16),
            "target": torch.randn(2, 16, dtype=torch.bfloat16),
            "source_type": "regularization",
        }
    ]
    with pytest.raises(ValueError, match="regularization"):
        execute_layerwise_microbatches(
            adapter=SyntheticLayerwiseAdapter(model),
            grad_accum=1,
            build_batch=batches.__getitem__,
            params=model.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(window=1),
        )


def test_layerwise_disconnected_hidden_preserves_none_grad_under_adamw() -> None:
    torch.manual_seed(91)
    batches = [
        {
            "x": torch.randn(2, 16, dtype=torch.bfloat16),
            "cond": torch.randn(2, 16, dtype=torch.bfloat16),
            "target": torch.randn(2, 16, dtype=torch.bfloat16),
        }
        for _ in range(2)
    ]

    class CondOnlyModel(SyntheticLayerwiseModel):
        def epilogue_loss(self, hidden: torch.Tensor, condition: SyntheticCondition, batch: dict[str, Any], *, grad_accum: int):
            _ = (hidden, batch)
            raw = condition.cond.float().pow(2).mean()
            return SyntheticLossResult(loss=raw / grad_accum, loss_pre_accum=raw.detach(), diagnostics={})

    seq_model = CondOnlyModel()
    lw_model = deepcopy(seq_model)
    seq_opt = torch.optim.AdamW(seq_model.parameters(), lr=1e-2, weight_decay=0.1)
    lw_opt = torch.optim.AdamW(lw_model.parameters(), lr=1e-2, weight_decay=0.1)

    for b in batches:
        seq_model.sequential_forward_loss(b, grad_accum=2).backward()
    seq_opt.step()

    _, non_finite, _ = execute_layerwise_microbatches(
        adapter=SyntheticLayerwiseAdapter(lw_model),
        grad_accum=2,
        build_batch=batches.__getitem__,
        params=lw_model.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(window=2),
    )
    assert not non_finite
    for name, param in lw_model.named_parameters():
        if name.startswith("blocks.") or name in {"prologue_weight", "head_weight"}:
            assert param.grad is None, f"Unexpected non-None grad on disconnected param {name}"
    lw_opt.step()
    for (name, p_seq), (_, p_lw) in zip(seq_model.named_parameters(), lw_model.named_parameters(), strict=True):
        assert torch.equal(p_seq.detach(), p_lw.detach()), name


def test_layerwise_aliased_cond_selector_does_not_double_grad() -> None:
    torch.manual_seed(101)
    batches = [
        {
            "x": torch.randn(2, 16, dtype=torch.bfloat16),
            "cond": torch.randn(2, 16, dtype=torch.bfloat16),
            "target": torch.randn(2, 16, dtype=torch.bfloat16),
        }
        for _ in range(2)
    ]

    class AliasedCondAdapter(SyntheticLayerwiseAdapter):
        def grad_cond_tensors(self, cond_state: Any) -> list[torch.Tensor]:
            return [cond_state.cond, cond_state.cond]

    seq_model = SyntheticLayerwiseModel()
    lw_model = deepcopy(seq_model)
    for b in batches:
        seq_model.sequential_forward_loss(b, grad_accum=2).backward()

    _, non_finite, _ = execute_layerwise_microbatches(
        adapter=AliasedCondAdapter(lw_model),
        grad_accum=2,
        build_batch=batches.__getitem__,
        params=lw_model.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(window=2),
    )
    assert not non_finite
    for (name, p_seq), (_, p_lw) in zip(seq_model.named_parameters(), lw_model.named_parameters(), strict=True):
        if not p_seq.requires_grad:
            assert p_lw.grad is None, name
            continue
        assert p_seq.grad is not None and p_lw.grad is not None, name
        assert torch.equal(p_seq.grad, p_lw.grad), name


def test_layerwise_aborted_window_flushes_offloads_and_allows_retry() -> None:
    from mirai.core.training.residency.block_swap import BlockSwapManager

    torch.manual_seed(111)
    batches = [
        {
            "x": torch.randn(2, 16, dtype=torch.bfloat16),
            "cond": torch.randn(2, 16, dtype=torch.bfloat16),
            "target": torch.randn(2, 16, dtype=torch.bfloat16),
        }
        for _ in range(2)
    ]
    model = SyntheticLayerwiseModel()
    manager = BlockSwapManager(total_blocks=len(model.blocks), blocks_to_swap=len(model.blocks), mode="async")
    manager.bind(list(enumerate(model.blocks)), device=torch.device("cpu"))

    class SwappedAdapter(SyntheticLayerwiseAdapter):
        def __init__(self, m: SyntheticLayerwiseModel, fail_once: bool) -> None:
            super().__init__(m)
            self.fail_once = fail_once

        def enter_layer_residency(self, layer_idx: int, active_experts: frozenset[int] | None = None):
            _ = active_experts
            return manager.hold_layer_residency(layer_idx)

        def prefetch_layer(self, layer_idx: int, active_experts: frozenset[int] | None = None) -> None:
            _ = active_experts
            manager.prefetch_block(layer_idx)

        def forward_layer(self, layer_idx: int, hidden: torch.Tensor, cond_state: Any, *, record_routing: bool = False, replay_routing=None):
            if not record_routing and self.fail_once and layer_idx == 1:
                self.fail_once = False
                raise RuntimeError("injected phase B failure")
            return super().forward_layer(
                layer_idx, hidden, cond_state, record_routing=record_routing, replay_routing=replay_routing
            )

        def release_step_leases(self) -> None:
            super().release_step_leases()
            manager.finish_backward()

    flush_calls = 0

    def finish_offloads() -> None:
        nonlocal flush_calls
        flush_calls += 1
        manager.finish_backward()

    adapter = SwappedAdapter(model, fail_once=True)
    with pytest.raises(RuntimeError, match="injected phase B failure"):
        execute_layerwise_microbatches(
            adapter=adapter,
            grad_accum=2,
            build_batch=batches.__getitem__,
            params=model.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(window=2),
            finish_backward_offloads=finish_offloads,
        )
    assert flush_calls == 1
    assert not manager._prefetch_q
    assert not manager._backward_active
    assert all(p.grad is None for p in model.parameters())

    _, non_finite, _ = execute_layerwise_microbatches(
        adapter=adapter,
        grad_accum=2,
        build_batch=batches.__getitem__,
        params=model.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(window=2),
        finish_backward_offloads=finish_offloads,
    )
    assert not non_finite
    assert flush_calls == 2
    assert any(p.grad is not None for p in model.parameters())
    manager.release_device()


def test_magi2_core_moe_route_replay_parity() -> None:
    from mirai.vendors.magi2_preview.model.magi2_preview import CoreMultiHeadMoE, CoreMultiHeadMoEConfig

    for score_func in ("sigmoid", "softmax"):
        for route_norm in (False, True):
            torch.manual_seed(131)
            cfg = CoreMultiHeadMoEConfig(
                hidden_size=16,
                num_heads=2,
                num_experts=6,
                top_k=2,
                expert_intermediate_size=16,
                num_layers=1,
                params_dtype=torch.float32,
                score_func=score_func,
                route_norm=route_norm,
                route_scale=1.75,
            )
            moe = CoreMultiHeadMoE(cfg)
            moe.train(True)
            with torch.no_grad():
                moe.gate.normal_(0.0, 0.25)
                moe.router.expert_bias.normal_(0.0, 0.15)
            moe.gate.requires_grad_(True)
            moe._mirai_router_candidates = torch.tensor([[5, 1, 3, 0], [4, 2, 0, 5]], dtype=torch.long)

            x_ref = torch.randn(5, 2, 8, requires_grad=True)
            probs_ref, idx_ref = moe._route(x_ref)
            (probs_ref * torch.linspace(0.5, 1.5, probs_ref.numel()).view_as(probs_ref)).sum().backward()
            x_grad_ref = x_ref.grad.detach().clone()
            gate_grad_ref = moe.gate.grad.detach().clone()

            moe.gate.grad = None
            x_rep = x_ref.detach().clone().requires_grad_(True)
            moe._mirai_routing_replay_override = idx_ref.detach().clone()
            try:
                probs_rep, idx_rep = moe._route(x_rep)
            finally:
                moe._mirai_routing_replay_override = None
            (probs_rep * torch.linspace(0.5, 1.5, probs_rep.numel()).view_as(probs_rep)).sum().backward()

            assert torch.equal(idx_rep, idx_ref)
            assert torch.equal(probs_rep, probs_ref)
            assert torch.equal(x_rep.grad, x_grad_ref)
            assert torch.equal(moe.gate.grad, gate_grad_ref)


def test_boundary_store_pop_uses_cuda_stream_wait_event_without_host_sync() -> None:
    from mirai.core.training.runtime.layerwise_microbatch import _StoredBoundary

    for codec in ("bf16", "int8_block256"):
        store = LayerwiseBoundaryStore(num_layers=2, window=1, codec=codec, budget_gib=1.0)
        fake_event = mock.Mock()
        fake_stream = mock.Mock()
        cuda_dev = torch.device("cuda:0")
        if codec == "int8_block256":
            quantized = torch.ones((1, 256), dtype=torch.int8)
            scales = torch.ones((1,), dtype=torch.float32)
            entry = _StoredBoundary(
                tensor=quantized,
                scales=scales,
                orig_shape=(2, 4),
                orig_dtype=torch.bfloat16,
                device=cuda_dev,
                codec=codec,
                event=fake_event,
                in_vram=False,
            )
            store._slots[(0, 0)] = entry
            store.current_host_bytes = quantized.numel() + scales.numel() * 4
            expected = torch.ones((2, 4), dtype=torch.bfloat16)
            with mock.patch("torch.cuda.current_stream", return_value=fake_stream), mock.patch(
                "mirai.core.training.runtime.layerwise_microbatch._dequantize_int8_block",
                return_value=expected,
            ) as dequant:
                restored = store.pop(0, 0)
            dequant.assert_called_once()
            assert torch.equal(restored, expected)
        else:
            host_tensor = mock.MagicMock()
            host_tensor.numel.return_value = 8
            host_tensor.element_size.return_value = 2
            moved = torch.zeros((2, 4), dtype=torch.bfloat16)
            host_tensor.to.return_value = moved
            entry = _StoredBoundary(
                tensor=host_tensor,
                scales=None,
                orig_shape=(2, 4),
                orig_dtype=torch.bfloat16,
                device=cuda_dev,
                codec=codec,
                event=fake_event,
                in_vram=False,
            )
            store._slots[(0, 0)] = entry
            store.current_host_bytes = 16
            with mock.patch("torch.cuda.current_stream", return_value=fake_stream):
                restored = store.pop(0, 0)
            assert restored is moved
            host_tensor.to.assert_called_once_with(device=cuda_dev, non_blocking=True)
        fake_stream.wait_event.assert_called_once_with(fake_event)
        fake_event.synchronize.assert_not_called()
        assert store.current_host_bytes == 0


def test_unified_paged_pool_exclusive_host_cache_and_lifo_tail_protection() -> None:
    from mirai.core.models.compressed_weights.packed.packed_stream_cache import PackedStreamHostCache
    from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
    from mirai.core.training.residency.unified_paged_pool import PageKind, UnifiedPagedPool

    host_cache = PackedStreamHostCache(64, exclusive_vram=True)
    k0 = ("slice", "layer0.w", (0,))
    k1 = ("slice", "layer1.w", (0,))
    k_tail = ("slice", "layer3.w", (0,))
    for k, val in ((k0, 1), (k1, 2), (k_tail, 3)):
        assert host_cache.put(k, (torch.full((4,), val, dtype=torch.uint8),)) is True

    planner = DeviceResidencyPlanner(16)
    pool = UnifiedPagedPool(
        planner=planner,
        owner="vram_pool",
        capacity_bytes=8,
        page_bytes=4,
        device="cpu",
        host_cache=host_cache,
        exclusive_host_cache=True,
    )
    try:
        pool.set_lifo_tail_keys((k_tail,))
        # Admit tail weight and k0 into the 2-page pool -> both evicted from host RAM.
        h_tail, _ = pool.request(k_tail, 4, kind=PageKind.WEIGHT)
        pool.write_reference(h_tail, (torch.full((4,), 3, dtype=torch.uint8),))
        h0, _ = pool.request(k0, 4, kind=PageKind.WEIGHT)
        pool.write_reference(h0, (torch.full((4,), 1, dtype=torch.uint8),))
        assert not host_cache.contains(k_tail) and not host_cache.contains(k0)
        assert host_cache.is_vram_resident(k_tail) and host_cache.is_vram_resident(k0)

        # Requesting k1 must evict k0 (non-tail) and preserve k_tail (LIFO tail).
        h1, _ = pool.request(k1, 4, kind=PageKind.WEIGHT)
        pool.write_reference(h1, (torch.full((4,), 2, dtype=torch.uint8),))
        assert pool.current_handle(k_tail) is not None
        assert pool.current_handle(k1) is not None
        assert pool.current_handle(k0) is None
        # Evicted k0 was unmarked from VRAM residency and can enter host RAM again.
        assert not host_cache.is_vram_resident(k0)
        assert host_cache.put(k0, (torch.full((4,), 1, dtype=torch.uint8),)) is True
    finally:
        pool.close()
    assert not host_cache.is_vram_resident(k_tail)
    assert not host_cache.is_vram_resident(k1)


def test_backward_oracle_plan_bitset_lookahead_and_asymmetric_eviction_order() -> None:
    from mirai.core.training.runtime.layerwise_microbatch import (
        BackwardOraclePlan,
        RoutingRecord,
        build_backward_oracle_plan,
        experts_to_bitset,
    )

    routing_table = [
        [RoutingRecord(0, 0, union_experts=frozenset({1, 3})), RoutingRecord(0, 1, union_experts=frozenset({3, 4}))],
        [RoutingRecord(1, 0, union_experts=frozenset({0, 2})), RoutingRecord(1, 1, union_experts=frozenset({2}))],
        [RoutingRecord(2, 0, union_experts=frozenset({5})), RoutingRecord(2, 1, union_experts=frozenset({6}))],
        [RoutingRecord(3, 0, union_experts=frozenset({0, 7})), RoutingRecord(3, 1, union_experts=frozenset({7}))],
    ]
    plan = build_backward_oracle_plan(routing_table, num_layers=4, vram_tail_layers=2)
    assert isinstance(plan, BackwardOraclePlan)
    assert plan.tail_layers == frozenset({2, 3})
    assert [entry.layer_idx for entry in plan.layers] == [3, 2, 1, 0]
    assert plan.active_experts_for(0) == frozenset({1, 3, 4})
    assert plan.active_bitset_for(0) == experts_to_bitset({1, 3, 4})
    assert [e.layer_idx for e in plan.lookahead_layers(3, depth=2)] == [2, 1]

    # Generalized Belady-MIN eviction at layer 2:
    # - (3, 7): already consumed (> 2) -> evict first
    # - (1, 9): inactive in layer 1 -> evict before any active future extent
    # - (0, 1) on fast Gen5 (14 GB/s) vs (0, 3) on slow Gen4 (7 GB/s) at same distance 2:
    #   fast-SSD extent evicts before slow-SSD extent!
    # - (2, 5): current layer (distance 0) -> keep last!
    order = plan.eviction_order(
        current_layer_idx=2,
        resident_extents={
            (2, 5): (1024, 14.0),
            (0, 1): (1024, 14.0),
            (0, 3): (1024, 7.0),
            (1, 9): (1024, 7.0),
            (3, 7): (1024, 7.0),
        },
    )
    assert set(order[:2]) == {(3, 7), (1, 9)}
    assert order[2] == (0, 1)
    assert order[3] == (0, 3)
    assert order[4] == (2, 5)

    # End-to-end execute_layerwise_microbatches invokes oracle + LIFO tail + multi-layer lookahead hooks.
    seen_tails: list[tuple[int, ...]] = []
    seen_oracles: list[BackwardOraclePlan] = []
    prefetched: list[tuple[int, frozenset[int] | None]] = []

    class _OracleToyAdapter:
        def __init__(self) -> None:
            self.weights = torch.nn.ParameterList(
                [torch.nn.Parameter(torch.eye(4)) for _ in range(4)]
            )

        def num_layers(self) -> int:
            return 4

        def has_trainable_prologue(self) -> bool:
            return False

        def prologue(self, batch: dict[str, Any], *, requires_grad: bool):
            return batch["x"], None

        def forward_layer(self, layer_idx, hidden, cond_state, *, record_routing=False, replay_routing=None):
            out = hidden @ self.weights[layer_idx]
            rec = RoutingRecord(layer_idx, 0, union_experts=frozenset({layer_idx})) if record_routing else None
            return out, rec

        def epilogue_and_loss(self, hidden_last, cond_state, batch, *, grad_accum):
            loss = (hidden_last ** 2).mean() / grad_accum
            return type("LossRes", (), {"loss": loss, "loss_pre_accum": loss * grad_accum})()

        def enter_layer_residency(self, layer_idx, active_experts=None):
            from contextlib import nullcontext

            return nullcontext()

        def prefetch_layer(self, layer_idx, active_experts=None):
            prefetched.append((layer_idx, active_experts))

        def set_lifo_tail_layers(self, layers):
            seen_tails.append(tuple(layers))

        def set_backward_oracle_plan(self, oracle_plan):
            seen_oracles.append(oracle_plan)

        def release_step_leases(self):
            pass

    adapter = _OracleToyAdapter()
    metrics_dict, non_finite, exec_metrics = execute_layerwise_microbatches(
        adapter=adapter,
        grad_accum=2,
        build_batch=lambda i: {"x": torch.ones((2, 4)) * (i + 1)},
        params=list(adapter.weights),
        config=LayerwiseMicrobatchConfig(
            window=2, vram_tail_layers=2, backward_oracle_lookahead=2
        ),
    )
    assert not non_finite
    assert seen_tails == [(2, 3), ()]
    assert len(seen_oracles) == 1
    assert [idx for idx, _ in prefetched] == [2, 1, 0]
    assert exec_metrics.backward_oracle_tail_layers == 2
    assert exec_metrics.backward_oracle_active_expert_reads == 4
    assert metrics_dict["diagnostics"]["backward_oracle_tail_layers"] == 2


def test_joint_budget_reserves_host_io_before_cache_and_rejects_exhaustion():
    _, model = make_model_pair()
    adapter = SyntheticLayerwiseAdapter(model)
    history = []
    adapter.weight_cache_budget_setter = lambda: history.append
    adapter.reserved_host_io_bytes = lambda: 1024

    def run(limit):
        return execute_layerwise_microbatches(
            adapter=adapter, grad_accum=1, build_batch=make_batches(1).__getitem__,
            params=model.trainable_parameters(), config=LayerwiseMicrobatchConfig(joint_host_budget_gib=limit),
        )

    with pytest.raises(ValueError, match="I/O reservation"):
        run(1024 / 1024**3)
    assert not history
    result, _, _ = run(1)
    assert result["diagnostics"]["layerwise_reserved_host_io_bytes"] == 1024
    assert history[0] == max(history[:-1]) == 1024**3 - 1024
    assert history[-1] is None
    history.clear()
    adapter.pending_snapshot_bytes = lambda: 4096
    with pytest.raises(ValueError, match="Pending checkpoint"):
        run(5120 / 1024**3)
    assert not history
    result, _, _ = run(1)
    assert result["diagnostics"]["layerwise_pending_snapshot_bytes"] == 4096
    assert history[0] == max(history[:-1]) == 1024**3 - 5120
    assert history[-1] is None
    history.clear()
    adapter.reserved_host_warm_bytes = lambda: 2048
    with pytest.raises(ValueError, match="warm-up buffers"):
        run(3072 / 1024**3)
    assert not history
    result, _, _ = run(1)
    assert result["diagnostics"]["layerwise_reserved_host_warm_bytes"] == 2048
    assert history[0] == max(history[:-1]) == 1024**3 - 7168
    assert history[-1] is None


def test_joint_budget_counts_train_and_validation_storage_without_loading_indexed_records():
    from types import SimpleNamespace
    from mirai.core.training.runtime.layerwise_microbatch import LayerwiseDatasetStorage

    lazy = SimpleNamespace(cache_data_access_mode="indexed_safetensors")
    assert LayerwiseDatasetStorage.from_prepared_data(lazy).size == 0
    batches = make_batches(2)
    shared = batches[0]["x"]
    extra = torch.zeros(32)
    dataset = LayerwiseDatasetStorage.from_prepared_data(SimpleNamespace(
        cache_data_access_mode="full_cache", train_records=[{"view": shared[:1]}],
        val_records=[{"other": shared[1:], "extra": extra}],
    ))
    assert dataset.size == shared.nbytes + extra.nbytes
    _, model = make_model_pair()
    adapter = SyntheticLayerwiseAdapter(model)
    adapter.layerwise_dataset_storage = dataset
    history = []
    adapter.weight_cache_budget_setter = lambda: history.append

    def run(limit):
        return execute_layerwise_microbatches(
            adapter=adapter, grad_accum=2, build_batch=batches.__getitem__, params=model.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(joint_host_budget_gib=limit / 1024**3),
        )

    with pytest.raises(ValueError, match="Resident dataset"):
        run(dataset.size)
    assert not history
    result, _, _ = run(1024**3)
    assert history[0] == 1024**3 - dataset.size
    assert result["diagnostics"]["layerwise_dataset_host_bytes"] == dataset.size
    assert result["diagnostics"]["layerwise_peak_input_host_bytes"] == (
        sum(t.nbytes for batch in batches for t in batch.values()) - shared.nbytes
    )


def test_joint_budget_deduplicates_views_and_rechecks_larger_input_batches():
    from mirai.core.training.runtime.layerwise_microbatch import LayerwiseBoundaryStore

    history = []
    store = LayerwiseBoundaryStore(num_layers=2, window=2, joint_host_ram_budget_bytes=128,
                                   on_weight_cache_budget_change=history.append)
    shared = torch.zeros(16)
    batch = {"views": [shared[1:], SyntheticCondition(shared[2:])]}
    batch["cycle"] = batch
    store.retain_batch(batch)
    store.retain_batch({"same": (shared[:1],)})
    assert history == [64] and store.input_host_bytes == 64
    store.save(0, 0, torch.zeros(16, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="input batches exceeded"):
        store.retain_batch({"larger": torch.zeros(9)})
    assert history == [64, 32] and store.available_weight_cache_bytes() == 32
    store.clear()
    store.retain_batch(batch)
    assert history[-2:] == [128, 64]


def test_joint_budget_auto_window_includes_inputs_when_all_boundaries_are_in_vram():
    reference, candidate = make_model_pair()
    batches = make_batches(3)
    adapter = SyntheticLayerwiseAdapter(candidate)
    history = []
    adapter.weight_cache_budget_setter = lambda: history.append
    size = sum(t.untyped_storage().nbytes() for t in batches[0].values())
    cap = size + torch.get_rng_state().untyped_storage().nbytes()
    run_sequential(reference, batches)
    result, _, metrics = execute_layerwise_microbatches(
        adapter=adapter, grad_accum=3, build_batch=batches.__getitem__, params=candidate.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(window=3, auto_window=True, vram_tail_layers=adapter.num_layers(),
                                        joint_host_budget_gib=cap / 1024**3),
    )
    assert metrics.windows == 3 and metrics.peak_boundary_host_bytes == 0
    assert result["diagnostics"]["layerwise_peak_input_host_bytes"] == size
    assert min(history[:-1]) == 0 and history[-1] is None
    assert_parameter_gradients_equal(reference, candidate)


def test_joint_budget_counts_replay_routes_and_rng_across_spaced_anchors():
    reference, candidate = make_model_pair()
    batches = make_batches(3)
    history = []

    class Routed(SyntheticLayerwiseAdapter):
        def forward_layer(self, layer_idx, *args, **kwargs):
            output, route = super().forward_layer(layer_idx, *args, **kwargs)
            if route is not None:
                # The slice retains the whole CPU allocation.
                route = RoutingRecord(layer_idx, 0, expert_indices=(torch.arange(16)[:3],))
            else:
                assert kwargs["replay_routing"].expert_indices[0].tolist() == [0, 1, 2]
            return output, route

    adapter = Routed(candidate)
    adapter.weight_cache_budget_setter = lambda: history.append
    run_sequential(reference, batches)
    result, _, metrics = execute_layerwise_microbatches(
        adapter=adapter, grad_accum=3, build_batch=batches.__getitem__, params=candidate.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(window=2, joint_host_budget_gib=1, checkpoint_interval=2,
                                        rng_mode="per_microbatch_fork"),
    )
    rng_size = torch.get_rng_state().untyped_storage().nbytes()
    expected = 2 * (rng_size + adapter.num_layers() * (rng_size + 16 * 8))
    assert result["diagnostics"]["layerwise_peak_replay_host_bytes"] == expected
    inputs = sum(t.untyped_storage().nbytes() for batch in batches[:2] for t in batch.values())
    assert result["diagnostics"]["layerwise_peak_input_host_bytes"] == inputs
    assert min(history[:-1]) == 1024**3 - expected - metrics.peak_boundary_host_bytes - inputs
    assert history[-2:] == [1024**3, None]
    assert_parameter_gradients_equal(reference, candidate)


@pytest.mark.parametrize("fail", [False, True])
def test_joint_budget_reserves_route_scratch_before_host_clone(fail):
    from mirai.core.models.magi2_preview.layerwise_adapter import _RouteCapture
    from mirai.core.training.runtime.layerwise_microbatch import route_capture_reservation

    reference, candidate = make_model_pair()
    batches = make_batches(2)
    history = []
    ids = torch.arange(64).reshape(2, 8, 4)

    class Routed(SyntheticLayerwiseAdapter):
        def forward_layer(self, layer_idx, *args, **kwargs):
            output, route = super().forward_layer(layer_idx, *args, **kwargs)
            if route is None:
                assert route_capture_reservation.get() is None
                assert torch.equal(kwargs["replay_routing"].expert_indices[0].long(), ids)
                return output, route
            before = history[-1]
            staged = _RouteCapture.stage(ids, 64, False)
            assert before - history[-1] >= ids.nbytes * 2
            if fail:
                raise RuntimeError("routing aborted")
            return output, RoutingRecord(layer_idx, 0, expert_indices=(staged.resolve(64)[0],))

    adapter = Routed(candidate)
    adapter.weight_cache_budget_setter = lambda: history.append

    def run():
        return execute_layerwise_microbatches(
            adapter=adapter, grad_accum=2, build_batch=batches.__getitem__, params=candidate.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(window=2, joint_host_budget_gib=1),
        )

    if fail:
        with pytest.raises(RuntimeError, match="routing aborted"):
            run()
    else:
        run_sequential(reference, batches)
        result, _, _ = run()
        assert result["diagnostics"]["layerwise_peak_route_capture_bytes"] >= ids.nbytes * 2
        assert_parameter_gradients_equal(reference, candidate)
    assert history[-2:] == [1024**3, None] and route_capture_reservation.get() is None


def test_joint_budget_rejects_replay_overflow_and_restores_cache():
    _, model = make_model_pair()
    adapter = SyntheticLayerwiseAdapter(model)
    history = []
    adapter.weight_cache_budget_setter = lambda: history.append
    with pytest.raises(ValueError, match="replay state exceeded"):
        execute_layerwise_microbatches(
            adapter=adapter, grad_accum=1, build_batch=make_batches(1).__getitem__,
            params=model.trainable_parameters(), config=LayerwiseMicrobatchConfig(joint_host_budget_gib=1 / 1024**3),
        )
    assert history == [1, 1, None]


@pytest.mark.parametrize("fail", [False, True])
def test_joint_budget_restoration_and_gradient_parity(fail):
    reference, candidate = make_model_pair()
    batches = make_batches(3)
    adapter = SyntheticLayerwiseAdapter(candidate)
    history = []
    adapter.weight_cache_budget_setter = lambda: history.append

    def run():
        return execute_layerwise_microbatches(
            adapter=adapter, grad_accum=3, build_batch=batches.__getitem__,
            params=candidate.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(window=2, joint_host_budget_gib=1, boundary_prefetch=True),
        )

    if fail:
        with mock.patch.object(adapter, "forward_layer", side_effect=RuntimeError("forward aborted")):
            with pytest.raises(RuntimeError, match="forward aborted"):
                run()
    else:
        run_sequential(reference, batches)
        run()
        assert_parameter_gradients_equal(reference, candidate)
    assert history[0] == 1024**3
    assert min(history[:-1]) < history[0]
    assert history[-1] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("codec", ["bf16", "int8_block256", "fp8_block256", "fp8_block256_outlier", "int8_block256_outlier"])
def test_boundary_return_stream_preserves_values_and_releases_aborted_slot(codec):
    value = torch.arange(513, dtype=torch.float32, device="cuda").bfloat16()
    store = LayerwiseBoundaryStore(num_layers=2, window=2, codec=codec, budget_gib=1)
    store.save(0, 0, value)
    store.save(0, 1, value)
    used = store.current_host_bytes
    store.prefetch(0, 0)
    store.prefetch(0, 1)
    assert store._pending_return[0] == (0, 0)
    assert store.current_host_bytes == used
    actual = store.pop(0, 0)
    expected = store.pop(0, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    store.save(1, 0, value)
    store.prefetch(1, 0)
    store.clear()
    assert store._pending_return is None
    assert store.current_host_bytes == 0


def test_joint_host_ram_budget_planner_and_dynamic_boundary_coupling() -> None:
    from mirai.core.training.runtime.layerwise_microbatch import (
        JointHostRamPlan,
        plan_joint_host_ram_budget,
    )

    gib = 1024 ** 3
    # Total host RAM = 64 GiB, weight working set = 48 GiB, 32 layers, M=4, 256 MiB BF16 boundary.
    # Full BF16 boundaries need 32 * 4 * 0.25 GiB = 32 GiB -> leaves 32 GiB for weights (16 GiB SSD read).
    # INT8 boundaries halve RAM to ~16 GiB -> leaves ~48 GiB for weights (0 SSD read!) at tiny compress cost.
    plan_int8 = plan_joint_host_ram_budget(
        total_host_ram_budget_bytes=64 * gib,
        num_layers=32,
        window=4,
        boundary_bytes_bf16=256 * (1024 ** 2),
        weight_working_set_bytes=48 * gib,
        ssd_bandwidth_gbps=20.0,
        allow_int8_codec=True,
    )
    assert isinstance(plan_int8, JointHostRamPlan)
    assert plan_int8.boundary_codec == "int8_block256"
    assert plan_int8.boundary_host_bytes + plan_int8.weight_cache_bytes <= 64 * gib
    assert plan_int8.incremental_ssd_read_bytes < 2 * gib

    # With allow_int8_codec=False, strictly keeps bit-exact BF16 and respects the joint cap.
    plan_bf16 = plan_joint_host_ram_budget(
        total_host_ram_budget_bytes=64 * gib,
        num_layers=32,
        window=4,
        boundary_bytes_bf16=256 * (1024 ** 2),
        weight_working_set_bytes=48 * gib,
        ssd_bandwidth_gbps=20.0,
        recompute_ms_per_layer=2.0,
        allow_int8_codec=False,
    )
    assert plan_bf16.boundary_codec == "bf16"
    assert plan_bf16.boundary_host_bytes + plan_bf16.weight_cache_bytes <= 64 * gib
    assert plan_bf16.estimated_step_overhead_ms <= plan_bf16.incremental_ssd_read_bytes / (20.0 * 1e6) + plan_bf16.recompute_layers * 4 * 2.0 + 1e-6

    # Dynamic coupling callback on LayerwiseBoundaryStore tracks remaining weight-cache bytes.
    observed_budgets: list[int] = []
    store = LayerwiseBoundaryStore(
        num_layers=2,
        window=1,
        codec="bf16",
        budget_gib=1.0,
        joint_host_ram_budget_bytes=1024,
        on_weight_cache_budget_change=observed_budgets.append,
    )
    assert store.available_weight_cache_bytes() == 1024
    store.save(0, 0, torch.zeros((4, 8), dtype=torch.bfloat16))  # 64 bytes
    assert store.available_weight_cache_bytes() == 960
    _ = store.pop(0, 0)
    assert store.available_weight_cache_bytes() == 1024
    store.clear()
    assert observed_budgets == [960, 1024, 1024]

    # Joint cap is enforced at both check_budget() and save() even when budget_gib is larger.
    tight_store = LayerwiseBoundaryStore(
        num_layers=2,
        window=1,
        codec="bf16",
        budget_gib=1.0,
        joint_host_ram_budget_bytes=32,
    )
    with pytest.raises(ValueError, match="exceeding budget"):
        tight_store.check_budget(torch.zeros((4, 8), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="exceeded its host RAM budget"):
        tight_store.save(0, 0, torch.zeros((4, 8), dtype=torch.bfloat16))

    # Tiny int8 boundary estimation matches padded 256-byte block + 4-byte scale (260 bytes).
    tiny_plan = plan_joint_host_ram_budget(
        total_host_ram_budget_bytes=4096,
        num_layers=1,
        window=1,
        boundary_bytes_bf16=2,
        weight_working_set_bytes=0,
        allow_int8_codec=True,
        compress_ms_per_boundary=0.0,
    )
    assert tiny_plan.boundary_codec == "bf16"
    tiny_store = LayerwiseBoundaryStore(num_layers=1, window=1, codec="int8_block256", budget_gib=1.0)
    assert tiny_store.estimate_host_bytes_per_boundary(torch.zeros((1,), dtype=torch.bfloat16)) == 260
    forced_int8 = plan_joint_host_ram_budget(
        total_host_ram_budget_bytes=4096,
        num_layers=1,
        window=1,
        boundary_bytes_bf16=512,
        weight_working_set_bytes=4096,
        allow_int8_codec=True,
        compress_ms_per_boundary=0.0,
    )
    assert forced_int8.boundary_codec == "int8_block256"
    assert forced_int8.boundary_host_bytes == 260


def test_tail_hook_failure_still_releases_step_leases() -> None:
    leases_released = 0

    class _FailingTailAdapter:
        def __init__(self) -> None:
            self.weights = [torch.nn.Parameter(torch.eye(4)) for _ in range(2)]

        def num_layers(self) -> int:
            return 2

        def prepare_microbatch(self, batch, *, micro_idx):
            return batch["x"], {}

        def run_layer(self, layer_idx, hidden, cond_state, *, micro_idx, record_active_experts=None):
            return hidden @ self.weights[layer_idx]

        def epilogue_and_loss(self, hidden_last, cond_state, batch, *, grad_accum):
            loss = (hidden_last ** 2).mean() / grad_accum
            return type("LossRes", (), {"loss": loss, "loss_pre_accum": loss * grad_accum})()

        def enter_layer_residency(self, layer_idx, active_experts=None):
            from contextlib import nullcontext

            return nullcontext()

        def set_lifo_tail_layers(self, layers):
            if not layers:
                raise RuntimeError("tail hook boom")

        def release_step_leases(self):
            nonlocal leases_released
            leases_released += 1

    adapter = _FailingTailAdapter()
    with pytest.raises(RuntimeError, match="tail hook boom"):
        execute_layerwise_microbatches(
            adapter=adapter,
            grad_accum=1,
            build_batch=lambda _i: {"x": torch.ones((2, 4))},
            params=list(adapter.weights),
            config=LayerwiseMicrobatchConfig(window=1, vram_tail_layers=1),
        )
    assert leases_released == 1


def test_boundary_spill_handles_partial_raw_io_and_rejects_short_eof(tmp_path) -> None:
    from mirai.core.training.runtime.layerwise_microbatch import _BoundarySpill

    class _PartialRawFile:
        def __init__(self, chunk_limit: int, *, fail_write_zero: bool = False, truncate_read: int | None = None):
            self.data = bytearray()
            self.pos = 0
            self.chunk_limit = chunk_limit
            self.fail_write_zero = fail_write_zero
            self.truncate_read = truncate_read
            self.write_calls = 0
            self.read_calls = 0

        def seek(self, offset: int) -> int:
            self.pos = offset
            return self.pos

        def write(self, buf: memoryview) -> int:
            self.write_calls += 1
            if self.fail_write_zero:
                return 0
            n = min(len(buf), self.chunk_limit)
            end = self.pos + n
            if end > len(self.data):
                self.data.extend(b"\x00" * (end - len(self.data)))
            self.data[self.pos:end] = bytes(buf[:n])
            self.pos = end
            return n

        def readinto(self, buf: memoryview) -> int:
            self.read_calls += 1
            limit = len(self.data) if self.truncate_read is None else min(len(self.data), self.truncate_read)
            avail = max(0, limit - self.pos)
            n = min(len(buf), self.chunk_limit, avail)
            if n == 0:
                return 0
            buf[:n] = self.data[self.pos:self.pos + n]
            self.pos += n
            return n

        def close(self) -> None:
            pass

    cfg = LayerwiseMicrobatchConfig(
        window=2,
        spill_dir=str(tmp_path),
        spill_layers=1,
        spill_window_mib=4,
        spill_run_mib=16,
    )
    src = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
    size = src.numel() * src.element_size()
    spill = _BoundarySpill(cfg, size, size * 2)
    spill.file.close()

    partial = _PartialRawFile(chunk_limit=19)
    spill.file = partial
    spill.save((0, 0), src)
    assert partial.write_calls > 1
    restored = spill.restore((0, 0))
    assert partial.read_calls > 1
    assert torch.equal(restored, src)

    # Premature EOF must raise OSError
    partial.truncate_read = size - 7
    with pytest.raises(OSError, match="Corrupt or incomplete boundary spill"):
        spill.restore((0, 0))

    # Corrupt byte must fail CRC32 check
    partial.truncate_read = None
    partial.data[5] ^= 0xFF
    with pytest.raises(OSError, match="Corrupt or incomplete boundary spill"):
        spill.restore((0, 0))

    # Zero-progress raw write must raise OSError
    spill.file = _PartialRawFile(chunk_limit=19, fail_write_zero=True)
    with pytest.raises(OSError, match="Short boundary spill write"):
        spill.save((1, 0), src)


def test_layerwise_phase_separated_packed_traffic_accounting(tmp_path) -> None:
    """Layerwise execution accounts packed storage bytes separately for F, reconstruct, replay, and B."""
    from safetensors.torch import save_file
    from mirai.core.models.compressed_weights.packed.packed_stream import StreamingPackedTensorMapping
    from mirai.core.models.compressed_weights.packed.packed_trace import PackedStorageCounter, packed_phase

    shard = tmp_path / "weights.safetensors"
    save_file({"w": torch.arange(64, dtype=torch.uint8).reshape(8, 8)}, shard)

    # Unit check on PackedStorageCounter phase attribution without capture_packed_traffic.
    parent = PackedStorageCounter()
    child = PackedStorageCounter(parent=parent)
    with StreamingPackedTensorMapping(shard) as reader:
        with parent.measure():
            with child.measure(), packed_phase("forward", 0, 0):
                with reader.borrow_packed_fields(["w"], [0, 1], device="cpu"):
                    pass
            with packed_phase("replay", 0, 0):
                with reader.borrow_packed_fields(["w"], [2], device="cpu"):
                    pass
            with packed_phase("backward", 0, 0):
                with reader.borrow_packed_fields(["w"], [3, 4, 5], device="cpu"):
                    pass
    assert child.phase_bytes("forward") == 16
    assert parent.phase_bytes("forward") == 16
    assert parent.phase_bytes("replay") == 8
    assert parent.phase_bytes("backward") == 24
    assert parent.snapshot_by_phase()["backward"]["storage_bytes"] == 24

    # End-to-end check inside execute_layerwise_microbatches across F / reconstruct / replay / B.
    model = SyntheticLayerwiseModel()
    adapter = SyntheticLayerwiseAdapter(model)
    batches = make_batches(2)
    orig_forward = adapter.forward_layer

    with StreamingPackedTensorMapping(shard) as reader:
        def traced_forward(layer_idx, hidden, cond, *, record_routing=False, replay_routing=None):
            row = layer_idx % 8
            with reader.borrow_packed_fields(["w"], [row], device="cpu"):
                pass
            out, rec = orig_forward(
                layer_idx, hidden, cond, record_routing=record_routing, replay_routing=replay_routing
            )
            if out.requires_grad:
                def _on_grad(grad):
                    with reader.borrow_packed_fields(["w"], [(row + 1) % 8], device="cpu"):
                        pass
                    return grad
                out.register_hook(_on_grad)
            return out, rec

        adapter.forward_layer = traced_forward
        result, aborted, metrics = execute_layerwise_microbatches(
            adapter=adapter,
            grad_accum=2,
            build_batch=batches.__getitem__,
            params=model.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(window=2, checkpoint_interval=2),
        )
    assert not aborted
    assert metrics.packed_storage_bytes_forward > 0
    assert metrics.packed_storage_bytes_reconstruct > 0
    assert metrics.packed_storage_bytes_replay > 0
    assert metrics.packed_storage_bytes_backward > 0
    phase_diag = result["diagnostics"]["layerwise_packed_phase_bytes"]
    assert phase_diag["forward"]["storage_bytes"] == metrics.packed_storage_bytes_forward
    assert phase_diag["reconstruct"]["storage_bytes"] == metrics.packed_storage_bytes_reconstruct
    assert phase_diag["replay"]["storage_bytes"] == metrics.packed_storage_bytes_replay
    assert phase_diag["backward"]["storage_bytes"] == metrics.packed_storage_bytes_backward


@pytest.mark.parametrize("codec", ["int4_block128", "int4_block128_outlier"])
def test_int4_block128_boundary_codec_exact_bytes_sqnr_shapes_and_fail_closed(codec: str) -> None:
    from mirai.config.schema import ConfigError, TrainingConfig
    from mirai.core.training.residency.activation_compression import (
        decode_int4_block128,
        encode_int4_block128,
        fwht_block128,
    )
    from mirai.core.training.runtime.layerwise_microbatch import estimate_boundary_codec_bytes

    outlier = codec.endswith("_outlier")
    # 1. Orthonormal FWHT-128 self-inverse check.
    torch.manual_seed(2026)
    probe = torch.randn(17, 128, dtype=torch.float32)
    roundtrip_fwht = fwht_block128(fwht_block128(probe))
    torch.testing.assert_close(roundtrip_fwht, probe, rtol=1e-4, atol=1e-5)

    # 2. Realistic multi-dimensional hidden states (mHC=4, non-contiguous, odd sizes, zero blocks).
    mhc4 = torch.randn(2, 4, 17, 32, dtype=torch.bfloat16)
    if outlier:
        mhc4[0, 1, 3, 5] = 42.0
        mhc4[1, 3, 11, 29] = -37.5
    mhc4_noncontig = mhc4.transpose(1, 2)
    assert not mhc4_noncontig.is_contiguous()

    expected_bytes = ((mhc4_noncontig.numel() + 127) // 128) * (76 if outlier else 68)
    assert estimate_boundary_codec_bytes(mhc4_noncontig.numel(), codec) == expected_bytes

    store = LayerwiseBoundaryStore(num_layers=2, window=1, codec=codec, budget_gib=1.0)
    assert store.estimate_host_bytes_per_boundary(mhc4_noncontig) == expected_bytes
    store.save(0, 0, mhc4_noncontig)
    assert store.current_host_bytes == expected_bytes
    restored = store.pop(0, 0)
    assert store.current_host_bytes == 0
    assert restored.shape == mhc4_noncontig.shape
    assert restored.dtype == mhc4_noncontig.dtype
    assert restored.device == mhc4_noncontig.device
    assert torch.isfinite(restored).all()

    # SQNR >= 18 dB on Gaussian + outlier activations.
    ref = mhc4_noncontig.float()
    err = ref - restored.float()
    sqnr_db = 10.0 * math.log10(float(ref.square().sum()) / max(float(err.square().sum()), 1e-12))
    assert sqnr_db >= 18.0, f"{codec} SQNR too low: {sqnr_db:.2f} dB"

    # Zero blocks, odd length, empty tensor.
    for sample in (
        torch.zeros(513, dtype=torch.bfloat16),
        torch.randn(1, dtype=torch.bfloat16),
        torch.empty((0, 4, 8), dtype=torch.bfloat16),
    ):
        packed, meta = encode_int4_block128(sample, outlier=outlier)
        rec = decode_int4_block128(packed, meta, tuple(sample.shape), sample.dtype, sample.device, outlier=outlier)
        assert rec.shape == sample.shape and rec.dtype == sample.dtype
        assert packed.numel() * packed.element_size() + meta.numel() * meta.element_size() == estimate_boundary_codec_bytes(sample.numel(), codec)
        if sample.numel() > 0 and bool((sample == 0).all()):
            assert torch.equal(rec, sample)

    # 3. Fail-closed on NaN and +/-Inf.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad = torch.zeros(130, dtype=torch.float32)
        bad[17] = bad_val
        with pytest.raises(ValueError, match="NaN or Inf"):
            encode_int4_block128(bad, outlier=outlier)

    # 4. End-to-end layerwise replay parity, new autograd leaf, and byte savings vs int8/bf16.
    first, second = make_model_pair()
    bf16_model, int8_model = make_model_pair()
    batches = make_batches(4)
    _, (_, nonfinite1, metrics1) = run_layerwise(first, batches, window=4, codec=codec)
    _, (_, nonfinite2, metrics2) = run_layerwise(second, batches, window=4, codec=codec)
    _, (_, _, bf16_metrics) = run_layerwise(bf16_model, batches, window=4, codec="bf16")
    _, (_, _, int8_metrics) = run_layerwise(int8_model, batches, window=4, codec="int8_block256")
    assert not nonfinite1 and not nonfinite2
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in first.trainable_parameters())
    assert_parameter_gradients_equal(first, second)
    assert 0 < metrics1.peak_boundary_host_bytes < int8_metrics.peak_boundary_host_bytes < bf16_metrics.peak_boundary_host_bytes

    # 5. Config acceptance + disabled default + fail-closed sparse-checkpoint barriers.
    cfg_default = TrainingConfig.from_dict({})
    assert cfg_default.training.layerwise_boundary_codec == "bf16"
    cfg_enabled = TrainingConfig.from_dict({
        "training": {"grad_accum_schedule": "layerwise", "layerwise_boundary_codec": codec.upper()},
    })
    assert cfg_enabled.training.layerwise_boundary_codec == codec
    with pytest.raises(ConfigError, match="layerwise_checkpoint_interval"):
        TrainingConfig.from_dict({
            "training": {
                "grad_accum_schedule": "layerwise",
                "layerwise_boundary_codec": codec,
                "layerwise_checkpoint_interval": 2,
            },
        })
    with pytest.raises(ValueError, match="Sparse checkpoints require the bf16 boundary codec"):
        LayerwiseMicrobatchConfig(boundary_codec=codec, checkpoint_interval=2).resolve_window(4)


def test_dp_max_segment_length_counterexample_enforced_in_both_planners() -> None:
    from mirai.core.training.runtime.layerwise_microbatch import (
        plan_replay_anchors,
        plan_tiered_checkpoints,
    )

    # Counterexample: 8 layers, 2 anchors (interval=4), expensive layer 0.
    costs = [100.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    unconstrained = plan_replay_anchors(costs, count=2)
    # Without cap, DP puts anchor 0 on [0..1) and anchor 1 on [1..8) (length 7 > 4).
    assert unconstrained == (0, 1, 1, 1, 1, 1, 1, 1)

    constrained = plan_replay_anchors(costs, count=2, max_segment_length=4)
    assert constrained == (0, 0, 0, 0, 4, 4, 4, 4)
    for anchor in set(constrained):
        assert constrained.count(anchor) <= 4

    tiered_uncapped, _ = plan_tiered_checkpoints(costs, host_slots=2, device_slots=0, offload_ms=1.0, reload_ms=0.5)
    assert max(tiered_uncapped.count(a) for a in set(tiered_uncapped)) > 4

    tiered_capped, resident = plan_tiered_checkpoints(
        costs, host_slots=2, device_slots=0, offload_ms=1.0, reload_ms=0.5, max_segment_length=4
    )
    assert tiered_capped == (0, 0, 0, 0, 4, 4, 4, 4)
    assert resident == frozenset()

    # With device slots + host slots, still respects max_segment_length=4.
    tiered_mixed, resident_mixed = plan_tiered_checkpoints(
        costs, host_slots=1, device_slots=1, offload_ms=1.0, reload_ms=0.5, max_segment_length=4
    )
    assert max(tiered_mixed.count(a) for a in set(tiered_mixed)) <= 4
    assert len(resident_mixed) == 1

    # Infeasible max_segment_length fails closed.
    with pytest.raises(ValueError, match="max_segment_length"):
        plan_replay_anchors(costs, count=1, max_segment_length=4)
    with pytest.raises(ValueError, match="max_segment_length"):
        plan_tiered_checkpoints(costs, host_slots=1, device_slots=0, offload_ms=1.0, reload_ms=0.5, max_segment_length=4)


def test_async_compressed_boundary_reload_pageable_exception_and_post_restore_release() -> None:
    from mirai.config.schema import ConfigError, TrainingConfig

    sample = torch.randn(2, 4, 16, 16, dtype=torch.bfloat16)
    store = LayerwiseBoundaryStore(
        num_layers=2,
        window=1,
        codec="int4_block128",
        budget_gib=1.0,
        pinned_boundary_layers=0,  # pageable path
        async_compress=True,
        unified_boundary_budget=True,
    )
    store.save(0, 0, sample)
    assert store.async_compress_saves == 1
    saved_bytes = store.current_host_bytes
    assert saved_bytes > 0

    # Repeated anchor reload keeps slot and bytes intact.
    r1 = store.reload_anchor(0, 0)
    r2 = store.reload_anchor(0, 0)
    torch.testing.assert_close(r1, r2, rtol=0, atol=0)
    assert store.current_host_bytes == saved_bytes

    # Budget accounting must NOT drop before restore completes, and exception preserves slot/accounting.
    observed_during_restore: list[int] = []
    orig_take = store._take_return

    def failing_take(key, entry):
        observed_during_restore.append(store.current_host_bytes)
        raise RuntimeError("simulated restore failure")

    store._take_return = failing_take
    with pytest.raises(RuntimeError, match="simulated restore failure"):
        store.pop(0, 0)
    assert observed_during_restore == [saved_bytes]
    assert store.current_host_bytes == saved_bytes
    assert (0, 0) in store._slots

    # Successful pop releases accounting strictly after restore returns.
    observed_during_restore.clear()

    def tracking_take(key, entry):
        observed_during_restore.append(store.current_host_bytes)
        return orig_take(key, entry)

    store._take_return = tracking_take
    restored = store.pop(0, 0)
    assert observed_during_restore == [saved_bytes]
    assert store.current_host_bytes == 0
    assert restored.shape == sample.shape

    # Exception cleanup via clear().
    store.save(0, 0, sample)
    store.clear()
    assert store.current_host_bytes == 0

    # End-to-end async_compress + route_local_replay parity.
    first, second = make_model_pair()
    batches = make_batches(4)
    res1, (_, nf1, _) = run_layerwise(first, batches, window=4, codec="int4_block128")
    res2, nf2, _ = execute_layerwise_microbatches(
        adapter=SyntheticLayerwiseAdapter(second),
        grad_accum=4,
        build_batch=batches.__getitem__,
        params=second.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(
            window=4,
            boundary_codec="int4_block128",
            boundary_async_compress=True,
            route_local_replay=True,
        ),
    )
    assert not nf1 and not nf2
    assert res2["diagnostics"]["layerwise_async_compress_saves"] > 0
    assert_parameter_gradients_equal(first, second)

    # Default-off and config validation.
    default_cfg = TrainingConfig.from_dict({})
    assert default_cfg.training.layerwise_boundary_async_compress is False
    assert default_cfg.training.layerwise_traffic_aware_checkpointing is False
    assert default_cfg.memory.residency_unified_boundary_budget is False
    with pytest.raises(ConfigError, match="layerwise_boundary_async_compress"):
        TrainingConfig.from_dict({"training": {"layerwise_boundary_async_compress": True}})
    with pytest.raises(ConfigError, match="layerwise_traffic_aware_checkpointing"):
        TrainingConfig.from_dict({"training": {"layerwise_traffic_aware_checkpointing": True}})


def test_unified_budget_counterexample_all_codecs_and_traffic_aware_checkpointing() -> None:
    from mirai.core.training.residency.residency_plan import EvictionChurnTracker
    from mirai.core.training.runtime.layerwise_microbatch import plan_joint_host_ram_budget

    # Counterexample: 100 B budget cannot fit a 128 B boundary -> fail closed before allocation.
    with pytest.raises(ValueError, match="mandatory first layer boundary anchor"):
        plan_joint_host_ram_budget(
            total_host_ram_budget_bytes=100,
            num_layers=4,
            window=1,
            boundary_bytes_bf16=128,
            weight_working_set_bytes=0,
            require_first_anchor=True,
        )

    store = LayerwiseBoundaryStore(
        num_layers=4,
        window=1,
        codec="bf16",
        budget_gib=0.0,
        joint_host_ram_budget_bytes=100,
        unified_boundary_budget=True,
    )
    with pytest.raises(ValueError, match="mandatory first layer boundary anchor"):
        store.check_budget(torch.zeros(64, dtype=torch.bfloat16))

    # All-codec planner picks int4_block128 when RAM is tight for bf16/int8, enforcing retained >= 1 and DMA overhead.
    gib = 1024 ** 3
    plan = plan_joint_host_ram_budget(
        total_host_ram_budget_bytes=20 * gib,
        num_layers=16,
        window=4,
        boundary_bytes_bf16=256 * (1024 ** 2),
        weight_working_set_bytes=16 * gib,
        allowed_codecs=("bf16", "int8_block256", "fp8_block256", "int4_block128", "int4_block128_outlier"),
        require_first_anchor=True,
        include_dma_double_buffer=True,
    )
    assert plan.boundary_codec in {"int4_block128", "int4_block128_outlier"}
    assert plan.retained_host_layers >= 1
    assert plan.boundary_host_bytes + plan.weight_cache_bytes <= 20 * gib

    # Traffic-aware checkpointing shifts anchors using per-layer eviction churn.
    tracker = EvictionChurnTracker()
    for i in range(3):
        tracker.record_eviction((0, i), 16 << 20, layer_idx=0)
        tracker.record_admission((0, i), 16 << 20, layer_idx=0)
    model = SyntheticLayerwiseModel()
    batches = make_batches(2)
    result, nonfinite, _ = execute_layerwise_microbatches(
        adapter=SyntheticLayerwiseAdapter(model),
        grad_accum=2,
        build_batch=batches.__getitem__,
        params=model.trainable_parameters(),
        config=LayerwiseMicrobatchConfig(
            window=2,
            checkpoint_interval=2,
            traffic_aware_checkpointing=True,
            unified_boundary_budget=True,
        ),
        churn_tracker=tracker,
    )
    assert not nonfinite
    assert result["diagnostics"]["layerwise_traffic_penalties"][0] > 0.0


def test_int4_codec_unified_dma_and_churn_contracts(tmp_path) -> None:
    from mirai.config.schema import ConfigError, TrainingConfig
    from mirai.core.training.residency.activation_compression import (
        decode_int4_block128,
        encode_int4_block128,
    )
    from mirai.core.training.residency.residency_plan import EvictionChurnTracker
    from mirai.core.training.runtime.layerwise_microbatch import plan_joint_host_ram_budget

    # FWHT codec stays FP32 under bf16 autocast and fails closed on 1e38 overflow.
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        packed, meta = encode_int4_block128(x, outlier=True)
        restored = decode_int4_block128(packed, meta, tuple(x.shape), x.dtype, x.device, outlier=True)
    cos = torch.nn.functional.cosine_similarity(x.float().reshape(1, -1), restored.float().reshape(1, -1)).item()
    assert cos > 0.99
    huge = torch.full((1, 128), 1e38, dtype=torch.float32)
    with pytest.raises(ValueError, match="overflowed during FWHT"):
        encode_int4_block128(huge)

    # Unified DMA reservation is deducted from weight cache budget and cleared on clear().
    budget_updates: list[int] = []
    store = LayerwiseBoundaryStore(
        num_layers=2,
        window=1,
        codec="bf16",
        budget_gib=0.0,
        joint_host_ram_budget_bytes=1024,
        async_compress=True,
        unified_boundary_budget=True,
        on_weight_cache_budget_change=budget_updates.append,
    )
    t = torch.zeros(64, dtype=torch.bfloat16)  # 128 B
    store.check_budget(t)
    assert store._active_dma_reservation_bytes == 256
    assert store.available_weight_cache_bytes() == 1024 - 256
    store.save(0, 0, t)
    assert store.available_weight_cache_bytes() == 1024 - 256 - 128
    assert budget_updates[-1] == 1024 - 256 - 128
    store.clear()
    assert store._active_dma_reservation_bytes == 0
    assert store.available_weight_cache_bytes() == 1024

    # traffic_aware_checkpointing + spill is rejected in both schema and config.
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    with pytest.raises(ValueError, match="Boundary spill requires"):
        LayerwiseMicrobatchConfig(
            checkpoint_interval=1,
            traffic_aware_checkpointing=True,
            spill_dir=str(spill_dir),
            spill_layers=1,
            spill_window_mib=1,
            spill_run_mib=1,
        ).resolve_window(2)
    with pytest.raises(ConfigError, match="fixed bf16 checkpoint placement"):
        TrainingConfig.from_dict(
            {
                "training": {
                    "grad_accum_schedule": "layerwise",
                    "layerwise_checkpoint_interval": 1,
                    "layerwise_traffic_aware_checkpointing": True,
                    "layerwise_spill_dir": str(spill_dir),
                    "layerwise_spill_layers": 1,
                    "layerwise_spill_window_mib": 1,
                    "layerwise_spill_run_mib": 1,
                }
            }
        )

    # Live churn tracking records real admissions/evictions during layerwise execution.
    class _TrafficAdapter(SyntheticLayerwiseAdapter):
        def layer_traffic_bytes(self, layer_idx: int) -> int:
            return (layer_idx + 1) * (4 << 20)

    live_tracker = EvictionChurnTracker()
    model = SyntheticLayerwiseModel()
    batches = make_batches(2)
    for _ in range(2):
        _, nf, _ = execute_layerwise_microbatches(
            adapter=_TrafficAdapter(model),
            grad_accum=2,
            build_batch=batches.__getitem__,
            params=model.trainable_parameters(),
            config=LayerwiseMicrobatchConfig(
                window=2,
                checkpoint_interval=2,
                traffic_aware_checkpointing=True,
            ),
            churn_tracker=live_tracker,
        )
        assert not nf
    assert live_tracker.admissions > 0
    assert live_tracker.evictions > 0
    assert live_tracker.re_admissions > 0

    # Invalid boundary_bytes_int8 override fails closed.
    with pytest.raises(ValueError, match="boundary_bytes_int8"):
        plan_joint_host_ram_budget(
            total_host_ram_budget_bytes=1 << 20,
            num_layers=4,
            window=1,
            boundary_bytes_bf16=1024,
            boundary_bytes_int8=0,
            weight_working_set_bytes=0,
            allow_int8_codec=True,
        )
    with pytest.raises(ValueError, match="boundary_bytes_int8"):
        plan_joint_host_ram_budget(
            total_host_ram_budget_bytes=1 << 20,
            num_layers=4,
            window=1,
            boundary_bytes_bf16=1024,
            boundary_bytes_int8=-1,
            weight_working_set_bytes=0,
            allow_int8_codec=True,
        )


@pytest.mark.parametrize("deferred", [False, True])
def test_invalid_loss_microbatch_events(deferred):
    p = nn.Parameter(torch.tensor(1.0))
    batches = []
    events = []

    def compute(i):
        batches.append(i)
        loss = (p if i == 0 else torch.tensor(float("nan"))) if deferred else p * float("nan")
        return SimpleNamespace(
            loss=loss, loss_pre_accum=loss * 2, timesteps=[1], loss_weights=[1],
            per_sample_loss=[1], weighted_loss=[1], auxiliary_losses={}, diagnostics={},
        )

    result = accumulate_training_gradients(
        trainer=SimpleNamespace(compute_loss_result=compute), grad_accum=2,
        build_batch=lambda i: i, params=[p], gradient_cpu_offload=False,
        defer_step_events=deferred, on_backward_completed=events.append if deferred else None,
    )
    assert result.non_finite_loss
    if deferred:
        assert batches == [0, 1] and events == [1.0]
    else:
        assert p.grad is None and batches == [0]


@pytest.mark.parametrize("bad_index", [None, 7])
def test_step_statistics_single_transfer(monkeypatch, bad_index):
    from mirai.core.training.runtime import execution

    p = nn.Parameter(torch.tensor(1.0))
    def compute(i):
        loss = p * (float("nan") if i == bad_index else i + 1)
        vector = torch.full((1 + i % 2,), i)
        return SimpleNamespace(
            loss=loss, loss_pre_accum=loss * 16, timesteps=vector, loss_weights=vector + 1,
            per_sample_loss=vector + 2, weighted_loss=vector + 3,
            auxiliary_losses={"a": loss}, diagnostics={"nested": [vector, True]},
        )

    calls = []
    events = []

    def track(owner, name):
        original = getattr(owner, name)
        def counted(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)
        monkeypatch.setattr(owner, name, counted)

    for name in ("item", "cpu", "tolist", "__bool__"):
        track(torch.Tensor, name)
    for name in ("to_python_scalar", "to_jsonable"):
        track(execution, name)
    result = accumulate_training_gradients(
        trainer=SimpleNamespace(compute_loss_result=compute), grad_accum=16,
        build_batch=lambda i: i, params=[p], gradient_cpu_offload=False,
        defer_step_events=True,
        on_forward_started=lambda i, total: events.append(("start", i, total)),
        on_forward_completed=lambda raw: events.append(("forward", raw)),
        on_backward_started=lambda value: events.append(("backward", value)),
        on_backward_completed=lambda value: events.append(("done", value)),
    )
    metrics = result.last_metrics
    assert calls.count("cpu") == 1 and len(calls) <= 6, calls
    for i in range(16 if bad_index is None else bad_index):
        assert events[4*i:4*i+4] == [
            ("start", i + 1, 16), ("forward", (i + 1) * 16),
            ("backward", i + 1), ("done", i + 1),
        ]
    assert result.non_finite_loss == (bad_index is not None)
    if bad_index is not None:
        assert metrics["non_finite_loss"] and math.isnan(metrics["loss_pre_accum"])
        assert len(events) == bad_index * 4 + 2 and math.isnan(events[-1][1])
        return
    sizes = [1, 2] * 8
    times = [i for i, size in enumerate(sizes) for _ in range(size)]
    assert metrics == dict(
        loss=16., loss_pre_accum=256., loss_values=list(range(1, 17)),
        loss_step_mean=sum((i + 1) * 16 for i in times) / len(times), microbatch_sizes=sizes,
        timesteps_all=times, loss_weights_all=[i + 1 for i in times],
        timesteps=[15, 15], loss_weights=[16, 16], per_sample_loss=[17, 17],
        weighted_loss=[18, 18], auxiliary_losses={"a": 16.}, diagnostics={"nested": [[15, 15], True]},
    )
    assert p.grad.item() == 136


def test_layerwise_loss_step_mean_uses_unscaled_loss_pre_accum():
    model = SyntheticLayerwiseModel()
    batches = make_batches(4)
    zero_grads(model)
    _, (last_metrics, non_finite, _) = run_layerwise(model, batches, window=2)
    assert not non_finite
    expected_raw = [
        float(model.sequential_forward_loss(batch, grad_accum=1).item())
        for batch in batches
    ]
    assert last_metrics["loss_values"] == pytest.approx([v / 4.0 for v in expected_raw], rel=1e-2, abs=1e-3)
    assert last_metrics["loss_step_mean"] == pytest.approx(
        sum(last_metrics["loss_values"]) / len(last_metrics["loss_values"]) * 4.0,
        rel=1e-6,
        abs=1e-7,
    )
    assert last_metrics["loss_step_mean"] == pytest.approx(sum(expected_raw) / len(expected_raw), rel=1e-2, abs=1e-3)


@pytest.mark.parametrize("interval", [1, 2])
@torch.random.fork_rng(devices=[])
def test_boundary_return_replay_order(monkeypatch, interval):
    from mirai.core.training.runtime import layerwise_microbatch as runtime

    model, _ = make_model_pair()
    batches = make_batches(2)
    calls = []
    monkeypatch.setattr(runtime, "_route_replay_order", lambda records: (1, 0))
    monkeypatch.setattr(LayerwiseBoundaryStore, "prefetch", lambda self, i, m: calls.append((i, m)))
    execute_layerwise_microbatches(
        adapter=SyntheticLayerwiseAdapter(model), grad_accum=2, params=model.trainable_parameters(),
        build_batch=batches.__getitem__,
        config=LayerwiseMicrobatchConfig(window=2, route_local_replay=True, checkpoint_interval=interval,
                                         boundary_prefetch=True),
    )
    assert calls == [(i, m) for i in reversed(range(0, 4, interval)) for m in (1, 0) if (i, m) != (3, 1)]


def test_boundary_return_stale_prediction():
    store = LayerwiseBoundaryStore(num_layers=1, window=2)
    value = torch.ones(8)
    store.save(0, 0, value)
    store.save(0, 1, value)
    ready = mock.Mock()
    store._pending_return = (0, 1), value, ready
    store.pop(0, 0)
    assert store._pending_return is None
    ready.synchronize.assert_called_once()
    assert torch.equal(store.pop(0, 1), value)


def test_boundary_return_storage_ownership(monkeypatch):
    from mirai.core.training.runtime import layerwise_microbatch as runtime

    store = LayerwiseBoundaryStore(num_layers=1, window=1, vram_tail_layers=1, codec="int8_block256")
    value = torch.arange(256, dtype=torch.bfloat16)
    encoded = runtime._encode_boundary_blocks(value, store.codec)
    monkeypatch.setattr(runtime, "_encode_boundary_blocks", lambda src, codec: encoded)
    store.save(0, 0, value)
    entry = store._slots[0, 0]
    assert entry.tensor is encoded[0] and entry.scales is encoded[1]
    raw = LayerwiseBoundaryStore(num_layers=1, window=2, vram_tail_layers=1, codec="bf16")
    expected = value.clone()
    raw.save(0, 0, value.detach())
    raw.save(0, 1, value[1:])
    value.zero_()
    assert torch.equal(raw.pop(0, 0), expected)
    assert torch.equal(raw.pop(0, 1), expected[1:])


@pytest.mark.parametrize("codec", ["bf16", "int8_block256"])
def test_boundary_return_pins_pageable_input(monkeypatch, codec):
    from contextlib import nullcontext

    store = LayerwiseBoundaryStore(num_layers=1, window=1, codec=codec)
    store.save(0, 0, torch.ones(4))
    entry = store._slots[0, 0]
    entry.device = torch.device("cuda")
    host = entry.tensor = mock.Mock()
    host.is_pinned.return_value = False
    host.pin_memory.return_value.to.return_value = torch.ones(1, 256)
    if codec == "int8_block256":
        entry.scales = mock.Mock()
        entry.scales.pin_memory.return_value.to.return_value = torch.ones(1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    store.prefetch(0, 0)
    assert store._pending_return is None
    host.pin_memory.assert_not_called()
    store._return_stream = object()
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", mock.Mock)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    store.prefetch(0, 0)
    host.pin_memory.assert_called_once()
    host.pin_memory.return_value.to.assert_called_once_with(device=entry.device, non_blocking=True)
    if entry.scales is not None:
        entry.scales.pin_memory.assert_called_once()
        entry.scales.pin_memory.return_value.to.assert_called_once_with(device=entry.device, non_blocking=True)
    assert entry.tensor is host
    store.clear()
