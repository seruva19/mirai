from __future__ import annotations

import unittest
import time
from unittest.mock import patch

import torch
import torch.nn as nn

from mirai.core.models.compressed_weights.execution.experts import CompressedGroupedExperts
from mirai.core.models.compressed_weights.execution.microbatch_weight_cache import MicrobatchWeightCache
from mirai.core.moe.runtime.specs import MoEOptimizationPolicy, active_moe_optimization_policy
from mirai.core.training.objectives.engine import TrainingLossResult
from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
from mirai.core.training.runtime.execution import accumulate_training_gradients
from mirai.core.models.compressed_weights.execution.linear import _FrozenDequantBatchedLinear
from mirai.config.schema import TrainingConfig
from mirai.core.training.runtime.contract import validate_training_runtime_config


class _Weights(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.num_experts = 2
        self.w1 = torch.randn(2, 16, 16, device=device) * 0.1
        self.w2 = torch.randn(2, 16, 16, device=device) * 0.1
        self.w3 = torch.randn(2, 16, 16, device=device) * 0.1


class _Pipeline:
    def __init__(self, experts: CompressedGroupedExperts) -> None:
        self.block = nn.Sequential(experts)
        self.planner = DeviceResidencyPlanner(1 << 20)

    def get_block_swap_units(self):
        return [(0, self.block)]

    def get_device_residency_planner(self):
        return self.planner


def _experts(quant_format: str, device: torch.device) -> CompressedGroupedExperts:
    torch.manual_seed(47)
    expert = CompressedGroupedExperts(
        _Weights(device), group_sizes=16, quant_format=quant_format,
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
    ).to(device)
    expert.attach_expert_lora(tensor_name="w1", adapter_name="test", rank=2, alpha=2)
    return expert.to(device)


def _execute(quant_format: str, device: torch.device, enabled: bool, input_dtype=torch.float32):
    experts = _experts(quant_format, device)
    initial_state = {key: value.detach().cpu().clone() for key, value in experts.state_dict().items()}
    pipeline = _Pipeline(experts)
    observed_caches = []
    inputs = []
    outputs = []
    losses = []
    hit_counts = []
    saved = []
    materialized_storages = set()

    class _ObservedCache(MicrobatchWeightCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            observed_caches.append(self)

    class _Trainer:
        def __init__(self):
            self.pipeline = pipeline

        def compute_loss_result(self, batch):
            x = batch["input"]
            indices = torch.tensor([[0], [1], [0], [1]], device=device)
            scores = torch.ones((4, 1), device=device)
            output = experts.run_direct_routed(x, scores, indices)
            loss = output.float().square().mean() / 4
            outputs.append(output.detach().cpu().clone())
            losses.append(loss.detach().cpu().clone())
            metric = loss.detach().reshape(1)
            return TrainingLossResult(loss, loss.detach(), metric, metric, metric, metric, metric)

    def batch(index):
        x = (torch.arange(64, device=device, dtype=torch.float32).reshape(4, 16) / 100 + index / 10).to(input_dtype)
        x.requires_grad_()
        inputs.append(x)
        return {"input": x}

    def after_microstep(_index):
        if observed_caches:
            cache = observed_caches[-1]
            hit_counts.append(cache.hits)
            for entry in cache._entries.values():
                values = entry.value if isinstance(entry.value, tuple) else (entry.value,)
                materialized_storages.update(item.untyped_storage()._cdata for item in values)

    def save_tensor(tensor):
        saved.append(tensor)
        return tensor

    policy = MoEOptimizationPolicy(
        expert_weight_access="chunked_dequant", expert_dequant_chunk_size=2,
        moe_batched_dequant=quant_format not in {"mxfp4", "nvfp4"},
    )
    with patch(
        "mirai.core.models.compressed_weights.execution.microbatch_weight_cache.MicrobatchWeightCache",
        _ObservedCache,
    ), active_moe_optimization_policy(policy), torch.autograd.graph.saved_tensors_hooks(save_tensor, lambda x: x):
        accumulate_training_gradients(
            trainer=_Trainer(), grad_accum=4, build_batch=batch,
            params=list(experts.parameters()), gradient_cpu_offload=False,
            microbatch_weight_cache_bytes=(1 << 18) if enabled else 0,
            on_microstep_completed=after_microstep,
        )
    saved_storage_ids = {tensor.untyped_storage()._cdata for tensor in saved}
    assert materialized_storages.isdisjoint(saved_storage_ids)
    assert not hasattr(experts, "_microbatch_weight_cache")
    assert pipeline.planner.snapshot()["reserved_bytes"] == 0
    assert set(experts.state_dict()) == set(initial_state)
    for key, value in experts.state_dict().items():
        torch.testing.assert_close(value.cpu(), initial_state[key], rtol=0, atol=0)
    if enabled:
        assert all(hit_counts[i] > hit_counts[i - 1] for i in range(1, 4))
        assert observed_caches[0].resident_bytes == 0
        assert observed_caches[0].peak_bytes <= 1 << 18
    result = (
        outputs, losses, [x.grad.detach().cpu().clone() for x in inputs],
        [p.grad.detach().cpu().clone() for p in experts.parameters()],
    )
    optimizer = torch.optim.SGD(experts.parameters(), lr=0.01)
    optimizer.step()
    assert pipeline.planner.snapshot()["reserved_bytes"] == 0
    return result


class MicrobatchWeightCacheTests(unittest.TestCase):
    def test_accumulation_matches_reference_for_cpu_formats(self):
        for quant_format in ("int8", "fp8", "mxfp4", "nvfp4"):
            with self.subTest(quant_format=quant_format):
                reference = _execute(quant_format, torch.device("cpu"), False)
                actual = _execute(quant_format, torch.device("cpu"), True)
                for actual_group, reference_group in zip(actual, reference):
                    for actual_tensor, expected in zip(actual_group, reference_group):
                        torch.testing.assert_close(actual_tensor, expected, rtol=0, atol=0)
        reference = _execute("int8", torch.device("cpu"), False, torch.bfloat16)
        actual = _execute("int8", torch.device("cpu"), True, torch.bfloat16)
        for actual_group, reference_group in zip(actual, reference):
            for actual_tensor, expected in zip(actual_group, reference_group):
                torch.testing.assert_close(actual_tensor, expected, rtol=0, atol=0)

    def test_versions_rebinding_full_storage_and_guard(self):
        experts = _experts("int8", torch.device("cpu"))
        pipeline = _Pipeline(experts)
        cache = MicrobatchWeightCache(1 << 18, pipeline.planner)
        cache.bind_pipeline(pipeline)
        try:
            make = lambda: experts._dequant_expert_stack("w1", (0,), dtype=torch.float32, device=torch.device("cpu"))
            first = cache.materialize(experts, ("w1",), (0,), torch.float32, torch.device("cpu"), make)
            self.assertIs(cache.materialize(experts, ("w1",), (0,), torch.float32, torch.device("cpu"), make), first)
            self.assertEqual(cache.hits, 1)
            with torch.no_grad():
                experts.w1_int8.add_(1)
            self.assertIsNot(cache.materialize(experts, ("w1",), (0,), torch.float32, torch.device("cpu"), make), first)
            guard = cache.guard(experts, ("w1",))
            experts.w1_int8.data = experts.w1_int8.clone()
            with self.assertRaisesRegex(RuntimeError, "between forward and backward"):
                cache.validate_guard(experts, ("w1",), guard)
            before = cache.misses
            cache.materialize(experts, ("w1",), (0,), torch.float32, torch.device("cpu"), make)
            self.assertEqual(cache.misses, before + 1)
            cache.invalidate(experts)
            large = torch.zeros(4096)
            value = cache.materialize(experts, ("w1",), (0,), torch.float32, torch.device("cpu"), lambda: large[:1])
            self.assertGreaterEqual(cache.resident_bytes, value.untyped_storage().nbytes())
            guard = cache.guard(experts, ("w1",))
            cache.invalidate(experts)
            with self.assertRaisesRegex(RuntimeError, "between forward and backward"):
                cache.validate_guard(experts, ("w1",), guard)
        finally:
            cache.close()
        self.assertEqual(pipeline.planner.snapshot()["reserved_bytes"], 0)

    def test_in_flight_mutation_fails_and_inference_tensors_are_rejected(self):
        experts = _experts("int8", torch.device("cpu"))
        pipeline = _Pipeline(experts)
        cache = MicrobatchWeightCache(1 << 18, pipeline.planner)
        cache.bind_pipeline(pipeline)
        try:
            x = torch.randn(2, 4, 16, requires_grad=True)
            y = _FrozenDequantBatchedLinear.apply(x, experts, "w1", (0, 1))
            with torch.no_grad():
                experts.w1_int8.add_(1)
            with self.assertRaisesRegex(RuntimeError, "between forward and backward"):
                y.sum().backward()
            with torch.inference_mode():
                unversioned = experts.w1_int8.clone()
            experts._set_buffer("w1_int8", unversioned)
            with self.assertRaisesRegex(RuntimeError, "inference tensors"):
                cache.guard(experts, ("w1",))
        finally:
            cache.close()

    def test_config_rejects_unbounded_and_incompatible_modes(self):
        config = TrainingConfig()
        config.memory.microbatch_weight_cache = True
        config.memory.microbatch_weight_cache_gib = float("inf")
        config.memory.expert_weight_access = "chunked_dequant"
        config.memory.expert_dequant_chunk_size = 2
        config.memory.frozen_weight_quantization = "int8"
        config.training.gradient_accumulation = 4
        with self.assertRaisesRegex(ValueError, "microbatch_weight_cache_gib"):
            validate_training_runtime_config(config)
        config.memory.microbatch_weight_cache_gib = 0.1
        config.training.blocks_to_swap = 1
        with self.assertRaisesRegex(ValueError, "resident weights without block swap"):
            validate_training_runtime_config(config)
        config.training.blocks_to_swap = 0
        config.adapter.type = "selected_expert"
        with self.assertRaisesRegex(ValueError, "frozen expert LoRA"):
            validate_training_runtime_config(config)

    def test_exception_clears_bindings_and_reservation(self):
        experts = _experts("int8", torch.device("cpu"))
        pipeline = _Pipeline(experts)
        trainer = type("Trainer", (), {"pipeline": pipeline})()
        def fail(_index):
            raise RuntimeError("batch failure")
        with self.assertRaisesRegex(RuntimeError, "batch failure"):
            accumulate_training_gradients(
                trainer=trainer, grad_accum=4, build_batch=fail,
                params=[], gradient_cpu_offload=False, microbatch_weight_cache_bytes=1 << 18,
            )
        self.assertFalse(hasattr(experts, "_microbatch_weight_cache"))
        self.assertEqual(pipeline.planner.snapshot()["reserved_bytes"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA probe")
    def test_gpu_formats_and_peak_memory_probe(self):
        device = torch.device("cuda")
        for quant_format in ("int8", "fp8", "mxfp4", "nvfp4", "nf4"):
            with self.subTest(quant_format=quant_format):
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                reference = _execute(quant_format, device, False, torch.bfloat16)
                torch.cuda.synchronize(device)
                baseline_ms = (time.perf_counter() - started) * 1000
                baseline_peak = torch.cuda.max_memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                started = time.perf_counter()
                actual = _execute(quant_format, device, True, torch.bfloat16)
                torch.cuda.synchronize(device)
                candidate_ms = (time.perf_counter() - started) * 1000
                candidate_peak = torch.cuda.max_memory_allocated(device)
                for actual_group, reference_group in zip(actual, reference):
                    for actual_tensor, expected in zip(actual_group, reference_group):
                        torch.testing.assert_close(actual_tensor, expected, rtol=0, atol=0)
                self.assertLessEqual(candidate_peak, baseline_peak + (1 << 18))
                print(f"{quant_format}: baseline_peak={baseline_peak} candidate_peak={candidate_peak} "
                      f"baseline_ms={baseline_ms:.3f} candidate_ms={candidate_ms:.3f}")
