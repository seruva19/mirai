"""CPU contract for model-agnostic packed-stream training prefetch intelligence."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from mirai.config.schema import ConfigError, MemoryConfig
from mirai.core.moe.runtime.training_prefetch import (
    BackwardExpertOraclePrefetcher,
    OnlineLookaheadRouterProbe,
    TimestepExpertWarmupPlanner,
)


class BackwardOracleContractTests(unittest.TestCase):
    def test_exact_backward_prefetch_and_forward_backward_parity(self) -> None:
        class Reader:
            def __init__(self) -> None:
                self.requests = []

            def warm_expert_cache(self, requests):
                self.requests.append({key: tuple(ids) for key, ids in requests.items()})
                return True

        def build():
            torch.manual_seed(17)
            layers = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(4)])
            reader = Reader()
            oracle = BackwardExpertOraclePrefetcher(reader, depth=2)
            for index, layer in enumerate(layers):
                oracle.register_layer(index, layer)
            recorded = {
                index: {f"layer{index}:W": (index, index + 10)} for index in range(4)
            }
            return layers, reader, oracle, recorded

        def run(enabled):
            layers, reader, oracle, recorded = build()
            x = torch.randn(3, 4, requires_grad=True)
            output = x
            for index, layer in enumerate(layers):
                if enabled:
                    oracle.record(index, recorded[index])
                output = layer(output)
            loss = output.square().mean()
            loss.backward()
            return output, x.grad, reader.requests

        torch.manual_seed(3)
        actual_out, actual_grad, requests = run(True)
        torch.manual_seed(3)
        expected_out, expected_grad, disabled_requests = run(False)
        torch.testing.assert_close(actual_out, expected_out, rtol=0, atol=0)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
        self.assertEqual(disabled_requests, [])
        self.assertEqual(
            requests[0],
            {"layer1:W": (1, 11), "layer2:W": (2, 12)},
        )
        self.assertEqual(
            requests[1],
            {"layer0:W": (0, 10), "layer1:W": (1, 11)},
        )
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[2], {"layer0:W": (0, 10)})


class TimestepPlannerContractTests(unittest.TestCase):
    def test_rolling_bucket_union_and_warmup(self) -> None:
        planner = TimestepExpertWarmupPlanner(num_bins=4, window_steps=2, max_experts_per_layer=2)
        self.assertEqual(planner.bin_for_timestep(0.0, 1.0), 0)
        self.assertEqual(planner.bin_for_timestep(1.0, 1.0), 3)
        planner.record(1, {"layer": (1, 2)})
        planner.record(1, {"layer": (2, 3)})
        self.assertEqual(planner.plan(1), {"layer": (2, 1)})
        planner.record(1, {"layer": (3,)})
        planner.record(1, {"layer": (3,)})
        self.assertEqual(planner.plan(1), {"layer": (3,)})
        # Recording other bins must not evict bin 1's per-bin rolling window.
        for other_bin in (0, 2, 3, 0, 2):
            planner.record(other_bin, {"layer": (0,)})
        self.assertEqual(planner.plan(1), {"layer": (3,)})

        class Reader:
            def __init__(self) -> None:
                self.requests = None

            def warm_expert_cache(self, requests):
                self.requests = requests
                return True

        reader = Reader()
        rolling = TimestepExpertWarmupPlanner(num_bins=4, window_steps=4, max_experts_per_layer=2)
        rolling.record(1, {"layer": (1, 2)})
        rolling.record(1, {"layer": (2, 3)})
        self.assertTrue(rolling.warm(reader, 1))
        self.assertEqual(reader.requests, {"layer": (2, 1)})


class OnlineLookaheadProbeContractTests(unittest.TestCase):
    def test_kl_convergence_isolated_gradients_and_state_roundtrip(self) -> None:
        torch.manual_seed(11)
        probe = OnlineLookaheadRouterProbe(6, 5, rank=4, lr=0.15)
        teacher_down = torch.randn(6, 4)
        teacher_up = torch.randn(4, 5)
        backbone_weight = torch.randn(6, 6, requires_grad=True)
        lora_weight = torch.randn(6, 6, requires_grad=True)
        losses = []
        for step in range(200):
            seed = torch.randn(8, 6)
            x = (seed @ backbone_weight.detach()).requires_grad_(True)
            target = ((x.detach() @ teacher_down) @ teacher_up).requires_grad_(True)
            losses.append(probe.observe_and_update(x, target))
            self.assertIsNone(x.grad)
            self.assertIsNone(target.grad)
            self.assertIsNone(backbone_weight.grad)
            self.assertIsNone(lora_weight.grad)
        self.assertLess(losses[-1], losses[0] * 0.25)
        clone = OnlineLookaheadRouterProbe(6, 5, rank=4, lr=0.08)
        clone.load_state_dict(probe.state_dict())
        x = torch.randn(3, 6)
        torch.testing.assert_close(clone.predict_top_k(x, 2), probe.predict_top_k(x, 2), rtol=0, atol=0)
        self.assertEqual(probe.snapshot()["online_updates"], 200)
        # Moving to a new dtype must rebuild SGD so live parameters actually update.
        mh_probe = OnlineLookaheadRouterProbe(7, 5, rank=4, lr=0.2, num_heads=3)
        x64 = torch.randn(4, 7, dtype=torch.float64)
        target64 = torch.randn(4, 3, 5, dtype=torch.float64)
        before = mh_probe.up.detach().to(torch.float64).clone()
        mh_probe.observe_and_update(x64, target64)
        self.assertEqual(mh_probe.up.dtype, torch.float64)
        self.assertIs(mh_probe.optimizer.param_groups[0]["params"][1], mh_probe.up)
        self.assertFalse(torch.equal(before, mh_probe.up.detach()))
        self.assertEqual(tuple(mh_probe.predict_top_k(x64, 2).shape), (4, 3, 2))
        # Low-precision 4D [B, S, H, E] inputs must stay in float32 and normalize KL over all tokens/heads.
        bf16_probe = OnlineLookaheadRouterProbe(16, 12, rank=4, lr=0.4, num_heads=2)
        x_bf16 = torch.randn(2, 16, 16, dtype=torch.bfloat16, requires_grad=True)
        t_bf16 = torch.randn(2, 16, 2, 12, dtype=torch.bfloat16)
        first_kl = bf16_probe.observe_and_update(x_bf16, t_bf16)
        last_kl = first_kl
        for _ in range(25):
            last_kl = bf16_probe.observe_and_update(x_bf16, t_bf16)
        self.assertEqual(bf16_probe.down.dtype, torch.float32)
        self.assertTrue(torch.isfinite(torch.tensor(last_kl)))
        self.assertLess(last_kl, first_kl)
        self.assertIsNone(x_bf16.grad)


class TrainingPrefetchConfigContractTests(unittest.TestCase):
    def test_default_off_ranges_and_cross_key_validation(self) -> None:
        self.assertEqual(MemoryConfig().packed_stream_backward_oracle_depth, 0)
        MemoryConfig(
            weight_residency_strategy="stream_disk",
            packed_stream_cache_gib=0.1,
            packed_stream_backward_oracle_depth=4,
            packed_stream_timestep_warmup_bins=64,
            packed_stream_online_lookahead_rank=128,
        )
        for kwargs in (
            {"packed_stream_backward_oracle_depth": 5},
            {"packed_stream_timestep_warmup_bins": 65},
            {"packed_stream_online_lookahead_rank": 3},
            {"packed_stream_backward_oracle_depth": True},
            {"packed_stream_online_lookahead_rank": 4.9},
            {"packed_stream_timestep_warmup_bins": -0.5},
        ):
            with self.assertRaises(ConfigError):
                MemoryConfig(
                    weight_residency_strategy="stream_disk",
                    packed_stream_cache_gib=0.1,
                    **kwargs,
                )
        with self.assertRaises(ConfigError):
            MemoryConfig(packed_stream_backward_oracle_depth=1)
        with self.assertRaises(ConfigError):
            MemoryConfig(
                packed_stream_cache_gib=0.1,
                packed_stream_backward_oracle_depth=1,
            )
        with self.assertRaises(ConfigError):
            MemoryConfig(
                weight_residency_strategy="stream_disk",
                packed_stream_cache_gib=0.1,
                packed_stream_backend="gds",
                packed_stream_backward_oracle_depth=1,
            )


if __name__ == "__main__":
    unittest.main()
