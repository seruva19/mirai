"""Unit tests: 2-step LoRA-A/B audit, frozen immutability, routing parity & autocast gate."""

from __future__ import annotations

import torch

from mirai.core.training.contracts.training_audit import TrainingAuditContract
from mirai.core.training.runtime.training_audit import verify_tie_aware_routing_parity

__all__ = ["TrainingAuditContract"]


def test_wr06_routing_parity_rejects_nan_forward_or_replay_weights() -> None:
    idx = torch.tensor([[0, 1]], dtype=torch.int64)
    w_nan = torch.tensor([[float("nan"), 0.5]], dtype=torch.float32)
    w_ok = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    v_fwd_nan = verify_tie_aware_routing_parity([(idx, w_nan)], [(idx, w_ok)])
    assert len(v_fwd_nan) == 1 and "routing_weight_mismatch" in v_fwd_nan[0]
    v_rep_nan = verify_tie_aware_routing_parity([(idx, w_ok)], [(idx, w_nan)])
    assert len(v_rep_nan) == 1 and "routing_weight_mismatch" in v_rep_nan[0]
