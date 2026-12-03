"""CUDA contracts for FP4 gradient accumulation."""

import pytest
import torch

from mirai.core.training.objectives.contracts.fp4_training_recipe import (
    exercise_chunked_gradient_accumulation,
    exercise_chunked_gradient_failure,
    exercise_chunked_selected_expert_optimizer,
    exercise_configured_gradient_overflow,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_cuda_gradient_accumulation_matches_reference(monkeypatch, format, dtype):
    exercise_chunked_gradient_accumulation(monkeypatch, format, dtype, device="cuda")


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_cuda_gradient_failure_preserves_buffer(monkeypatch, format):
    exercise_chunked_gradient_failure(monkeypatch, format, device="cuda")


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_cuda_gradient_overflow_rolls_back_commits(format):
    exercise_configured_gradient_overflow(format, device="cuda")


@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_cuda_gradient_route_preserves_selected_expert_optimizer(monkeypatch, format):
    exercise_chunked_selected_expert_optimizer(monkeypatch, format, device="cuda")
