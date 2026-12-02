"""CUDA contract for selected-expert ALTO on resident hybrid projections."""

import pytest
import torch

from mirai.core.training.policies.contracts.alto_deoscillation import (
    exercise_hybrid_resume,
    exercise_native_trainer_resume,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("format", ["mxfp4", "nvfp4"])
def test_hybrid_resident_routed_selected_expert_cuda_resume(format):
    exercise_hybrid_resume(torch.device("cuda"), format)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_native_trainer_binds_and_restores_alto_cuda():
    exercise_native_trainer_resume(torch.device("cuda"))
