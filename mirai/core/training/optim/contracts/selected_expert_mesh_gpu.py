"""CUDA contract for selected-expert hidden MESH."""

import pytest
import torch

from mirai.core.training.optim.contracts.selected_expert_mesh import exercise_fp32_reference_and_resume


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_hidden_momentum_reference_and_resume():
    exercise_fp32_reference_and_resume("cuda")
