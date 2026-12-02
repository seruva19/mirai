"""CUDA contracts for resident native Theseus QAD."""

import pytest
import torch

from mirai.core.training.policies.contracts.theseus_qad import exercise_native_theseus, exercise_plain_int4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_plain_int4_cuda_forward_loss_and_gradients():
    exercise_plain_int4(torch.device("cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_native_theseus_cuda_segments_and_resume():
    exercise_native_theseus(torch.device("cuda"))
