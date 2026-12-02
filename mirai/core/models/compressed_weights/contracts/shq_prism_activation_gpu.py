"""CUDA contract for calibrated Prism activation quantization."""

import os

import pytest
import torch

from mirai.core.models.compressed_weights.contracts.shq_prism_activation import _assert_routed_contract


@pytest.mark.skipif(
    os.environ.get("MIRAI_REMOTE_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="configured remote CUDA validation required",
)
def test_activation_int4_bfloat16_output_loss_and_gradients():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 or later required")
    _assert_routed_contract("cuda", torch.bfloat16)
