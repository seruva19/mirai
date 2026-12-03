"""CUDA contracts for selected-expert hidden MESH.

With an exclusive GPU lease, set MIRAI_RUN_MESH_MIXED_GPU=1 and run
``python -m pytest mirai/core/training/optim/contracts/selected_expert_mesh_gpu.py -q -s``
to print the mixed-role measurements on an exact SM80, SM90 or SM120 device.
The peak allocated figure includes the workload and checkpoint save, and is not
an assertion that one optimizer uses less total memory than another.
"""

import json
import os

import pytest
import torch

from mirai.core.training.optim.contracts.selected_expert_mesh import (
    exercise_fp32_reference_and_resume, exercise_synthetic_mixed_fit,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_hidden_momentum_reference_and_resume():
    exercise_fp32_reference_and_resume("cuda")


@pytest.mark.skipif(os.environ.get("MIRAI_RUN_MESH_MIXED_GPU") != "1",
                    reason="requires an exclusive CUDA lease and MIRAI_RUN_MESH_MIXED_GPU=1")
@pytest.mark.parametrize("kind", ("mesh", "skew_adam", "adamw"))
def test_cuda_synthetic_mixed_role_fit_and_resume(kind, tmp_path, record_property):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    capability = torch.cuda.get_device_capability()
    if capability not in {(8, 0), (9, 0), (12, 0)}:
        pytest.skip("requires an exact SM80, SM90 or SM120 device")
    result = exercise_synthetic_mixed_fit(kind, "cuda", tmp_path / f"{kind}.pt")
    result["cuda_capability"] = f"{capability[0]}.{capability[1]}"
    result["cuda_device_name"] = torch.cuda.get_device_name()
    record_property("synthetic_mixed_role", json.dumps(result, sort_keys=True))
    print(json.dumps(result, sort_keys=True))
    assert result["cuda_peak_allocated_bytes"] > 0
    # Match the existing 200-step synthetic expert contract's reduction floor.
    assert result["final_loss"] < result["initial_loss"] * 0.5
