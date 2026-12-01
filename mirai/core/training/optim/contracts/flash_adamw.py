from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from mirai.core.persistence.checkpoints import load_checkpoint, save_checkpoint  # noqa: E402
from mirai.core.training.optim.flash_adamw import (  # noqa: E402
    FlashAdamWReference,
    _decode,
)
from mirai.core.training.optim.optimizer import build_optimizer  # noqa: E402
from mirai.core.training.optim.philox_adamw import PhiloxAdamW, _philox_words  # noqa: E402


def _optimizer(kind, parameter, name="model.weight"):
    if kind == "philox":
        return PhiloxAdamW([parameter], named_params=[(name, parameter)], lr=1e-3)
    return FlashAdamWReference([parameter], lr=1e-3)


def test_random123_philox4x32_zero_vector() -> None:
    first, second = _philox_words(torch.tensor([0], dtype=torch.int64), 0, (0, 0))
    assert first.item() == 0x6627E8D5
    assert second.item() == 0xE169C58D


@pytest.mark.parametrize("kind", ["philox", "flash"])
def test_100_steps_checkpoint_resume_state_bytes_and_fp32_reference(kind, tmp_path) -> None:
    count = 4096
    parameter = torch.nn.Parameter(torch.ones(count, dtype=torch.bfloat16))
    fp32 = torch.nn.Parameter(torch.ones(count))
    optimizer = _optimizer(kind, parameter)
    reference = torch.optim.AdamW([fp32], lr=1e-3, weight_decay=0.0)
    rng = torch.get_rng_state().clone()
    restored = None
    restored_parameter = None
    saved = None
    for step in range(100):
        gradient = torch.full_like(parameter, 0.125)
        parameter.grad = gradient
        fp32.grad = gradient.float()
        optimizer.step()
        reference.step()
        if restored is not None:
            assert restored_parameter is not None
            restored_parameter.grad = gradient.clone()
            restored.step()
        if step == 49:
            saved = copy.deepcopy(optimizer.state_dict())
            checkpoint = tmp_path / "optimizer.pt"
            save_checkpoint(
                checkpoint, {"parameter": parameter.detach().clone(), "optimizer": saved}
            )
            payload = load_checkpoint(checkpoint)
            restored_parameter = torch.nn.Parameter(payload["parameter"])
            restored = _optimizer(kind, restored_parameter)
            restored.load_state_dict(payload["optimizer"])
    assert torch.equal(torch.get_rng_state(), rng)
    assert restored is not None and restored_parameter is not None and saved is not None
    assert torch.equal(parameter, restored_parameter)
    final = optimizer.state[parameter]
    restored_state = restored.state[restored_parameter]
    for key in final:
        assert torch.equal(final[key], restored_state[key]), key
    if kind == "philox":
        variance = final["exp_avg_sq"].float()
        stored_bytes = parameter.numel() * parameter.element_size() + sum(
            value.numel() * value.element_size() for value in final.values()
        )
        assert stored_bytes == 6 * count + 8
        assert "mirai_philox_adamw" in saved
    else:
        variance = _decode(final["exp_avg_sq_q"], final["exp_avg_sq_scale"], square_root=True)
        stored_bytes = parameter.numel() * parameter.element_size() + sum(
            value.numel() * value.element_size() for value in final.values()
        )
        assert stored_bytes == 5 * count + count // 32 * 4 + 8
        entry = saved["state"][0]
        assert entry["exp_avg::quantized"].dtype == torch.int8
        assert entry["exp_avg_sq::quantized"].dtype == torch.uint8
        assert entry["exp_avg::scales"].dtype == torch.bfloat16
        assert entry["error_bits"].dtype == torch.bfloat16
        assert entry["step"].dtype == torch.int64
    expected_variance = reference.state[fp32]["exp_avg_sq"]
    assert abs(float(variance.mean() / expected_variance.mean()) - 1.0) < 0.03
    assert abs(float(parameter.float().mean() - fp32.detach().mean())) < 0.01


def test_philox_skip_scale_name_binding_and_invalid_inputs() -> None:
    parameter = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    optimizer = _optimizer("philox", parameter)
    parameter.grad = torch.ones_like(parameter)
    version = parameter._version
    optimizer.defer_grad_scale(torch.tensor(0.5))
    optimizer.skip_next_step_if(torch.tensor(True))
    optimizer.step()
    assert parameter._version == version
    assert optimizer.state[parameter]["step"].item() == 0
    assert torch.equal(parameter, torch.ones_like(parameter))
    optimizer.defer_grad_scale(torch.tensor(0.5))
    optimizer.step()
    assert optimizer.state[parameter]["step"].item() == 1
    assert torch.allclose(
        optimizer.state[parameter]["exp_avg"].float(), torch.full((16,), 0.05), atol=0.001
    )
    payload = copy.deepcopy(optimizer.state_dict())
    incompatible = _optimizer(
        "philox", torch.nn.Parameter(torch.ones_like(parameter)), "other.weight"
    )
    with pytest.raises(ValueError, match="names"):
        incompatible.load_state_dict(payload)
    with pytest.raises(ValueError, match="boolean"):
        optimizer.skip_next_step_if(torch.tensor(1))
    with pytest.raises(ValueError, match="floating"):
        optimizer.defer_grad_scale(torch.tensor(1))
    with pytest.raises(ValueError, match="unique"):
        PhiloxAdamW([parameter], named_params=[("x", parameter), ("x", parameter)])
    assert parameter._version > version


def test_flash_checkpoint_rejects_bad_types_before_mutation() -> None:
    param = torch.nn.Parameter(torch.ones(32, dtype=torch.bfloat16))
    opt = _optimizer("flash", param)
    param.grad = torch.ones_like(param)
    opt.step()
    payload = copy.deepcopy(opt.state_dict())
    payload["state"][0]["exp_avg::quantized"] = payload["state"][0]["exp_avg::quantized"].float()
    before = opt.state[param]["step"].clone()
    with pytest.raises(ValueError, match="exp_avg::quantized"):
        opt.load_state_dict(payload)
    assert torch.equal(opt.state[param]["step"], before)
    with pytest.raises(RuntimeError, match="skip"):
        opt.skip_next_step_if(torch.tensor(True))
    with pytest.raises(RuntimeError, match="scaling"):
        opt.defer_grad_scale(torch.tensor(0.5))


def test_factory_legacy_and_new_paths_and_name_requirement() -> None:
    param = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    common = dict(params=[param], lr=1e-3, weight_decay=0.0, allow_fallback=True)
    assert type(build_optimizer(optimizer_type="adamw", **common).optimizer) is torch.optim.AdamW
    assert isinstance(
        build_optimizer(optimizer_type="flash_adamw", **common).optimizer, FlashAdamWReference
    )
    assert isinstance(
        build_optimizer(
            optimizer_type="adamw_bf16_sr", named_params=[("model.weight", param)], **common
        ).optimizer,
        PhiloxAdamW,
    )
    with pytest.raises(ValueError, match="named parameters"):
        build_optimizer(optimizer_type="adamw_bf16_sr", **common)
