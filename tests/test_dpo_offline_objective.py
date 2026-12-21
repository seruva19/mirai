"""Acceptance tests for dpo_offline objective and exact adapter_toggle."""

from __future__ import annotations

import math

import pytest
import torch

from mirai.core.training.objectives.dpo_offline import compute_diffusion_dpo_loss


def test_diffusion_dpo_loss_formula_and_equal_policy_log2() -> None:
    ref_c = torch.tensor([0.5, 0.8], dtype=torch.float32)
    ref_r = torch.tensor([0.6, 0.4], dtype=torch.float32)
    beta = 100.0

    # Equal policy and reference -> logits=0 -> loss = log(2).
    loss_eq, diag_eq = compute_diffusion_dpo_loss(
        policy_chosen_mse=ref_c.clone(),
        policy_rejected_mse=ref_r.clone(),
        ref_chosen_mse=ref_c,
        ref_rejected_mse=ref_r,
        beta=beta,
    )
    assert torch.allclose(loss_eq, torch.full_like(loss_eq, math.log(2.0)), atol=1e-6)
    assert diag_eq["dpo_ref_forwards"] == 0

    # Policy prefers chosen (lower chosen error, higher rejected error) -> loss < log(2), acc = 1.0.
    loss_good, diag_good = compute_diffusion_dpo_loss(
        policy_chosen_mse=ref_c - 0.02,
        policy_rejected_mse=ref_r + 0.02,
        ref_chosen_mse=ref_c,
        ref_rejected_mse=ref_r,
        beta=beta,
    )
    assert (loss_good < math.log(2.0)).all()
    assert diag_good["dpo_implicit_acc"] == pytest.approx(1.0)

    # Swapping chosen/rejected flips preference -> loss > log(2), acc = 0.0.
    loss_bad, diag_bad = compute_diffusion_dpo_loss(
        policy_chosen_mse=ref_c + 0.02,
        policy_rejected_mse=ref_r - 0.02,
        ref_chosen_mse=ref_c,
        ref_rejected_mse=ref_r,
        beta=beta,
    )
    assert (loss_bad > math.log(2.0)).all()
    assert diag_bad["dpo_implicit_acc"] == pytest.approx(0.0)


def test_diffusion_dpo_rejects_non_positive_beta_and_detaches_ref() -> None:
    pol_c = torch.tensor([0.3], requires_grad=True)
    pol_r = torch.tensor([0.7], requires_grad=True)
    ref_c = torch.tensor([0.5], requires_grad=True)
    ref_r = torch.tensor([0.5], requires_grad=True)

    loss, _ = compute_diffusion_dpo_loss(
        policy_chosen_mse=pol_c,
        policy_rejected_mse=pol_r,
        ref_chosen_mse=ref_c,
        ref_rejected_mse=ref_r,
        beta=50.0,
    )
    loss.mean().backward()
    assert pol_c.grad is not None and pol_c.grad.item() > 0.0
    assert pol_r.grad is not None and pol_r.grad.item() < 0.0
    assert ref_c.grad is None
    assert ref_r.grad is None

    with pytest.raises(ValueError):
        compute_diffusion_dpo_loss(
            policy_chosen_mse=pol_c.detach(),
            policy_rejected_mse=pol_r.detach(),
            ref_chosen_mse=ref_c.detach(),
            ref_rejected_mse=ref_r.detach(),
            beta=0.0,
        )


def test_adapter_toggle_capability_and_nested_restore() -> None:
    from mirai.core.models.providers import adapter_toggle

    class _DummyProvider:
        def __init__(self, exact: bool) -> None:
            self._exact = exact

        def adapter_disable_is_exact(self, cfg=None) -> bool:
            _ = cfg
            return self._exact

    class _DummyPipeline:
        def __init__(self, exact: bool) -> None:
            self.provider = _DummyProvider(exact)
            self._scale = 0.75
            self.training = True

        def get_lora_scale(self) -> float:
            return self._scale

        def set_lora_scale(self, scale: float) -> None:
            self._scale = float(scale)

    pipe = _DummyPipeline(exact=True)
    with adapter_toggle(pipe):
        assert pipe.get_lora_scale() == 0.0
        with adapter_toggle(pipe):
            assert pipe.get_lora_scale() == 0.0
        assert pipe.get_lora_scale() == 0.0
    assert pipe.get_lora_scale() == pytest.approx(0.75)

    # Restore even on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with adapter_toggle(pipe):
            assert pipe.get_lora_scale() == 0.0
            raise RuntimeError("boom")
    assert pipe.get_lora_scale() == pytest.approx(0.75)

    # Non-exact adapter (e.g. selected_expert, DoRA, PERFT-E) fails closed.
    unsafe_pipe = _DummyPipeline(exact=False)
    with pytest.raises(ValueError):
        with adapter_toggle(unsafe_pipe):
            pass


def test_magi2_provider_fail_closed_capabilities() -> None:
    from types import SimpleNamespace

    from mirai.core.models.magi2_preview.pipeline import Magi2PreviewModelFamilyProvider

    prov = Magi2PreviewModelFamilyProvider()
    assert prov.adapter_disable_is_exact(None) is False
    assert prov.adapter_disable_is_exact(SimpleNamespace(adapter=None)) is False
    assert prov.supports_feature_tap(None) is False
    assert prov.supports_paired_batches(None) is False

    base_adapter = SimpleNamespace(
        type="lora",
        perft_e_enabled=False,
        expert_selection="all",
        use_dora=False,
        timestep_rank_schedule="none",
        condenser_rank=0,
    )
    assert prov.adapter_disable_is_exact(SimpleNamespace(adapter=base_adapter)) is True

    tlora_adapter = SimpleNamespace(**{**vars(base_adapter), "timestep_rank_schedule": "tlora"})
    assert prov.adapter_disable_is_exact(SimpleNamespace(adapter=tlora_adapter)) is False

    condenser_adapter = SimpleNamespace(**{**vars(base_adapter), "condenser_rank": 4})
    assert prov.adapter_disable_is_exact(SimpleNamespace(adapter=condenser_adapter)) is False


def test_dpo_offline_rank1_predictions_and_runtime_fail_closed() -> None:
    from types import SimpleNamespace

    from mirai.core.models.providers import adapter_toggle
    from mirai.core.training.objectives.dpo_offline import DPOOfflineObjective
    from mirai.core.training.runtime.trainer import initialize_trainer_runtime

    obj = DPOOfflineObjective()
    cfg = SimpleNamespace(training=SimpleNamespace(dpo_beta=10.0))
    terms = obj.compute_per_sample_loss(
        prediction=(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])),
        target=(torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0])),
        inputs=SimpleNamespace(
            ref_chosen_mse=torch.tensor([1.0, 4.0]),
            ref_rejected_mse=torch.tensor([1.0, 4.0]),
        ),
        loss_fn=None,
        strategy=None,
        config=cfg,
    )
    assert terms.per_sample_loss.shape == (2,)
    assert torch.allclose(
        terms.per_sample_loss, torch.full((2,), math.log(2.0)), atol=1e-6
    )

    class _ExactProvider:
        def adapter_disable_is_exact(self, cfg=None) -> bool:
            _ = cfg
            return True

    class _Pipe:
        provider = _ExactProvider()

        def get_lora_scale(self) -> float:
            return 1.0

        def set_lora_scale(self, scale: float) -> None:
            _ = scale

    with pytest.raises(ValueError, match="Ladder Side-Tuning"):
        with adapter_toggle(_Pipe(), SimpleNamespace(adapter=SimpleNamespace(ladder_side_enabled=True))):
            pass

    for blocked in ("dpo_offline", "offline_teacher_distill", "videorepa", "velocity_diff"):
        with pytest.raises(ValueError, match="fail-closed"):
            initialize_trainer_runtime(
                config=SimpleNamespace(
                    training=SimpleNamespace(objective=blocked),
                    memory=SimpleNamespace(),
                    adapter=SimpleNamespace(),
                ),
                pipeline=None,
            )
