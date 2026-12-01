"""CPU contracts for paired SAGE training."""

import pytest
import torch

from mirai.config.schema import ModelConfig, ModelParams, TrainingConfig, TrainingSection
from mirai.core.builtins import register_builtin_components
from mirai.core.training.policies.sage_cfg_alignment import (
    SageCfgAlignmentPolicy, _validate_config, sage_alignment_loss,
)
from mirai.core.training.strategies.base import TrainingInputs
from mirai.core.training.training_policy import PredictionContext, TrainingPolicySet
from mirai.core.training.trainer import Trainer


def test_sage_formula_detaches_conditional_and_keeps_unconditional_norm_live():
    conditional = torch.tensor([[[1., 0., 0., 0.], [0., 1., 0., 0.]]], requires_grad=True)
    unconditional = torch.tensor([[[1., 2., 0., 0.], [0., 0., 3., 0.]]], requires_grad=True)
    loss = sage_alignment_loss(conditional, unconditional, split_factor=4,
                               columns=torch.tensor([0]))
    torch.testing.assert_close(loss, torch.tensor(13. / 14.))
    loss.backward()
    assert conditional.grad is None
    assert unconditional.grad is not None
    assert unconditional.grad[0, 0, 0] != 0  # denominator is not detached


def test_rank_deficiency_and_invalid_pair_fail_explicitly():
    with pytest.raises(ValueError, match="rank deficient"):
        sage_alignment_loss(torch.zeros(1, 2, 4), torch.ones(1, 2, 4), split_factor=4)
    with pytest.raises(ValueError, match="paired"):
        sage_alignment_loss(torch.ones(1, 2, 4), torch.ones(1, 3, 4), split_factor=4)


def test_policy_pairs_identical_latent_and_step_and_cleans_hooks():
    layer = torch.nn.Linear(4, 4, bias=False)
    class Pipeline:
        def sage_alignment_layers(self):
            return (("layer", layer),)
    pipeline = Pipeline()
    policy = SageCfgAlignmentPolicy(weight=.3, split_factor=4, epsilon=1e-12, empty_value=0.)
    policy.configure_pipeline(pipeline)
    policy.before_forward(pipeline, {}, training=True)
    noisy = torch.tensor([[[1., 2., 3., 4.], [2., 1., 0., 1.]]])
    time = torch.tensor([.37])
    inputs = TrainingInputs(noisy, time, noisy, noisy, {"t5": torch.ones_like(noisy)})
    observed = []
    def predict(arg):
        observed.append(arg)
        return layer(arg.noisy_latents + arg.text_embeds["t5"])
    prediction = policy.predict(pipeline=pipeline, inputs=inputs, predict=predict, training=True)
    assert observed[0].noisy_latents is observed[1].noisy_latents is noisy
    assert observed[0].timestep is observed[1].timestep is time
    assert torch.count_nonzero(observed[0].text_embeds["t5"]) == 0
    assert observed[1] is inputs and len(layer._forward_hooks) == 0
    aux = policy.prediction_auxiliary_losses(PredictionContext({}, inputs, prediction, True))
    aux["sage_cfg_alignment"].backward()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()


def test_disabled_policy_preserves_prediction_identity():
    token = object()
    calls = []
    out = TrainingPolicySet().predict(pipeline=object(), inputs=token,
                                      predict=lambda x: calls.append(x) or token, training=True)
    assert out is token and calls == [token]


def test_config_rejects_dropout_and_mutable_routing_state():
    cfg = TrainingConfig.from_dict({"training": {"gradient_checkpointing": "off",
        "policy_options": {"sage_cfg_alignment": {"enabled": True, "weight": .1}}}})
    assert not _validate_config(cfg)
    cfg.strategy.params["conditioning_dropout_p"] = .2
    cfg.model.params.moe_bias_update_rate = .1
    errors = _validate_config(cfg)
    assert any("conditioning_dropout" in item for item in errors)
    assert any("moe_bias_update_rate" in item for item in errors)


def test_native_lingbot_trainer_emits_sage_and_trainable_gradients():
    register_builtin_components()
    cfg = TrainingConfig(
        model=ModelConfig(type="lingbot-video", path="./models/lingbot_video",
            params=ModelParams(variant="tiny-video", latent_channels=2, num_experts=4,
                experts_per_token=2, shared_experts=1, hidden_size=16, num_layers=1,
                attention_heads=2, patch_size=1)),
        training=TrainingSection(seed=12, batch_size=1, gradient_checkpointing="off",
            policy_options={"sage_cfg_alignment": {"enabled": True, "weight": .1, "split_factor": 8}}),
    )
    trainer = Trainer(cfg)
    loss, metrics = trainer.compute_loss({"latents": torch.randn(1, 2, 3, 2, 2),
                                          "text_embeds": torch.randn(1, 3, 16)})
    assert torch.isfinite(metrics["auxiliary_losses"]["sage_cfg_alignment"])
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in trainer.get_trainable_parameters())
