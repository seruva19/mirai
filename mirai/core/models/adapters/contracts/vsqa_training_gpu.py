"""CUDA/CPU output and gradient parity for the eager VSQA curriculum."""

import pytest
import torch

from mirai.core.models.nvfp4_sparse_attention import (
    VSQACoarseGate, VSQATrainingContext, VSQATrainingPolicy, vsqa_training_attention,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("stage", ["quantized", "sparse_quantized"])
def test_cuda_autocast_output_loss_and_gradients_match_cpu(stage):
    generator = torch.Generator().manual_seed(971)
    source = [torch.randn(1, 10, 2, 8, generator=generator) for _ in range(3)]
    policy = VSQATrainingPolicy((1, 2, 2), .5, 0, 1, 10000)
    context = VSQATrainingContext(policy, (1, 2, 4), stage)
    results = []
    for device in ("cpu", "cuda"):
        q, k, v = [tensor.to(device).requires_grad_() for tensor in source]
        gate = VSQACoarseGate(2, 8, device=torch.device(device))
        with torch.no_grad():
            gate.scale.fill_(.125)
            gate.bias.fill_(.25)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            output = vsqa_training_attention(q, k, v, context=context, gate=gate)
            loss = output.square().mean()
        args = (q, k, v) if stage == "quantized" else (q, k, v, gate.scale, gate.bias)
        gradients = torch.autograd.grad(loss, args)
        results.append((output.detach().cpu(), loss.detach().cpu(),
                        [grad.detach().cpu() for grad in gradients]))
    torch.testing.assert_close(results[1][0], results[0][0], rtol=2e-3, atol=2e-4)
    torch.testing.assert_close(results[1][1], results[0][1], rtol=2e-3, atol=2e-4)
    for actual, expected in zip(results[1][2], results[0][2]):
        torch.testing.assert_close(actual, expected, rtol=3e-3, atol=3e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_native_lora_and_gate_gradients_match_checkpoint_recompute(tmp_path):
    from mirai.core.models.adapters.contracts.vsqa_training import _pipeline

    generator = torch.Generator().manual_seed(1101)
    sample = torch.randn(1, 2, 2, 4, 4, generator=generator)
    text = torch.randn(1, 3, 16, generator=generator).cuda()
    observations = []
    for checkpoint in ("off", "standard"):
        pipeline = _pipeline(tmp_path).cuda().train()
        pipeline.set_gradient_checkpointing(checkpoint)
        pipeline.set_vsqa_training_progress(step=4)
        latent = sample.cuda().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = pipeline(latent, torch.tensor([.8], device="cuda"), {"t5": text})
            loss = output.float().square().mean()
        pipeline.set_vsqa_training_progress(step=0)
        loss.backward()
        gradients = {name: parameter.grad.detach().cpu().clone()
                     for name, parameter in pipeline.get_named_trainable_parameters()
                     if parameter.grad is not None}
        assert any("_mirai_vsqa_gate" in name and grad.abs().sum() > 0
                   for name, grad in gradients.items())
        assert any("lora_" in name and grad.abs().sum() > 0 for name, grad in gradients.items())
        observations.append((output.detach().cpu(), loss.detach().cpu(),
                             latent.grad.detach().cpu(), gradients))
    torch.testing.assert_close(observations[0][0], observations[1][0], rtol=2e-3, atol=2e-4)
    torch.testing.assert_close(observations[0][1], observations[1][1], rtol=2e-3, atol=2e-4)
    torch.testing.assert_close(observations[0][2], observations[1][2], rtol=3e-3, atol=3e-4)
    assert observations[0][3].keys() == observations[1][3].keys()
    for name in observations[0][3]:
        torch.testing.assert_close(observations[0][3][name], observations[1][3][name],
                                   rtol=3e-3, atol=3e-4)
