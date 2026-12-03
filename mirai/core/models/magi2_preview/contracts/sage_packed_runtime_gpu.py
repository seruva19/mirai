"""CUDA contract for paired SAGE with resident MAGI-2 packed expert LoRA."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import pytest
import torch

from mirai.core.models.magi2_preview.contracts.sage_runtime import _packed_fixture
from mirai.core.models.magi2_preview.sage_alignment import pair_magi2_sage_media_writes
from mirai.core.models.magi2_preview.sage_runtime import _process_rng_state, _set_process_rng_state
from mirai.core.training.policies.sage_cfg_alignment import sage_alignment_loss


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_packed_lora_paired_media_gradient_parity(monkeypatch):
    from mirai.vendors.magi2_preview.model import magi2_preview as native
    from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy

    monkeypatch.setenv("MAGI2_MHC_BACKEND", "torch")
    monkeypatch.setattr(native, "_HAS_MAGI2_FAST_ATTENTION", False)
    original_process_input = Magi2DataProxy.process_input
    observed_audio = []

    def observe_audio(proxy, item):
        observed_audio.append(item.audio_x_t.detach().clone())
        return original_process_input(proxy, item)

    monkeypatch.setattr(Magi2DataProxy, "process_input", observe_audio)
    torch.manual_seed(319)
    device = torch.device("cuda", torch.cuda.current_device())
    pipeline, runtime, inputs, backend = _packed_fixture(device)
    layers = runtime._validate_runtime(inputs)
    modules = [layer.moe_mlp for _, layer in layers]
    adapters = [adapter for module in modules for adapter in module._mirai_expert_lora.values()]
    with torch.no_grad():
        for adapter in adapters:
            adapter.lora_b.normal_(std=.03)

    trainables = [(name, parameter) for name, parameter in pipeline.transformer.named_parameters()
                  if parameter.requires_grad]
    assert trainables
    packed_before = {
        (name, key): value.detach().clone()
        for name, store in pipeline._expert_stores.items() for key, value in store.named_buffers()
    }
    initial_rng = _process_rng_state(device)
    initial_audio = pipeline._audio_noise_generator.get_state()
    initial_backend = dict(backend._resolved)
    initial_alphas = [adapter._alpha_value for adapter in adapters]
    projection = torch.Generator(device="cpu")
    projection.set_state(runtime._projection_generator.get_state())

    def make_inputs():
        latent = inputs.noisy_latents.detach().clone().requires_grad_()
        return replace(inputs, noisy_latents=latent)

    calls = []

    def forward(value):
        result = pipeline(value.noisy_latents, value.timestep, value.text_embeds, **value.extra_forward_kwargs)
        calls.append((value, pipeline.data_proxy._saved_data, dict(pipeline.data_proxy._saved_data),
                      pipeline._last_audio_prediction, pipeline._last_diagnostics))
        return result

    reference_inputs = make_inputs()
    with runtime._capture(layers, 1) as reference_conditional:
        reference_prediction = forward(reference_inputs)
    after_rng = _process_rng_state(device)
    after_audio = pipeline._audio_noise_generator.get_state()
    after_backend = dict(backend._resolved)
    after_alphas = [adapter._alpha_value for adapter in adapters]
    null_inputs = replace(reference_inputs, text_embeds={
        "magi2": reference_inputs.noisy_latents.new_empty((1, 0, 5120)),
    })
    _set_process_rng_state(initial_rng, device)
    pipeline._audio_noise_generator.set_state(initial_audio)
    with runtime._capture(layers, 1) as reference_unconditional:
        forward(null_inputs)
    reference_audio_prediction = calls[0][3].detach().clone()
    _set_process_rng_state(after_rng, device)
    pipeline._audio_noise_generator.set_state(after_audio)

    terms = []
    for name, _ in layers:
        conditional, unconditional = pair_magi2_sage_media_writes(
            reference_conditional[name], reference_unconditional[name],
        )
        count = conditional.shape[0] * conditional.shape[1]
        columns = torch.randperm(count, generator=projection)[:min(count, conditional.shape[2] // 64)].to(device)
        terms.append(sage_alignment_loss(conditional, unconditional, split_factor=64,
                                         epsilon=1e-12, columns=columns))
    reference_loss = torch.stack(terms).sum()
    reference_total = reference_prediction.float().square().mean() + .1 * reference_loss
    reference_gradients = torch.autograd.grad(
        reference_total, [reference_inputs.noisy_latents, *(parameter for _, parameter in trainables)],
        allow_unused=True,
    )

    backend._resolved.clear()
    backend._resolved.update(initial_backend)
    for adapter, alpha in zip(adapters, initial_alphas, strict=True):
        adapter._alpha_value = alpha
    _set_process_rng_state(initial_rng, device)
    pipeline._audio_noise_generator.set_state(initial_audio)
    calls.clear()
    observed_audio.clear()
    actual_inputs = make_inputs()
    actual_writes = []
    capture = runtime._capture

    @contextmanager
    def observe_writes(*args):
        with capture(*args) as writes:
            yield writes
            actual_writes.append(dict(writes))

    monkeypatch.setattr(runtime, "_capture", observe_writes)
    actual_prediction, actual_loss = runtime.predict(actual_inputs, forward)
    assert [int(call[0].text_embeds.get("t5", call[0].text_embeds.get("magi2")).shape[1]) for call in calls] == [3, 0]
    assert calls[0][0].noisy_latents is calls[1][0].noisy_latents
    assert calls[0][0].timestep is calls[1][0].timestep
    assert len(observed_audio) == 2
    torch.testing.assert_close(observed_audio[0], observed_audio[1])
    assert pipeline.data_proxy._saved_data is calls[0][1]
    assert all(pipeline.data_proxy._saved_data[key] is value for key, value in calls[0][2].items())
    assert pipeline._last_audio_prediction is calls[0][3]
    assert pipeline._last_diagnostics is calls[0][4]
    assert torch.equal(torch.get_rng_state(), after_rng[0])
    assert torch.equal(torch.cuda.get_rng_state(device), after_rng[1])
    assert torch.equal(pipeline._audio_noise_generator.get_state(), after_audio)
    assert torch.equal(runtime._projection_generator.get_state(), projection.get_state())
    assert backend._resolved == after_backend
    assert [adapter._alpha_value for adapter in adapters] == after_alphas
    torch.testing.assert_close(actual_prediction, reference_prediction)
    torch.testing.assert_close(pipeline._last_audio_prediction, reference_audio_prediction)
    torch.testing.assert_close(actual_loss, reference_loss)
    assert len(actual_writes) == 2
    for name, _ in layers:
        actual_pair = pair_magi2_sage_media_writes(actual_writes[0][name], actual_writes[1][name])
        reference_pair = pair_magi2_sage_media_writes(reference_conditional[name], reference_unconditional[name])
        for actual, expected in zip(actual_pair, reference_pair, strict=True):
            assert actual.numel() > 0 and actual.requires_grad
            torch.testing.assert_close(actual, expected)

    actual_total = actual_prediction.float().square().mean() + .1 * actual_loss
    actual_gradients = torch.autograd.grad(
        actual_total, [actual_inputs.noisy_latents, *(parameter for _, parameter in trainables)],
        allow_unused=True,
    )
    for actual, expected in zip(actual_gradients, reference_gradients, strict=True):
        assert (actual is None) == (expected is None)
        if actual is not None:
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-5)
    for key in ("W_gate", "W_up", "W_down"):
        for factor in ("lora_a", "lora_b"):
            matched = [gradient for (name, _), gradient in zip(trainables, actual_gradients[1:], strict=True)
                       if f"._mirai_expert_lora.{key}.{factor}" in name and gradient is not None]
            assert matched and any(torch.count_nonzero(gradient) for gradient in matched)
    for name, store in pipeline._expert_stores.items():
        for key, value in store.named_buffers():
            assert not value.requires_grad
            assert torch.equal(value, packed_before[name, key])
